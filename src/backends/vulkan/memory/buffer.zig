// Vulkan buffer allocation and management
// Refactor: Now uses vk.zig types instead of ?*anyopaque

const std = @import("std");
const memory = @import("memory.zig");
const suballocator_mod = @import("suballocator.zig");
const vk_mod = @import("../core/vk.zig");
const vk = vk_mod.vk;
const device_mod = @import("../device/device.zig");
const queue_mod = @import("../device/queue.zig");
const context_mod = @import("../core/context.zig");
const env = @import("../env.zig");

fn syncQueue(dev: *device_mod.VkDevice) *queue_mod.VkQueue {
    // Multi-device correctness: use the compute queue for synchronous staging transfers.
    //
    // Rationale:
    // - Our buffers are created with `VK_SHARING_MODE_EXCLUSIVE`.
    // - The sync staging helpers in this file submit copy/fill command buffers directly and
    //   (by design) do not participate in the backend's timeline-semaphore submission graph.
    // - If these helpers submit work on a dedicated transfer queue family, the lack of
    //   semaphores/ownership transfers can cause missing memory dependencies (stale reads),
    //   which shows up as incorrect logits on multi-GPU (e.g. "2+2" -> "100000...").
    //
    // The compute queue is created with `ComputeAndTransfer` stage flags (vendor parity) so
    // transfer commands are valid on it.
    //
    // NOTE: Bug #21 tested - using transfer_queue (like vendor) had no effect on the issue.
    return &dev.compute_queue;
}

fn cmdBarrierBeforeTransferRead(vkd: vk.DeviceWrapper, cmd_buf: vk.CommandBuffer) void {
    // Ensure prior shader/transfer writes are visible to transfer reads in this command stream.
    const barrier = vk.MemoryBarrier{
        .src_access_mask = .{ .shader_write = true, .transfer_write = true },
        .dst_access_mask = .{ .transfer_read = true },
    };
    vkd.cmdPipelineBarrier(
        cmd_buf,
        .{ .compute_shader = true, .transfer = true }, // srcStageMask
        .{ .transfer = true }, // dstStageMask
        .{},
        &.{barrier},
        null,
        null,
    );
}

fn cmdBarrierBeforeTransferWrite(vkd: vk.DeviceWrapper, cmd_buf: vk.CommandBuffer) void {
    // Ensure prior shader/transfer operations are complete before transfer writes.
    // Vendor parity: ggml_vk_sync_buffers is called before every copy operation.
    const barrier = transferWriteBarrier();
    vkd.cmdPipelineBarrier(
        cmd_buf,
        .{ .compute_shader = true, .transfer = true }, // srcStageMask
        .{ .transfer = true }, // dstStageMask
        .{},
        &.{barrier},
        null,
        null,
    );
}

fn transferWriteBarrier() vk.MemoryBarrier {
    return .{
        .src_access_mask = .{ .shader_write = true, .shader_read = true, .transfer_write = true, .transfer_read = true },
        .dst_access_mask = .{ .transfer_write = true },
    };
}

fn cmdBarrierAfterTransferWrite(vkd: vk.DeviceWrapper, cmd_buf: vk.CommandBuffer) void {
    // Ensure transfer writes are visible to subsequent shader/transfer reads.
    const barrier = vk.MemoryBarrier{
        .src_access_mask = .{ .transfer_write = true },
        .dst_access_mask = .{ .shader_read = true, .transfer_read = true },
    };
    vkd.cmdPipelineBarrier(
        cmd_buf,
        .{ .transfer = true }, // srcStageMask
        .{ .compute_shader = true, .transfer = true }, // dstStageMask
        .{},
        &.{barrier},
        null,
        null,
    );
}

// =============================================================================
// Sync Staging Cache (host-visible staging for sync read/write)
// =============================================================================

// Keyed by device index + thread id to avoid accidental data races when callers
// use synchronous read/write from multiple threads.
const SyncStagingKey = struct {
    device_idx: usize,
    thread_id: usize,
};

const SyncStagingCache = struct {
    allocator: std.mem.Allocator,
    mutex: std.Io.Mutex = .init,
    map: std.AutoHashMap(SyncStagingKey, *VkBuffer),

    fn init(allocator: std.mem.Allocator) SyncStagingCache {
        return .{
            .allocator = allocator,
            .map = std.AutoHashMap(SyncStagingKey, *VkBuffer).init(allocator),
        };
    }

    fn deinit(self: *SyncStagingCache) void {
        var it = self.map.valueIterator();
        while (it.next()) |buf_ptr| {
            const buf = buf_ptr.*;
            if (buf.device) |dev| {
                destroyBuffer(dev.allocator, buf);
            } else {
                destroyBuffer(self.allocator, buf);
            }
        }
        self.map.deinit();
    }

    fn getOrCreate(self: *SyncStagingCache, dev: *device_mod.VkDevice, size: u64) !*VkBuffer {
        const key = SyncStagingKey{
            .device_idx = dev.idx,
            .thread_id = @intCast(std.Thread.getCurrentId()),
        };

        std.Io.Threaded.mutexLockUncancelable(&self.mutex);
        defer std.Io.Threaded.mutexUnlock(&self.mutex);

        if (self.map.get(key)) |existing| {
            if (existing.size >= size) return existing;

            // Grow exponentially to reduce churn.
            const doubled = existing.size * 2;
            const desired = @max(size, doubled);
            const alloc_size = std.mem.alignForward(u64, desired, 4096);

            destroyBuffer(dev.allocator, existing);
            _ = self.map.remove(key);

            const new_buf = try createStagingBuffer(dev.allocator, dev, alloc_size);
            self.map.put(key, new_buf) catch |err| {
                destroyBuffer(dev.allocator, new_buf);
                return err;
            };
            return new_buf;
        }

        const alloc_size = std.mem.alignForward(u64, size, 4096);
        const new_buf = try createStagingBuffer(dev.allocator, dev, alloc_size);
        self.map.put(key, new_buf) catch |err| {
            destroyBuffer(dev.allocator, new_buf);
            return err;
        };
        return new_buf;
    }
};

var global_sync_staging_cache: ?SyncStagingCache = null;

fn getGlobalSyncStagingCache(allocator: std.mem.Allocator) *SyncStagingCache {
    if (global_sync_staging_cache == null) {
        global_sync_staging_cache = SyncStagingCache.init(allocator);
    }
    return &global_sync_staging_cache.?;
}

pub fn deinitGlobalSyncStagingCache() void {
    if (global_sync_staging_cache) |*cache| {
        cache.deinit();
        global_sync_staging_cache = null;
    }
}

// =============================================================================
// Sync Transfer Cache (command buffer + fence)
// =============================================================================

const SyncTransferResources = struct {
    dev: *device_mod.VkDevice,
    cmd_pool: vk.CommandPool,
    cmd_buf: vk.CommandBuffer,
    fence: vk.Fence,
    fence_pending: bool = false,
    device_lost: bool = false,
    resources_released: bool = false,

    fn mapError(self: *SyncTransferResources, err: anyerror) anyerror {
        if (err == error.DeviceLost) self.device_lost = true;
        return mapSyncTransferError(err);
    }

    fn wait(self: *SyncTransferResources, vkd: vk.DeviceWrapper) !void {
        if (!self.fence_pending) return;
        _ = vkd.waitForFences(self.dev.device, &.{self.fence}, vk.Bool32.true, std.math.maxInt(u64)) catch |err| {
            if (err == error.DeviceLost) {
                self.fence_pending = false;
                self.device_lost = true;
            }
            return err;
        };
        self.fence_pending = false;
    }

    fn submitAndWait(self: *SyncTransferResources, vkd: vk.DeviceWrapper, queue: vk.Queue, submit_info: vk.SubmitInfo) !void {
        if (self.device_lost) return error.DeviceLost;
        try self.wait(vkd);

        vkd.resetFences(self.dev.device, &.{self.fence}) catch |err| {
            if (err == error.DeviceLost) self.device_lost = true;
            return self.mapError(err);
        };
        queue_mod.submitSerializedWithMutex(&self.dev.queue_api_mutex, vkd, queue, &.{submit_info}, self.fence) catch |err| {
            if (err == error.DeviceLost) {
                // A device-lost submit is treated as submitted for resource lifetime.
                self.device_lost = true;
                self.fence_pending = true;
                self.wait(vkd) catch |wait_err| {
                    std.log.debug("vk sync transfer wait after DeviceLost failed: {s}", .{@errorName(wait_err)});
                };
                return error.DeviceLost;
            }
            return self.mapError(err);
        };
        self.fence_pending = true;
        self.wait(vkd) catch |err| return self.mapError(err);
    }
};

fn mapVulkanTransferError(err: anyerror) anyerror {
    return switch (err) {
        error.DeviceLost => error.DeviceLost,
        error.OutOfHostMemory, error.OutOfMemory => error.OutOfHostMemory,
        error.OutOfDeviceMemory, error.AllocationFailed => error.OutOfDeviceMemory,
        error.VulkanError => error.VulkanError,
        else => blk: {
            std.log.warn("vk transfer error mapped to VulkanError: {s}", .{@errorName(err)});
            break :blk error.VulkanError;
        },
    };
}

fn mapSyncTransferError(err: anyerror) anyerror {
    return mapVulkanTransferError(err);
}

fn mapPipelinedTransferError(err: anyerror) anyerror {
    return mapVulkanTransferError(err);
}

const SyncTransferCache = struct {
    allocator: std.mem.Allocator,
    mutex: std.Io.Mutex = .init,
    map: std.AutoHashMap(SyncStagingKey, SyncTransferResources),

    fn init(allocator: std.mem.Allocator) SyncTransferCache {
        return .{
            .allocator = allocator,
            .map = std.AutoHashMap(SyncStagingKey, SyncTransferResources).init(allocator),
        };
    }

    fn deinit(self: *SyncTransferCache) bool {
        var can_release_cache = true;
        var it = self.map.valueIterator();
        while (it.next()) |res_ptr| {
            const res = res_ptr;
            if (res.resources_released) continue;

            // Skip if vkd is not available or device handle is null
            const vkd = res.dev.vkd orelse {
                can_release_cache = false;
                continue;
            };
            if (res.dev.device == .null_handle) {
                can_release_cache = false;
                continue;
            }
            res.wait(vkd) catch |err| {
                if (res.fence_pending) {
                    std.log.err("vk transfer: retaining sync transfer resources device={} after fence wait error={s}", .{ res.dev.idx, @errorName(err) });
                    can_release_cache = false;
                    continue;
                }
            };
            if (res.cmd_buf != .null_handle and res.cmd_pool != .null_handle) {
                vkd.freeCommandBuffers(res.dev.device, res.cmd_pool, &.{res.cmd_buf});
                res.cmd_buf = .null_handle;
            }
            if (res.fence != .null_handle) {
                vkd.destroyFence(res.dev.device, res.fence, null);
                res.fence = .null_handle;
            }
            res.resources_released = true;
        }
        if (!can_release_cache) return false;
        self.map.deinit();
        return true;
    }

    fn getOrCreate(self: *SyncTransferCache, dev: *device_mod.VkDevice) !*SyncTransferResources {
        const key = SyncStagingKey{
            .device_idx = dev.idx,
            .thread_id = @intCast(std.Thread.getCurrentId()),
        };

        std.Io.Threaded.mutexLockUncancelable(&self.mutex);
        defer std.Io.Threaded.mutexUnlock(&self.mutex);

        if (self.map.getPtr(key)) |existing| {
            if (existing.device_lost) return error.DeviceLost;
            existing.wait(dev.vkd orelse return error.NoDeviceWrapper) catch |err| return mapSyncTransferError(err);
            return existing;
        }

        try self.map.ensureUnusedCapacity(1);
        const vkd = dev.vkd orelse return error.NoDeviceWrapper;
        const cmd_pool = syncQueue(dev).cmd_pool.pool_handle orelse return error.NoCommandPool;

        const alloc_info = vk.CommandBufferAllocateInfo{
            .command_pool = cmd_pool,
            .level = .primary,
            .command_buffer_count = 1,
        };

        var cmd_buf: vk.CommandBuffer = undefined;
        vkd.allocateCommandBuffers(dev.device, &alloc_info, @ptrCast(&cmd_buf)) catch |err| return mapSyncTransferError(err);

        const fence = vkd.createFence(dev.device, &vk.FenceCreateInfo{ .flags = .{} }, null) catch |err| {
            if (dev.device != .null_handle) {
                vkd.freeCommandBuffers(dev.device, cmd_pool, &.{cmd_buf});
            }
            return mapSyncTransferError(err);
        };

        self.map.putAssumeCapacity(key, .{
            .dev = dev,
            .cmd_pool = cmd_pool,
            .cmd_buf = cmd_buf,
            .fence = fence,
        });

        return self.map.getPtr(key).?;
    }
};

var global_sync_transfer_cache: ?SyncTransferCache = null;

fn getGlobalSyncTransferCache(allocator: std.mem.Allocator) *SyncTransferCache {
    if (global_sync_transfer_cache == null) {
        global_sync_transfer_cache = SyncTransferCache.init(allocator);
    }
    return &global_sync_transfer_cache.?;
}

pub fn deinitGlobalSyncTransferCache() bool {
    if (global_sync_transfer_cache) |*cache| {
        if (!cache.deinit()) return false;
        global_sync_transfer_cache = null;
    }
    return true;
}

// =============================================================================
// Pipelined Sync Transfer Cache (double-buffered staging + fences)
// =============================================================================

fn transferStagingSize(max_batch_bytes: u64, regions: anytype) u64 {
    var total_bytes: u64 = 0;
    for (regions) |region| total_bytes +|= region.size;
    if (total_bytes == 0) return 0;
    if (total_bytes >= max_batch_bytes) return max_batch_bytes;
    const bucket = std.math.ceilPowerOfTwo(u64, total_bytes) catch max_batch_bytes;
    return @min(max_batch_bytes, bucket);
}

const PipelinedLane = struct {
    dev: *device_mod.VkDevice,
    staging: *VkBuffer,
    cmd_buf: vk.CommandBuffer,
    fence: vk.Fence,
    fence_pending: bool = false,
};

const PipelinedWriteResources = struct {
    allocator: std.mem.Allocator,
    dev: *device_mod.VkDevice,
    staging_size: u64,
    lanes: std.ArrayList(PipelinedLane),
    next_lane: usize = 0,
    resources_released: bool = false,
    device_lost: bool = false,

    fn init(allocator: std.mem.Allocator, dev: *device_mod.VkDevice, staging_size: u64, lane_count: usize) !PipelinedWriteResources {
        const vkd = dev.vkd orelse return error.NoDeviceWrapper;
        const cmd_pool = syncQueue(dev).cmd_pool.pool_handle orelse return error.NoCommandPool;

        var lanes = std.ArrayList(PipelinedLane).empty;
        errdefer {
            for (lanes.items) |lane| {
                destroyBuffer(dev.allocator, lane.staging);
                vkd.freeCommandBuffers(dev.device, cmd_pool, &.{lane.cmd_buf});
                vkd.destroyFence(dev.device, lane.fence, null);
            }
            lanes.deinit(allocator);
        }
        try lanes.ensureTotalCapacity(allocator, lane_count);

        const alloc_info = vk.CommandBufferAllocateInfo{
            .command_pool = cmd_pool,
            .level = .primary,
            .command_buffer_count = 1,
        };

        var i: usize = 0;
        while (i < lane_count) : (i += 1) {
            const staging = try createStagingBuffer(dev.allocator, dev, staging_size);
            errdefer destroyBuffer(dev.allocator, staging);

            var cmd_buf: vk.CommandBuffer = undefined;
            vkd.allocateCommandBuffers(dev.device, &alloc_info, @ptrCast(&cmd_buf)) catch |err| return mapPipelinedTransferError(err);
            errdefer vkd.freeCommandBuffers(dev.device, cmd_pool, &.{cmd_buf});

            const fence = vkd.createFence(dev.device, &vk.FenceCreateInfo{ .flags = .{} }, null) catch |err| return mapPipelinedTransferError(err);
            errdefer vkd.destroyFence(dev.device, fence, null);

            lanes.appendAssumeCapacity(.{
                .dev = dev,
                .staging = staging,
                .cmd_buf = cmd_buf,
                .fence = fence,
                .fence_pending = false,
            });
        }

        return .{
            .allocator = allocator,
            .dev = dev,
            .staging_size = staging_size,
            .lanes = lanes,
            .next_lane = 0,
            .resources_released = false,
        };
    }

    fn deinit(self: *PipelinedWriteResources) bool {
        if (self.resources_released) return true;
        if (self.lanes.items.len == 0) {
            self.lanes.deinit(self.allocator);
            self.lanes = .empty;
            self.resources_released = true;
            return true;
        }
        const vkd = self.dev.vkd orelse return false;
        const cmd_pool = syncQueue(self.dev).cmd_pool.pool_handle orelse return false;

        // Drain in-flight work (best-effort).
        var can_destroy = true;
        for (self.lanes.items) |*lane| {
            if (!lane.fence_pending) continue;
            _ = vkd.waitForFences(self.dev.device, &.{lane.fence}, vk.Bool32.true, std.math.maxInt(u64)) catch |err| {
                if (err == error.DeviceLost) {
                    lane.fence_pending = false;
                } else {
                    std.log.err("vk transfer: retaining write lane after drain failure device={} error={s}", .{ self.dev.idx, @errorName(err) });
                    can_destroy = false;
                }
                continue;
            };
            lane.fence_pending = false;
        }
        if (!can_destroy) return false;

        for (self.lanes.items) |lane| {
            destroyBuffer(self.dev.allocator, lane.staging);
            vkd.freeCommandBuffers(self.dev.device, cmd_pool, &.{lane.cmd_buf});
            vkd.destroyFence(self.dev.device, lane.fence, null);
        }
        self.lanes.deinit(self.allocator);
        self.lanes = .empty;
        self.resources_released = true;
        return true;
    }

    fn ensureStagingSize(self: *PipelinedWriteResources, staging_size: u64) !void {
        if (self.device_lost) return error.DeviceLost;
        if (staging_size <= self.staging_size) return;

        const vkd = self.dev.vkd orelse return error.NoDeviceWrapper;

        // Drain before resizing.
        for (self.lanes.items) |*lane| {
            if (!lane.fence_pending) continue;
            _ = vkd.waitForFences(self.dev.device, &.{lane.fence}, vk.Bool32.true, std.math.maxInt(u64)) catch |err| {
                if (err == error.DeviceLost) self.device_lost = true;
                return mapPipelinedTransferError(err);
            };
            lane.fence_pending = false;
        }

        const replacements = try self.allocator.alloc(*VkBuffer, self.lanes.items.len);
        defer self.allocator.free(replacements);
        var created: usize = 0;
        errdefer for (replacements[0..created]) |staging| destroyBuffer(self.dev.allocator, staging);

        for (replacements) |*staging| {
            staging.* = try createStagingBuffer(self.dev.allocator, self.dev, staging_size);
            created += 1;
        }

        for (self.lanes.items, 0..) |*lane, i| {
            destroyBuffer(self.dev.allocator, lane.staging);
            lane.staging = replacements[i];
        }
        self.staging_size = staging_size;
    }

    fn acquireLane(self: *PipelinedWriteResources) !*PipelinedLane {
        if (self.device_lost) return error.DeviceLost;
        if (self.lanes.items.len == 0) return error.NoCommandPool;
        const idx = self.next_lane % self.lanes.items.len;
        self.next_lane = (idx + 1) % self.lanes.items.len;
        const lane = &self.lanes.items[idx];

        const vkd = self.dev.vkd orelse return error.NoDeviceWrapper;
        if (lane.fence_pending) {
            _ = vkd.waitForFences(self.dev.device, &.{lane.fence}, vk.Bool32.true, std.math.maxInt(u64)) catch |err| {
                if (err == error.DeviceLost) self.device_lost = true;
                std.log.err("vk transfer: write-lane fence wait failed device={} error={s}", .{ self.dev.idx, @errorName(err) });
                return mapPipelinedTransferError(err);
            };
            lane.fence_pending = false;
        }
        return lane;
    }

    fn submitLane(self: *PipelinedWriteResources, lane: *PipelinedLane) !void {
        if (self.device_lost) return error.DeviceLost;
        const vkd = self.dev.vkd orelse return error.NoDeviceWrapper;
        const queue = syncQueue(self.dev).queue;
        if (queue == .null_handle) return error.NoQueue;

        const submit_info = vk.SubmitInfo{
            .wait_semaphore_count = 0,
            .p_wait_semaphores = null,
            .p_wait_dst_stage_mask = null,
            .command_buffer_count = 1,
            .p_command_buffers = @ptrCast(&lane.cmd_buf),
            .signal_semaphore_count = 0,
            .p_signal_semaphores = null,
        };

        vkd.resetFences(self.dev.device, &.{lane.fence}) catch |err| {
            std.log.err("vk transfer: write-lane fence reset failed device={} error={s}", .{ self.dev.idx, @errorName(err) });
            if (err == error.DeviceLost) self.device_lost = true;
            return mapPipelinedTransferError(err);
        };
        queue_mod.submitSerializedWithMutex(&self.dev.queue_api_mutex, vkd, queue, &.{submit_info}, lane.fence) catch |err| {
            if (err == error.DeviceLost) {
                self.device_lost = true;
                lane.fence_pending = true;
            }
            std.log.err("vk transfer: write-lane queue submit failed device={} error={s}", .{ self.dev.idx, @errorName(err) });
            return mapPipelinedTransferError(err);
        };
        lane.fence_pending = true;
    }

    fn drain(self: *PipelinedWriteResources) !void {
        if (self.device_lost) return error.DeviceLost;
        const vkd = self.dev.vkd orelse return error.NoDeviceWrapper;
        for (self.lanes.items) |*lane| {
            if (!lane.fence_pending) continue;
            _ = vkd.waitForFences(self.dev.device, &.{lane.fence}, vk.Bool32.true, std.math.maxInt(u64)) catch |err| {
                if (err == error.DeviceLost) self.device_lost = true;
                std.log.err("vk transfer: write-lane drain failed device={} error={s}", .{ self.dev.idx, @errorName(err) });
                return mapPipelinedTransferError(err);
            };
            lane.fence_pending = false;
        }
    }
};

const PipelinedWriteCache = struct {
    allocator: std.mem.Allocator,
    mutex: std.Io.Mutex = .init,
    map: std.AutoHashMap(SyncStagingKey, PipelinedWriteResources),

    fn init(allocator: std.mem.Allocator) PipelinedWriteCache {
        return .{
            .allocator = allocator,
            .map = std.AutoHashMap(SyncStagingKey, PipelinedWriteResources).init(allocator),
        };
    }

    fn deinit(self: *PipelinedWriteCache) bool {
        var can_release_cache = true;
        var it = self.map.valueIterator();
        while (it.next()) |res| {
            if (!res.deinit()) can_release_cache = false;
        }
        if (!can_release_cache) return false;
        self.map.deinit();
        return true;
    }

    fn getOrCreate(self: *PipelinedWriteCache, dev: *device_mod.VkDevice, staging_size: u64, lane_count: usize) !*PipelinedWriteResources {
        const key = SyncStagingKey{
            .device_idx = dev.idx,
            .thread_id = @intCast(std.Thread.getCurrentId()),
        };

        std.Io.Threaded.mutexLockUncancelable(&self.mutex);
        defer std.Io.Threaded.mutexUnlock(&self.mutex);

        if (self.map.getPtr(key)) |existing| {
            try existing.ensureStagingSize(staging_size);
            return existing;
        }

        try self.map.ensureUnusedCapacity(1);
        const resources = try PipelinedWriteResources.init(self.allocator, dev, staging_size, lane_count);
        self.map.putAssumeCapacity(key, resources);
        return self.map.getPtr(key).?;
    }
};

var global_pipelined_write_cache: ?PipelinedWriteCache = null;

fn getGlobalPipelinedWriteCache(allocator: std.mem.Allocator) *PipelinedWriteCache {
    if (global_pipelined_write_cache == null) {
        global_pipelined_write_cache = PipelinedWriteCache.init(allocator);
    }
    return &global_pipelined_write_cache.?;
}

pub fn deinitGlobalPipelinedWriteCache() bool {
    if (global_pipelined_write_cache) |*cache| {
        if (!cache.deinit()) return false;
        global_pipelined_write_cache = null;
    }
    return true;
}

// =============================================================================
// Pipelined Host-Staged Copy Cache (cross-device migration)
// =============================================================================

const PipelinedCopyKey = struct {
    src_device_idx: usize,
    dst_device_idx: usize,
    thread_id: usize,
};

const PipelinedCopyLane = struct {
    src_dev: *device_mod.VkDevice,
    dst_dev: *device_mod.VkDevice,

    src_staging: *VkBuffer,
    dst_staging: *VkBuffer,

    src_cmd: vk.CommandBuffer,
    dst_cmd: vk.CommandBuffer,

    src_fence: vk.Fence,
    dst_fence: vk.Fence,

    src_pending: bool = false,
    dst_pending: bool = false,
};

const PipelinedCopyResources = struct {
    allocator: std.mem.Allocator,
    src_dev: *device_mod.VkDevice,
    dst_dev: *device_mod.VkDevice,
    staging_size: u64,
    lanes: std.ArrayList(PipelinedCopyLane),
    resources_released: bool = false,
    src_device_lost: bool = false,
    dst_device_lost: bool = false,

    fn init(
        allocator: std.mem.Allocator,
        src_dev: *device_mod.VkDevice,
        dst_dev: *device_mod.VkDevice,
        staging_size: u64,
        lane_count: usize,
    ) !PipelinedCopyResources {
        const src_vkd = src_dev.vkd orelse return error.NoDeviceWrapper;
        const dst_vkd = dst_dev.vkd orelse return error.NoDeviceWrapper;

        const src_pool = syncQueue(src_dev).cmd_pool.pool_handle orelse return error.NoCommandPool;
        const dst_pool = syncQueue(dst_dev).cmd_pool.pool_handle orelse return error.NoCommandPool;

        const alloc_info_src = vk.CommandBufferAllocateInfo{
            .command_pool = src_pool,
            .level = .primary,
            .command_buffer_count = 1,
        };
        const alloc_info_dst = vk.CommandBufferAllocateInfo{
            .command_pool = dst_pool,
            .level = .primary,
            .command_buffer_count = 1,
        };

        var lanes = std.ArrayList(PipelinedCopyLane).empty;
        errdefer {
            for (lanes.items) |lane| {
                destroyBuffer(src_dev.allocator, lane.src_staging);
                destroyBuffer(dst_dev.allocator, lane.dst_staging);
                src_vkd.freeCommandBuffers(src_dev.device, src_pool, &.{lane.src_cmd});
                dst_vkd.freeCommandBuffers(dst_dev.device, dst_pool, &.{lane.dst_cmd});
                src_vkd.destroyFence(src_dev.device, lane.src_fence, null);
                dst_vkd.destroyFence(dst_dev.device, lane.dst_fence, null);
            }
            lanes.deinit(allocator);
        }
        try lanes.ensureTotalCapacity(allocator, lane_count);

        var i: usize = 0;
        while (i < lane_count) : (i += 1) {
            const src_staging = try createStagingBuffer(src_dev.allocator, src_dev, staging_size);
            errdefer destroyBuffer(src_dev.allocator, src_staging);
            const dst_staging = try createStagingBuffer(dst_dev.allocator, dst_dev, staging_size);
            errdefer destroyBuffer(dst_dev.allocator, dst_staging);

            var src_cmd: vk.CommandBuffer = undefined;
            src_vkd.allocateCommandBuffers(src_dev.device, &alloc_info_src, @ptrCast(&src_cmd)) catch |err| return mapPipelinedTransferError(err);
            errdefer src_vkd.freeCommandBuffers(src_dev.device, src_pool, &.{src_cmd});

            var dst_cmd: vk.CommandBuffer = undefined;
            dst_vkd.allocateCommandBuffers(dst_dev.device, &alloc_info_dst, @ptrCast(&dst_cmd)) catch |err| return mapPipelinedTransferError(err);
            errdefer dst_vkd.freeCommandBuffers(dst_dev.device, dst_pool, &.{dst_cmd});

            const src_fence = src_vkd.createFence(src_dev.device, &vk.FenceCreateInfo{ .flags = .{} }, null) catch |err| return mapPipelinedTransferError(err);
            errdefer src_vkd.destroyFence(src_dev.device, src_fence, null);
            const dst_fence = dst_vkd.createFence(dst_dev.device, &vk.FenceCreateInfo{ .flags = .{} }, null) catch |err| return mapPipelinedTransferError(err);
            errdefer dst_vkd.destroyFence(dst_dev.device, dst_fence, null);

            lanes.appendAssumeCapacity(.{
                .src_dev = src_dev,
                .dst_dev = dst_dev,
                .src_staging = src_staging,
                .dst_staging = dst_staging,
                .src_cmd = src_cmd,
                .dst_cmd = dst_cmd,
                .src_fence = src_fence,
                .dst_fence = dst_fence,
                .src_pending = false,
                .dst_pending = false,
            });
        }

        return .{
            .allocator = allocator,
            .src_dev = src_dev,
            .dst_dev = dst_dev,
            .staging_size = staging_size,
            .lanes = lanes,
            .resources_released = false,
        };
    }

    fn deinit(self: *PipelinedCopyResources) bool {
        if (self.resources_released) return true;
        if (self.lanes.items.len == 0) {
            self.lanes.deinit(self.allocator);
            self.lanes = .empty;
            self.resources_released = true;
            return true;
        }
        const src_vkd = self.src_dev.vkd orelse return false;
        const dst_vkd = self.dst_dev.vkd orelse return false;
        const src_pool = syncQueue(self.src_dev).cmd_pool.pool_handle orelse return false;
        const dst_pool = syncQueue(self.dst_dev).cmd_pool.pool_handle orelse return false;

        // Drain (best-effort).
        var can_destroy = true;
        for (self.lanes.items) |*lane| {
            if (lane.src_pending) {
                _ = src_vkd.waitForFences(self.src_dev.device, &.{lane.src_fence}, vk.Bool32.true, std.math.maxInt(u64)) catch |err| {
                    if (err == error.DeviceLost) {
                        lane.src_pending = false;
                    } else {
                        std.log.err("vk transfer: retaining migration source lane after drain failure device={} error={s}", .{ self.src_dev.idx, @errorName(err) });
                        can_destroy = false;
                        continue;
                    }
                };
                lane.src_pending = false;
            }
            if (lane.dst_pending) {
                _ = dst_vkd.waitForFences(self.dst_dev.device, &.{lane.dst_fence}, vk.Bool32.true, std.math.maxInt(u64)) catch |err| {
                    if (err == error.DeviceLost) {
                        lane.dst_pending = false;
                    } else {
                        std.log.err("vk transfer: retaining migration destination lane after drain failure device={} error={s}", .{ self.dst_dev.idx, @errorName(err) });
                        can_destroy = false;
                        continue;
                    }
                };
                lane.dst_pending = false;
            }
        }
        if (!can_destroy) return false;

        for (self.lanes.items) |lane| {
            destroyBuffer(self.src_dev.allocator, lane.src_staging);
            destroyBuffer(self.dst_dev.allocator, lane.dst_staging);
            src_vkd.freeCommandBuffers(self.src_dev.device, src_pool, &.{lane.src_cmd});
            dst_vkd.freeCommandBuffers(self.dst_dev.device, dst_pool, &.{lane.dst_cmd});
            src_vkd.destroyFence(self.src_dev.device, lane.src_fence, null);
            dst_vkd.destroyFence(self.dst_dev.device, lane.dst_fence, null);
        }
        self.lanes.deinit(self.allocator);
        self.lanes = .empty;
        self.resources_released = true;
        return true;
    }

    fn ensureStagingSize(self: *PipelinedCopyResources, staging_size: u64) !void {
        if (self.src_device_lost or self.dst_device_lost) return error.DeviceLost;
        if (staging_size <= self.staging_size) return;

        const src_vkd = self.src_dev.vkd orelse return error.NoDeviceWrapper;
        const dst_vkd = self.dst_dev.vkd orelse return error.NoDeviceWrapper;

        // Drain before resizing.
        for (self.lanes.items) |*lane| {
            if (lane.src_pending) {
                _ = src_vkd.waitForFences(self.src_dev.device, &.{lane.src_fence}, vk.Bool32.true, std.math.maxInt(u64)) catch |err| {
                    if (err == error.DeviceLost) self.src_device_lost = true;
                    return mapPipelinedTransferError(err);
                };
                lane.src_pending = false;
            }
            if (lane.dst_pending) {
                _ = dst_vkd.waitForFences(self.dst_dev.device, &.{lane.dst_fence}, vk.Bool32.true, std.math.maxInt(u64)) catch |err| {
                    if (err == error.DeviceLost) self.dst_device_lost = true;
                    return mapPipelinedTransferError(err);
                };
                lane.dst_pending = false;
            }
        }

        const replacements = try self.allocator.alloc(struct { src: ?*VkBuffer = null, dst: ?*VkBuffer = null }, self.lanes.items.len);
        defer self.allocator.free(replacements);
        @memset(replacements, .{});
        errdefer for (replacements) |replacement| {
            if (replacement.src) |staging| destroyBuffer(self.src_dev.allocator, staging);
            if (replacement.dst) |staging| destroyBuffer(self.dst_dev.allocator, staging);
        };

        for (self.lanes.items, 0..) |_, i| {
            replacements[i].src = try createStagingBuffer(self.src_dev.allocator, self.src_dev, staging_size);
            replacements[i].dst = try createStagingBuffer(self.dst_dev.allocator, self.dst_dev, staging_size);
        }

        for (self.lanes.items, 0..) |*lane, i| {
            destroyBuffer(self.src_dev.allocator, lane.src_staging);
            destroyBuffer(self.dst_dev.allocator, lane.dst_staging);
            lane.src_staging = replacements[i].src.?;
            lane.dst_staging = replacements[i].dst.?;
        }
        self.staging_size = staging_size;
    }

    fn waitLaneSrc(self: *PipelinedCopyResources, lane: *PipelinedCopyLane) !void {
        if (self.src_device_lost) return error.DeviceLost;
        if (!lane.src_pending) return;
        const vkd = self.src_dev.vkd orelse return error.NoDeviceWrapper;
        _ = vkd.waitForFences(self.src_dev.device, &.{lane.src_fence}, vk.Bool32.true, std.math.maxInt(u64)) catch |err| {
            if (err == error.DeviceLost) self.src_device_lost = true;
            std.log.err("vk transfer: migration source-fence wait failed device={} error={s}", .{ self.src_dev.idx, @errorName(err) });
            return mapPipelinedTransferError(err);
        };
        lane.src_pending = false;
    }

    fn waitLaneDst(self: *PipelinedCopyResources, lane: *PipelinedCopyLane) !void {
        if (self.dst_device_lost) return error.DeviceLost;
        if (!lane.dst_pending) return;
        const vkd = self.dst_dev.vkd orelse return error.NoDeviceWrapper;
        _ = vkd.waitForFences(self.dst_dev.device, &.{lane.dst_fence}, vk.Bool32.true, std.math.maxInt(u64)) catch |err| {
            if (err == error.DeviceLost) self.dst_device_lost = true;
            std.log.err("vk transfer: migration destination-fence wait failed device={} error={s}", .{ self.dst_dev.idx, @errorName(err) });
            return mapPipelinedTransferError(err);
        };
        lane.dst_pending = false;
    }

    fn drainDst(self: *PipelinedCopyResources) !void {
        for (self.lanes.items) |*lane| {
            try self.waitLaneDst(lane);
        }
    }
};

const PipelinedCopyCache = struct {
    allocator: std.mem.Allocator,
    mutex: std.Io.Mutex = .init,
    map: std.AutoHashMap(PipelinedCopyKey, PipelinedCopyResources),

    fn init(allocator: std.mem.Allocator) PipelinedCopyCache {
        return .{
            .allocator = allocator,
            .map = std.AutoHashMap(PipelinedCopyKey, PipelinedCopyResources).init(allocator),
        };
    }

    fn deinit(self: *PipelinedCopyCache) bool {
        var can_release_cache = true;
        var it = self.map.valueIterator();
        while (it.next()) |res| {
            if (!res.deinit()) can_release_cache = false;
        }
        if (!can_release_cache) return false;
        self.map.deinit();
        return true;
    }

    fn getOrCreate(
        self: *PipelinedCopyCache,
        src_dev: *device_mod.VkDevice,
        dst_dev: *device_mod.VkDevice,
        staging_size: u64,
        lane_count: usize,
    ) !*PipelinedCopyResources {
        const key = PipelinedCopyKey{
            .src_device_idx = src_dev.idx,
            .dst_device_idx = dst_dev.idx,
            .thread_id = @intCast(std.Thread.getCurrentId()),
        };

        std.Io.Threaded.mutexLockUncancelable(&self.mutex);
        defer std.Io.Threaded.mutexUnlock(&self.mutex);

        if (self.map.getPtr(key)) |existing| {
            try existing.ensureStagingSize(staging_size);
            return existing;
        }

        try self.map.ensureUnusedCapacity(1);
        const resources = try PipelinedCopyResources.init(self.allocator, src_dev, dst_dev, staging_size, lane_count);
        self.map.putAssumeCapacity(key, resources);
        return self.map.getPtr(key).?;
    }
};

var global_pipelined_copy_cache: ?PipelinedCopyCache = null;

fn getGlobalPipelinedCopyCache(allocator: std.mem.Allocator) *PipelinedCopyCache {
    if (global_pipelined_copy_cache == null) {
        global_pipelined_copy_cache = PipelinedCopyCache.init(allocator);
    }
    return &global_pipelined_copy_cache.?;
}

pub fn deinitGlobalPipelinedCopyCache() bool {
    if (global_pipelined_copy_cache) |*cache| {
        if (!cache.deinit()) return false;
        global_pipelined_copy_cache = null;
    }
    return true;
}

// =============================================================================
// Buffer Structure
// =============================================================================

// Represents an allocated GPU buffer with optional host-visible mapping.
// Refactor: Uses typed vk.Buffer and vk.DeviceMemory instead of ?*anyopaque
// Refactor: Renamed from VkBufferStruct, removed pointer alias VkBuffer (was = *VkBuffer)
pub const VkBuffer = struct {
    // Vulkan handles
    buffer: vk.Buffer = .null_handle, // VkBuffer handle
    device_memory: vk.DeviceMemory = .null_handle, // VkDeviceMemory handle
    memory_offset: u64 = 0, // Byte offset within `device_memory` (non-zero when sub-allocated)
    alloc_size: u64 = 0, // Reserved slab size when sub-allocated (0 for dedicated allocations)
    suballoc_slab_id: u64 = 0, // 0 = dedicated VkDeviceMemory owned by this VkBuffer; >0 = owned by VkDevice.suballocator

    // Memory properties (VkMemoryPropertyFlags)
    memory_property_flags: u32 = 0,

    // Host-visible mapped pointer (non-null if host-mapped)
    ptr: ?[*]u8 = null,

    // Buffer size in bytes
    size: u64 = 0,

    // Device address for shaders (VK_KHR_buffer_device_address)
    bda_addr: u64 = 0,

    // Reference to parent device
    device: ?*device_mod.VkDevice = null,

    /// Intrusive link used only while BufferContext retains this buffer for deferred destruction.
    deferred_destroy_next: ?*VkBuffer = null,

    /// Set once the buffer has been zero-cleared for sparse `set_rows` writes.
    set_rows_cleared: bool = false,

    /// Set for short-lived scratch buffers that may be recycled in `BufferContext.flushDeferredDestroys`.
    recyclable: bool = false,

    // Check if buffer is host visible
    pub fn isHostVisible(self: *const VkBuffer) bool {
        return memory.isHostVisible(self.memory_property_flags);
    }

    // Check if buffer is device local
    pub fn isDeviceLocal(self: *const VkBuffer) bool {
        return memory.isDeviceLocal(self.memory_property_flags);
    }

    // Check if buffer is coherent
    pub fn isHostCoherent(self: *const VkBuffer) bool {
        return memory.isHostCoherent(self.memory_property_flags);
    }

    // Get mapped slice if host visible
    pub fn getMappedSlice(self: *const VkBuffer) ?[]u8 {
        if (self.ptr) |p| {
            if (self.size > 0) {
                return p[0..@intCast(self.size)];
            }
        }
        return null;
    }

    fn alignedNonCoherentRange(self: *const VkBuffer, offset: u64, size: u64) ?struct { off: u64, size: u64 } {
        const dev = self.device orelse return null;
        const atom: u64 = @as(u64, @intCast(dev.properties.limits.non_coherent_atom_size));
        if (atom == 0 or !std.math.isPowerOfTwo(atom)) return null;

        const end_in = std.math.add(u64, offset, size) catch return null;
        const off_aligned: u64 = std.mem.alignBackward(u64, offset, atom);
        const end_aligned: u64 = std.mem.alignForward(u64, end_in, atom);

        const max_span: u64 = if (self.alloc_size > 0) self.alloc_size else self.size;
        const clamped_end: u64 = @min(end_aligned, max_span);
        if (clamped_end <= off_aligned) return null;
        return .{ .off = self.memory_offset + off_aligned, .size = clamped_end - off_aligned };
    }

    fn flushIfNeeded(self: *const VkBuffer, offset: u64, size: u64) !void {
        if (self.ptr == null) return;
        if (self.isHostCoherent()) return;

        const dev = self.device orelse return error.NoDevice;
        const vkd = dev.vkd orelse return error.NoDeviceWrapper;
        if (dev.device == .null_handle) return error.NoDevice;
        if (self.device_memory == .null_handle) return error.NoDeviceMemory;

        const r = self.alignedNonCoherentRange(offset, size) orelse return;
        const range = vk.MappedMemoryRange{
            .memory = self.device_memory,
            .offset = r.off,
            .size = r.size,
        };
        _ = try vkd.flushMappedMemoryRanges(dev.device, &.{range});
    }

    fn invalidateIfNeeded(self: *const VkBuffer, offset: u64, size: u64) !void {
        if (self.ptr == null) return;
        if (self.isHostCoherent()) return;

        const dev = self.device orelse return error.NoDevice;
        const vkd = dev.vkd orelse return error.NoDeviceWrapper;
        if (dev.device == .null_handle) return error.NoDevice;
        if (self.device_memory == .null_handle) return error.NoDeviceMemory;

        const r = self.alignedNonCoherentRange(offset, size) orelse return;
        const range = vk.MappedMemoryRange{
            .memory = self.device_memory,
            .offset = r.off,
            .size = r.size,
        };
        _ = try vkd.invalidateMappedMemoryRanges(dev.device, &.{range});
    }

    // Write data to mapped buffer
    pub fn write(self: *VkBuffer, offset: u64, data: []const u8) !void {
        if (self.ptr == null) return error.NotMapped;
        if (offset + data.len > self.size) return error.OutOfBounds;

        const dst = self.ptr.?[@intCast(offset)..@intCast(offset + data.len)];
        @memcpy(dst, data);
        try self.flushIfNeeded(offset, @as(u64, @intCast(data.len)));
    }

    // Read data from mapped buffer
    pub fn read(self: *const VkBuffer, offset: u64, data: []u8) !void {
        if (self.ptr == null) return error.NotMapped;
        if (offset + data.len > self.size) return error.OutOfBounds;

        try self.invalidateIfNeeded(offset, @as(u64, @intCast(data.len)));
        const src = self.ptr.?[@intCast(offset)..@intCast(offset + data.len)];
        @memcpy(data, src);
    }
};

fn mappedPtrOrError(buf: *const VkBuffer) ![*]u8 {
    return buf.ptr orelse error.NotMapped;
}

// =============================================================================
// Subbuffer View
// =============================================================================

// Represents a contiguous view into a larger buffer.
// Used for descriptor buffer info (VkDescriptorBufferInfo).
pub const VkSubbuffer = struct {
    buffer: ?*VkBuffer = null,
    offset: u64 = 0,
    size: u64 = 0,

    // Convert to DescriptorBufferInfo-compatible tuple
    pub fn toDescriptorInfo(self: *const VkSubbuffer) struct {
        buffer_handle: ?*anyopaque,
        offset: u64,
        range: u64,
    } {
        return .{
            .buffer_handle = if (self.buffer) |b| b.buffer else null,
            .offset = self.offset,
            .range = self.size,
        };
    }
};

// =============================================================================
// Buffer Usage Flags
// =============================================================================

// Use vulkan-zig's BufferUsageFlags directly
// Refactor: Replaced custom packed struct with vulkan-zig type
pub const BufferUsageFlags = vk.BufferUsageFlags;

// Common presets for ggml-vulkan buffers
pub const BufferUsagePresets = struct {
    pub const StorageTransfer = BufferUsageFlags{
        .storage_buffer = true,
        .transfer_src = true,
        .transfer_dst = true,
    };

    pub const StorageTransferBDA = BufferUsageFlags{
        .storage_buffer = true,
        .transfer_src = true,
        .transfer_dst = true,
        .shader_device_address = true,
    };
};

// =============================================================================
// Buffer Errors
// =============================================================================

pub const BufferError = error{
    BufferSizeTooLarge,
    ZeroSizeBuffer,
    NoSuitableMemoryType,
    AllocationFailed,
    OutOfMemory,
    DeviceLost,
    VulkanError,
};

test "buffer: synchronous transfer error mapping preserves device loss" {
    try std.testing.expect(mapSyncTransferError(error.DeviceLost) == error.DeviceLost);
    try std.testing.expect(mapSyncTransferError(error.OutOfDeviceMemory) == error.OutOfDeviceMemory);
    try std.testing.expect(mapSyncTransferError(error.OutOfMemory) == error.OutOfHostMemory);
    try std.testing.expect(mapSyncTransferError(error.AllocationFailed) == error.OutOfDeviceMemory);
    try std.testing.expect(mapSyncTransferError(error.VulkanError) == error.VulkanError);
}

test "buffer: pipelined transfer errors preserve device loss and allocation failures" {
    try std.testing.expect(mapPipelinedTransferError(error.DeviceLost) == error.DeviceLost);
    try std.testing.expect(mapPipelinedTransferError(error.OutOfHostMemory) == error.OutOfHostMemory);
    try std.testing.expect(mapPipelinedTransferError(error.OutOfMemory) == error.OutOfHostMemory);
    try std.testing.expect(mapPipelinedTransferError(error.OutOfDeviceMemory) == error.OutOfDeviceMemory);
    try std.testing.expect(mapPipelinedTransferError(error.AllocationFailed) == error.OutOfDeviceMemory);
    try std.testing.expect(mapPipelinedTransferError(error.VulkanError) == error.VulkanError);
}

// =============================================================================
// Buffer Creation
// =============================================================================

// Allocates GPU memory and creates a buffer with specified memory property preferences.
// Tries memory types in order until successful allocation.
//
// Parameters:
//   allocator: Zig allocator for VkBuffer
//   dev: Device struct with Vulkan handles and dispatch
//   size: Buffer size in bytes
//   strategy: Memory allocation strategy (fallback chain)
//
// Returns: Allocated buffer or error
pub fn createBuffer(
    allocator: std.mem.Allocator,
    dev: *device_mod.VkDevice,
    size: u64,
    strategy: *const memory.MemoryAllocationStrategy,
) BufferError!*VkBuffer {
    // Validate size
    if (dev.max_buffer_size > 0 and size > dev.max_buffer_size) {
        return BufferError.BufferSizeTooLarge;
    }

    // Safety: we bind these buffers as storage buffers in shaders. Many drivers
    // effectively cap usable storage-buffer ranges (often ~2 GiB). Large model
    // loads can request very large tensor buffers; fail fast instead of creating
    // an oversized VkBuffer that may later trigger driver instability on cleanup.
    const max_storage_range: u64 = @as(u64, @intCast(dev.properties.limits.max_storage_buffer_range));
    if (max_storage_range > 0 and size > max_storage_range) {
        return BufferError.BufferSizeTooLarge;
    }

    if (size == 0) {
        // Return empty buffer for zero size (matches vendor behavior)
        const buf = allocator.create(VkBuffer) catch return BufferError.OutOfMemory;
        buf.* = VkBuffer{ .device = dev, .size = 0 };
        return buf;
    }

    const vkd = dev.vkd orelse return BufferError.VulkanError;

    // Determine usage flags based on device capabilities
    var usage_flags: vk.BufferUsageFlags = .{
        .storage_buffer = true,
        .transfer_src = true,
        .transfer_dst = true,
    };
    var mem_alloc_flags: vk.MemoryAllocateFlags = .{};

    if (dev.buffer_device_address) {
        usage_flags.shader_device_address = true;
        mem_alloc_flags.device_address = true;
    }

    // Create buffer object
    const buffer_create_info = vk.BufferCreateInfo{
        .size = size,
        .usage = usage_flags,
        .sharing_mode = .exclusive,
        .queue_family_index_count = 0,
        .p_queue_family_indices = null,
    };

    const buffer_handle = vkd.createBuffer(dev.device, &buffer_create_info, null) catch |err| {
        if (err == error.DeviceLost) return BufferError.DeviceLost;
        return BufferError.VulkanError;
    };
    var keep_buffer = false;
    defer if (!keep_buffer) {
        vkd.destroyBuffer(dev.device, buffer_handle, null);
    };

    // Get memory requirements for this buffer
    const mem_req = vkd.getBufferMemoryRequirements(dev.device, buffer_handle);

    // Reuse cached physical device memory properties when available.
    const mem_props = if (dev.has_memory_properties)
        dev.memory_properties
    else blk: {
        const vki = dev.vki orelse return BufferError.VulkanError;
        break :blk vki.getPhysicalDeviceMemoryProperties(dev.physical_device);
    };

    // CRITICAL FIX (Bug #25): Add memory priority support (vendor parity)
    // Vendor: if (device->memory_priority) mem_flags_info.setPNext(&mem_priority_info);
    const mem_priority_info = vk.MemoryPriorityAllocateInfoEXT{
        .priority = 1.0,
    };

    var mem_flags_info = vk.MemoryAllocateFlagsInfo{
        .p_next = if (dev.memory_priority) &mem_priority_info else null,
        .flags = mem_alloc_flags,
        .device_mask = 0,
    };

    var saw_allocation_failure = false;
    var last_allocation_error: ?[]const u8 = null;
    var last_allocation_type: ?u32 = null;
    var attempted_memory_types: u32 = 0;

    // Try each flag set in strategy
    for (strategy.slice()) |flags| {
        // Find suitable memory type indices
        const indices = findMemoryTypeIndices(&mem_props, &mem_req, flags);

        for (indices) |mem_type_idx| {
            if (mem_type_idx == null) break;

            // The same Vulkan memory type can satisfy multiple strategy tiers.
            // `vkAllocateMemory` receives identical parameters for that type, so
            // retrying it after a failure only repeats the same expensive OOM.
            const type_idx = mem_type_idx.?;
            const type_bit = @as(u32, 1) << @intCast(type_idx);
            if ((attempted_memory_types & type_bit) != 0) continue;
            attempted_memory_types |= type_bit;

            const actual_flags = mem_props.memory_types[type_idx].property_flags;
            const should_map = flags.host_visible or (dev.uma and actual_flags.host_visible);

            if (!dev.disable_suballocation) {
                const slab_cap = if (dev.max_memory_allocation_size > 0)
                    @min(dev.suballoc_slab_max_bytes, dev.max_memory_allocation_size)
                else
                    dev.suballoc_slab_max_bytes;
                const atom_size: u64 = @as(u64, @intCast(dev.properties.limits.non_coherent_atom_size));
                const heap_index = mem_props.memory_types[type_idx].heap_index;
                const budget_source = suballocator_mod.HeapBudgetSource{
                    .vki = dev.vki,
                    .physical_device = dev.physical_device,
                    .memory_budget_supported = dev.memory_budget_supported,
                    .heap_index = heap_index,
                };
                const sub_opt = dev.suballocator.tryAllocate(
                    vkd,
                    dev.device,
                    type_idx,
                    should_map,
                    dev.buffer_device_address,
                    dev.memory_priority,
                    mem_alloc_flags,
                    mem_req.size,
                    mem_req.alignment,
                    atom_size,
                    slab_cap,
                    budget_source,
                ) catch |err| switch (err) {
                    error.DeviceLost => return BufferError.DeviceLost,
                };

                if (sub_opt) |sub| {
                    var keep_sub = false;
                    defer if (!keep_sub) {
                        dev.suballocator.free(vkd, dev.device, sub.slab_id, sub.offset, sub.size);
                    };

                    const bound_ok = blk: {
                        vkd.bindBufferMemory(dev.device, buffer_handle, sub.device_memory, sub.offset) catch |err| {
                            if (err == error.DeviceLost) return BufferError.DeviceLost;
                            std.log.debug("vk suballoc bindBufferMemory failed (slab={} offset={}): {s}", .{ sub.slab_id, sub.offset, @errorName(err) });
                            break :blk false;
                        };
                        break :blk true;
                    };
                    if (bound_ok) {
                        var bda_addr: u64 = 0;
                        if (dev.buffer_device_address) {
                            const addr_info = vk.BufferDeviceAddressInfo{ .buffer = buffer_handle };
                            bda_addr = vkd.getBufferDeviceAddress(dev.device, &addr_info);
                        }
                        var stored_flags = actual_flags;
                        stored_flags.host_visible = should_map and sub.mapped_ptr != null;
                        const buf = allocator.create(VkBuffer) catch return BufferError.OutOfMemory;
                        buf.* = VkBuffer{
                            .device = dev,
                            .buffer = buffer_handle,
                            .device_memory = sub.device_memory,
                            .memory_offset = sub.offset,
                            .alloc_size = sub.size,
                            .suballoc_slab_id = sub.slab_id,
                            .size = size,
                            .bda_addr = bda_addr,
                            .memory_property_flags = stored_flags.toInt(),
                            .ptr = sub.mapped_ptr,
                        };
                        keep_sub = true;
                        keep_buffer = true;
                        return buf;
                    }
                }
            }

            const alloc_info = vk.MemoryAllocateInfo{
                .p_next = if (dev.buffer_device_address) &mem_flags_info else null,
                .allocation_size = mem_req.size,
                .memory_type_index = type_idx,
            };

            const device_memory = vkd.allocateMemory(dev.device, &alloc_info, null) catch |err| {
                if (err == error.DeviceLost) return BufferError.DeviceLost;
                // Most commonly OOM (device or host), but we intentionally avoid
                // overfitting on error enums here. If we had a suitable type but
                // allocation failed, report AllocationFailed instead of
                // NoSuitableMemoryType.
                last_allocation_error = @errorName(err);
                last_allocation_type = type_idx;
                saw_allocation_failure = true;
                continue;
            };
            var keep_memory = false;
            defer if (!keep_memory) {
                vkd.freeMemory(dev.device, device_memory, null);
            };

            // Map memory if host visible (must be unmapped before freeing on failure).
            var mapped_ptr: ?[*]u8 = null;
            var keep_mapping = false;
            defer if (!keep_mapping and mapped_ptr != null) {
                vkd.unmapMemory(dev.device, device_memory);
            };

            if (should_map) {
                const ptr = vkd.mapMemory(dev.device, device_memory, 0, vk.WHOLE_SIZE, .{}) catch |err| blk: {
                    if (err == error.DeviceLost) return BufferError.DeviceLost;
                    break :blk null;
                };
                if (ptr) |p| {
                    mapped_ptr = @ptrCast(p);
                }
            }

            // Bind buffer to memory
            vkd.bindBufferMemory(dev.device, buffer_handle, device_memory, 0) catch |err| {
                if (err == error.DeviceLost) return BufferError.DeviceLost;
                continue;
            };

            // Get buffer device address if supported
            var bda_addr: u64 = 0;
            if (dev.buffer_device_address) {
                const addr_info = vk.BufferDeviceAddressInfo{
                    .buffer = buffer_handle,
                };
                bda_addr = vkd.getBufferDeviceAddress(dev.device, &addr_info);
            }

            var stored_flags = actual_flags;
            stored_flags.host_visible = should_map and mapped_ptr != null;

            // Allocate buffer struct
            const buf = allocator.create(VkBuffer) catch {
                return BufferError.OutOfMemory;
            };

            buf.* = VkBuffer{
                .device = dev,
                .buffer = buffer_handle,
                .device_memory = device_memory,
                .size = size,
                .alloc_size = mem_req.size,
                .bda_addr = bda_addr,
                .memory_property_flags = stored_flags.toInt(),
                .ptr = mapped_ptr,
            };

            keep_mapping = true;
            keep_memory = true;
            keep_buffer = true;
            return buf;
        }
    }

    // No memory type worked; `defer` will clean up the buffer handle.
    if (env.config().trace_ops) {
        std.debug.print(
            "vk: createBuffer failed device={} size={} mem_req.size={} bits=0x{x} bda={} alloc_failed={} max_allocations={} last_alloc_type={any} last_alloc_error={s}\n",
            .{
                dev.idx,
                size,
                mem_req.size,
                mem_req.memory_type_bits,
                dev.buffer_device_address,
                saw_allocation_failure,
                dev.properties.limits.max_memory_allocation_count,
                last_allocation_type,
                last_allocation_error orelse "none",
            },
        );
    }

    if (saw_allocation_failure) return BufferError.AllocationFailed;
    return BufferError.NoSuitableMemoryType;
}

// Helper: Find memory type indices matching requirements and property flags
fn findMemoryTypeIndices(
    mem_props: *const vk.PhysicalDeviceMemoryProperties,
    mem_req: *const vk.MemoryRequirements,
    required_flags: memory.MemoryPropertyFlags,
) [32]?u32 {
    var result: [32]?u32 = @as([32]?u32, @splat(null));
    var count: usize = 0;

    for (0..mem_props.memory_type_count) |i| {
        // Check if memory type is suitable for buffer
        if ((mem_req.memory_type_bits & (@as(u32, 1) << @intCast(i))) == 0) continue;

        const mem_type = mem_props.memory_types[i];

        // Check if memory type has required properties
        const has_device_local = !required_flags.device_local or
            (mem_type.property_flags.device_local);
        const has_host_visible = !required_flags.host_visible or
            (mem_type.property_flags.host_visible);
        const has_host_coherent = !required_flags.host_coherent or
            (mem_type.property_flags.host_coherent);
        const has_host_cached = !required_flags.host_cached or
            (mem_type.property_flags.host_cached);

        if (has_device_local and has_host_visible and has_host_coherent and has_host_cached) {
            result[count] = @intCast(i);
            count += 1;
            if (count >= 32) break;
        }
    }

    return result;
}

// Creates a device buffer with intelligent memory type selection based on device capabilities.
//
// The strategy is determined by device capabilities:
// - prefer_host_memory: HostVisible+Coherent -> DeviceLocal
// - uma: DeviceLocal -> HostVisible+Coherent
// - disable_host_visible_vidmem: DeviceLocal only (or with sysmem fallback)
// - default (rebar): DeviceLocal+HostVisible -> DeviceLocal -> HostVisible
pub fn createBufferDevice(
    allocator: std.mem.Allocator,
    dev: *device_mod.VkDevice,
    size: u64,
) BufferError!*VkBuffer {
    const caps = memory.DeviceMemoryCapabilities{
        .uma = dev.uma,
        .has_rebar = dev.rebar,
        .prefer_host_memory = dev.prefer_host_memory,
        .disable_host_visible_vidmem = dev.disable_host_visible_vidmem,
        .allow_sysmem_fallback = dev.allow_sysmem_fallback,
    };
    const strategy = memory.buildDeviceMemoryStrategy(&caps);
    return createBuffer(allocator, dev, size, &strategy);
}

// Creates a buffer with primary flags and optional fallback.
pub fn createBufferCheck(
    allocator: std.mem.Allocator,
    dev: *device_mod.VkDevice,
    size: u64,
    req_flags: memory.MemoryPropertyFlags,
    fallback_flags: ?memory.MemoryPropertyFlags,
) BufferError!*VkBuffer {
    var strategy = memory.MemoryAllocationStrategy.init();
    strategy.add(req_flags);
    if (fallback_flags) |fb| {
        strategy.add(fb);
    }
    return createBuffer(allocator, dev, size, &strategy);
}

// =============================================================================
// Buffer Destruction
// =============================================================================

// Frees GPU memory and destroys buffer handle.
pub fn destroyBuffer(allocator: std.mem.Allocator, buf: ?*VkBuffer) void {
    if (buf == null) return;
    const b = buf.?;

    if (b.size == 0) {
        allocator.destroy(b);
        return;
    }

    // Get device wrapper for cleanup
    if (b.device) |dev| {
        if (dev.vkd) |vkd| {
            // Destroy buffer before releasing backing memory.
            if (b.buffer != .null_handle) {
                vkd.destroyBuffer(dev.device, b.buffer, null);
            }

            if (b.suballoc_slab_id != 0) {
                dev.suballocator.free(vkd, dev.device, b.suballoc_slab_id, b.memory_offset, b.alloc_size);
            } else {
                // Unmap memory if it was mapped
                if (b.ptr != null and b.device_memory != .null_handle) {
                    vkd.unmapMemory(dev.device, b.device_memory);
                }

                // Free device memory
                if (b.device_memory != .null_handle) {
                    vkd.freeMemory(dev.device, b.device_memory, null);
                }
            }
        }
    }

    allocator.destroy(b);
}

// =============================================================================
// Subbuffer Creation
// =============================================================================

// Creates a subbuffer view of a larger buffer.
pub fn subbuffer(buf: *VkBuffer, offset: u64, size: u64) VkSubbuffer {
    return VkSubbuffer{
        .buffer = buf,
        .offset = offset,
        .size = size,
    };
}

// Create a subbuffer covering the entire buffer
pub fn subbufferFull(buf: *VkBuffer) VkSubbuffer {
    return VkSubbuffer{
        .buffer = buf,
        .offset = 0,
        .size = buf.size,
    };
}

// =============================================================================
// Memory Mapping (Staging)
// =============================================================================

// Creates a staging buffer for CPU-GPU transfer
pub fn createStagingBuffer(
    allocator: std.mem.Allocator,
    dev: *device_mod.VkDevice,
    size: u64,
) BufferError!*VkBuffer {
    // Prefer host-visible + coherent + cached so device->host staging reads avoid WC RAM stalls.
    const preferred_flags = memory.MemoryPropertyFlags{
        .host_visible = true,
        .host_coherent = true,
        .host_cached = true,
    };
    const fallback_flags = memory.MemoryPropertyPresets.HostVisibleCoherent;
    return createBufferCheck(allocator, dev, size, preferred_flags, fallback_flags);
}

// =============================================================================
// Buffer Transfer Operations
// =============================================================================

// Writes data to a GPU buffer asynchronously via command buffer.
// If buffer is host-visible, this should use synchronous write instead.
//
// Parameters:
//   ctx: VkContext with active command buffer
//   dst: Destination GPU buffer
//   offset: Byte offset in destination buffer
//   src: Source host pointer
//   spitch: Source pitch (stride between rows)
//   width: Width of each row in bytes
//   height: Number of rows
//   staging: Staging buffer for the transfer
pub fn bufferWrite2DAsync(
    ctx: *context_mod.VkContext,
    dst: *VkBuffer,
    offset: u64,
    src: [*]const u8,
    spitch: u64,
    width: u64,
    height: u64,
    staging: *VkBuffer,
) !void {
    if (ctx.s == null) return error.NoActiveSubmission;

    const dev = dst.device orelse return error.NoDevice;
    const vkd = dev.vkd orelse return error.NoDeviceWrapper;

    // Record deferred memcpys for staging buffer
    if (width == spitch) {
        // Contiguous copy
        const memcpy_op = context_mod.VkStagingMemcpy.init(
            staging.ptr orelse return error.StagingNotMapped,
            src,
            @intCast(width * height),
        );
        try ctx.in_memcpys.append(memcpy_op);
    } else {
        // Strided copy - one memcpy per row
        for (0..height) |i| {
            const staging_ptr = staging.ptr orelse return error.StagingNotMapped;
            const memcpy_op = context_mod.VkStagingMemcpy.init(
                staging_ptr + i * width,
                src + i * spitch,
                @intCast(width),
            );
            try ctx.in_memcpys.append(memcpy_op);
        }
    }

    // CRITICAL FIX (Bug #22): Add sync_buffers before async copy (vendor parity)
    // Vendor: ggml_vk_sync_buffers(nullptr, subctx); before copyBuffer
    // Ensures prior operations complete and memory is coherent before async transfer
    const is_transfer_queue = false; // async operations use compute queue (ctx.p.q)
    try context_mod.sync_buffers(null, ctx, is_transfer_queue, vkd);

    // Record buffer copy command
    const copy_region = vk.BufferCopy{
        .src_offset = 0,
        .dst_offset = offset,
        .size = width * height,
    };

    vkd.cmdCopyBuffer(ctx.s.?.buffer, staging.buffer, dst.buffer, &.{copy_region});
}

// Convenience wrapper for 1D buffer write
pub fn bufferWriteAsync(
    ctx: *context_mod.VkContext,
    dst: *VkBuffer,
    offset: u64,
    src: [*]const u8,
    size: u64,
    staging: *VkBuffer,
) !void {
    return bufferWrite2DAsync(ctx, dst, offset, src, size, size, 1, staging);
}

// Reads data from a GPU buffer asynchronously via command buffer.
//
// Parameters:
//   ctx: VkContext with active command buffer
//   src: Source GPU buffer
//   offset: Byte offset in source buffer
//   dst: Destination host pointer
//   spitch: Source pitch (stride between rows in GPU buffer)
//   dpitch: Destination pitch (stride between rows in host memory)
//   width: Width of each row in bytes
//   height: Number of rows
//   staging: Staging buffer for the transfer
pub fn bufferRead2DAsync(
    ctx: *context_mod.VkContext,
    src: *VkBuffer,
    offset: u64,
    dst: [*]u8,
    spitch: u64,
    dpitch: u64,
    width: u64,
    height: u64,
    staging: *VkBuffer,
) !void {
    if (ctx.s == null) return error.NoActiveSubmission;

    const dev = src.device orelse return error.NoDevice;
    const vkd = dev.vkd orelse return error.NoDeviceWrapper;

    // CRITICAL FIX (Bug #22): Add sync_buffers before async copy (vendor parity)
    // Vendor: ggml_vk_sync_buffers(nullptr, subctx); before copyBuffer
    // Ensures prior shader writes are visible before async read
    const is_transfer_queue = false; // async operations use compute queue
    try context_mod.sync_buffers(null, ctx, is_transfer_queue, vkd);

    // Record buffer copy command
    const copy_region = vk.BufferCopy{
        .src_offset = offset,
        .dst_offset = 0,
        .size = width * height,
    };

    vkd.cmdCopyBuffer(ctx.s.?.buffer, src.buffer, staging.buffer, &.{copy_region});

    // Record deferred memcpys from staging buffer (executed after GPU completion)
    if (width == spitch and width == dpitch) {
        // Contiguous copy
        const memcpy_op = context_mod.VkStagingMemcpy.init(
            dst,
            staging.ptr orelse return error.StagingNotMapped,
            @intCast(width * height),
        );
        try ctx.out_memcpys.append(memcpy_op);
    } else {
        // Strided copy - one memcpy per row
        for (0..height) |i| {
            const staging_ptr = staging.ptr orelse return error.StagingNotMapped;
            const memcpy_op = context_mod.VkStagingMemcpy.init(
                dst + i * dpitch,
                staging_ptr + i * width,
                @intCast(width),
            );
            try ctx.out_memcpys.append(memcpy_op);
        }
    }
}

// Convenience wrapper for 1D buffer read
pub fn bufferReadAsync(
    ctx: *context_mod.VkContext,
    src: *VkBuffer,
    offset: u64,
    dst: [*]u8,
    size: u64,
    staging: *VkBuffer,
) !void {
    return bufferRead2DAsync(ctx, src, offset, dst, size, size, size, 1, staging);
}

// Copies data between two GPU buffers asynchronously.
pub fn bufferCopyAsync(
    ctx: *context_mod.VkContext,
    dst: *VkBuffer,
    dst_offset: u64,
    src: *VkBuffer,
    src_offset: u64,
    size: u64,
) !void {
    if (ctx.s == null) return error.NoActiveSubmission;

    const dev = dst.device orelse return error.NoDevice;
    const vkd = dev.vkd orelse return error.NoDeviceWrapper;

    const copy_region = vk.BufferCopy{
        .src_offset = src_offset,
        .dst_offset = dst_offset,
        .size = size,
    };

    vkd.cmdCopyBuffer(ctx.s.?.buffer, src.buffer, dst.buffer, &.{copy_region});
}

// Fills a GPU buffer with a 32-bit value asynchronously.
pub fn bufferMemsetAsync(
    ctx: *context_mod.VkContext,
    dst: *VkBuffer,
    offset: u64,
    value: u32,
    size: u64,
) !void {
    if (ctx.s == null) return error.NoActiveSubmission;

    const dev = dst.device orelse return error.NoDevice;
    const vkd = dev.vkd orelse return error.NoDeviceWrapper;

    vkd.cmdFillBuffer(ctx.s.?.buffer, dst.buffer, offset, size, value);
}

// =============================================================================
// Synchronous Buffer Operations
// =============================================================================

// Reads data from a GPU buffer synchronously.
// For UMA devices with host-visible memory, uses direct memcpy.
// For discrete GPUs, uses a staging buffer and GPU copy.
pub fn bufferRead(
    buf: *VkBuffer,
    offset: u64,
    dst: [*]u8,
    size: u64,
) !void {
    const dev = buf.device orelse return error.NoDevice;

    // If host-visible memory, use direct mapped read (with invalidate for non-coherent).
    if (buf.isHostVisible()) {
        try buf.read(offset, dst[0..@intCast(size)]);
        return;
    }

    // For discrete GPUs, need to use staging buffer
    const vkd = dev.vkd orelse return error.NoDeviceWrapper;

    // Reuse a per-device+per-thread staging buffer to avoid allocation churn.
    const cache = getGlobalSyncStagingCache(dev.allocator);
    const staging = try cache.getOrCreate(dev, size);

    // Reuse a per-device+per-thread command buffer + fence.
    const transfer_cache = getGlobalSyncTransferCache(dev.allocator);
    const res = try transfer_cache.getOrCreate(dev);
    const cmd_buf = res.cmd_buf;

    // Begin command buffer
    const begin_info = vk.CommandBufferBeginInfo{
        .flags = .{ .one_time_submit = true },
        .p_inheritance_info = null,
    };
    vkd.resetCommandBuffer(cmd_buf, .{}) catch |err| return res.mapError(err);
    vkd.beginCommandBuffer(cmd_buf, &begin_info) catch |err| return res.mapError(err);

    // Copy from device buffer to staging
    cmdBarrierBeforeTransferRead(vkd, cmd_buf);
    const copy_region = vk.BufferCopy{
        .src_offset = offset,
        .dst_offset = 0,
        .size = size,
    };
    vkd.cmdCopyBuffer(cmd_buf, buf.buffer, staging.buffer, &.{copy_region});

    // End command buffer
    vkd.endCommandBuffer(cmd_buf) catch |err| return res.mapError(err);

    // Submit and wait
    const submit_info = vk.SubmitInfo{
        .wait_semaphore_count = 0,
        .p_wait_semaphores = null,
        .p_wait_dst_stage_mask = null,
        .command_buffer_count = 1,
        .p_command_buffers = @ptrCast(&cmd_buf),
        .signal_semaphore_count = 0,
        .p_signal_semaphores = null,
    };

    const queue = syncQueue(dev).queue;
    if (queue == .null_handle) return error.NoQueue;
    try res.submitAndWait(vkd, queue, submit_info);

    // Copy from staging to host
    const staging_ptr = staging.ptr orelse return error.StagingNotMapped;
    try staging.invalidateIfNeeded(0, size);
    @memcpy(dst[0..@intCast(size)], staging_ptr[0..@intCast(size)]);
}

// Writes data to a GPU buffer synchronously.
// For UMA devices with host-visible memory, uses direct memcpy.
// For discrete GPUs, uses a staging buffer and GPU copy.
pub fn bufferWrite(
    buf: *VkBuffer,
    offset: u64,
    src: [*]const u8,
    size: u64,
) !void {
    const trace = env.trace();
    // DEBUG: Trace buffer uploads
    if (trace.trace_all_uploads) {
        std.debug.print("UPLOAD: size={} MB={d:.1} buffer={}\n", .{
            size, @as(f64, @floatFromInt(size)) / (1024.0 * 1024.0), buf.buffer,
        });
    }

    // DEBUG: Trace large buffer uploads
    if (trace.trace_q6k_upload) {
        if (size > 10_000_000) { // > 10MB
            std.debug.print("LARGE_UPLOAD: buffer={} offset={} size={} MB={d:.1}\n", .{
                buf.buffer, offset, size, @as(f64, @floatFromInt(size)) / (1024.0 * 1024.0),
            });
            // Show first 32 bytes for Q6_K tensors (~510MB)
            if (size > 500_000_000 and size < 520_000_000) {
                std.debug.print("  Q6K first_32=", .{});
                for (0..@min(size, 32)) |i| {
                    std.debug.print("{x:0>2} ", .{src[i]});
                }
                std.debug.print("\n", .{});
            }
        }
    }

    _ = try bufferWriteWithSubmitInfo(buf, offset, src, size);
}

// Refactor: report whether this call required a GPU submit (staging + vkCmdCopyBuffer).
// This is used for more accurate multi-device transfer stats.
pub fn bufferWriteWithSubmitInfo(
    buf: *VkBuffer,
    offset: u64,
    src: [*]const u8,
    size: u64,
) !bool {
    const dev = buf.device orelse return error.NoDevice;

    // If host-visible memory, use direct memcpy
    if (buf.isHostVisible()) {
        try buf.write(offset, src[0..@intCast(size)]);
        return false;
    }

    // For device-local only memory, need to use staging buffer
    const vkd = dev.vkd orelse return error.NoDeviceWrapper;

    // Reuse a per-device+per-thread staging buffer to avoid allocation churn.
    const cache = getGlobalSyncStagingCache(dev.allocator);
    const staging = try cache.getOrCreate(dev, size);

    // Copy data to staging buffer
    const staging_ptr = staging.ptr orelse return error.StagingNotMapped;
    @memcpy(staging_ptr[0..@intCast(size)], src[0..@intCast(size)]);
    try staging.flushIfNeeded(0, size);

    // Reuse a per-device+per-thread command buffer + fence.
    const transfer_cache = getGlobalSyncTransferCache(dev.allocator);
    const res = try transfer_cache.getOrCreate(dev);
    const cmd_buf = res.cmd_buf;

    // Begin command buffer
    const begin_info = vk.CommandBufferBeginInfo{
        .flags = .{ .one_time_submit = true },
        .p_inheritance_info = null,
    };
    vkd.resetCommandBuffer(cmd_buf, .{}) catch |err| return res.mapError(err);
    vkd.beginCommandBuffer(cmd_buf, &begin_info) catch |err| return res.mapError(err);

    // CRITICAL FIX (Bug #20): Add barrier BEFORE transfer write (vendor parity)
    // Vendor: ggml_vk_sync_buffers called before every copy (read or write)
    // Ensures prior operations complete and memory is coherent before transfer
    cmdBarrierBeforeTransferWrite(vkd, cmd_buf);

    // Copy from staging to device buffer
    const copy_region = vk.BufferCopy{
        .src_offset = 0,
        .dst_offset = offset,
        .size = size,
    };
    vkd.cmdCopyBuffer(cmd_buf, staging.buffer, buf.buffer, &.{copy_region});
    cmdBarrierAfterTransferWrite(vkd, cmd_buf);

    // End command buffer
    vkd.endCommandBuffer(cmd_buf) catch |err| return res.mapError(err);

    // Submit and wait
    const submit_info = vk.SubmitInfo{
        .wait_semaphore_count = 0,
        .p_wait_semaphores = null,
        .p_wait_dst_stage_mask = null,
        .command_buffer_count = 1,
        .p_command_buffers = @ptrCast(&cmd_buf),
        .signal_semaphore_count = 0,
        .p_signal_semaphores = null,
    };

    const queue = syncQueue(dev).queue;
    if (queue == .null_handle) return error.NoQueue;
    try res.submitAndWait(vkd, queue, submit_info);

    // DEBUG: Trace buffer writes
    if (env.trace().trace_buf_write) {
        std.debug.print("[BUF_WRITE] Completed write: buf={x} offset={d} size={d}\n", .{
            @backingInt(buf.buffer), offset, size,
        });
    }

    return true;
}

pub const BufferWriteRegion = struct {
    dst: *VkBuffer,
    dst_offset: u64,
    src: [*]const u8,
    size: u64,
};

pub const BufferWriteManyResult = struct {
    submits: u32,
    bytes: u64,
};

/// Writes multiple regions to (potentially different) buffers on the *same* device.
///
/// Behavior:
/// - Host-visible destinations are memcpy'd directly (no queue submit).
/// - Device-local destinations are packed into a staging buffer and copied via the sync queue.
///   The copy commands are batched into one command buffer submit per staging chunk.
///
/// Refactor: used to speed up model-load and multi-device host->device uploads (no vendor equivalent).
pub fn bufferWriteManySync(regions: []const BufferWriteRegion) !BufferWriteManyResult {
    if (regions.len == 0) return .{ .submits = 0, .bytes = 0 };

    // Default to 64 MiB batches; override with env var when debugging/perf tuning.
    const batch_mib: u64 = env.config().write_batch_mib;
    const max_batch_bytes: u64 = @max(@as(u64, 1), batch_mib) * 1024 * 1024;

    var total_bytes: u64 = 0;
    var submit_count: u32 = 0;

    // Fast path: all host-visible.
    var any_device_local: bool = false;
    for (regions) |r| {
        total_bytes +|= r.size;
        if (r.size == 0) continue;
        if (!r.dst.isHostVisible()) any_device_local = true;
    }
    if (!any_device_local) {
        for (regions) |r| {
            if (r.size == 0) continue;
            if (!r.dst.isHostVisible()) return error.NotMapped;
            try r.dst.write(r.dst_offset, r.src[0..@intCast(r.size)]);
        }
        return .{ .submits = 0, .bytes = total_bytes };
    }

    // Determine the device for staging/queue submits from the first non-host-visible region.
    const pickDev = struct {
        fn call(rs: []const BufferWriteRegion) ?*device_mod.VkDevice {
            for (rs) |r| {
                if (r.size == 0) continue;
                if (r.dst.isHostVisible()) continue;
                return r.dst.device;
            }
            return null;
        }
    }.call;

    const dev = pickDev(regions) orelse return error.NoDevice;
    const vkd = dev.vkd orelse return error.NoDeviceWrapper;
    const queue = syncQueue(dev).queue;
    if (queue == .null_handle) return error.NoQueue;

    // Reuse staging + transfer resources.
    const staging_cache = getGlobalSyncStagingCache(dev.allocator);
    const staging = try staging_cache.getOrCreate(dev, @min(max_batch_bytes, std.math.maxInt(u64)));
    const staging_ptr = staging.ptr orelse return error.StagingNotMapped;

    const transfer_cache = getGlobalSyncTransferCache(dev.allocator);
    const res = try transfer_cache.getOrCreate(dev);
    const cmd_buf = res.cmd_buf;

    const begin_info = vk.CommandBufferBeginInfo{
        .flags = .{ .one_time_submit = true },
        .p_inheritance_info = null,
    };

    var i: usize = 0;
    var i_off: u64 = 0;

    while (i < regions.len) {
        // Flush any leading host-visible writes directly.
        while (i < regions.len) {
            const r = regions[i];
            if (r.size == 0) {
                i += 1;
                i_off = 0;
                continue;
            }
            if (!r.dst.isHostVisible()) break;
            try r.dst.write(r.dst_offset, r.src[0..@intCast(r.size)]);
            i += 1;
            i_off = 0;
        }
        if (i >= regions.len) break;

        vkd.resetCommandBuffer(cmd_buf, .{}) catch |err| return res.mapError(err);
        vkd.beginCommandBuffer(cmd_buf, &begin_info) catch |err| return res.mapError(err);
        cmdBarrierBeforeTransferWrite(vkd, cmd_buf);

        var staging_used: u64 = 0;

        while (i < regions.len and staging_used < max_batch_bytes) {
            const r = regions[i];
            if (r.size == 0) {
                i += 1;
                i_off = 0;
                continue;
            }

            // Interleave host-visible writes even inside the batch loop.
            if (r.dst.isHostVisible()) {
                try r.dst.write(r.dst_offset, r.src[0..@intCast(r.size)]);
                i += 1;
                i_off = 0;
                continue;
            }

            const r_dev = r.dst.device orelse return error.NoDevice;
            if (r_dev.idx != dev.idx) return error.InvalidDevice;

            const remaining: u64 = r.size - i_off;
            if (remaining == 0) {
                i += 1;
                i_off = 0;
                continue;
            }

            const cap: u64 = max_batch_bytes - staging_used;
            const chunk: u64 = @min(remaining, cap);
            if (chunk == 0) break;

            // Copy into staging at the current packing offset.
            @memcpy(staging_ptr[@intCast(staging_used)..][0..@intCast(chunk)], (r.src + i_off)[0..@intCast(chunk)]);

            const copy_region = vk.BufferCopy{
                .src_offset = staging_used,
                .dst_offset = r.dst_offset + i_off,
                .size = chunk,
            };
            vkd.cmdCopyBuffer(cmd_buf, staging.buffer, r.dst.buffer, &.{copy_region});

            staging_used += chunk;
            if (chunk == remaining) {
                i += 1;
                i_off = 0;
            } else {
                i_off += chunk;
                // Staging is full; submit this batch and resume this same region.
                break;
            }
        }

        if (staging_used == 0) {
            // No device-local copies were recorded; end and continue.
            vkd.endCommandBuffer(cmd_buf) catch |err| return res.mapError(err);
            continue;
        }

        try staging.flushIfNeeded(0, staging_used);
        cmdBarrierAfterTransferWrite(vkd, cmd_buf);
        vkd.endCommandBuffer(cmd_buf) catch |err| return res.mapError(err);

        const submit_info = vk.SubmitInfo{
            .wait_semaphore_count = 0,
            .p_wait_semaphores = null,
            .p_wait_dst_stage_mask = null,
            .command_buffer_count = 1,
            .p_command_buffers = @ptrCast(&cmd_buf),
            .signal_semaphore_count = 0,
            .p_signal_semaphores = null,
        };

        try res.submitAndWait(vkd, queue, submit_info);
        submit_count += 1;
    }

    return .{ .submits = submit_count, .bytes = total_bytes };
}

/// Like `bufferWriteManySync`, but uses N staging lanes to reduce submit+wait serialization.
///
/// Intended for model-load paths where many large weight uploads occur.
/// This preserves synchronous semantics by draining all in-flight submits before returning.
pub fn bufferWriteManySyncPipelined(regions: []const BufferWriteRegion) !BufferWriteManyResult {
    if (regions.len == 0) return .{ .submits = 0, .bytes = 0 };

    // Default to 64 MiB batches; override with env var when debugging/perf tuning.
    const batch_mib: u64 = env.config().write_batch_mib;
    const max_batch_bytes: u64 = @max(@as(u64, 1), batch_mib) * 1024 * 1024;

    // Default to 2 lanes (double-buffer); cap at 4 to keep memory bounded.
    const lane_count_env: u64 = env.config().write_pipeline_lanes;
    const lane_count: usize = @intCast(@min(@as(u64, 4), @max(@as(u64, 1), lane_count_env)));

    var total_bytes: u64 = 0;
    var submit_count: u32 = 0;

    // Fast path: all host-visible.
    var any_device_local: bool = false;
    for (regions) |r| {
        total_bytes +|= r.size;
        if (r.size == 0) continue;
        if (!r.dst.isHostVisible()) any_device_local = true;
    }
    if (!any_device_local) {
        for (regions) |r| {
            if (r.size == 0) continue;
            if (!r.dst.isHostVisible()) return error.NotMapped;
            try r.dst.write(r.dst_offset, r.src[0..@intCast(r.size)]);
        }
        return .{ .submits = 0, .bytes = total_bytes };
    }

    // Determine the device for staging/queue submits from the first non-host-visible region.
    const pickDev = struct {
        fn call(rs: []const BufferWriteRegion) ?*device_mod.VkDevice {
            for (rs) |r| {
                if (r.size == 0) continue;
                if (r.dst.isHostVisible()) continue;
                return r.dst.device;
            }
            return null;
        }
    }.call;

    const dev = pickDev(regions) orelse return error.NoDevice;
    const vkd = dev.vkd orelse return error.NoDeviceWrapper;

    const staging_size = transferStagingSize(max_batch_bytes, regions);
    if (staging_size == 0) return .{ .submits = 0, .bytes = total_bytes };

    const cache = getGlobalPipelinedWriteCache(dev.allocator);
    const res = try cache.getOrCreate(dev, staging_size, lane_count);

    const begin_info = vk.CommandBufferBeginInfo{
        .flags = .{ .one_time_submit = true },
        .p_inheritance_info = null,
    };

    var i: usize = 0;
    var i_off: u64 = 0;

    while (i < regions.len) {
        // Flush any leading host-visible writes directly.
        while (i < regions.len) {
            const r = regions[i];
            if (r.size == 0) {
                i += 1;
                i_off = 0;
                continue;
            }
            if (!r.dst.isHostVisible()) break;
            try r.dst.write(r.dst_offset, r.src[0..@intCast(r.size)]);
            i += 1;
            i_off = 0;
        }
        if (i >= regions.len) break;

        const lane = try res.acquireLane();
        const staging = lane.staging;
        const staging_ptr = staging.ptr orelse return error.StagingNotMapped;

        vkd.resetCommandBuffer(lane.cmd_buf, .{}) catch |err| {
            if (err == error.DeviceLost) res.device_lost = true;
            return mapPipelinedTransferError(err);
        };
        vkd.beginCommandBuffer(lane.cmd_buf, &begin_info) catch |err| {
            if (err == error.DeviceLost) res.device_lost = true;
            return mapPipelinedTransferError(err);
        };
        cmdBarrierBeforeTransferWrite(vkd, lane.cmd_buf);

        var staging_used: u64 = 0;

        while (i < regions.len and staging_used < max_batch_bytes) {
            const r = regions[i];
            if (r.size == 0) {
                i += 1;
                i_off = 0;
                continue;
            }

            // Interleave host-visible writes even inside the batch loop.
            if (r.dst.isHostVisible()) {
                try r.dst.write(r.dst_offset, r.src[0..@intCast(r.size)]);
                i += 1;
                i_off = 0;
                continue;
            }

            const r_dev = r.dst.device orelse return error.NoDevice;
            if (r_dev.idx != dev.idx) return error.InvalidDevice;

            const remaining: u64 = r.size - i_off;
            if (remaining == 0) {
                i += 1;
                i_off = 0;
                continue;
            }

            const cap: u64 = max_batch_bytes - staging_used;
            const chunk: u64 = @min(remaining, cap);
            if (chunk == 0) break;

            @memcpy(staging_ptr[@intCast(staging_used)..][0..@intCast(chunk)], (r.src + i_off)[0..@intCast(chunk)]);

            const copy_region = vk.BufferCopy{
                .src_offset = staging_used,
                .dst_offset = r.dst_offset + i_off,
                .size = chunk,
            };
            vkd.cmdCopyBuffer(lane.cmd_buf, staging.buffer, r.dst.buffer, &.{copy_region});

            staging_used += chunk;
            if (chunk == remaining) {
                i += 1;
                i_off = 0;
            } else {
                i_off += chunk;
                // Staging is full; submit this batch and resume this same region.
                break;
            }
        }

        if (staging_used == 0) {
            vkd.endCommandBuffer(lane.cmd_buf) catch |err| {
                if (err == error.DeviceLost) res.device_lost = true;
                return mapPipelinedTransferError(err);
            };
            continue;
        }

        try staging.flushIfNeeded(0, staging_used);
        cmdBarrierAfterTransferWrite(vkd, lane.cmd_buf);
        vkd.endCommandBuffer(lane.cmd_buf) catch |err| {
            if (err == error.DeviceLost) res.device_lost = true;
            return mapPipelinedTransferError(err);
        };

        try res.submitLane(lane);
        submit_count += 1;
    }

    try res.drain();
    return .{ .submits = submit_count, .bytes = total_bytes };
}

// Refactor: host-staged copy helper for ggml multi-device execution.
// No vendor equivalent; built on top of the same sync staging + transfer resources.
pub const HostStagedCopyResult = struct {
    src_submitted: bool,
    dst_submitted: bool,
};

/// Copies `size` bytes from `src` to `dst` synchronously.
///
/// Behavior:
/// - If either buffer is host-visible, prefers direct CPU copies to avoid extra submits.
/// - Otherwise uses per-device host-visible staging buffers and one transfer submit per side.
///
/// Refactor: used by multi-device tensor migration (device A -> host-visible staging -> device B).
pub fn bufferCopyHostStagedSync(
    src: *VkBuffer,
    src_offset: u64,
    dst: *VkBuffer,
    dst_offset: u64,
    size: u64,
) !HostStagedCopyResult {
    if (size == 0) return .{ .src_submitted = false, .dst_submitted = false };

    const src_dev = src.device orelse return error.NoDevice;
    const dst_dev = dst.device orelse return error.NoDevice;

    // Fast path: both host-visible.
    if (src.isHostVisible() and dst.isHostVisible()) {
        const src_ptr = src.ptr orelse return error.NotMapped;
        const dst_ptr = dst.ptr orelse return error.NotMapped;
        try src.invalidateIfNeeded(src_offset, size);
        @memcpy((dst_ptr + dst_offset)[0..@intCast(size)], (src_ptr + src_offset)[0..@intCast(size)]);
        try dst.flushIfNeeded(dst_offset, size);
        return .{ .src_submitted = false, .dst_submitted = false };
    }

    // Host-visible src: copy CPU->dst staging, submit dst copy.
    if (src.isHostVisible() and !dst.isHostVisible()) {
        const vkd = dst_dev.vkd orelse return error.NoDeviceWrapper;

        const cache = getGlobalSyncStagingCache(dst_dev.allocator);
        const staging = try cache.getOrCreate(dst_dev, size);
        const staging_ptr = staging.ptr orelse return error.StagingNotMapped;

        const src_ptr = src.ptr orelse return error.NotMapped;
        try src.invalidateIfNeeded(src_offset, size);
        @memcpy(staging_ptr[0..@intCast(size)], (src_ptr + src_offset)[0..@intCast(size)]);
        try staging.flushIfNeeded(0, size);

        const transfer_cache = getGlobalSyncTransferCache(dst_dev.allocator);
        const res = try transfer_cache.getOrCreate(dst_dev);
        const cmd_buf = res.cmd_buf;

        const begin_info = vk.CommandBufferBeginInfo{
            .flags = .{ .one_time_submit = true },
            .p_inheritance_info = null,
        };
        vkd.resetCommandBuffer(cmd_buf, .{}) catch |err| return res.mapError(err);
        vkd.beginCommandBuffer(cmd_buf, &begin_info) catch |err| return res.mapError(err);

        const copy_region = vk.BufferCopy{
            .src_offset = 0,
            .dst_offset = dst_offset,
            .size = size,
        };
        cmdBarrierBeforeTransferWrite(vkd, cmd_buf);
        vkd.cmdCopyBuffer(cmd_buf, staging.buffer, dst.buffer, &.{copy_region});
        cmdBarrierAfterTransferWrite(vkd, cmd_buf);
        vkd.endCommandBuffer(cmd_buf) catch |err| return res.mapError(err);

        const submit_info = vk.SubmitInfo{
            .wait_semaphore_count = 0,
            .p_wait_semaphores = null,
            .p_wait_dst_stage_mask = null,
            .command_buffer_count = 1,
            .p_command_buffers = @ptrCast(&cmd_buf),
            .signal_semaphore_count = 0,
            .p_signal_semaphores = null,
        };

        const queue = syncQueue(dst_dev).queue;
        if (queue == .null_handle) return error.NoQueue;
        try res.submitAndWait(vkd, queue, submit_info);

        return .{ .src_submitted = false, .dst_submitted = true };
    }

    // Host-visible dst: submit src copy to src staging, then CPU->dst mapped.
    if (!src.isHostVisible() and dst.isHostVisible()) {
        const vkd = src_dev.vkd orelse return error.NoDeviceWrapper;

        const cache = getGlobalSyncStagingCache(src_dev.allocator);
        const staging = try cache.getOrCreate(src_dev, size);

        const transfer_cache = getGlobalSyncTransferCache(src_dev.allocator);
        const res = try transfer_cache.getOrCreate(src_dev);
        const cmd_buf = res.cmd_buf;

        const begin_info = vk.CommandBufferBeginInfo{
            .flags = .{ .one_time_submit = true },
            .p_inheritance_info = null,
        };
        vkd.resetCommandBuffer(cmd_buf, .{}) catch |err| return res.mapError(err);
        vkd.beginCommandBuffer(cmd_buf, &begin_info) catch |err| return res.mapError(err);

        const copy_region = vk.BufferCopy{
            .src_offset = src_offset,
            .dst_offset = 0,
            .size = size,
        };
        cmdBarrierBeforeTransferRead(vkd, cmd_buf);
        vkd.cmdCopyBuffer(cmd_buf, src.buffer, staging.buffer, &.{copy_region});
        vkd.endCommandBuffer(cmd_buf) catch |err| return res.mapError(err);

        const submit_info = vk.SubmitInfo{
            .wait_semaphore_count = 0,
            .p_wait_semaphores = null,
            .p_wait_dst_stage_mask = null,
            .command_buffer_count = 1,
            .p_command_buffers = @ptrCast(&cmd_buf),
            .signal_semaphore_count = 0,
            .p_signal_semaphores = null,
        };

        const queue = syncQueue(src_dev).queue;
        if (queue == .null_handle) return error.NoQueue;
        try res.submitAndWait(vkd, queue, submit_info);

        const staging_ptr = staging.ptr orelse return error.StagingNotMapped;
        try staging.invalidateIfNeeded(0, size);

        const dst_ptr = dst.ptr orelse return error.NotMapped;
        @memcpy((dst_ptr + dst_offset)[0..@intCast(size)], staging_ptr[0..@intCast(size)]);
        try dst.flushIfNeeded(dst_offset, size);

        return .{ .src_submitted = true, .dst_submitted = false };
    }

    // Both device-local: submit src->src_staging, memcpy to dst staging, submit dst staging->dst.
    const src_vkd = src_dev.vkd orelse return error.NoDeviceWrapper;
    const dst_vkd = dst_dev.vkd orelse return error.NoDeviceWrapper;

    const src_cache = getGlobalSyncStagingCache(src_dev.allocator);
    const src_staging = try src_cache.getOrCreate(src_dev, size);
    const dst_cache = getGlobalSyncStagingCache(dst_dev.allocator);
    const dst_staging = try dst_cache.getOrCreate(dst_dev, size);

    const src_transfer_cache = getGlobalSyncTransferCache(src_dev.allocator);
    const src_res = try src_transfer_cache.getOrCreate(src_dev);
    const src_cmd = src_res.cmd_buf;

    const dst_transfer_cache = getGlobalSyncTransferCache(dst_dev.allocator);
    const dst_res = try dst_transfer_cache.getOrCreate(dst_dev);
    const dst_cmd = dst_res.cmd_buf;

    const begin_info = vk.CommandBufferBeginInfo{
        .flags = .{ .one_time_submit = true },
        .p_inheritance_info = null,
    };

    // src submit
    src_vkd.resetCommandBuffer(src_cmd, .{}) catch |err| return src_res.mapError(err);
    src_vkd.beginCommandBuffer(src_cmd, &begin_info) catch |err| return src_res.mapError(err);
    cmdBarrierBeforeTransferRead(src_vkd, src_cmd);
    const src_copy = vk.BufferCopy{
        .src_offset = src_offset,
        .dst_offset = 0,
        .size = size,
    };
    src_vkd.cmdCopyBuffer(src_cmd, src.buffer, src_staging.buffer, &.{src_copy});
    src_vkd.endCommandBuffer(src_cmd) catch |err| return src_res.mapError(err);

    const src_submit = vk.SubmitInfo{
        .wait_semaphore_count = 0,
        .p_wait_semaphores = null,
        .p_wait_dst_stage_mask = null,
        .command_buffer_count = 1,
        .p_command_buffers = @ptrCast(&src_cmd),
        .signal_semaphore_count = 0,
        .p_signal_semaphores = null,
    };

    const src_queue = syncQueue(src_dev).queue;
    if (src_queue == .null_handle) return error.NoQueue;
    try src_res.submitAndWait(src_vkd, src_queue, src_submit);

    const src_staging_ptr = src_staging.ptr orelse return error.StagingNotMapped;
    try src_staging.invalidateIfNeeded(0, size);
    const dst_staging_ptr = dst_staging.ptr orelse return error.StagingNotMapped;
    @memcpy(dst_staging_ptr[0..@intCast(size)], src_staging_ptr[0..@intCast(size)]);
    try dst_staging.flushIfNeeded(0, size);

    // dst submit
    dst_vkd.resetCommandBuffer(dst_cmd, .{}) catch |err| return dst_res.mapError(err);
    dst_vkd.beginCommandBuffer(dst_cmd, &begin_info) catch |err| return dst_res.mapError(err);
    const dst_copy = vk.BufferCopy{
        .src_offset = 0,
        .dst_offset = dst_offset,
        .size = size,
    };
    cmdBarrierBeforeTransferWrite(dst_vkd, dst_cmd);
    dst_vkd.cmdCopyBuffer(dst_cmd, dst_staging.buffer, dst.buffer, &.{dst_copy});
    cmdBarrierAfterTransferWrite(dst_vkd, dst_cmd);
    dst_vkd.endCommandBuffer(dst_cmd) catch |err| return dst_res.mapError(err);

    const dst_submit = vk.SubmitInfo{
        .wait_semaphore_count = 0,
        .p_wait_semaphores = null,
        .p_wait_dst_stage_mask = null,
        .command_buffer_count = 1,
        .p_command_buffers = @ptrCast(&dst_cmd),
        .signal_semaphore_count = 0,
        .p_signal_semaphores = null,
    };

    const dst_queue = syncQueue(dst_dev).queue;
    if (dst_queue == .null_handle) return error.NoQueue;
    try dst_res.submitAndWait(dst_vkd, dst_queue, dst_submit);

    return .{ .src_submitted = true, .dst_submitted = true };
}

// Refactor: batched host-staged copy helper for ggml multi-device execution.
// No vendor equivalent; built on top of the same sync staging + transfer resources.
pub const HostStagedCopyRegion = struct {
    src: *VkBuffer,
    src_offset: u64,
    dst: *VkBuffer,
    dst_offset: u64,
    size: u64,
};

pub const HostStagedCopyManyResult = struct {
    src_submits: u32,
    dst_submits: u32,
    bytes: u64,
};

/// Like `bufferCopyHostStagedManySync`, but overlaps src download and dst upload across
/// batches by using multiple staging lanes.
///
/// Synchronous semantics: waits for completion of all dst uploads before returning.
pub fn bufferCopyHostStagedManySyncPipelined(
    src_dev: *device_mod.VkDevice,
    dst_dev: *device_mod.VkDevice,
    regions: []const HostStagedCopyRegion,
    max_batch_bytes: u64,
) !HostStagedCopyManyResult {
    if (regions.len == 0) return .{ .src_submits = 0, .dst_submits = 0, .bytes = 0 };
    if (max_batch_bytes == 0) return error.InvalidSize;

    const src_vkd = src_dev.vkd orelse return error.NoDeviceWrapper;
    const dst_vkd = dst_dev.vkd orelse return error.NoDeviceWrapper;

    const src_queue = syncQueue(src_dev).queue;
    const dst_queue = syncQueue(dst_dev).queue;
    if (src_queue == .null_handle or dst_queue == .null_handle) return error.NoQueue;

    const lane_count_env: u64 = env.config().migration_pipeline_lanes;
    const lane_count: usize = @intCast(@min(@as(u64, 4), @max(@as(u64, 1), lane_count_env)));

    const staging_size = transferStagingSize(max_batch_bytes, regions);
    if (staging_size == 0) return .{ .src_submits = 0, .dst_submits = 0, .bytes = 0 };

    const cache = getGlobalPipelinedCopyCache(src_dev.allocator);
    const res = try cache.getOrCreate(src_dev, dst_dev, staging_size, lane_count);

    const staging_cap: u64 = @min(max_batch_bytes, res.staging_size);
    if (staging_cap == 0) return error.InvalidSize;

    const begin_info = vk.CommandBufferBeginInfo{
        .flags = .{ .one_time_submit = true },
        .p_inheritance_info = null,
    };

    var total_bytes: u64 = 0;
    var src_submits: u32 = 0;
    var dst_submits: u32 = 0;

    var i: usize = 0;
    var pending: ?HostStagedCopyRegion = null;
    var batch_idx: usize = 0;

    while (i < regions.len or pending != null) : (batch_idx += 1) {
        const lane = &res.lanes.items[batch_idx % res.lanes.items.len];

        // Ensure this lane is free to reuse.
        try res.waitLaneDst(lane);
        try res.waitLaneSrc(lane);

        const src_staging = lane.src_staging;
        const dst_staging = lane.dst_staging;
        const src_staging_ptr = src_staging.ptr orelse return error.StagingNotMapped;
        const dst_staging_ptr = dst_staging.ptr orelse return error.StagingNotMapped;

        src_vkd.resetCommandBuffer(lane.src_cmd, .{}) catch |err| {
            if (err == error.DeviceLost) res.src_device_lost = true;
            return mapPipelinedTransferError(err);
        };
        src_vkd.beginCommandBuffer(lane.src_cmd, &begin_info) catch |err| {
            if (err == error.DeviceLost) res.src_device_lost = true;
            return mapPipelinedTransferError(err);
        };
        cmdBarrierBeforeTransferRead(src_vkd, lane.src_cmd);
        dst_vkd.resetCommandBuffer(lane.dst_cmd, .{}) catch |err| {
            if (err == error.DeviceLost) res.dst_device_lost = true;
            return mapPipelinedTransferError(err);
        };
        dst_vkd.beginCommandBuffer(lane.dst_cmd, &begin_info) catch |err| {
            if (err == error.DeviceLost) res.dst_device_lost = true;
            return mapPipelinedTransferError(err);
        };
        cmdBarrierBeforeTransferWrite(dst_vkd, lane.dst_cmd);

        var staging_off: u64 = 0;
        var batch_bytes: u64 = 0;

        while (staging_off < staging_cap and (i < regions.len or pending != null)) {
            var r = pending orelse regions[i];
            if (pending == null) i += 1;

            if (r.size == 0) {
                pending = null;
                continue;
            }

            // Only device-local <-> device-local regions should be routed here.
            if (r.src.device == null or r.dst.device == null) return error.NoDevice;
            if (r.src.isHostVisible() or r.dst.isHostVisible()) return error.InvalidArgument;
            if (r.src.device.?.idx != src_dev.idx or r.dst.device.?.idx != dst_dev.idx) return error.InvalidArgument;

            const avail: u64 = staging_cap - staging_off;
            const take: u64 = @min(r.size, avail);

            const src_copy = vk.BufferCopy{
                .src_offset = r.src_offset,
                .dst_offset = staging_off,
                .size = take,
            };
            src_vkd.cmdCopyBuffer(lane.src_cmd, r.src.buffer, src_staging.buffer, &.{src_copy});

            const dst_copy = vk.BufferCopy{
                .src_offset = staging_off,
                .dst_offset = r.dst_offset,
                .size = take,
            };
            dst_vkd.cmdCopyBuffer(lane.dst_cmd, dst_staging.buffer, r.dst.buffer, &.{dst_copy});

            staging_off += take;
            batch_bytes +|= take;
            total_bytes +|= take;

            if (take < r.size) {
                r.src_offset += take;
                r.dst_offset += take;
                r.size -= take;
                pending = r;
                break;
            }

            pending = null;
        }

        src_vkd.endCommandBuffer(lane.src_cmd) catch |err| {
            if (err == error.DeviceLost) res.src_device_lost = true;
            return mapPipelinedTransferError(err);
        };
        cmdBarrierAfterTransferWrite(dst_vkd, lane.dst_cmd);
        dst_vkd.endCommandBuffer(lane.dst_cmd) catch |err| {
            if (err == error.DeviceLost) res.dst_device_lost = true;
            return mapPipelinedTransferError(err);
        };

        if (batch_bytes == 0) break;

        // Submit src download (async w.r.t dst uploads from other lanes).
        const src_submit = vk.SubmitInfo{
            .wait_semaphore_count = 0,
            .p_wait_semaphores = null,
            .p_wait_dst_stage_mask = null,
            .command_buffer_count = 1,
            .p_command_buffers = @ptrCast(&lane.src_cmd),
            .signal_semaphore_count = 0,
            .p_signal_semaphores = null,
        };
        src_vkd.resetFences(src_dev.device, &.{lane.src_fence}) catch |err| {
            if (err == error.DeviceLost) res.src_device_lost = true;
            std.log.err("vk transfer: migration source-fence reset failed device={} error={s}", .{ src_dev.idx, @errorName(err) });
            return mapPipelinedTransferError(err);
        };
        queue_mod.submitSerializedWithMutex(&src_dev.queue_api_mutex, src_vkd, src_queue, &.{src_submit}, lane.src_fence) catch |err| {
            if (err == error.DeviceLost) {
                res.src_device_lost = true;
                lane.src_pending = true;
            }
            std.log.err("vk transfer: migration source submit failed device={} bytes={} error={s}", .{ src_dev.idx, batch_bytes, @errorName(err) });
            return mapPipelinedTransferError(err);
        };
        lane.src_pending = true;
        src_submits += 1;

        // Wait for src so we can CPU copy staging.
        try res.waitLaneSrc(lane);

        try src_staging.invalidateIfNeeded(0, batch_bytes);
        @memcpy(dst_staging_ptr[0..@intCast(batch_bytes)], src_staging_ptr[0..@intCast(batch_bytes)]);
        try dst_staging.flushIfNeeded(0, batch_bytes);

        // Submit dst upload (do not wait here; overlap with next batch's src download).
        const dst_submit = vk.SubmitInfo{
            .wait_semaphore_count = 0,
            .p_wait_semaphores = null,
            .p_wait_dst_stage_mask = null,
            .command_buffer_count = 1,
            .p_command_buffers = @ptrCast(&lane.dst_cmd),
            .signal_semaphore_count = 0,
            .p_signal_semaphores = null,
        };
        dst_vkd.resetFences(dst_dev.device, &.{lane.dst_fence}) catch |err| {
            if (err == error.DeviceLost) res.dst_device_lost = true;
            std.log.err("vk transfer: migration destination-fence reset failed device={} error={s}", .{ dst_dev.idx, @errorName(err) });
            return mapPipelinedTransferError(err);
        };
        queue_mod.submitSerializedWithMutex(&dst_dev.queue_api_mutex, dst_vkd, dst_queue, &.{dst_submit}, lane.dst_fence) catch |err| {
            if (err == error.DeviceLost) {
                res.dst_device_lost = true;
                lane.dst_pending = true;
            }
            std.log.err("vk transfer: migration destination submit failed device={} bytes={} error={s}", .{ dst_dev.idx, batch_bytes, @errorName(err) });
            return mapPipelinedTransferError(err);
        };
        lane.dst_pending = true;
        dst_submits += 1;
    }

    // Ensure all dst uploads complete before returning.
    try res.drainDst();
    return .{ .src_submits = src_submits, .dst_submits = dst_submits, .bytes = total_bytes };
}

/// Copies multiple regions from `src_dev` to `dst_dev` using host-staged transfers.
///
/// Notes:
/// - This function is optimized for device-local -> device-local transfers.
/// - Regions that involve host-visible buffers should be handled separately (callers can fall
///   back to `bufferCopyHostStagedSync`).
/// - Performs at most 2 queue submits per batch (src download + dst upload).
///
/// Refactor: used by multi-device tensor migration batching (device A -> host staging -> device B).
/// Batched copy from host-visible source buffers (e.g. UMA) into device-local destination buffers.
/// Coalesces all regions per staging chunk into one command buffer submit on `dst_dev`.
pub fn bufferCopyHostVisibleSrcManySync(
    dst_dev: *device_mod.VkDevice,
    regions: []const HostStagedCopyRegion,
    max_batch_bytes: u64,
) !HostStagedCopyManyResult {
    if (regions.len == 0) return .{ .src_submits = 0, .dst_submits = 0, .bytes = 0 };
    if (max_batch_bytes == 0) return error.InvalidSize;

    const dst_vkd = dst_dev.vkd orelse return error.NoDeviceWrapper;
    const dst_queue = syncQueue(dst_dev).queue;
    if (dst_queue == .null_handle) return error.NoQueue;

    const dst_staging_cache = getGlobalSyncStagingCache(dst_dev.allocator);
    const staging_size = transferStagingSize(max_batch_bytes, regions);
    if (staging_size == 0) return .{ .src_submits = 0, .dst_submits = 0, .bytes = 0 };

    // Pre-validate all regions before recording so errors never leave cmd_buf in Recording state.
    for (regions) |r| {
        if (r.size == 0) continue;
        if (!r.src.isHostVisible() or r.dst.isHostVisible()) return error.InvalidArgument;
        if (r.src.ptr == null) return error.NotMapped;
        if (r.dst.device == null or r.dst.device.?.idx != dst_dev.idx) return error.InvalidArgument;
        if (r.src_offset > r.src.size or r.size > r.src.size - r.src_offset) return error.InvalidOffset;
        if (r.dst_offset > r.dst.size or r.size > r.dst.size - r.dst_offset) return error.InvalidOffset;
    }

    const dst_staging = try dst_staging_cache.getOrCreate(dst_dev, staging_size);
    const dst_staging_ptr = dst_staging.ptr orelse return error.StagingNotMapped;

    const dst_transfer_cache = getGlobalSyncTransferCache(dst_dev.allocator);
    const dst_res = try dst_transfer_cache.getOrCreate(dst_dev);
    const dst_cmd = dst_res.cmd_buf;

    const begin_info = vk.CommandBufferBeginInfo{
        .flags = .{ .one_time_submit = true },
        .p_inheritance_info = null,
    };

    const staging_cap: u64 = @min(max_batch_bytes, dst_staging.size);
    if (staging_cap == 0) return error.InvalidSize;

    var total_bytes: u64 = 0;
    var dst_submits: u32 = 0;
    var i: usize = 0;
    var pending_off: u64 = 0;

    while (i < regions.len) {
        dst_vkd.resetCommandBuffer(dst_cmd, .{}) catch |err| return dst_res.mapError(err);
        dst_vkd.beginCommandBuffer(dst_cmd, &begin_info) catch |err| return dst_res.mapError(err);
        cmdBarrierBeforeTransferWrite(dst_vkd, dst_cmd);

        var staging_off: u64 = 0;
        var batch_bytes: u64 = 0;

        while (staging_off < staging_cap and i < regions.len) {
            const r = regions[i];
            if (pending_off >= r.size) {
                i += 1;
                pending_off = 0;
                continue;
            }
            if (!r.src.isHostVisible() or r.dst.isHostVisible()) return error.InvalidArgument;
            const src_ptr = r.src.ptr orelse return error.NotMapped;

            const remain: u64 = r.size - pending_off;
            const take: u64 = @min(remain, staging_cap - staging_off);
            const src_off = r.src_offset + pending_off;
            const dst_off = r.dst_offset + pending_off;

            try r.src.invalidateIfNeeded(src_off, take);
            @memcpy((dst_staging_ptr + staging_off)[0..@intCast(take)], (src_ptr + src_off)[0..@intCast(take)]);

            const copy_region = vk.BufferCopy{
                .src_offset = staging_off,
                .dst_offset = dst_off,
                .size = take,
            };
            dst_vkd.cmdCopyBuffer(dst_cmd, dst_staging.buffer, r.dst.buffer, &.{copy_region});

            staging_off += take;
            batch_bytes +|= take;
            total_bytes +|= take;
            if (take < remain) {
                pending_off += take;
                break;
            }
            i += 1;
            pending_off = 0;
        }

        cmdBarrierAfterTransferWrite(dst_vkd, dst_cmd);
        dst_vkd.endCommandBuffer(dst_cmd) catch |err| return dst_res.mapError(err);
        if (batch_bytes == 0) break;

        try dst_staging.flushIfNeeded(0, batch_bytes);
        const submit_info = vk.SubmitInfo{
            .wait_semaphore_count = 0,
            .p_wait_semaphores = null,
            .p_wait_dst_stage_mask = null,
            .command_buffer_count = 1,
            .p_command_buffers = @ptrCast(&dst_cmd),
            .signal_semaphore_count = 0,
            .p_signal_semaphores = null,
        };
        try dst_res.submitAndWait(dst_vkd, dst_queue, submit_info);
        dst_submits +|= 1;
    }

    return .{ .src_submits = 0, .dst_submits = dst_submits, .bytes = total_bytes };
}

/// Batched copy from device-local source buffers into host-visible destination buffers (e.g. UMA).
/// Coalesces all regions per staging chunk into one command buffer submit on `src_dev`.
pub fn bufferCopyHostVisibleDstManySync(
    src_dev: *device_mod.VkDevice,
    regions: []const HostStagedCopyRegion,
    max_batch_bytes: u64,
) !HostStagedCopyManyResult {
    if (regions.len == 0) return .{ .src_submits = 0, .dst_submits = 0, .bytes = 0 };
    if (max_batch_bytes == 0) return error.InvalidSize;

    const src_vkd = src_dev.vkd orelse return error.NoDeviceWrapper;
    const src_queue = syncQueue(src_dev).queue;
    if (src_queue == .null_handle) return error.NoQueue;

    const src_staging_cache = getGlobalSyncStagingCache(src_dev.allocator);
    const staging_size = transferStagingSize(max_batch_bytes, regions);
    if (staging_size == 0) return .{ .src_submits = 0, .dst_submits = 0, .bytes = 0 };

    // Pre-validate all regions (including dst.ptr) before submitting any GPU copy.
    for (regions) |r| {
        if (r.size == 0) continue;
        if (r.src.isHostVisible() or !r.dst.isHostVisible()) return error.InvalidArgument;
        if (r.dst.ptr == null) return error.NotMapped;
        if (r.src.device == null or r.src.device.?.idx != src_dev.idx) return error.InvalidArgument;
        if (r.src_offset > r.src.size or r.size > r.src.size - r.src_offset) return error.InvalidOffset;
        if (r.dst_offset > r.dst.size or r.size > r.dst.size - r.dst_offset) return error.InvalidOffset;
    }

    const src_staging = try src_staging_cache.getOrCreate(src_dev, staging_size);
    const src_staging_ptr = src_staging.ptr orelse return error.StagingNotMapped;

    const src_transfer_cache = getGlobalSyncTransferCache(src_dev.allocator);
    const src_res = try src_transfer_cache.getOrCreate(src_dev);
    const src_cmd = src_res.cmd_buf;

    const begin_info = vk.CommandBufferBeginInfo{
        .flags = .{ .one_time_submit = true },
        .p_inheritance_info = null,
    };

    const staging_cap: u64 = @min(max_batch_bytes, src_staging.size);
    if (staging_cap == 0) return error.InvalidSize;

    var total_bytes: u64 = 0;
    var src_submits: u32 = 0;
    var i: usize = 0;
    var pending_off: u64 = 0;

    while (i < regions.len) {
        const batch_start_i = i;
        const batch_start_off = pending_off;

        src_vkd.resetCommandBuffer(src_cmd, .{}) catch |err| return src_res.mapError(err);
        src_vkd.beginCommandBuffer(src_cmd, &begin_info) catch |err| return src_res.mapError(err);
        cmdBarrierBeforeTransferRead(src_vkd, src_cmd);

        var staging_off: u64 = 0;
        var batch_bytes: u64 = 0;

        while (staging_off < staging_cap and i < regions.len) {
            const r = regions[i];
            if (pending_off >= r.size) {
                i += 1;
                pending_off = 0;
                continue;
            }
            if (r.src.isHostVisible() or !r.dst.isHostVisible()) return error.InvalidArgument;

            const remain: u64 = r.size - pending_off;
            const take: u64 = @min(remain, staging_cap - staging_off);
            const src_off = r.src_offset + pending_off;

            const copy_region = vk.BufferCopy{
                .src_offset = src_off,
                .dst_offset = staging_off,
                .size = take,
            };
            src_vkd.cmdCopyBuffer(src_cmd, r.src.buffer, src_staging.buffer, &.{copy_region});

            staging_off += take;
            batch_bytes +|= take;
            total_bytes +|= take;
            if (take < remain) {
                pending_off += take;
                break;
            }
            i += 1;
            pending_off = 0;
        }

        src_vkd.endCommandBuffer(src_cmd) catch |err| return src_res.mapError(err);
        if (batch_bytes == 0) break;

        const submit_info = vk.SubmitInfo{
            .wait_semaphore_count = 0,
            .p_wait_semaphores = null,
            .p_wait_dst_stage_mask = null,
            .command_buffer_count = 1,
            .p_command_buffers = @ptrCast(&src_cmd),
            .signal_semaphore_count = 0,
            .p_signal_semaphores = null,
        };
        try src_res.submitAndWait(src_vkd, src_queue, submit_info);
        src_submits +|= 1;

        try src_staging.invalidateIfNeeded(0, batch_bytes);

        var copy_i = batch_start_i;
        var copy_off = batch_start_off;
        var copy_staging_off: u64 = 0;
        while (copy_staging_off < batch_bytes and copy_i < regions.len) {
            const r = regions[copy_i];
            if (copy_off >= r.size) {
                copy_i += 1;
                copy_off = 0;
                continue;
            }
            const dst_ptr = r.dst.ptr orelse return error.NotMapped;
            const remain: u64 = r.size - copy_off;
            const take: u64 = @min(remain, batch_bytes - copy_staging_off);
            const dst_off = r.dst_offset + copy_off;
            @memcpy((dst_ptr + dst_off)[0..@intCast(take)], (src_staging_ptr + copy_staging_off)[0..@intCast(take)]);
            try r.dst.flushIfNeeded(dst_off, take);
            copy_staging_off += take;
            if (take < remain) {
                copy_off += take;
                break;
            }
            copy_i += 1;
            copy_off = 0;
        }
    }

    return .{ .src_submits = src_submits, .dst_submits = 0, .bytes = total_bytes };
}

pub fn bufferCopyHostStagedManySync(
    src_dev: *device_mod.VkDevice,
    dst_dev: *device_mod.VkDevice,
    regions: []const HostStagedCopyRegion,
    max_batch_bytes: u64,
) !HostStagedCopyManyResult {
    if (regions.len == 0) return .{ .src_submits = 0, .dst_submits = 0, .bytes = 0 };
    if (max_batch_bytes == 0) return error.InvalidSize;

    const src_vkd = src_dev.vkd orelse return error.NoDeviceWrapper;
    const dst_vkd = dst_dev.vkd orelse return error.NoDeviceWrapper;

    const src_queue = syncQueue(src_dev).queue;
    const dst_queue = syncQueue(dst_dev).queue;
    if (src_queue == .null_handle or dst_queue == .null_handle) return error.NoQueue;

    // Reuse per-device+per-thread staging and transfer resources.
    const src_staging_cache = getGlobalSyncStagingCache(src_dev.allocator);
    const dst_staging_cache = getGlobalSyncStagingCache(dst_dev.allocator);
    const src_staging = try src_staging_cache.getOrCreate(src_dev, max_batch_bytes);
    const dst_staging = try dst_staging_cache.getOrCreate(dst_dev, max_batch_bytes);

    const src_staging_ptr = src_staging.ptr orelse return error.StagingNotMapped;
    const dst_staging_ptr = dst_staging.ptr orelse return error.StagingNotMapped;

    const src_transfer_cache = getGlobalSyncTransferCache(src_dev.allocator);
    const dst_transfer_cache = getGlobalSyncTransferCache(dst_dev.allocator);
    const src_res = try src_transfer_cache.getOrCreate(src_dev);
    const dst_res = try dst_transfer_cache.getOrCreate(dst_dev);
    const src_cmd = src_res.cmd_buf;
    const dst_cmd = dst_res.cmd_buf;

    const begin_info = vk.CommandBufferBeginInfo{
        .flags = .{ .one_time_submit = true },
        .p_inheritance_info = null,
    };

    const staging_cap: u64 = @min(max_batch_bytes, @min(src_staging.size, dst_staging.size));
    if (staging_cap == 0) return error.InvalidSize;

    var total_bytes: u64 = 0;
    var src_submits: u32 = 0;
    var dst_submits: u32 = 0;

    var i: usize = 0;
    var pending: ?HostStagedCopyRegion = null;

    while (i < regions.len or pending != null) {
        // Start a new batch.
        src_vkd.resetCommandBuffer(src_cmd, .{}) catch |err| return src_res.mapError(err);
        src_vkd.beginCommandBuffer(src_cmd, &begin_info) catch |err| return src_res.mapError(err);
        cmdBarrierBeforeTransferRead(src_vkd, src_cmd);
        dst_vkd.resetCommandBuffer(dst_cmd, .{}) catch |err| return dst_res.mapError(err);
        dst_vkd.beginCommandBuffer(dst_cmd, &begin_info) catch |err| return dst_res.mapError(err);
        cmdBarrierBeforeTransferWrite(dst_vkd, dst_cmd);

        var staging_off: u64 = 0;
        var batch_bytes: u64 = 0;

        // Pack as many regions as fit into staging.
        while (staging_off < staging_cap and (i < regions.len or pending != null)) {
            var r = pending orelse regions[i];
            if (pending == null) i += 1;

            if (r.size == 0) {
                pending = null;
                continue;
            }

            // Defensive: validate device-local expectations.
            if (r.src.device == null or r.dst.device == null) return error.NoDevice;
            if (r.src.isHostVisible() or r.dst.isHostVisible()) return error.InvalidArgument;
            if (r.src.device.?.idx != src_dev.idx or r.dst.device.?.idx != dst_dev.idx) return error.InvalidArgument;

            const avail: u64 = staging_cap - staging_off;
            const take: u64 = @min(r.size, avail);

            const src_copy = vk.BufferCopy{
                .src_offset = r.src_offset,
                .dst_offset = staging_off,
                .size = take,
            };
            src_vkd.cmdCopyBuffer(src_cmd, r.src.buffer, src_staging.buffer, &.{src_copy});

            const dst_copy = vk.BufferCopy{
                .src_offset = staging_off,
                .dst_offset = r.dst_offset,
                .size = take,
            };
            dst_vkd.cmdCopyBuffer(dst_cmd, dst_staging.buffer, r.dst.buffer, &.{dst_copy});

            staging_off += take;
            batch_bytes +|= take;
            total_bytes +|= take;

            if (take < r.size) {
                // Carry the remainder into the next batch.
                r.src_offset += take;
                r.dst_offset += take;
                r.size -= take;
                pending = r;
                break;
            }

            pending = null;
        }

        src_vkd.endCommandBuffer(src_cmd) catch |err| return src_res.mapError(err);
        cmdBarrierAfterTransferWrite(dst_vkd, dst_cmd);
        dst_vkd.endCommandBuffer(dst_cmd) catch |err| return dst_res.mapError(err);

        if (batch_bytes == 0) break;

        // Submit src download and wait.
        const src_submit = vk.SubmitInfo{
            .wait_semaphore_count = 0,
            .p_wait_semaphores = null,
            .p_wait_dst_stage_mask = null,
            .command_buffer_count = 1,
            .p_command_buffers = @ptrCast(&src_cmd),
            .signal_semaphore_count = 0,
            .p_signal_semaphores = null,
        };
        try src_res.submitAndWait(src_vkd, src_queue, src_submit);
        src_submits += 1;

        // CPU memcpy from src staging to dst staging.
        try src_staging.invalidateIfNeeded(0, batch_bytes);
        @memcpy(dst_staging_ptr[0..@intCast(batch_bytes)], src_staging_ptr[0..@intCast(batch_bytes)]);
        try dst_staging.flushIfNeeded(0, batch_bytes);

        // Submit dst upload and wait.
        const dst_submit = vk.SubmitInfo{
            .wait_semaphore_count = 0,
            .p_wait_semaphores = null,
            .p_wait_dst_stage_mask = null,
            .command_buffer_count = 1,
            .p_command_buffers = @ptrCast(&dst_cmd),
            .signal_semaphore_count = 0,
            .p_signal_semaphores = null,
        };
        try dst_res.submitAndWait(dst_vkd, dst_queue, dst_submit);
        dst_submits += 1;
    }

    return .{ .src_submits = src_submits, .dst_submits = dst_submits, .bytes = total_bytes };
}

// Fills a GPU buffer with a 32-bit value synchronously.
fn fillHostPatternU32(dst_ptr: [*]u8, offset: u64, size: u64, value: u32) void {
    const byte_val: u8 = @truncate(value);
    const len: usize = @intCast(size);
    const dst = (dst_ptr + @as(usize, @intCast(offset)))[0..len];
    if (value == @as(u32, byte_val) *% 0x01010101) {
        @memset(dst, byte_val);
        return;
    }
    var pattern: [4]u8 = undefined;
    std.mem.writeInt(u32, &pattern, value, .little);
    var i: usize = 0;
    while (i + 4 <= len) : (i += 4) {
        @memcpy(dst[i .. i + 4], &pattern);
    }
    if (i < len) {
        @memcpy(dst[i..len], pattern[0 .. len - i]);
    }
}

pub fn bufferMemset(
    buf: *VkBuffer,
    offset: u64,
    value: u32,
    size: u64,
) !void {
    const dev = buf.device orelse return error.NoDevice;
    const vkd = dev.vkd orelse return error.NoDeviceWrapper;

    // If UMA device with host-visible memory, use direct memset
    if (buf.isHostVisible() and dev.uma) {
        const dst_ptr = try mappedPtrOrError(buf);
        fillHostPatternU32(dst_ptr, offset, size, value);
        try buf.flushIfNeeded(offset, size);
        return;
    }

    // Reuse a per-device+per-thread command buffer + fence.
    const transfer_cache = getGlobalSyncTransferCache(dev.allocator);
    const res = try transfer_cache.getOrCreate(dev);
    const cmd_buf = res.cmd_buf;

    // Begin command buffer
    const begin_info = vk.CommandBufferBeginInfo{
        .flags = .{ .one_time_submit = true },
        .p_inheritance_info = null,
    };
    vkd.resetCommandBuffer(cmd_buf, .{}) catch |err| return res.mapError(err);
    vkd.beginCommandBuffer(cmd_buf, &begin_info) catch |err| return res.mapError(err);

    // CRITICAL FIX (Bug #23): Add barrier BEFORE memset (consistency with other sync ops)
    // Ensures prior operations complete before overwriting buffer
    cmdBarrierBeforeTransferWrite(vkd, cmd_buf);

    // Fill buffer
    vkd.cmdFillBuffer(cmd_buf, buf.buffer, offset, size, value);
    cmdBarrierAfterTransferWrite(vkd, cmd_buf);

    // End command buffer
    vkd.endCommandBuffer(cmd_buf) catch |err| return res.mapError(err);

    // Submit and wait
    const submit_info = vk.SubmitInfo{
        .wait_semaphore_count = 0,
        .p_wait_semaphores = null,
        .p_wait_dst_stage_mask = null,
        .command_buffer_count = 1,
        .p_command_buffers = @ptrCast(&cmd_buf),
        .signal_semaphore_count = 0,
        .p_signal_semaphores = null,
    };

    const queue = syncQueue(dev).queue;
    if (queue == .null_handle) return error.NoQueue;
    try res.submitAndWait(vkd, queue, submit_info);
}

/// Batch version of `bufferMemset` for offset=0 and full-buffer fills.
///
/// This avoids `vkCmdFillBuffer` + fence wait per buffer, which is a huge
/// startup cost for workloads that allocate thousands of tensors (KV cache).
pub fn bufferMemsetMany(
    buffers: []const *VkBuffer,
    value: u32,
) !void {
    if (buffers.len == 0) return;

    const dev = buffers[0].device orelse return error.NoDevice;
    const vkd = dev.vkd orelse return error.NoDeviceWrapper;

    var needs_submit = false;

    // Reuse a per-device+per-thread command buffer + fence.
    const transfer_cache = getGlobalSyncTransferCache(dev.allocator);
    const res = try transfer_cache.getOrCreate(dev);
    const cmd_buf = res.cmd_buf;

    const begin_info = vk.CommandBufferBeginInfo{
        .flags = .{ .one_time_submit = true },
        .p_inheritance_info = null,
    };
    vkd.resetCommandBuffer(cmd_buf, .{}) catch |err| return res.mapError(err);
    vkd.beginCommandBuffer(cmd_buf, &begin_info) catch |err| return res.mapError(err);

    for (buffers) |buf| {
        // Best-effort: ignore buffers from other devices (callers should group by device).
        if (buf.device == null or buf.device.?.idx != dev.idx) continue;

        // If UMA device with host-visible memory, use direct memset (matches bufferMemset).
        if (buf.isHostVisible() and dev.uma) {
            const dst_ptr = try mappedPtrOrError(buf);
            fillHostPatternU32(dst_ptr, 0, buf.size, value);
            try buf.flushIfNeeded(0, buf.size);
            continue;
        }

        vkd.cmdFillBuffer(cmd_buf, buf.buffer, 0, buf.size, value);
        needs_submit = true;
    }

    if (needs_submit) {
        cmdBarrierAfterTransferWrite(vkd, cmd_buf);
    }
    vkd.endCommandBuffer(cmd_buf) catch |err| return res.mapError(err);

    if (!needs_submit) return;

    const submit_info = vk.SubmitInfo{
        .wait_semaphore_count = 0,
        .p_wait_semaphores = null,
        .p_wait_dst_stage_mask = null,
        .command_buffer_count = 1,
        .p_command_buffers = @ptrCast(&cmd_buf),
        .signal_semaphore_count = 0,
        .p_signal_semaphores = null,
    };

    const queue = syncQueue(dev).queue;
    if (queue == .null_handle) return error.NoQueue;
    try res.submitAndWait(vkd, queue, submit_info);
}

// Copies data between two GPU buffers synchronously.
pub fn bufferCopy(
    dst: *VkBuffer,
    dst_offset: u64,
    src_buf: *VkBuffer,
    src_offset: u64,
    size: u64,
) !void {
    const dev = dst.device orelse return error.NoDevice;
    const vkd = dev.vkd orelse return error.NoDeviceWrapper;

    // Reuse a per-device+per-thread command buffer + fence.
    const transfer_cache = getGlobalSyncTransferCache(dev.allocator);
    const res = try transfer_cache.getOrCreate(dev);
    const cmd_buf = res.cmd_buf;

    // Begin command buffer
    const begin_info = vk.CommandBufferBeginInfo{
        .flags = .{ .one_time_submit = true },
        .p_inheritance_info = null,
    };
    vkd.resetCommandBuffer(cmd_buf, .{}) catch |err| return res.mapError(err);
    vkd.beginCommandBuffer(cmd_buf, &begin_info) catch |err| return res.mapError(err);

    // Copy buffer. Source reads and destination writes can both depend on prior
    // compute accesses recorded on this queue.
    cmdBarrierBeforeTransferRead(vkd, cmd_buf);
    cmdBarrierBeforeTransferWrite(vkd, cmd_buf);
    const copy_region = vk.BufferCopy{
        .src_offset = src_offset,
        .dst_offset = dst_offset,
        .size = size,
    };
    vkd.cmdCopyBuffer(cmd_buf, src_buf.buffer, dst.buffer, &.{copy_region});
    cmdBarrierAfterTransferWrite(vkd, cmd_buf);

    // End command buffer
    vkd.endCommandBuffer(cmd_buf) catch |err| return res.mapError(err);

    // Submit and wait
    const submit_info = vk.SubmitInfo{
        .wait_semaphore_count = 0,
        .p_wait_semaphores = null,
        .p_wait_dst_stage_mask = null,
        .command_buffer_count = 1,
        .p_command_buffers = @ptrCast(&cmd_buf),
        .signal_semaphore_count = 0,
        .p_signal_semaphores = null,
    };

    const queue = syncQueue(dev).queue;
    if (queue == .null_handle) return error.NoQueue;
    try res.submitAndWait(vkd, queue, submit_info);
}

// =============================================================================
// Tests
// =============================================================================

test "VkBuffer methods" {
    var buf = VkBuffer{
        .size = 1024,
        .memory_property_flags = memory.MemoryPropertyPresets.DeviceLocalHostVisible.toInt(),
    };

    try std.testing.expect(buf.isHostVisible());
    try std.testing.expect(buf.isDeviceLocal());
    try std.testing.expect(buf.isHostCoherent());
}

test "buffer: fillHostPatternU32 handles uniform, non-uniform, offset, and tail bytes" {
    var uniform: [12]u8 = @splat(0);
    fillHostPatternU32(&uniform, 2, 8, 0xABABABAB);
    try std.testing.expectEqualSlices(u8, &[_]u8{ 0, 0, 0xAB, 0xAB, 0xAB, 0xAB, 0xAB, 0xAB, 0xAB, 0xAB, 0, 0 }, &uniform);

    var patterned: [12]u8 = @splat(0xFF);
    fillHostPatternU32(&patterned, 3, 7, 0x11223344);
    try std.testing.expectEqualSlices(
        u8,
        &[_]u8{ 0xFF, 0xFF, 0xFF, 0x44, 0x33, 0x22, 0x11, 0x44, 0x33, 0x22, 0xFF, 0xFF },
        &patterned,
    );
}

test "buffer: host-visible memset rejects an unmapped buffer" {
    const buf = VkBuffer{};
    try std.testing.expectError(error.NotMapped, mappedPtrOrError(&buf));
}

test "buffer: alignedNonCoherentRange guards atom pow2 and offset+size overflow" {
    var dev: device_mod.VkDevice = undefined;
    dev.properties.limits.non_coherent_atom_size = 64;
    const buf = VkBuffer{
        .device = &dev,
        .size = 256,
        .alloc_size = 256,
        .memory_offset = 16,
    };

    const r = buf.alignedNonCoherentRange(70, 20).?;
    try std.testing.expectEqual(@as(u64, 16 + 64), r.off);
    try std.testing.expectEqual(@as(u64, 64), r.size);

    try std.testing.expect(buf.alignedNonCoherentRange(std.math.maxInt(u64) - 4, 8) == null);

    dev.properties.limits.non_coherent_atom_size = 48;
    try std.testing.expect(buf.alignedNonCoherentRange(0, 64) == null);
}

test "BufferUsageFlags" {
    const storage = BufferUsagePresets.StorageTransfer;
    try std.testing.expect(storage.storage_buffer);
    try std.testing.expect(storage.transfer_src);
    try std.testing.expect(storage.transfer_dst);
    try std.testing.expect(!storage.shader_device_address);

    const bda = BufferUsagePresets.StorageTransferBDA;
    try std.testing.expect(bda.shader_device_address);
}

test "VkSubbuffer" {
    var buf = VkBuffer{
        .size = 4096,
        .buffer = .null_handle,
    };

    const sub = subbuffer(&buf, 1024, 512);
    try std.testing.expectEqual(@as(u64, 1024), sub.offset);
    try std.testing.expectEqual(@as(u64, 512), sub.size);
    try std.testing.expect(sub.buffer == &buf);

    const full = subbufferFull(&buf);
    try std.testing.expectEqual(@as(u64, 0), full.offset);
    try std.testing.expectEqual(@as(u64, 4096), full.size);
}

test "buffer: pipelined transfer staging follows payload size and max batch" {
    const small = [_]struct { size: u64 }{ .{ .size = 8 }, .{ .size = 16 } };
    const large = [_]struct { size: u64 }{ .{ .size = 1024 }, .{ .size = 512 } };
    const empty = [_]struct { size: u64 }{};

    try std.testing.expectEqual(@as(u64, 32), transferStagingSize(256, &small));
    try std.testing.expectEqual(@as(u64, 256), transferStagingSize(256, &large));
    try std.testing.expectEqual(@as(u64, 0), transferStagingSize(256, &empty));
    const medium = [_]struct { size: u64 }{.{ .size = 1025 }};
    try std.testing.expectEqual(@as(u64, 2048), transferStagingSize(4096, &medium));
}

test "buffer: transfer-write barrier waits for prior compute and transfer accesses" {
    const barrier = transferWriteBarrier();
    try std.testing.expect(barrier.src_access_mask.shader_read);
    try std.testing.expect(barrier.src_access_mask.shader_write);
    try std.testing.expect(barrier.src_access_mask.transfer_read);
    try std.testing.expect(barrier.src_access_mask.transfer_write);
    try std.testing.expect(barrier.dst_access_mask.transfer_write);
}

// Note: createBuffer tests removed as they require a real Vulkan device.
// Buffer creation is integration-tested via main.zig validation.
