// Async Compute Infrastructure for Vulkan Backend
//
// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp
// Implements multi-queue compute/transfer overlap for improved throughput
//
// Key features:
// - Separate compute and transfer queues
// - Async tensor upload/download with timeline semaphores
// - Pipeline barriers for compute→transfer dependencies
// - Command buffer reuse and pooling

const std = @import("std");
const vk_mod = @import("../core/vk.zig");
const vk = vk_mod.vk;
const device_mod = @import("../device/device.zig");
const buffer_mod = @import("../memory/buffer.zig");
const queue_mod = @import("../device/queue.zig");

// ============================================================================
// Async Operation Types
// ============================================================================

pub const AsyncOpType = enum {
    tensor_upload, // Host → Device
    tensor_download, // Device → Host
    buffer_copy, // Device → Device
    compute_dispatch, // Compute shader execution
};

pub const AsyncOperation = struct {
    op_type: AsyncOpType,
    src_buffer: ?*buffer_mod.VkBuffer = null,
    dst_buffer: ?*buffer_mod.VkBuffer = null,
    size: u64 = 0,
    offset_src: u64 = 0,
    offset_dst: u64 = 0,
    timeline_value: u64 = 0, // For ordering
    completed: bool = false,
};

// ============================================================================
// Async Queue Manager
// ============================================================================

pub const AsyncQueueManager = struct {
    device: ?*device_mod.VkDevice = null,
    allocator: std.mem.Allocator,

    // Queue management
    compute_queue: queue_mod.VkQueue = .{},
    transfer_queue: queue_mod.VkQueue = .{},
    use_separate_transfer: bool = false,

    // Timeline semaphores for synchronization
    compute_timeline: vk.Semaphore = .null_handle,
    transfer_timeline: vk.Semaphore = .null_handle,
    timeline_value: u64 = 0,

    // Pending operations
    pending_uploads: std.ArrayList(AsyncOperation),
    pending_downloads: std.ArrayList(AsyncOperation),

    // Statistics
    total_uploads: u64 = 0,
    total_downloads: u64 = 0,
    total_overlap_ms: f64 = 0.0,

    const Self = @This();

    pub fn init(allocator: std.mem.Allocator, dev: *device_mod.VkDevice) !AsyncQueueManager {
        var manager = AsyncQueueManager{
            .device = dev,
            .allocator = allocator,
            .pending_uploads = .empty,
            .pending_downloads = .empty,
        };

        // Determine if we have separate compute/transfer queues
        manager.use_separate_transfer = !dev.single_queue;
        manager.compute_queue = dev.compute_queue;
        manager.transfer_queue = dev.transfer_queue;

        if (manager.use_separate_transfer) {
            // Create timeline semaphores for synchronization
            const vkd = dev.vkd orelse return error.NoDevice;

            const timeline_info = vk.SemaphoreTypeCreateInfo{
                .semaphore_type = .timeline,
                .initial_value = 0,
            };

            const semaphore_info = vk.SemaphoreCreateInfo{
                .p_next = &timeline_info,
            };

            manager.compute_timeline = try vkd.createSemaphore(dev.device, &semaphore_info, null);
            manager.transfer_timeline = try vkd.createSemaphore(dev.device, &semaphore_info, null);

            std.log.info("ggml_vulkan: Async compute enabled with separate transfer queue", .{});
        } else {
            std.log.info("ggml_vulkan: Single queue mode, async overlap limited", .{});
        }

        return manager;
    }

    pub fn deinit(self: *AsyncQueueManager) void {
        defer self.pending_uploads.deinit(self.allocator);
        defer self.pending_downloads.deinit(self.allocator);

        // Wait for all operations to complete
        self.waitAll() catch {};

        const dev = self.device orelse return;
        const vkd = dev.vkd orelse return;

        // Destroy semaphores
        if (self.compute_timeline != .null_handle) {
            vkd.destroySemaphore(dev.device, self.compute_timeline, null);
        }
        if (self.transfer_timeline != .null_handle) {
            vkd.destroySemaphore(dev.device, self.transfer_timeline, null);
        }
    }

    /// Submit async upload: copy from host to device buffer
    pub fn submitUpload(
        self: *AsyncQueueManager,
        src_host: []const u8,
        dst_buffer: *buffer_mod.VkBuffer,
        offset: u64,
    ) !void {
        // NOTE: The async transfer submission path is not implemented yet (staging pool,
        // command buffer pool, queue submit + timeline signaling). Until it is, treat all
        // uploads as synchronous to avoid accumulating unsignaled timeline waits.
        _ = self.device orelse return error.NoDevice;
        const dst_ptr = dst_buffer.ptr orelse return error.NoDevice;
        @memcpy(dst_ptr[offset .. offset + src_host.len], src_host);
        self.total_uploads += 1;
    }

    /// Submit async download: copy from device to host buffer
    pub fn submitDownload(
        self: *AsyncQueueManager,
        src_buffer: *buffer_mod.VkBuffer,
        offset: u64,
        dst_host: []u8,
    ) !void {
        // NOTE: Async transfer submission is not implemented yet; keep this synchronous.
        const src_ptr = src_buffer.ptr orelse return error.NoDevice;
        @memcpy(dst_host, src_ptr[offset .. offset + dst_host.len]);
        self.total_downloads += 1;
    }

    /// Wait for all pending operations to complete
    pub fn waitAll(self: *AsyncQueueManager) !void {
        // There is currently no async submission path that signals timeline semaphores.
        // Keep waitAll as a no-op barrier (clears bookkeeping only) to avoid deadlocks.
        self.pending_uploads.clearRetainingCapacity();
        self.pending_downloads.clearRetainingCapacity();
    }

    /// Get overlap efficiency statistics
    pub fn getOverlapStats(self: *const AsyncQueueManager) struct { uploads: u64, downloads: u64, overlap_ms: f64 } {
        return .{
            .uploads = self.total_uploads,
            .downloads = self.total_downloads,
            .overlap_ms = self.total_overlap_ms,
        };
    }
};

// ============================================================================
// Pipeline Barrier Utilities
// ============================================================================

pub const BarrierType = enum {
    compute_to_transfer, // Compute shader → Transfer queue
    transfer_to_compute, // Transfer → Compute shader
    compute_to_compute, // Between compute dispatches
};

/// Create pipeline barrier for compute→transfer dependency
pub fn insertComputeToTransferBarrier(
    vkd: vk.DeviceWrapper,
    cmd_buffer: vk.CommandBuffer,
    buffer_barrier: *buffer_mod.VkBuffer,
) void {
    const barrier = vk.BufferMemoryBarrier{
        .src_access_mask = .{ .shader_write_bit = true },
        .dst_access_mask = .{ .transfer_read_bit = true },
        .src_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
        .dst_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
        .buffer = buffer_barrier.vk_buffer.?,
        .offset = 0,
        .size = buffer_barrier.size,
    };

    vkd.cmdPipelineBarrier(
        cmd_buffer,
        .{ .compute_shader_bit = true }, // src stage
        .{ .transfer_bit = true }, // dst stage
        .{}, // dependency flags
        null, // memory barriers
        &.{barrier}, // buffer barriers
        null, // image barriers
    );
}

/// Create pipeline barrier for transfer→compute dependency
pub fn insertTransferToComputeBarrier(
    vkd: vk.DeviceWrapper,
    cmd_buffer: vk.CommandBuffer,
    buffer_barrier: *buffer_mod.VkBuffer,
) void {
    const barrier = vk.BufferMemoryBarrier{
        .src_access_mask = .{ .transfer_write_bit = true },
        .dst_access_mask = .{ .shader_read_bit = true },
        .src_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
        .dst_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
        .buffer = buffer_barrier.vk_buffer.?,
        .offset = 0,
        .size = buffer_barrier.size,
    };

    vkd.cmdPipelineBarrier(
        cmd_buffer,
        .{ .transfer_bit = true }, // src stage
        .{ .compute_shader_bit = true }, // dst stage
        .{},
        null,
        &.{barrier},
        null,
    );
}

// ============================================================================
// Command Buffer Pool for Async Operations
// ============================================================================

pub const AsyncCommandPool = struct {
    device: vk.Device,
    vkd: vk.DeviceWrapper,
    pool: vk.CommandPool = .null_handle,
    buffers: std.ArrayList(vk.CommandBuffer),
    free_buffers: std.ArrayList(vk.CommandBuffer),
    allocator: std.mem.Allocator,

    pub fn init(
        allocator: std.mem.Allocator,
        dev: vk.Device,
        vkd: vk.DeviceWrapper,
        queue_family: u32,
    ) !AsyncCommandPool {
        const pool_info = vk.CommandPoolCreateInfo{
            .flags = .{ .reset_command_buffer_bit = true },
            .queue_family_index = queue_family,
        };

        const pool = try vkd.createCommandPool(dev, &pool_info, null);

        return AsyncCommandPool{
            .device = dev,
            .vkd = vkd,
            .pool = pool,
            .buffers = .empty,
            .free_buffers = .empty,
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *AsyncCommandPool) void {
        if (self.pool != .null_handle) {
            self.vkd.destroyCommandPool(self.device, self.pool, null);
        }
        self.buffers.deinit(self.allocator);
        self.free_buffers.deinit(self.allocator);
    }

    pub fn allocate(self: *AsyncCommandPool) !vk.CommandBuffer {
        // Reuse free buffer if available
        if (self.free_buffers.items.len > 0) {
            return self.free_buffers.pop();
        }

        // Allocate new buffer
        const alloc_info = vk.CommandBufferAllocateInfo{
            .command_pool = self.pool,
            .level = .primary,
            .command_buffer_count = 1,
        };

        var cmd_buffer: vk.CommandBuffer = undefined;
        try self.vkd.allocateCommandBuffers(self.device, &alloc_info, @ptrCast(&cmd_buffer));
        try self.buffers.append(cmd_buffer);

        return cmd_buffer;
    }

    pub fn free(self: *AsyncCommandPool, cmd_buffer: vk.CommandBuffer) !void {
        try self.vkd.resetCommandBuffer(cmd_buffer, .{});
        try self.free_buffers.append(cmd_buffer);
    }
};

// ============================================================================
// Tests
// ============================================================================

test "AsyncQueueManager init/deinit" {
    const allocator = std.testing.allocator;

    var dev = device_mod.VkDevice.init(allocator, 0);
    dev.single_queue = true;
    dev.vkd = null;

    var mgr = try AsyncQueueManager.init(allocator, &dev);
    defer mgr.deinit();

    try std.testing.expect(!mgr.use_separate_transfer);
    try std.testing.expectEqual(vk.Semaphore.null_handle, mgr.compute_timeline);
    try std.testing.expectEqual(vk.Semaphore.null_handle, mgr.transfer_timeline);
}

test "async upload/download queuing" {
    const allocator = std.testing.allocator;

    var dev = device_mod.VkDevice.init(allocator, 0);
    dev.single_queue = true;
    dev.vkd = null;

    var mgr = try AsyncQueueManager.init(allocator, &dev);
    defer mgr.deinit();

    var backing = try allocator.alloc(u8, 64);
    defer allocator.free(backing);
    @memset(backing, 0);

    var buf = buffer_mod.VkBuffer{
        .ptr = backing.ptr,
        .size = backing.len,
        .device = &dev,
    };

    const src = "hello async";
    try mgr.submitUpload(src, &buf, 8);
    try std.testing.expectEqualSlices(u8, src, backing[8 .. 8 + src.len]);

    var dst: [16]u8 = undefined;
    @memset(&dst, 0);
    try mgr.submitDownload(&buf, 8, dst[0..src.len]);
    try std.testing.expectEqualSlices(u8, src, dst[0..src.len]);

    const stats = mgr.getOverlapStats();
    try std.testing.expectEqual(@as(u64, 1), stats.uploads);
    try std.testing.expectEqual(@as(u64, 1), stats.downloads);
}
