// Vulkan transfer operations and staging buffer management
// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp

const std = @import("std");
const buffer = @import("buffer.zig");
const memory = @import("memory.zig");
const context = @import("../core/context.zig");
const device_mod = @import("../device/device.zig");
const vk_mod = @import("../core/vk.zig");
const vk = vk_mod.vk;

// =============================================================================
// Pipeline Stage Flags - Using vulkan-zig
// =============================================================================

// Re-export vulkan-zig type for API compatibility
pub const PipelineStageFlags = vk.PipelineStageFlags;

// Common presets for ggml-vulkan operations
pub const PipelineStagePresets = struct {
    pub const ComputeAndTransfer = PipelineStageFlags{
        .compute_shader_bit = true,
        .transfer_bit = true,
    };

    pub const TransferOnly = PipelineStageFlags{
        .transfer_bit = true,
    };

    pub const AllCommands = PipelineStageFlags{
        .all_commands_bit = true,
    };
};

// =============================================================================
// Access Flags - Using vulkan-zig
// =============================================================================

// Re-export vulkan-zig type for API compatibility
pub const AccessFlags = vk.AccessFlags;

// Common presets from vendor ggml_vk_sync_buffers (line 2496)
pub const AccessFlagsPresets = struct {
    pub const ShaderAndTransfer = AccessFlags{
        .shader_read_bit = true,
        .shader_write_bit = true,
        .transfer_read_bit = true,
        .transfer_write_bit = true,
    };

    pub const TransferReadWrite = AccessFlags{
        .transfer_read_bit = true,
        .transfer_write_bit = true,
    };

    pub const ShaderRead = AccessFlags{
        .shader_read_bit = true,
    };

    pub const ShaderWrite = AccessFlags{
        .shader_write_bit = true,
    };
};

// =============================================================================
// Memory Barrier - Using vulkan-zig
// =============================================================================

// Re-export vulkan-zig types for API compatibility
pub const MemoryBarrier = vk.MemoryBarrier;
pub const BufferMemoryBarrier = vk.BufferMemoryBarrier;

// =============================================================================
// Buffer Copy Region - Using vulkan-zig
// =============================================================================

// Re-export vulkan-zig type for API compatibility
pub const BufferCopy = vk.BufferCopy;

// =============================================================================
// Transfer Context
// =============================================================================

// Transfer operation state for a command buffer
// Ported from vendor vk_context usage in transfer functions
pub const TransferContext = struct {
    // Command buffer handle
    command_buffer: vk.CommandBuffer = .null_handle,

    // Device wrapper for Vulkan calls
    vkd: ?vk.DeviceWrapper = null,

    // Queue properties
    transfer_only: bool = false, // True if this is a transfer-only queue

    // Pending copy operations (for batching)
    pending_copies: std.ArrayList(BufferCopy) = undefined,

    // Deferred memcpy operations (staging buffer pattern)
    in_memcpys: std.ArrayList(context.VkStagingMemcpy) = undefined,
    out_memcpys: std.ArrayList(context.VkStagingMemcpy) = undefined,
    memsets: std.ArrayList(context.VkStagingMemset) = undefined,

    allocator: std.mem.Allocator = undefined,

    pub fn init(allocator: std.mem.Allocator) TransferContext {
        return TransferContext{
            .pending_copies = std.ArrayList(BufferCopy).empty,
            .in_memcpys = std.ArrayList(context.VkStagingMemcpy).empty,
            .out_memcpys = std.ArrayList(context.VkStagingMemcpy).empty,
            .memsets = std.ArrayList(context.VkStagingMemset).empty,
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *TransferContext) void {
        self.pending_copies.deinit(self.allocator);
        self.in_memcpys.deinit(self.allocator);
        self.out_memcpys.deinit(self.allocator);
        self.memsets.deinit(self.allocator);
    }

    pub fn reset(self: *TransferContext) void {
        self.pending_copies.clearRetainingCapacity();
        self.in_memcpys.clearRetainingCapacity();
        self.out_memcpys.clearRetainingCapacity();
        self.memsets.clearRetainingCapacity();
    }
};

// =============================================================================
// Sync Buffers (Pipeline Barrier)
// =============================================================================

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: ggml_vk_sync_buffers (line 2487)
// Records a pipeline barrier to synchronize buffer access between operations.
//
// For compute queues: synchronizes shader read/write and transfer read/write
// For transfer-only queues: synchronizes only transfer read/write
//
// Parameters:
//   ctx: Transfer context with command buffer
//
// Returns: error if command buffer not available
pub fn syncBuffers(ctx: *const TransferContext) !void {
    const vkd = ctx.vkd orelse return error.NoDeviceWrapper;
    if (ctx.command_buffer == .null_handle) return error.NoCommandBuffer;

    const access_mask: vk.AccessFlags = if (ctx.transfer_only)
        .{ .transfer_read_bit = true, .transfer_write_bit = true }
    else
        .{ .shader_read_bit = true, .shader_write_bit = true, .transfer_read_bit = true, .transfer_write_bit = true };

    const stage_flags: vk.PipelineStageFlags = if (ctx.transfer_only)
        .{ .transfer_bit = true }
    else
        .{ .compute_shader_bit = true, .transfer_bit = true };

    const memory_barrier = vk.MemoryBarrier{
        .src_access_mask = access_mask,
        .dst_access_mask = access_mask,
    };

    // Record pipeline barrier
    vkd.cmdPipelineBarrier(
        ctx.command_buffer,
        stage_flags, // srcStageMask
        stage_flags, // dstStageMask
        .{}, // dependencyFlags
        &.{memory_barrier}, // pMemoryBarriers
        null, // pBufferMemoryBarriers
        null, // pImageMemoryBarriers
    );
}

// Get pipeline stage flags for queue type
pub fn getStageFlags(transfer_only: bool) PipelineStageFlags {
    return if (transfer_only)
        PipelineStagePresets.TransferOnly
    else
        PipelineStagePresets.ComputeAndTransfer;
}

// =============================================================================
// Buffer Copy Operations
// =============================================================================

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: ggml_vk_buffer_copy_async (line 6229)
// Records a buffer-to-buffer copy command.
//
// Parameters:
//   ctx: Transfer context
//   dst: Destination buffer
//   dst_offset: Offset in destination buffer
//   src: Source buffer
//   src_offset: Offset in source buffer
//   size: Number of bytes to copy
pub fn bufferCopyAsync(
    ctx: *TransferContext,
    dst: *buffer.VkBuffer,
    dst_offset: u64,
    src: *buffer.VkBuffer,
    src_offset: u64,
    size: u64,
) !void {
    const vkd = ctx.vkd orelse return error.NoDeviceWrapper;
    if (ctx.command_buffer == .null_handle) return error.NoCommandBuffer;

    // Add to pending copies for batching/tracking
    try ctx.pending_copies.append(ctx.allocator, .{
        .src_offset = src_offset,
        .dst_offset = dst_offset,
        .size = size,
    });

    // Record vkCmdCopyBuffer
    const copy_region = vk.BufferCopy{
        .src_offset = src_offset,
        .dst_offset = dst_offset,
        .size = size,
    };

    vkd.cmdCopyBuffer(
        ctx.command_buffer,
        src.buffer,
        dst.buffer,
        1,
        @ptrCast(&copy_region),
    );
}

// Copy multiple regions in a single command
pub fn bufferCopyRegions(
    ctx: *TransferContext,
    dst: *buffer.VkBuffer,
    src: *buffer.VkBuffer,
    regions: []const BufferCopy,
) !void {
    const vkd = ctx.vkd orelse return error.NoDeviceWrapper;
    if (ctx.command_buffer == .null_handle) return error.NoCommandBuffer;

    // Convert BufferCopy to vk.BufferCopy array
    // Using stack allocation for small arrays, heap for large
    if (regions.len <= 16) {
        var vk_regions: [16]vk.BufferCopy = undefined;
        for (regions, 0..) |region, i| {
            vk_regions[i] = .{
                .src_offset = region.src_offset,
                .dst_offset = region.dst_offset,
                .size = region.size,
            };
        }

        vkd.cmdCopyBuffer(
            ctx.command_buffer,
            src.buffer,
            dst.buffer,
            @intCast(regions.len),
            vk_regions[0..regions.len].ptr,
        );
    } else {
        // Large region count - allocate on heap
        const vk_regions = ctx.allocator.alloc(vk.BufferCopy, regions.len) catch return error.OutOfMemory;
        defer ctx.allocator.free(vk_regions);

        for (regions, 0..) |region, i| {
            vk_regions[i] = .{
                .src_offset = region.src_offset,
                .dst_offset = region.dst_offset,
                .size = region.size,
            };
        }

        vkd.cmdCopyBuffer(
            ctx.command_buffer,
            src.buffer,
            dst.buffer,
            @intCast(regions.len),
            vk_regions.ptr,
        );
    }
}

// =============================================================================
// 2D Buffer Write (Strided Copy)
// =============================================================================

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: ggml_vk_buffer_write_2d_async (line 6035)
// Writes data from host to device buffer, handling stride differences.
//
// Parameters:
//   ctx: Transfer context
//   dst: Destination buffer (must be device-local, not host-visible)
//   offset: Offset in destination buffer
//   src: Source host memory
//   src_pitch: Stride between rows in source
//   width: Bytes per row to copy
//   height: Number of rows
//   staging: Staging buffer for transfer
pub fn bufferWrite2DAsync(
    ctx: *TransferContext,
    dst: *buffer.VkBuffer,
    offset: u64,
    src: [*]const u8,
    src_pitch: u64,
    width: u64,
    height: u64,
    staging: *buffer.VkBuffer,
) !void {
    // Ensure destination is not host-visible (would use direct write instead)
    if (dst.isHostVisible()) {
        return error.HostVisibleBuffer;
    }

    const staging_ptr = staging.ptr orelse return error.StagingNotMapped;

    // Calculate copy regions
    if (width == src_pitch) {
        // Single contiguous copy
        try ctx.pending_copies.append(ctx.allocator, .{
            .src_offset = 0,
            .dst_offset = offset,
            .size = width * height,
        });

        // Deferred memcpy to staging buffer
        try ctx.in_memcpys.append(ctx.allocator, context.VkStagingMemcpy.init(
            staging_ptr,
            src,
            @intCast(width * height),
        ));
    } else {
        // Strided copy - one region per row
        for (0..height) |i| {
            const row: u64 = @intCast(i);
            try ctx.pending_copies.append(ctx.allocator, .{
                .src_offset = row * width,
                .dst_offset = offset + row * width,
                .size = width,
            });

            try ctx.in_memcpys.append(ctx.allocator, context.VkStagingMemcpy.init(
                staging_ptr + @as(usize, @intCast(row * width)),
                src + @as(usize, @intCast(row * src_pitch)),
                @intCast(width),
            ));
        }
    }

    // Record vkCmdCopyBuffer from staging to destination
    const vkd = ctx.vkd orelse return error.NoDeviceWrapper;
    if (ctx.command_buffer == .null_handle) return error.NoCommandBuffer;

    // CRITICAL FIX (Bug #26): Add sync_buffers before copy (vendor parity)
    // Vendor: ggml_vk_sync_buffers(nullptr, subctx); before copyBuffer
    try syncBuffers(ctx);

    // Build copy regions from pending copies
    const region_count = ctx.pending_copies.items.len;
    if (region_count > 0) {
        if (region_count <= 16) {
            var vk_regions: [16]vk.BufferCopy = undefined;
            for (ctx.pending_copies.items, 0..) |region, i| {
                vk_regions[i] = .{
                    .src_offset = region.src_offset,
                    .dst_offset = region.dst_offset,
                    .size = region.size,
                };
            }
            vkd.cmdCopyBuffer(
                ctx.command_buffer,
                staging.buffer,
                dst.buffer,
                @intCast(region_count),
                vk_regions[0..region_count].ptr,
            );
        } else {
            const vk_regions = ctx.allocator.alloc(vk.BufferCopy, region_count) catch return error.OutOfMemory;
            defer ctx.allocator.free(vk_regions);
            for (ctx.pending_copies.items, 0..) |region, i| {
                vk_regions[i] = .{
                    .src_offset = region.src_offset,
                    .dst_offset = region.dst_offset,
                    .size = region.size,
                };
            }
            vkd.cmdCopyBuffer(
                ctx.command_buffer,
                staging.buffer,
                dst.buffer,
                @intCast(region_count),
                vk_regions.ptr,
            );
        }
    }
}

// Synchronous version - writes directly if host-visible, otherwise uses staging
// Ported from vendor ggml_vk_buffer_write_2d (line 6102)
pub fn bufferWrite2D(
    dst: *buffer.VkBuffer,
    offset: u64,
    src: [*]const u8,
    src_pitch: u64,
    width: u64,
    height: u64,
) !void {
    if (dst.isHostVisible()) {
        // Direct write to mapped memory
        const dst_ptr = dst.ptr orelse return error.NoMappedMemory;
        for (0..height) |i| {
            const row: u64 = @intCast(i);
            const dst_row = dst_ptr + @as(usize, @intCast(offset + row * width));
            const src_row = src + @as(usize, @intCast(row * src_pitch));
            @memcpy(dst_row[0..@intCast(width)], src_row[0..@intCast(width)]);
        }
    } else {
        // Requires staging for device-local memory.
        return error.StagingRequired;
    }
}

// Simple version - contiguous data
pub fn bufferWrite(
    dst: *buffer.VkBuffer,
    offset: u64,
    src: []const u8,
) !void {
    try bufferWrite2D(dst, offset, src.ptr, src.len, src.len, 1);
}

// =============================================================================
// 2D Buffer Read (Strided Copy)
// =============================================================================

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: ggml_vk_buffer_read_2d_async (line 6139)
// Reads data from device buffer to host, handling stride differences.
//
// Parameters:
//   ctx: Transfer context
//   src: Source buffer
//   offset: Offset in source buffer
//   dst: Destination host memory
//   src_pitch: Stride between rows in source buffer
//   dst_pitch: Stride between rows in destination
//   width: Bytes per row to copy
//   height: Number of rows
//   staging: Staging buffer for transfer
//
// Returns: true if copy was initiated, false if fallback needed
pub fn bufferRead2DAsync(
    ctx: *TransferContext,
    src: *buffer.VkBuffer,
    offset: u64,
    dst: [*]u8,
    src_pitch: u64,
    dst_pitch: u64,
    width: u64,
    height: u64,
    staging: *buffer.VkBuffer,
) !void {
    const staging_ptr = staging.ptr orelse return error.StagingNotMapped;

    // Calculate copy regions
    if (width == src_pitch and width == dst_pitch) {
        // Single contiguous copy
        try ctx.pending_copies.append(ctx.allocator, .{
            .src_offset = offset,
            .dst_offset = 0,
            .size = width * height,
        });

        // Deferred memcpy from staging buffer
        try ctx.out_memcpys.append(ctx.allocator, context.VkStagingMemcpy.init(
            dst,
            staging_ptr,
            @intCast(width * height),
        ));
    } else {
        // Strided copy
        for (0..height) |i| {
            const row: u64 = @intCast(i);
            try ctx.pending_copies.append(ctx.allocator, .{
                .src_offset = offset + row * src_pitch,
                .dst_offset = row * dst_pitch,
                .size = width,
            });
        }

        try ctx.out_memcpys.append(ctx.allocator, context.VkStagingMemcpy.init(
            dst,
            staging_ptr,
            @intCast(dst_pitch * height),
        ));
    }

    // Record vkCmdCopyBuffer from source to staging
    const vkd = ctx.vkd orelse return error.NoDeviceWrapper;
    if (ctx.command_buffer == .null_handle) return error.NoCommandBuffer;

    // CRITICAL FIX (Bug #26): Add sync_buffers before copy (vendor parity)
    // Vendor: ggml_vk_sync_buffers(nullptr, subctx); before copyBuffer
    try syncBuffers(ctx);

    // Build copy regions from pending copies
    const region_count = ctx.pending_copies.items.len;
    if (region_count > 0) {
        if (region_count <= 16) {
            var vk_regions: [16]vk.BufferCopy = undefined;
            for (ctx.pending_copies.items, 0..) |region, i| {
                vk_regions[i] = .{
                    .src_offset = region.src_offset,
                    .dst_offset = region.dst_offset,
                    .size = region.size,
                };
            }
            vkd.cmdCopyBuffer(
                ctx.command_buffer,
                src.buffer,
                staging.buffer,
                @intCast(region_count),
                vk_regions[0..region_count].ptr,
            );
        } else {
            const vk_regions = ctx.allocator.alloc(vk.BufferCopy, region_count) catch return error.OutOfMemory;
            defer ctx.allocator.free(vk_regions);
            for (ctx.pending_copies.items, 0..) |region, i| {
                vk_regions[i] = .{
                    .src_offset = region.src_offset,
                    .dst_offset = region.dst_offset,
                    .size = region.size,
                };
            }
            vkd.cmdCopyBuffer(
                ctx.command_buffer,
                src.buffer,
                staging.buffer,
                @intCast(region_count),
                vk_regions.ptr,
            );
        }
    }
}

// Synchronous version for host-visible buffers or UMA
// Ported from vendor ggml_vk_buffer_read (line 6198)
pub fn bufferRead(
    src: *buffer.VkBuffer,
    offset: u64,
    dst: []u8,
    uma: bool,
) !void {
    // On UMA devices, host-visible memory can be read directly
    // On discrete GPUs with rebar, use staging for better performance
    if (src.isHostVisible() and uma) {
        const src_ptr = src.ptr orelse return error.NoMappedMemory;
        const src_slice = src_ptr + @as(usize, @intCast(offset));
        @memcpy(dst, src_slice[0..dst.len]);
    } else {
        // Requires staging for device-local memory (or non-UMA reads).
        return error.StagingRequired;
    }
}

// =============================================================================
// Staging Buffer Management
// =============================================================================

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: ggml_vk_ensure_sync_staging_buffer (line 5918)
// Ensures staging buffer is allocated with sufficient size.
//
// The staging buffer is grown as needed, preferring cached host memory.
pub const StagingBufferManager = struct {
    staging: ?*buffer.VkBuffer = null,
    allocator: std.mem.Allocator,
    device: ?*device_mod.VkDevice = null,
    caps: memory.DeviceMemoryCapabilities = .{},
    mem_props: memory.PhysicalDeviceMemoryProperties = std.mem.zeroes(memory.PhysicalDeviceMemoryProperties),

    pub fn init(allocator: std.mem.Allocator) StagingBufferManager {
        return StagingBufferManager{
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *StagingBufferManager) void {
        if (self.staging) |s| {
            buffer.destroyBuffer(self.allocator, s);
            self.staging = null;
        }
    }

    // Ported from vendor ggml_vk_ensure_sync_staging_buffer (line 5918)
    // Ensures staging buffer exists with at least `size` bytes.
    // Prefers HostVisible + HostCoherent + HostCached memory.
    pub fn ensureSize(self: *StagingBufferManager, size: u64) !void {
        const dev = self.device orelse return error.NoDevice;

        if (self.staging) |s| {
            if (s.size >= size) {
                return; // Already large enough
            }
            // Need to grow - prefer exponential growth to reduce churn.
            // Keep behavior compatible (single buffer), but allocate larger than
            // requested when growing.
            const doubled = s.size * 2;
            const desired = @max(size, doubled);
            // Align to a page-ish boundary to reduce fragmentation.
            const alloc_size = std.mem.alignForward(u64, desired, 4096);

            buffer.destroyBuffer(self.allocator, s);
            self.staging = null;

            self.staging = buffer.createStagingBuffer(self.allocator, dev, alloc_size) catch return error.StagingAllocationFailed;
            return;
        }

        // First allocation: align size similarly.
        const alloc_size = std.mem.alignForward(u64, size, 4096);

        self.staging = buffer.createStagingBuffer(self.allocator, dev, alloc_size) catch return error.StagingAllocationFailed;
    }

    pub fn getBuffer(self: *StagingBufferManager) ?*buffer.VkBuffer {
        return self.staging;
    }
};

// =============================================================================
// Deferred Memory Operations
// =============================================================================

// Ported from vendor deferred_memcpy (line 5902)
// Execute all pending deferred memcpy operations
pub fn executeDeferredMemcpys(memcpys: *std.ArrayList(context.VkStagingMemcpy)) void {
    for (memcpys.items) |cpy| {
        cpy.execute();
    }
    memcpys.clearRetainingCapacity();
}

// Ported from vendor deferred_memset (line 5910)
// Execute all pending deferred memset operations
pub fn executeDeferredMemsets(memsets: *std.ArrayList(context.VkStagingMemset)) void {
    for (memsets.items) |mset| {
        mset.execute();
    }
    memsets.clearRetainingCapacity();
}

// Execute all deferred operations after command buffer completion
pub fn executeAllDeferred(ctx: *TransferContext) void {
    executeDeferredMemcpys(&ctx.in_memcpys);
    executeDeferredMemcpys(&ctx.out_memcpys);
    executeDeferredMemsets(&ctx.memsets);
}

// =============================================================================
// Tests
// =============================================================================

test "transfer: pipeline stage presets" {
    const compute = PipelineStagePresets.ComputeAndTransfer;
    try std.testing.expect(compute.compute_shader_bit);
    try std.testing.expect(compute.transfer_bit);
    try std.testing.expect(!compute.vertex_shader_bit);

    const transfer = PipelineStagePresets.TransferOnly;
    try std.testing.expect(transfer.transfer_bit);
    try std.testing.expect(!transfer.compute_shader_bit);
}

test "transfer: access flag presets" {
    const shader = AccessFlagsPresets.ShaderAndTransfer;
    try std.testing.expect(shader.shader_read_bit);
    try std.testing.expect(shader.shader_write_bit);
    try std.testing.expect(shader.transfer_read_bit);
    try std.testing.expect(shader.transfer_write_bit);

    const transfer = AccessFlagsPresets.TransferReadWrite;
    try std.testing.expect(transfer.transfer_read_bit);
    try std.testing.expect(transfer.transfer_write_bit);
    try std.testing.expect(!transfer.shader_read_bit);
}

test "transfer: context reset clears pending queues" {
    const allocator = std.testing.allocator;

    var ctx = TransferContext.init(allocator);
    defer ctx.deinit();

    try ctx.pending_copies.append(allocator, .{
        .src_offset = 0,
        .dst_offset = 100,
        .size = 256,
    });

    try std.testing.expectEqual(@as(usize, 1), ctx.pending_copies.items.len);
    try std.testing.expectEqual(@as(u64, 256), ctx.pending_copies.items[0].size);

    var src_bytes = [_]u8{ 1, 2, 3, 4 };
    var dst_bytes = [_]u8{ 0, 0, 0, 0 };
    var memset_bytes = [_]u8{ 0, 0, 0, 0 };
    try ctx.in_memcpys.append(allocator, context.VkStagingMemcpy.init(dst_bytes[0..].ptr, src_bytes[0..].ptr, src_bytes.len));
    try ctx.memsets.append(allocator, context.VkStagingMemset.init(memset_bytes[0..].ptr, 0xAB, memset_bytes.len));

    ctx.reset();
    try std.testing.expectEqual(@as(usize, 0), ctx.pending_copies.items.len);
    try std.testing.expectEqual(@as(usize, 0), ctx.in_memcpys.items.len);
    try std.testing.expectEqual(@as(usize, 0), ctx.memsets.items.len);
}

test "transfer: syncBuffers rejects missing device wrapper" {
    var ctx = TransferContext.init(std.testing.allocator);
    defer ctx.deinit();

    try std.testing.expectError(error.NoDeviceWrapper, syncBuffers(&ctx));
}

test "transfer: direct read and write helpers gate on memory visibility" {
    var buf = buffer.VkBuffer{
        .size = 256,
        .memory_property_flags = memory.MemoryPropertyPresets.HostVisibleCoherent.toInt(),
    };

    // Allocate actual memory for test
    var backing: [256]u8 = undefined;
    buf.ptr = &backing;

    const src_data = "Hello, World!";
    try bufferWrite(&buf, 0, src_data);

    try std.testing.expectEqualStrings(src_data, backing[0..src_data.len]);

    var read_back: [13]u8 = undefined;
    try bufferRead(&buf, 0, read_back[0..], true);
    try std.testing.expectEqualStrings(src_data, read_back[0..]);
    try std.testing.expectError(error.StagingRequired, bufferRead(&buf, 0, read_back[0..], false));

    var device_local = buffer.VkBuffer{
        .size = 64,
        .memory_property_flags = memory.MemoryPropertyPresets.DeviceLocal.toInt(),
    };
    try std.testing.expectError(error.StagingRequired, bufferWrite(&device_local, 0, src_data));
}

test "transfer: direct strided write packs rows contiguously" {
    var buf = buffer.VkBuffer{
        .size = 64,
        .memory_property_flags = memory.MemoryPropertyPresets.HostVisibleCoherent.toInt(),
    };

    var backing: [64]u8 = [_]u8{0} ** 64;
    buf.ptr = backing[0..].ptr;

    const src = [_]u8{ 1, 2, 3, 99, 4, 5, 6, 99 };
    try bufferWrite2D(&buf, 2, src[0..].ptr, 4, 3, 2);

    try std.testing.expectEqualSlices(u8, &[_]u8{ 1, 2, 3, 4, 5, 6 }, backing[2..8]);
}

test "transfer: deferred ops execute and clear arrays" {
    const allocator = std.testing.allocator;

    var ctx = TransferContext.init(allocator);
    defer ctx.deinit();

    var upload_src = [_]u8{ 1, 2, 3, 4 };
    var upload_dst = [_]u8{ 0, 0, 0, 0 };
    var download_src = [_]u8{ 5, 6, 7, 8 };
    var download_dst = [_]u8{ 0, 0, 0, 0 };
    var memset_dst = [_]u8{ 0, 0, 0, 0 };

    try ctx.in_memcpys.append(allocator, context.VkStagingMemcpy.init(upload_dst[0..].ptr, upload_src[0..].ptr, upload_src.len));
    try ctx.out_memcpys.append(allocator, context.VkStagingMemcpy.init(download_dst[0..].ptr, download_src[0..].ptr, download_src.len));
    try ctx.memsets.append(allocator, context.VkStagingMemset.init(memset_dst[0..].ptr, 0xAB, memset_dst.len));

    executeAllDeferred(&ctx);

    try std.testing.expectEqualSlices(u8, &upload_src, &upload_dst);
    try std.testing.expectEqualSlices(u8, &download_src, &download_dst);
    try std.testing.expectEqualSlices(u8, &[_]u8{ 0xAB, 0xAB, 0xAB, 0xAB }, &memset_dst);
    try std.testing.expectEqual(@as(usize, 0), ctx.in_memcpys.items.len);
    try std.testing.expectEqual(@as(usize, 0), ctx.out_memcpys.items.len);
    try std.testing.expectEqual(@as(usize, 0), ctx.memsets.items.len);
}

test "transfer: staging manager starts empty and rejects missing device" {
    const allocator = std.testing.allocator;

    var manager = StagingBufferManager.init(allocator);
    defer manager.deinit();

    try std.testing.expect(manager.getBuffer() == null);
    try std.testing.expectError(error.NoDevice, manager.ensureSize(1024));
    try std.testing.expect(manager.getBuffer() == null);
}
