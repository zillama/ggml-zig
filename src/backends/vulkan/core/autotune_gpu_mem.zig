// Opt-in GPU-side memory bandwidth microbenchmarks using Vulkan timestamp queries.
//
// This is best-effort and must never fail initialization.
// It is intended to inform other autotune heuristics (e.g. staging thresholds).

const std = @import("std");
const env = @import("../env.zig");
const vk_mod = @import("vk.zig");
const vk = vk_mod.vk;
const device_mod = @import("../device/device.zig");
const queue_mod = @import("../device/queue.zig");
const buffer = @import("../memory/buffer.zig");
const memory = @import("../memory/memory.zig");
const ts = @import("timestamp.zig");

pub const GpuMemTune = struct {
    /// Approx GPU device-to-device copy bandwidth (bytes/sec).
    device_copy_bw_Bps: f64 = 0,

    /// Approx host-visible staging -> device-local upload bandwidth (bytes/sec).
    upload_bw_Bps: f64 = 0,

    /// Approx device-local -> host-visible staging readback bandwidth (bytes/sec).
    readback_bw_Bps: f64 = 0,
};

pub fn autotune(dev: *device_mod.VkDevice, allocator: std.mem.Allocator) error{DeviceLost}!?GpuMemTune {
    const vkd = dev.vkd orelse return null;

    // Requires timestamp queries support.
    if (dev.properties.limits.timestamp_compute_and_graphics == .false) return null;
    if (!queueFamilyHasTimestamps(dev, allocator, dev.transfer_queue.queue_family_index)) return null;

    // Keep this fast.
    const cfg = env.config();
    const iters_env: u64 = cfg.autotune_iters orelse 8;
    const iters: u32 = @intCast(@min(@as(u64, 32), @max(@as(u64, 1), iters_env)));

    // Sizes: large enough to amortize overhead, small enough to avoid allocation pain.
    const size_bytes: u64 = 32 * 1024 * 1024;

    // Allocate buffers.
    const src_dev = buffer.createBufferCheck(
        allocator,
        dev,
        size_bytes,
        memory.MemoryPropertyPresets.DeviceLocal,
        null,
    ) catch |err| {
        if (err == error.DeviceLost) return error.DeviceLost;
        std.log.debug("vk autotune_gpu_mem: src_dev alloc failed (bytes={d}): {s}", .{ size_bytes, @errorName(err) });
        return null;
    };
    defer buffer.destroyBuffer(allocator, src_dev);

    const dst_dev = buffer.createBufferCheck(
        allocator,
        dev,
        size_bytes,
        memory.MemoryPropertyPresets.DeviceLocal,
        null,
    ) catch |err| {
        if (err == error.DeviceLost) return error.DeviceLost;
        std.log.debug("vk autotune_gpu_mem: dst_dev alloc failed (bytes={d}): {s}", .{ size_bytes, @errorName(err) });
        return null;
    };
    defer buffer.destroyBuffer(allocator, dst_dev);

    const staging = buffer.createStagingBuffer(allocator, dev, size_bytes) catch |err| {
        if (err == error.DeviceLost) return error.DeviceLost;
        std.log.debug("vk autotune_gpu_mem: staging alloc failed (bytes={d}): {s}", .{ size_bytes, @errorName(err) });
        return null;
    };
    defer buffer.destroyBuffer(allocator, staging);

    // Touch staging memory so CPU page faults don't leak into GPU timings.
    if (staging.ptr) |p| {
        @memset(p[0..@intCast(size_bytes)], 0);
        std.mem.doNotOptimizeAway(p[0]);
    }

    const device_copy_ns = timeCopyNs(dev, vkd, dst_dev, src_dev, size_bytes, iters) catch |err| {
        if (err == error.DeviceLost) return error.DeviceLost;
        std.log.debug("vk autotune_gpu_mem: device_copy timing failed: {s}", .{@errorName(err)});
        return null;
    };
    const upload_ns = timeCopyNs(dev, vkd, dst_dev, staging, size_bytes, iters) catch |err| {
        if (err == error.DeviceLost) return error.DeviceLost;
        std.log.debug("vk autotune_gpu_mem: upload timing failed: {s}", .{@errorName(err)});
        return null;
    };
    const readback_ns = timeCopyNs(dev, vkd, staging, src_dev, size_bytes, iters) catch |err| {
        if (err == error.DeviceLost) return error.DeviceLost;
        std.log.debug("vk autotune_gpu_mem: readback timing failed: {s}", .{@errorName(err)});
        return null;
    };

    const device_bw = nsToBps(size_bytes, device_copy_ns);
    const upload_bw = nsToBps(size_bytes, upload_ns);
    const readback_bw = nsToBps(size_bytes, readback_ns);

    if (device_bw <= 0 or upload_bw <= 0 or readback_bw <= 0) return null;

    return .{
        .device_copy_bw_Bps = device_bw,
        .upload_bw_Bps = upload_bw,
        .readback_bw_Bps = readback_bw,
    };
}

fn nsToBps(size_bytes: u64, ns: u64) f64 {
    if (size_bytes == 0 or ns == 0) return 0;
    const sec: f64 = @as(f64, @floatFromInt(ns)) / 1e9;
    if (sec <= 0) return 0;
    return @as(f64, @floatFromInt(size_bytes)) / sec;
}

fn queueFamilyHasTimestamps(dev: *device_mod.VkDevice, allocator: std.mem.Allocator, family_index: u32) bool {
    const vki = dev.vki orelse return false;

    var queue_family_count: u32 = 0;
    vki.getPhysicalDeviceQueueFamilyProperties(dev.physical_device, &queue_family_count, null);
    if (queue_family_count == 0) return false;

    const props = allocator.alloc(vk.QueueFamilyProperties, queue_family_count) catch return false;
    defer allocator.free(props);
    vki.getPhysicalDeviceQueueFamilyProperties(dev.physical_device, &queue_family_count, props.ptr);

    if (family_index >= props.len) return false;
    return props[family_index].timestamp_valid_bits != 0;
}

fn createCommandPool(dev: *device_mod.VkDevice, vkd: vk.DeviceWrapper) !vk.CommandPool {
    const info = vk.CommandPoolCreateInfo{
        .flags = .{ .reset_command_buffer = true },
        .queue_family_index = dev.transfer_queue.queue_family_index,
    };
    return vkd.createCommandPool(dev.device, &info, null);
}

fn allocatePrimaryCommandBuffer(dev: *device_mod.VkDevice, vkd: vk.DeviceWrapper, pool: vk.CommandPool) !vk.CommandBuffer {
    const alloc_info = vk.CommandBufferAllocateInfo{
        .command_pool = pool,
        .level = .primary,
        .command_buffer_count = 1,
    };
    var out: [1]vk.CommandBuffer = undefined;
    try vkd.allocateCommandBuffers(dev.device, &alloc_info, &out);
    return out[0];
}

fn beginCmd(vkd: vk.DeviceWrapper, cmd: vk.CommandBuffer) !void {
    const begin_info = vk.CommandBufferBeginInfo{
        .flags = .{ .one_time_submit = true },
        .p_inheritance_info = null,
    };
    try vkd.beginCommandBuffer(cmd, &begin_info);
}

fn endCmd(vkd: vk.DeviceWrapper, cmd: vk.CommandBuffer) !void {
    try vkd.endCommandBuffer(cmd);
}

fn submitAndWait(dev: *device_mod.VkDevice, vkd: vk.DeviceWrapper, cmd: vk.CommandBuffer) !void {
    const submit = vk.SubmitInfo{
        .wait_semaphore_count = 0,
        .p_wait_semaphores = null,
        .p_wait_dst_stage_mask = null,
        .command_buffer_count = 1,
        .p_command_buffers = @ptrCast(&cmd),
        .signal_semaphore_count = 0,
        .p_signal_semaphores = null,
    };

    const fence_info = vk.FenceCreateInfo{ .flags = .{} };
    const fence = try vkd.createFence(dev.device, &fence_info, null);
    defer vkd.destroyFence(dev.device, fence, null);

    const q = dev.transfer_queue.queue;
    if (q == .null_handle) return error.NoQueue;

    try queue_mod.submitSerializedWithMutex(&dev.queue_api_mutex, vkd, q, &.{submit}, fence);
    _ = try vkd.waitForFences(dev.device, &.{fence}, @as(vk.Bool32, @fromBackingInt(@intCast(1))), std.math.maxInt(u64));
}

fn timeCopyNs(
    dev: *device_mod.VkDevice,
    vkd: vk.DeviceWrapper,
    dst: *buffer.VkBuffer,
    src: *buffer.VkBuffer,
    size_bytes: u64,
    iterations: u32,
) !u64 {
    if (iterations == 0) return 0;

    const cmd_pool = try createCommandPool(dev, vkd);
    defer vkd.destroyCommandPool(dev.device, cmd_pool, null);

    const cmd = try allocatePrimaryCommandBuffer(dev, vkd, cmd_pool);

    var tq = try ts.TimestampQuery.init(vkd, dev.device, 2);
    defer tq.deinit(vkd, dev.device);

    try beginCmd(vkd, cmd);

    tq.cmdResetAll(vkd, cmd);
    tq.cmdWrite(vkd, cmd, .{ .all_commands = true }, 0);

    var i: u32 = 0;
    while (i < iterations) : (i += 1) {
        const region = vk.BufferCopy{ .src_offset = 0, .dst_offset = 0, .size = size_bytes };
        vkd.cmdCopyBuffer(cmd, src.buffer, dst.buffer, &.{region});
    }

    tq.cmdWrite(vkd, cmd, .{ .all_commands = true }, 1);

    try endCmd(vkd, cmd);
    try submitAndWait(dev, vkd, cmd);

    const pair = try tq.readU64Pair(vkd, dev.device, 0);
    const total_ns = ts.TimestampQuery.deltaNs(dev.properties.limits.timestamp_period, pair.start, pair.end);
    return total_ns / @as(u64, iterations);
}

// ============================================================================
// Tests
// ============================================================================

test "nsToBps basic" {
    // 1 GB in 1 second = 1 GB/s
    const bw_1gb = nsToBps(1_000_000_000, 1_000_000_000);
    try std.testing.expectApproxEqRel(@as(f64, 1_000_000_000), bw_1gb, 0.001);

    // 32 MB in 10 ms = 32MB * 100 = 3200 MB/s = 3.2 GB/s
    // But in bytes: 32*1024*1024 bytes / 0.01 sec = 3355443200 bytes/sec
    const bw_32mb = nsToBps(32 * 1024 * 1024, 10_000_000);
    const expected_32mb: f64 = @as(f64, 32 * 1024 * 1024) / 0.01;
    try std.testing.expectApproxEqRel(expected_32mb, bw_32mb, 0.001);

    // Edge cases
    try std.testing.expectEqual(@as(f64, 0), nsToBps(0, 1000));
    try std.testing.expectEqual(@as(f64, 0), nsToBps(1000, 0));
    try std.testing.expectEqual(@as(f64, 0), nsToBps(0, 0));
}

test "GpuMemTune struct init" {
    const tune = GpuMemTune{};
    try std.testing.expectEqual(@as(f64, 0), tune.device_copy_bw_Bps);
    try std.testing.expectEqual(@as(f64, 0), tune.upload_bw_Bps);
    try std.testing.expectEqual(@as(f64, 0), tune.readback_bw_Bps);
}
