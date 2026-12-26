const std = @import("std");

const vk_mod = @import("vk.zig");
const vk = vk_mod.vk;

const env = @import("../env.zig");
const device_mod = @import("../device/device.zig");
const queue_mod = @import("../device/queue.zig");
const buffer = @import("../memory/buffer.zig");
const memory = @import("../memory/memory.zig");
const ts = @import("timestamp.zig");

const pipeline = @import("../pipeline/pipeline.zig");
const push_constants = @import("../pipeline/push_constants.zig");
const utils = @import("../utils.zig");

// Ref: vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `struct vk_device_struct` (matmul pipeline members)
// This module is Zig-only glue for ranking visible Vulkan devices using the existing mul_mat pipelines.
pub const BenchResult = struct {
    /// Higher is better.
    score: u64,
    /// Average nanoseconds per dispatch iteration.
    avg_ns: u64,
};

fn queueFamilyHasTimestamps(dev: *device_mod.VkDevice, allocator: std.mem.Allocator, family_index: u32) bool {
    const vki = dev.vki orelse return false;
    const props = vki.getPhysicalDeviceQueueFamilyPropertiesAlloc(dev.physical_device, allocator) catch return false;
    defer allocator.free(props);

    if (family_index >= props.len) return false;
    return props[family_index].timestamp_valid_bits != 0;
}

fn createCommandPool(dev: *device_mod.VkDevice, vkd: vk.DeviceWrapper) !vk.CommandPool {
    const info = vk.CommandPoolCreateInfo{
        .flags = .{ .reset_command_buffer = true },
        .queue_family_index = dev.compute_queue.queue_family_index,
    };
    return vkd.createCommandPool(dev.device, &info, null);
}

fn allocatePrimaryCommandBuffer(vkd: vk.DeviceWrapper, device: vk.Device, pool: vk.CommandPool) !vk.CommandBuffer {
    var cmd: vk.CommandBuffer = .null_handle;
    const info = vk.CommandBufferAllocateInfo{
        .command_pool = pool,
        .level = .primary,
        .command_buffer_count = 1,
    };

    _ = try vkd.allocateCommandBuffers(device, &info, @ptrCast(&cmd));
    return cmd;
}

fn beginCmd(vkd: vk.DeviceWrapper, cmd: vk.CommandBuffer) !void {
    const info = vk.CommandBufferBeginInfo{
        .flags = .{ .one_time_submit = true },
        .p_inheritance_info = null,
    };
    try vkd.beginCommandBuffer(cmd, &info);
}

fn endCmd(vkd: vk.DeviceWrapper, cmd: vk.CommandBuffer) !void {
    try vkd.endCommandBuffer(cmd);
}

fn submitAndWait(dev: *device_mod.VkDevice, vkd: vk.DeviceWrapper, cmd: vk.CommandBuffer) !void {
    const queue = dev.compute_queue.queue;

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

    try queue_mod.submitSerializedWithMutex(&dev.queue_api_mutex, vkd, queue, &.{submit}, fence);
    _ = try vkd.waitForFences(dev.device, &.{fence}, vk.Bool32.true, std.math.maxInt(u64));
}

fn createDescriptorPool(dev: *device_mod.VkDevice, vkd: vk.DeviceWrapper) !vk.DescriptorPool {
    const pool_size = vk.DescriptorPoolSize{ .type = .storage_buffer, .descriptor_count = 3 };
    const info = vk.DescriptorPoolCreateInfo{
        .flags = .{ .free_descriptor_set = true },
        .max_sets = 1,
        .pool_size_count = 1,
        .p_pool_sizes = @ptrCast(&pool_size),
    };
    return vkd.createDescriptorPool(dev.device, &info, null);
}

fn allocateOneDescriptorSet(dev: *device_mod.VkDevice, vkd: vk.DeviceWrapper, pool: vk.DescriptorPool) !vk.DescriptorSet {
    const dsl = dev.dsl;
    if (dsl == .null_handle) return error.NoDescriptorSetLayout;

    var set: vk.DescriptorSet = .null_handle;
    const info = vk.DescriptorSetAllocateInfo{
        .descriptor_pool = pool,
        .descriptor_set_count = 1,
        .p_set_layouts = @ptrCast(&dsl),
    };
    _ = try vkd.allocateDescriptorSets(dev.device, &info, @ptrCast(&set));
    return set;
}

fn updateDescriptorSet3(
    dev: *device_mod.VkDevice,
    vkd: vk.DeviceWrapper,
    set: vk.DescriptorSet,
    buf0: *buffer.VkBuffer,
    buf1: *buffer.VkBuffer,
    buf2: *buffer.VkBuffer,
) void {
    var infos: [3]vk.DescriptorBufferInfo = .{
        .{ .buffer = buf0.buffer, .offset = 0, .range = buf0.size },
        .{ .buffer = buf1.buffer, .offset = 0, .range = buf1.size },
        .{ .buffer = buf2.buffer, .offset = 0, .range = buf2.size },
    };

    var writes: [3]vk.WriteDescriptorSet = undefined;
    for (0..3) |i| {
        writes[i] = .{
            .dst_set = set,
            .dst_binding = @intCast(i),
            .dst_array_element = 0,
            .descriptor_count = 1,
            .descriptor_type = .storage_buffer,
            .p_image_info = undefined,
            .p_buffer_info = @ptrCast(&infos[i]),
            .p_texel_buffer_view = undefined,
        };
    }

    vkd.updateDescriptorSets(dev.device, &writes, null);
}

fn pickAnyCompiledMatmulPipeline(dev: *device_mod.VkDevice) ?*pipeline.VkPipeline {
    if (!dev.pipeline_registry_initialized) return null;

    const mp = &dev.pipeline_registry.matmul_pipelines.f32;
    const candidates = [_]?*pipeline.VkPipeline{ mp.l, mp.m, mp.s, mp.a_l, mp.a_m, mp.a_s };
    for (candidates) |p| {
        if (p) |pip| {
            if (pip.pipeline != .null_handle and pip.layout != .null_handle and pip.compiled.load(.acquire)) {
                return pip;
            }
        }
    }

    return null;
}

fn recordMatmulDispatch(
    vkd: vk.DeviceWrapper,
    cmd: vk.CommandBuffer,
    pip: *const pipeline.VkPipeline,
    set: vk.DescriptorSet,
    infos: *const [3]vk.DescriptorBufferInfo,
    pc: *const push_constants.MatMatPushConstants,
    elements: [3]u32,
) void {
    const wg0 = utils.ceil_div(elements[0], pip.wg_denoms[0]);
    const wg1 = utils.ceil_div(elements[1], pip.wg_denoms[1]);
    const wg2 = utils.ceil_div(elements[2], pip.wg_denoms[2]);

    vkd.cmdBindPipeline(cmd, .compute, pip.pipeline);

    if (pip.push_descriptor) {
        var dummy_image_info: vk.DescriptorImageInfo = std.mem.zeroes(vk.DescriptorImageInfo);
        var dummy_texel_view: vk.BufferView = .null_handle;
        const write = vk.WriteDescriptorSet{
            .dst_set = .null_handle,
            .dst_binding = 0,
            .dst_array_element = 0,
            .descriptor_count = 3,
            .descriptor_type = .storage_buffer,
            .p_image_info = @ptrCast(&dummy_image_info),
            .p_buffer_info = infos,
            .p_texel_buffer_view = @ptrCast(&dummy_texel_view),
        };
        vkd.cmdPushDescriptorSetKHR(cmd, .compute, pip.layout, 0, &.{write});
    } else {
        const sets = [_]vk.DescriptorSet{set};
        vkd.cmdBindDescriptorSets(cmd, .compute, pip.layout, 0, &sets, null);
    }

    vkd.cmdPushConstants(cmd, pip.layout, .{ .compute = true }, 0, @sizeOf(push_constants.MatMatPushConstants), @ptrCast(pc));

    vkd.cmdDispatch(cmd, @intCast(wg0), @intCast(wg1), @intCast(wg2));
}

fn scoreFromMatmulNs(avg_ns: u64, m: u32, n: u32, k: u32) u64 {
    if (avg_ns == 0) return 0;
    const ops: u128 = @as(u128, 2) * @as(u128, m) * @as(u128, n) * @as(u128, k);
    const score: u128 = (ops * 1_000_000_000) / @as(u128, avg_ns);
    return if (score > std.math.maxInt(u64)) std.math.maxInt(u64) else @intCast(score);
}

/// Benchmark a small matmul compute dispatch on a given device.
///
/// Ref: vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: mul_mat pipeline setup / dispatch patterns.
///
/// Returns null if the device doesn't support timestamp queries or lacks the required pipelines.
pub fn benchDeviceMatmul(dev: *device_mod.VkDevice, allocator: std.mem.Allocator) error{DeviceLost}!?BenchResult {
    const vkd = dev.vkd orelse return null;

    if (dev.properties.limits.timestamp_compute_and_graphics == .false) return null;
    if (!queueFamilyHasTimestamps(dev, allocator, dev.compute_queue.queue_family_index)) return null;

    const pip = pickAnyCompiledMatmulPipeline(dev) orelse return null;

    // Keep this quick.
    const iters_env: u64 = env.config().autotune_iters orelse 8;
    const iters: u32 = @intCast(@min(@as(u64, 16), @max(@as(u64, 1), iters_env)));

    // Representative-ish but small.
    const m: u32 = 256;
    const n: u32 = 256;
    const k: u32 = 256;

    const bytes_a: u64 = @as(u64, m) * @as(u64, k) * 4;
    const bytes_b: u64 = @as(u64, n) * @as(u64, k) * 4;
    const bytes_d: u64 = @as(u64, m) * @as(u64, n) * 4;

    const a_dev = buffer.createBufferCheck(allocator, dev, bytes_a, memory.MemoryPropertyPresets.DeviceLocal, null) catch |err| {
        if (err == error.DeviceLost) return error.DeviceLost;
        return null;
    };
    defer buffer.destroyBuffer(allocator, a_dev);
    const b_dev = buffer.createBufferCheck(allocator, dev, bytes_b, memory.MemoryPropertyPresets.DeviceLocal, null) catch |err| {
        if (err == error.DeviceLost) return error.DeviceLost;
        return null;
    };
    defer buffer.destroyBuffer(allocator, b_dev);
    const d_dev = buffer.createBufferCheck(allocator, dev, bytes_d, memory.MemoryPropertyPresets.DeviceLocal, null) catch |err| {
        if (err == error.DeviceLost) return error.DeviceLost;
        return null;
    };
    defer buffer.destroyBuffer(allocator, d_dev);

    const a_stage = buffer.createBufferCheck(allocator, dev, bytes_a, memory.MemoryPropertyPresets.HostVisibleCoherent, null) catch |err| {
        if (err == error.DeviceLost) return error.DeviceLost;
        return null;
    };
    defer buffer.destroyBuffer(allocator, a_stage);
    const b_stage = buffer.createBufferCheck(allocator, dev, bytes_b, memory.MemoryPropertyPresets.HostVisibleCoherent, null) catch |err| {
        if (err == error.DeviceLost) return error.DeviceLost;
        return null;
    };
    defer buffer.destroyBuffer(allocator, b_stage);

    if (a_stage.getMappedSlice()) |s| @memset(s, 0);
    if (b_stage.getMappedSlice()) |s| @memset(s, 0);

    const desc_pool = createDescriptorPool(dev, vkd) catch |err| {
        if (err == error.DeviceLost) return error.DeviceLost;
        return null;
    };
    defer vkd.destroyDescriptorPool(dev.device, desc_pool, null);
    const set = allocateOneDescriptorSet(dev, vkd, desc_pool) catch |err| {
        if (err == error.DeviceLost) return error.DeviceLost;
        return null;
    };

    const pc = push_constants.MatMatPushConstants{
        .M = m,
        .N = n,
        .K = k,
        .stride_a = k,
        .stride_b = k,
        .stride_d = n,
        .batch_stride_a = 0,
        .batch_stride_b = 0,
        .batch_stride_d = 0,
        .k_split = 1,
        .ne02 = 1,
        .ne12 = 1,
        .broadcast2 = 1,
        .broadcast3 = 1,
        .padded_N = n,
    };

    const elements = [3]u32{ m, n, 1 };

    const cmd_pool = createCommandPool(dev, vkd) catch |err| {
        if (err == error.DeviceLost) return error.DeviceLost;
        return null;
    };
    defer vkd.destroyCommandPool(dev.device, cmd_pool, null);

    const cmd = allocatePrimaryCommandBuffer(vkd, dev.device, cmd_pool) catch |err| {
        if (err == error.DeviceLost) return error.DeviceLost;
        return null;
    };

    var tq = ts.TimestampQuery.init(vkd, dev.device, 2) catch |err| {
        if (err == error.DeviceLost) return error.DeviceLost;
        return null;
    };
    defer tq.deinit(vkd, dev.device);

    beginCmd(vkd, cmd) catch |err| {
        if (err == error.DeviceLost) return error.DeviceLost;
        return null;
    };

    // Upload A/B once.
    const copy_a = vk.BufferCopy{ .src_offset = 0, .dst_offset = 0, .size = bytes_a };
    vkd.cmdCopyBuffer(cmd, a_stage.buffer, a_dev.buffer, &.{copy_a});
    const copy_b = vk.BufferCopy{ .src_offset = 0, .dst_offset = 0, .size = bytes_b };
    vkd.cmdCopyBuffer(cmd, b_stage.buffer, b_dev.buffer, &.{copy_b});

    const barrier = vk.MemoryBarrier{
        .src_access_mask = .{ .transfer_write = true },
        .dst_access_mask = .{ .shader_read = true, .shader_write = true },
    };
    vkd.cmdPipelineBarrier(
        cmd,
        .{ .transfer = true },
        .{ .compute_shader = true },
        .{},
        &.{barrier},
        null,
        null,
    );

    const desc_infos = [3]vk.DescriptorBufferInfo{
        .{ .buffer = a_dev.buffer, .offset = 0, .range = a_dev.size },
        .{ .buffer = b_dev.buffer, .offset = 0, .range = b_dev.size },
        .{ .buffer = d_dev.buffer, .offset = 0, .range = d_dev.size },
    };
    if (!pip.push_descriptor) {
        updateDescriptorSet3(dev, vkd, set, a_dev, b_dev, d_dev);
    }

    tq.cmdResetAll(vkd, cmd);
    tq.cmdWrite(vkd, cmd, .{ .compute_shader = true }, 0);

    var i: u32 = 0;
    while (i < iters) : (i += 1) {
        recordMatmulDispatch(vkd, cmd, pip, set, &desc_infos, &pc, elements);
    }

    tq.cmdWrite(vkd, cmd, .{ .compute_shader = true }, 1);

    endCmd(vkd, cmd) catch |err| {
        if (err == error.DeviceLost) return error.DeviceLost;
        return null;
    };
    submitAndWait(dev, vkd, cmd) catch |err| {
        if (err == error.DeviceLost) return error.DeviceLost;
        return null;
    };

    const pair = tq.readU64Pair(vkd, dev.device, 0) catch |err| {
        if (err == error.DeviceLost) return error.DeviceLost;
        return null;
    };
    const total_ns = ts.TimestampQuery.deltaNs(dev.properties.limits.timestamp_period, pair.start, pair.end);
    const avg_ns = total_ns / @as(u64, iters);

    return .{ .score = scoreFromMatmulNs(avg_ns, m, n, k), .avg_ns = avg_ns };
}
