// Mul-mat (GEMM) autotuning utilities
//
// Goal: improve the L/M/S variant selection thresholds per device by measuring
// actual GPU time using timestamp queries.
//
// This is intentionally best-effort and gated by env vars.
//
// Ported intent from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp
// (pipeline L/M/S selection + performance-driven tuning).

const std = @import("std");
const ggml = @import("../../../ggml.zig");

const vk_mod = @import("../core/vk.zig");
const vk = vk_mod.vk;

const env = @import("../env.zig");
const ts = @import("../core/timestamp.zig");

const device_mod = @import("../device/device.zig");
const queue_mod = @import("../device/queue.zig");
const buffer_context = @import("../memory/buffer_context.zig");
const buffer = @import("../memory/buffer.zig");
const push_constants = @import("push_constants.zig");
const shader = @import("shader.zig");

pub const AutotuneError = error{
    Skip,
    NoDeviceWrapper,
    NoInstanceWrapper,
    NoBuffers,
    NoPipelines,
    TimestampUnsupported,
    QueueFamilyUnsupported,
    DescriptorAllocFailed,
    CommandPoolFailed,
    CommandBufferFailed,
    SubmitFailed,
};

const VariantTimes = struct {
    l_ns: ?u64 = null,
    m_ns: ?u64 = null,
    s_ns: ?u64 = null,

    fn bestVariant(self: *const VariantTimes) ?shader.PipelineVariant {
        var best: ?shader.PipelineVariant = null;
        var best_ns: u64 = std.math.maxInt(u64);

        if (self.l_ns) |t| if (t < best_ns) {
            best_ns = t;
            best = .large;
        };
        if (self.m_ns) |t| if (t < best_ns) {
            best_ns = t;
            best = .medium;
        };
        if (self.s_ns) |t| if (t < best_ns) {
            best_ns = t;
            best = .small;
        };

        return best;
    }

    fn add(self: VariantTimes, other: VariantTimes) VariantTimes {
        return .{
            .l_ns = if (self.l_ns != null or other.l_ns != null) (self.l_ns orelse 0) + (other.l_ns orelse 0) else null,
            .m_ns = if (self.m_ns != null or other.m_ns != null) (self.m_ns orelse 0) + (other.m_ns orelse 0) else null,
            .s_ns = if (self.s_ns != null or other.s_ns != null) (self.s_ns orelse 0) + (other.s_ns orelse 0) else null,
        };
    }
};

fn benchmarkOrFallback(result: anyerror!VariantTimes) error{DeviceLost}!VariantTimes {
    return result catch |err| {
        if (err == error.DeviceLost) return error.DeviceLost;
        return .{};
    };
}

fn typeSizeBytes(type_: ggml.ggml_type) u32 {
    return switch (type_) {
        .F32 => 4,
        .F16 => 2,
        else => 0,
    };
}

fn strideInElements(stride_bytes: usize, elem_size_bytes: u32) u32 {
    if (elem_size_bytes == 0) return 0;
    return @intCast(stride_bytes / @as(usize, elem_size_bytes));
}

fn createTensor(
    allocator: std.mem.Allocator,
    type_: ggml.ggml_type,
    dims: [4]i64,
) !*ggml.ggml_tensor_struct {
    const tensor = try allocator.create(ggml.ggml_tensor_struct);

    const elem_size = type_.type_size();
    const stride0 = elem_size;
    const stride1 = stride0 * @as(usize, @intCast(dims[0]));
    const stride2 = stride1 * @as(usize, @intCast(dims[1]));
    const stride3 = stride2 * @as(usize, @intCast(dims[2]));

    const src_array: [ggml.GGML_MAX_SRC]*ggml.ggml_tensor_struct = undefined;

    tensor.* = ggml.ggml_tensor_struct{
        .type_ = type_,
        .buffer = null,
        .dims = dims,
        .strides = .{ stride0, stride1, stride2, stride3 },
        .op = .NONE,
        .op_params = undefined,
        .flags = 0,
        .src = src_array,
        .view_src = null,
        .view_offs = 0,
        .data = null,
        .name = @as([ggml.GGML_MAX_NAME]u8, @splat(0)),
        .extra = null,
        .padding = @as([8]u8, @splat(0)),
    };

    return tensor;
}

fn fillTensorF32Const(tensor: *ggml.ggml_tensor_struct, allocator: std.mem.Allocator, value: f32) !void {
    const num_elements = @as(usize, @intCast(tensor.dims[0] * tensor.dims[1] * tensor.dims[2] * tensor.dims[3]));
    const data = try allocator.alloc(f32, num_elements);

    for (data) |*elem| {
        elem.* = value;
    }

    tensor.data = @ptrCast(data.ptr);
}

fn freeTensorDataF32(tensor: *ggml.ggml_tensor_struct, allocator: std.mem.Allocator) void {
    if (tensor.data) |ptr| {
        const n = @as(usize, @intCast(tensor.dims[0] * tensor.dims[1] * tensor.dims[2] * tensor.dims[3]));
        allocator.free(@as([*]f32, @ptrCast(@alignCast(ptr)))[0..n]);
        tensor.data = null;
    }
}

fn fillTensorF16Const(tensor: *ggml.ggml_tensor_struct, allocator: std.mem.Allocator, value: f16) !void {
    const num_elements = @as(usize, @intCast(tensor.dims[0] * tensor.dims[1] * tensor.dims[2] * tensor.dims[3]));
    const data = try allocator.alloc(f16, num_elements);

    for (data) |*elem| {
        elem.* = value;
    }

    tensor.data = @ptrCast(data.ptr);
}

fn freeTensorDataF16(tensor: *ggml.ggml_tensor_struct, allocator: std.mem.Allocator) void {
    if (tensor.data) |ptr| {
        const n = @as(usize, @intCast(tensor.dims[0] * tensor.dims[1] * tensor.dims[2] * tensor.dims[3]));
        allocator.free(@as([*]f16, @ptrCast(@alignCast(ptr)))[0..n]);
        tensor.data = null;
    }
}

fn queueFamilyHasTimestamps(dev: *device_mod.VkDevice) !bool {
    const vki = dev.vki orelse return AutotuneError.NoInstanceWrapper;

    var count: u32 = 0;
    vki.getPhysicalDeviceQueueFamilyProperties(dev.physical_device, &count, null);
    if (count == 0) return false;

    const props = try dev.allocator.alloc(vk.QueueFamilyProperties, count);
    defer dev.allocator.free(props);

    vki.getPhysicalDeviceQueueFamilyProperties(dev.physical_device, &count, props.ptr);

    const family = props[@intCast(dev.compute_queue.queue_family_index)];
    return family.timestamp_valid_bits != 0;
}

fn allocateOneDescriptorSet(
    dev: *device_mod.VkDevice,
    vkd: vk.DeviceWrapper,
    pool: vk.DescriptorPool,
) !vk.DescriptorSet {
    const layout = dev.dsl;
    if (layout == .null_handle) return AutotuneError.DescriptorAllocFailed;

    const info = vk.DescriptorSetAllocateInfo{
        .descriptor_pool = pool,
        .descriptor_set_count = 1,
        .p_set_layouts = @ptrCast(&layout),
    };

    var set: vk.DescriptorSet = undefined;
    try vkd.allocateDescriptorSets(dev.device, &info, @ptrCast(&set));
    return set;
}

fn createDescriptorPool(dev: *device_mod.VkDevice, vkd: vk.DeviceWrapper) !vk.DescriptorPool {
    const pool_size = vk.DescriptorPoolSize{
        .type = .storage_buffer,
        .descriptor_count = 16,
    };

    const info = vk.DescriptorPoolCreateInfo{
        .max_sets = 1,
        .pool_size_count = 1,
        .p_pool_sizes = @ptrCast(&pool_size),
        .flags = .{},
    };

    return try vkd.createDescriptorPool(dev.device, &info, null);
}

fn createCommandPool(dev: *device_mod.VkDevice, vkd: vk.DeviceWrapper) !vk.CommandPool {
    const info = vk.CommandPoolCreateInfo{
        .queue_family_index = dev.compute_queue.queue_family_index,
        .flags = .{ .reset_command_buffer = true },
    };
    return try vkd.createCommandPool(dev.device, &info, null);
}

fn allocatePrimaryCommandBuffer(dev: *device_mod.VkDevice, vkd: vk.DeviceWrapper, pool: vk.CommandPool) !vk.CommandBuffer {
    const info = vk.CommandBufferAllocateInfo{
        .command_pool = pool,
        .level = .primary,
        .command_buffer_count = 1,
    };

    var cmd: vk.CommandBuffer = undefined;
    try vkd.allocateCommandBuffers(dev.device, &info, @ptrCast(&cmd));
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
    const submit = vk.SubmitInfo{
        .wait_semaphore_count = 0,
        .p_wait_semaphores = undefined,
        .p_wait_dst_stage_mask = undefined,
        .command_buffer_count = 1,
        .p_command_buffers = @ptrCast(&cmd),
        .signal_semaphore_count = 0,
        .p_signal_semaphores = undefined,
    };

    try queue_mod.submitSerializedWithMutex(&dev.queue_api_mutex, vkd, dev.compute_queue.queue, &.{submit}, .null_handle);
    try queue_mod.waitIdleSerializedWithMutex(&dev.queue_api_mutex, vkd, dev.compute_queue.queue);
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

fn recordMatmulDispatch(
    vkd: vk.DeviceWrapper,
    cmd: vk.CommandBuffer,
    pip: *const @import("pipeline.zig").VkPipeline,
    set: vk.DescriptorSet,
    infos: *const [3]vk.DescriptorBufferInfo,
    pc: *const push_constants.MatMatPushConstants,
    elements: [3]u32,
) void {
    // Workgroup counts derived from pipeline denominators.
    const utils = @import("../utils.zig");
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

fn timePipelineMatmulNs(
    dev: *device_mod.VkDevice,
    vkd: vk.DeviceWrapper,
    pip: *const @import("pipeline.zig").VkPipeline,
    set: vk.DescriptorSet,
    buf_a: *buffer.VkBuffer,
    buf_b: *buffer.VkBuffer,
    buf_d: *buffer.VkBuffer,
    pc: *const push_constants.MatMatPushConstants,
    elements: [3]u32,
    iterations: u32,
) !u64 {
    if (iterations == 0) return 0;

    if (pip.pipeline == .null_handle or pip.layout == .null_handle) return AutotuneError.NoPipelines;
    if (!pip.compiled.load(.acquire)) return AutotuneError.NoPipelines;

    // Fresh command pool/cmd so we can reset query pool safely per run.
    const cmd_pool = try createCommandPool(dev, vkd);
    defer vkd.destroyCommandPool(dev.device, cmd_pool, null);

    const cmd = try allocatePrimaryCommandBuffer(dev, vkd, cmd_pool);

    var tq = try ts.TimestampQuery.init(vkd, dev.device, 2);
    defer tq.deinit(vkd, dev.device);

    try beginCmd(vkd, cmd);

    const desc_infos = [3]vk.DescriptorBufferInfo{
        .{ .buffer = buf_a.buffer, .offset = 0, .range = buf_a.size },
        .{ .buffer = buf_b.buffer, .offset = 0, .range = buf_b.size },
        .{ .buffer = buf_d.buffer, .offset = 0, .range = buf_d.size },
    };
    if (!pip.push_descriptor) {
        updateDescriptorSet3(dev, vkd, set, buf_a, buf_b, buf_d);
    }

    tq.cmdResetAll(vkd, cmd);
    tq.cmdWrite(vkd, cmd, .{ .compute_shader = true }, 0);

    var i: u32 = 0;
    while (i < iterations) : (i += 1) {
        recordMatmulDispatch(vkd, cmd, pip, set, &desc_infos, pc, elements);
    }

    tq.cmdWrite(vkd, cmd, .{ .compute_shader = true }, 1);

    try endCmd(vkd, cmd);
    try submitAndWait(dev, vkd, cmd);

    const pair = try tq.readU64Pair(vkd, dev.device, 0);
    const total_ns = ts.TimestampQuery.deltaNs(dev.properties.limits.timestamp_period, pair.start, pair.end);
    return total_ns / @as(u64, iterations);
}

fn benchmarkVariantsForSize(
    dev: *device_mod.VkDevice,
    allocator: std.mem.Allocator,
    mp: *const @import("pipeline.zig").VkMatmulPipeline,
    src0_type: ggml.ggml_type,
    m: u32,
    n: u32,
    k: u32,
    iterations: u32,
) !VariantTimes {
    const vkd = dev.vkd orelse return AutotuneError.NoDeviceWrapper;

    if (dev.properties.limits.timestamp_compute_and_graphics == .false) return AutotuneError.TimestampUnsupported;
    const family_ok = try queueFamilyHasTimestamps(dev);
    if (!family_ok) return AutotuneError.QueueFamilyUnsupported;

    const ctx = buffer_context.getGlobalContext() orelse return AutotuneError.NoBuffers;

    // Allocate tensors in the same layout that dispatchMulMat expects.
    // src0: [K, M], src1: [K, N], dst: [M, N]
    const t_a = try createTensor(allocator, src0_type, .{ @intCast(k), @intCast(m), 1, 1 });
    defer allocator.destroy(t_a);
    switch (src0_type) {
        .F32 => {
            try fillTensorF32Const(t_a, allocator, 0.01);
            defer freeTensorDataF32(t_a, allocator);
        },
        .F16 => {
            try fillTensorF16Const(t_a, allocator, @as(f16, 0.01));
            defer freeTensorDataF16(t_a, allocator);
        },
        else => return AutotuneError.Skip,
    }

    const t_b = try createTensor(allocator, .F32, .{ @intCast(k), @intCast(n), 1, 1 });
    defer allocator.destroy(t_b);
    try fillTensorF32Const(t_b, allocator, 0.02);
    defer freeTensorDataF32(t_b, allocator);

    const t_d = try createTensor(allocator, .F32, .{ @intCast(m), @intCast(n), 1, 1 });
    defer allocator.destroy(t_d);

    _ = try ctx.allocateAndUpload(t_a);
    _ = try ctx.allocateAndUpload(t_b);
    _ = try ctx.allocateForTensor(t_d);

    const buf_a = ctx.getTensorBuffer(t_a) orelse return AutotuneError.NoBuffers;
    const buf_b = ctx.getTensorBuffer(t_b) orelse return AutotuneError.NoBuffers;
    const buf_d = ctx.getTensorBuffer(t_d) orelse return AutotuneError.NoBuffers;

    // Local descriptor pool + set (don’t consume the device-wide allocator).
    const desc_pool = try createDescriptorPool(dev, vkd);
    defer vkd.destroyDescriptorPool(dev.device, desc_pool, null);

    const desc_set = try allocateOneDescriptorSet(dev, vkd, desc_pool);

    // Push constants follow dispatchMulMat’s mat-mat path.
    const src0_type_size = typeSizeBytes(src0_type);
    if (src0_type_size == 0) return AutotuneError.Skip;

    const stride_a: u32 = strideInElements(t_a.strides[1], src0_type_size);
    const stride_b: u32 = strideInElements(t_b.strides[1], 4);
    const stride_d: u32 = strideInElements(t_d.strides[1], 4);

    const pc = push_constants.MatMatPushConstants{
        .M = m,
        .N = n,
        .K = k,
        .stride_a = stride_a,
        .stride_b = stride_b,
        .stride_d = stride_d,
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

    var out: VariantTimes = .{};
    if (mp.l) |p| out.l_ns = try timePipelineMatmulNs(dev, vkd, p, desc_set, buf_a, buf_b, buf_d, &pc, elements, iterations);
    if (mp.m) |p| out.m_ns = try timePipelineMatmulNs(dev, vkd, p, desc_set, buf_a, buf_b, buf_d, &pc, elements, iterations);
    if (mp.s) |p| out.s_ns = try timePipelineMatmulNs(dev, vkd, p, desc_set, buf_a, buf_b, buf_d, &pc, elements, iterations);

    return out;
}

/// Autotune matmul selection thresholds for f32 kernels.
///
/// Updates `registry.mul_mat_threshold_l` and `registry.mul_mat_threshold_m`.
///
/// Behavior:
/// - Benchmarks L/M/S at a few representative square sizes.
/// - Aggregates across a small set of K values to better reflect real workloads.
/// - Picks the smallest size where L is best as `l_threshold`.
/// - Picks the smallest size where M beats S as `m_threshold`.
/// - Falls back to defaults if the measurements are inconclusive.
pub fn autotuneMulMatThresholdsF32(dev: *device_mod.VkDevice, allocator: std.mem.Allocator) error{DeviceLost}!void {
    const cfg = env.config();
    if (!cfg.autotune) return;
    if (dev.pipeline_registry_initialized == false) return;

    // Avoid repeated work (per device).
    if (dev.pipeline_registry.mul_mat_thresholds_autotuned) return;

    // Best-effort: never fail init because of autotune.
    const iterations_cfg: u32 = @intCast(@max(
        @as(u64, 1),
        cfg.autotune_iters orelse 16,
    ));

    const mp_f32 = &dev.pipeline_registry.matmul_pipelines.f32;
    const mp_f16 = &dev.pipeline_registry.matmul_pipelines.f16;
    if (mp_f32.is_empty() and mp_f16.is_empty()) {
        dev.pipeline_registry.mul_mat_thresholds_autotuned = true;
        return;
    }

    // Keep sizes small-ish to avoid huge allocations during init.
    // These probe the default thresholds (64/128) boundaries.
    const sizes = [_]u32{ 32, 64, 96, 128, 192, 256 };
    // Vary K: attention/FFN matmuls often have much larger K than M.
    // Keep this small set to avoid a long init-time benchmark.
    const ks = [_]u32{ 128, 256, 512 };
    // Add a couple of asymmetric shapes (e.g. FFN up/down projections) while
    // keeping the vendor-derived selection rule intact. Since selection uses
    // `m>=T && n>=T`, thresholds effectively compare against `min(m,n)`.
    // We therefore keep sizing buckets square (sz) but add samples where the
    // other dimension is scaled up.
    const aspect_scale: u32 = 4;
    const k_asym: u32 = 256;

    var found_m: ?u32 = null;
    var found_l: ?u32 = null;

    for (sizes) |sz| {
        var vt_total: VariantTimes = .{};

        for (ks) |k| {
            if (!mp_f32.is_empty()) {
                const vt_f32 = try benchmarkOrFallback(benchmarkVariantsForSize(dev, allocator, mp_f32, .F32, sz, sz, k, iterations_cfg));
                vt_total = vt_total.add(vt_f32);
            }

            if (!mp_f16.is_empty()) {
                const vt_f16 = try benchmarkOrFallback(benchmarkVariantsForSize(dev, allocator, mp_f16, .F16, sz, sz, k, iterations_cfg));
                vt_total = vt_total.add(vt_f16);
            }
        }

        // Extra asymmetric probes (2 samples per size per dtype max).
        // Keep iterations the same to keep the signal comparable.
        const wide_n = sz * aspect_scale;
        const tall_m = sz * aspect_scale;

        if (!mp_f32.is_empty()) {
            const vt_wide_f32 = try benchmarkOrFallback(benchmarkVariantsForSize(dev, allocator, mp_f32, .F32, sz, wide_n, k_asym, iterations_cfg));
            vt_total = vt_total.add(vt_wide_f32);
            const vt_tall_f32 = try benchmarkOrFallback(benchmarkVariantsForSize(dev, allocator, mp_f32, .F32, tall_m, sz, k_asym, iterations_cfg));
            vt_total = vt_total.add(vt_tall_f32);
        }

        if (!mp_f16.is_empty()) {
            const vt_wide_f16 = try benchmarkOrFallback(benchmarkVariantsForSize(dev, allocator, mp_f16, .F16, sz, wide_n, k_asym, iterations_cfg));
            vt_total = vt_total.add(vt_wide_f16);
            const vt_tall_f16 = try benchmarkOrFallback(benchmarkVariantsForSize(dev, allocator, mp_f16, .F16, tall_m, sz, k_asym, iterations_cfg));
            vt_total = vt_total.add(vt_tall_f16);
        }

        const best = vt_total.bestVariant() orelse continue;

        // Threshold for medium: first size where M is best (and S exists).
        if (found_m == null) {
            if (vt_total.m_ns != null and vt_total.s_ns != null) {
                if (best == .medium) found_m = sz;
            }
        }

        // Threshold for large: first size where L is best.
        if (found_l == null) {
            if (vt_total.l_ns != null and (vt_total.m_ns != null or vt_total.s_ns != null)) {
                if (best == .large) found_l = sz;
            }
        }

        if (found_m != null and found_l != null) break;
    }

    // Apply fallbacks + sanity.
    const default_m: u32 = 64;
    const default_l: u32 = 128;

    var new_m = found_m orelse default_m;
    var new_l = found_l orelse default_l;

    // Keep ordering sane: m_threshold <= l_threshold and both >= 1.
    if (new_m < 1) new_m = 1;
    if (new_l < 1) new_l = 1;
    if (new_m > new_l) {
        new_l = default_l;
        new_m = default_m;
    }

    dev.pipeline_registry.mul_mat_threshold_m = new_m;
    dev.pipeline_registry.mul_mat_threshold_l = new_l;
    dev.pipeline_registry.mul_mat_thresholds_autotuned = true;

    std.log.info(
        "ggml_vulkan: autotuned mul_mat thresholds (f32+f16): m_threshold={}, l_threshold={} (iters={})",
        .{ new_m, new_l, iterations_cfg },
    );
}

// ============================================================================
// Tests
// ============================================================================

test "autotune: best-effort benchmark fallback propagates device loss" {
    const fallback = try benchmarkOrFallback(error.Skip);
    try std.testing.expect(fallback.bestVariant() == null);
    try std.testing.expectError(error.DeviceLost, benchmarkOrFallback(error.DeviceLost));
}

test "VariantTimes.bestVariant" {
    // Large is fastest
    const t1 = VariantTimes{ .l_ns = 100, .m_ns = 200, .s_ns = 300 };
    try std.testing.expectEqual(shader.PipelineVariant.large, t1.bestVariant().?);

    // Medium is fastest
    const t2 = VariantTimes{ .l_ns = 200, .m_ns = 100, .s_ns = 300 };
    try std.testing.expectEqual(shader.PipelineVariant.medium, t2.bestVariant().?);

    // Small is fastest
    const t3 = VariantTimes{ .l_ns = 300, .m_ns = 200, .s_ns = 100 };
    try std.testing.expectEqual(shader.PipelineVariant.small, t3.bestVariant().?);

    // Only one variant measured
    const t4 = VariantTimes{ .l_ns = null, .m_ns = 150, .s_ns = null };
    try std.testing.expectEqual(shader.PipelineVariant.medium, t4.bestVariant().?);

    // No variants measured
    const t5 = VariantTimes{ .l_ns = null, .m_ns = null, .s_ns = null };
    try std.testing.expectEqual(@as(?shader.PipelineVariant, null), t5.bestVariant());
}

test "VariantTimes.add" {
    const a = VariantTimes{ .l_ns = 100, .m_ns = 200, .s_ns = null };
    const b = VariantTimes{ .l_ns = 50, .m_ns = null, .s_ns = 150 };

    const sum = a.add(b);
    try std.testing.expectEqual(@as(?u64, 150), sum.l_ns);
    try std.testing.expectEqual(@as(?u64, 200), sum.m_ns); // b.m_ns was null, treated as 0
    try std.testing.expectEqual(@as(?u64, 150), sum.s_ns); // a.s_ns was null, treated as 0

    // Both null stays null
    const c = VariantTimes{ .l_ns = null, .m_ns = null, .s_ns = null };
    const d = VariantTimes{ .l_ns = null, .m_ns = null, .s_ns = null };
    const sum2 = c.add(d);
    try std.testing.expectEqual(@as(?u64, null), sum2.l_ns);
    try std.testing.expectEqual(@as(?u64, null), sum2.m_ns);
    try std.testing.expectEqual(@as(?u64, null), sum2.s_ns);
}

test "typeSizeBytes" {
    try std.testing.expectEqual(@as(u32, 4), typeSizeBytes(.F32));
    try std.testing.expectEqual(@as(u32, 2), typeSizeBytes(.F16));
    try std.testing.expectEqual(@as(u32, 0), typeSizeBytes(.Q4_0)); // Quantized not supported
}

test "strideInElements" {
    try std.testing.expectEqual(@as(u32, 64), strideInElements(256, 4)); // 256 bytes / 4 bytes per f32
    try std.testing.expectEqual(@as(u32, 128), strideInElements(256, 2)); // 256 bytes / 2 bytes per f16
    try std.testing.expectEqual(@as(u32, 0), strideInElements(256, 0)); // Division by zero
    try std.testing.expectEqual(@as(u32, 0), strideInElements(0, 4)); // Zero stride
}
