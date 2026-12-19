// Miscellaneous Operation Implementations
//
// sum, argsort, im2col, timestep_embedding, pool, leaky_relu, rwkv, ssm, arange, fill, topk, tri, add_id
// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp
//
// Refactor: moved miscellaneous dispatchers from `src/ggml/backends/vulkan/compute/op_impl.zig` -> `src/ggml/backends/vulkan/compute/ops/misc.zig`
// Reason: keep `op_impl.zig` focused while extracting unrelated ops into dedicated modules.
// Diff: no functional changes; code moved and now uses `ops/helpers.zig` utilities.

const std = @import("std");
const h = @import("helpers.zig");
const constants = @import("../../core/constants.zig");

const buffer_context = h.buffer_context;
const buffer = h.buffer;
const graph = h.graph;
const context_mod = h.context_mod;
const push_constants = h.push_constants;
const OpError = h.OpError;
const vk = h.vk;

const computeMisalignInfo = h.computeMisalignInfo;
const packUnaryMisalign = h.packUnaryMisalign;
const strideInElements = h.strideInElements;
const toVkType = h.toVkType;
const getTypeSize = h.getTypeSize;
const tensorNElements = h.tensorNElements;
const getPipelineForOp = h.getPipelineForOp;
const getBufferInfo = h.getBufferInfo;
const dispatchPipeline = h.dispatchPipeline;

fn floorLog2(value: u32) u32 {
    std.debug.assert(value > 0);
    return 31 - @clz(value);
}

fn ceilLog2(value: u32) u32 {
    if (value <= 1) return 0;

    const floor = floorLog2(value);
    return if ((@as(u32, 1) << @intCast(floor)) == value) floor else floor + 1;
}

fn descriptorInfoFromSubbuffer(buf: *buffer.VkBuffer, offset: u64, size: u64) vk.DescriptorBufferInfo {
    return .{
        .buffer = buf.buffer,
        .offset = offset,
        .range = size,
    };
}

fn ensureTopKScratchBuffer(ctx: *graph.GraphComputeContext, size: u64) OpError!*buffer.VkBuffer {
    const dev = ctx.device orelse return OpError.NoDevice;

    if (ctx.prealloc_x) |scratch| {
        if (scratch.size >= size) {
            ctx.prealloc_size_x = size;
            return scratch;
        }
        buffer.destroyBuffer(dev.allocator, scratch);
        ctx.prealloc_x = null;
    }

    ctx.prealloc_size_x = size;
    ctx.prealloc_x = buffer.createBufferDevice(dev.allocator, dev, size) catch |err| switch (err) {
        error.OutOfMemory, error.AllocationFailed => return OpError.OutOfMemory,
        else => return OpError.DispatchFailed,
    };
    return ctx.prealloc_x.?;
}

/// Dispatch add_id operation
pub fn dispatchAddId(
    ctx: *graph.GraphComputeContext,
    src0: ?*graph.GgmlTensor,
    src1: ?*graph.GgmlTensor,
    src2: ?*graph.GgmlTensor,
    dst: *graph.GgmlTensor,
) OpError!void {
    _ = ctx;
    _ = src0;
    _ = src1;
    _ = src2;
    _ = dst;
    return OpError.NoPipeline;
}

/// Dispatch sum/sum_rows operation
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `ggml_vk_sum_rows`
pub fn dispatchSum(
    ctx: *graph.GraphComputeContext,
    src0: ?*graph.GgmlTensor,
    dst: *graph.GgmlTensor,
) OpError!void {
    const s0 = src0 orelse return OpError.InvalidTensor;
    const dev = ctx.device orelse return OpError.NoDevice;
    const registry = &dev.pipeline_registry;

    const p = registry.getPipelineForOp(.sum_rows, toVkType(s0.type_)) orelse {
        return OpError.NoPipeline;
    };

    const type_size = h.getTypeSize(toVkType(s0.type_));
    const src_info = try computeMisalignInfo(s0, dev, type_size);
    const dst_info = try computeMisalignInfo(dst, dev, type_size);

    const is_sum_rows = dst.dims[0] == 1 and
        dst.dims[1] == s0.dims[1] and
        dst.dims[2] == s0.dims[2] and
        dst.dims[3] == s0.dims[3];
    const n_cols: u32 = if (is_sum_rows)
        @intCast(s0.dims[0])
    else
        @intCast(tensorNElements(s0));

    var pc = push_constants.OpSumRowsPushConstants{
        .n_cols = n_cols,
        .ne01 = @intCast(s0.dims[1]),
        .ne02 = @intCast(s0.dims[2]),
        .nb01 = @intCast(strideInElements(s0.strides[1], type_size)),
        .nb02 = @intCast(strideInElements(s0.strides[2], type_size)),
        .nb03 = @intCast(strideInElements(s0.strides[3], type_size)),
        .nb11 = @intCast(strideInElements(dst.strides[1], type_size)),
        .nb12 = @intCast(strideInElements(dst.strides[2], type_size)),
        .nb13 = @intCast(strideInElements(dst.strides[3], type_size)),
        .weight = 1.0,
        .misalign_offsets = try packUnaryMisalign(src_info.elem_offset, dst_info.elem_offset),
    };

    const fd12 = push_constants.initFastdivValues(pc.ne01 * pc.ne02);
    pc.ne0_12mp = fd12.mp;
    pc.ne0_12L = fd12.L;

    const fd1 = push_constants.initFastdivValues(pc.ne01);
    pc.ne0_1mp = fd1.mp;
    pc.ne0_1L = fd1.L;

    try dispatchPipeline(ctx, p, &.{
        src_info.info,
        dst_info.info,
    }, std.mem.asBytes(&pc), h.calcStandardElements(tensorNElements(dst)));
}

/// Dispatch argsort operation
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `ggml_vk_argsort`
pub fn dispatchArgsort(
    ctx: *graph.GraphComputeContext,
    src0: ?*graph.GgmlTensor,
    dst: *graph.GgmlTensor,
) OpError!void {
    const s0 = src0 orelse return OpError.InvalidTensor;
    const dev = ctx.device orelse return OpError.NoDevice;
    const registry = &dev.pipeline_registry;
    const vkd = dev.vkd orelse return OpError.NoDevice;
    const compute_ctx = ctx.compute_ctx orelse return OpError.NoDevice;

    const ncols: u32 = @intCast(s0.dims[0]);
    if (ncols == 0) return OpError.InvalidTensor;

    var ncols_padded: u32 = 1;
    var ncols_padded_log2: u32 = 0;
    while (ncols_padded < ncols) : (ncols_padded_log2 += 1) {
        ncols_padded <<= 1;
    }

    const pipeline_idx = @min(ncols_padded_log2, constants.NUM_ARGSORT_PIPELINES - 1);
    const small_pipeline = registry.getOrCreateArgsortPipeline(pipeline_idx);
    const large_pipeline = registry.getOrCreateArgsortLargePipeline(pipeline_idx);
    const use_small = ncols_padded_log2 <= dev.max_workgroup_size_log2 and small_pipeline != null;

    if (!use_small and large_pipeline == null) {
        return OpError.NoPipeline;
    }

    const nrows: u32 = @intCast(tensorNElements(s0) / ncols);
    const max_groups_y: u32 = @intCast(dev.properties.limits.max_compute_work_group_count[1]);
    const order: u32 = @intCast(dst.op_params[0]);
    const base_pc = push_constants.OpArgsortPushConstants{
        .ncols = ncols,
        .ncols_padded = ncols_padded,
        .ncols_padded_log2 = ncols_padded_log2,
        .nrows = nrows,
        .order = order,
        .outer_start = 0,
        .outer_end = ncols_padded_log2,
        .inner_start = 0,
        .inner_end = 100,
    };

    const src_info = getBufferInfo(s0, dev);
    const dst_info = getBufferInfo(dst, dev);
    const first_pipeline = if (use_small) small_pipeline.? else large_pipeline.?;

    var tmp_info = dst_info;
    if (!use_small) {
        const scratch_size = @as(u64, ncols_padded) * @as(u64, nrows) * 2 * @sizeOf(i32);

        if (ctx.prealloc_x_need_sync) {
            context_mod.sync_buffers(null, compute_ctx, false, vkd) catch return OpError.DispatchFailed;
            ctx.prealloc_x_need_sync = false;
        }

        const scratch = try ensureTopKScratchBuffer(ctx, scratch_size);
        tmp_info = descriptorInfoFromSubbuffer(scratch, 0, scratch_size);
    }

    var first_pc = base_pc;
    first_pc.outer_end = @min(ncols_padded_log2, dev.max_workgroup_size_log2);

    try dispatchPipeline(ctx, first_pipeline, &.{ src_info, tmp_info, dst_info }, std.mem.asBytes(&first_pc), .{
        ncols_padded,
        @min(nrows, max_groups_y),
        1,
    });

    if (!use_small) {
        context_mod.sync_buffers(null, compute_ctx, false, vkd) catch return OpError.DispatchFailed;

        var outer = dev.max_workgroup_size_log2;
        while (outer < ncols_padded_log2) : (outer += 1) {
            var inner: u32 = 0;
            while (inner < outer + 1) : (inner += 1) {
                var pass_pc = base_pc;
                pass_pc.outer_start = outer;
                pass_pc.outer_end = outer + 1;
                pass_pc.inner_start = inner;
                pass_pc.inner_end = inner + 1;

                var pass_pipeline = large_pipeline.?;
                if (outer - inner < pipeline_idx) {
                    pass_pc.inner_end = 100;
                    inner = outer;
                } else if (pipeline_idx >= 2) {
                    pass_pipeline = registry.getOrCreateArgsortLargePipeline(pipeline_idx - 2) orelse large_pipeline.?;
                }

                try dispatchPipeline(ctx, pass_pipeline, &.{ src_info, tmp_info, dst_info }, std.mem.asBytes(&pass_pc), .{
                    ncols_padded,
                    @min(nrows, max_groups_y),
                    1,
                });
                context_mod.sync_buffers(null, compute_ctx, false, vkd) catch return OpError.DispatchFailed;
            }
        }

        ctx.prealloc_x_need_sync = true;
    }
}

/// Dispatch im2col operation
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `ggml_vk_im2col` (line 10448)
pub fn dispatchIm2Col(
    ctx: *graph.GraphComputeContext,
    src0: ?*graph.GgmlTensor,
    dst: *graph.GgmlTensor,
) OpError!void {
    const kernel = src0 orelse return OpError.InvalidTensor;
    const src1 = dst.src[1] orelse return OpError.InvalidTensor;
    const dev = ctx.device orelse return OpError.NoDevice;
    const registry = &dev.pipeline_registry;

    const p = registry.getPipelineForOp(.im2col, toVkType(kernel.type_)) orelse {
        return OpError.NoPipeline;
    };

    const stride_x = dst.op_params[0];
    const stride_y = dst.op_params[1];
    const pad_x = dst.op_params[2];
    const pad_y = dst.op_params[3];
    const dil_x = dst.op_params[4];
    const dil_y = dst.op_params[5];
    const is_2d = dst.op_params[6] == 1;

    const channel_dim_index: usize = if (is_2d) 2 else 1;
    const batch_dim_index: usize = if (is_2d) 3 else 2;
    const src1_type_size = getTypeSize(toVkType(src1.type_));

    const IC: u32 = @intCast(src1.dims[channel_dim_index]);
    const IH: u32 = @intCast(if (is_2d) src1.dims[1] else 1);
    const IW: u32 = @intCast(src1.dims[0]);
    const KH: u32 = @intCast(if (is_2d) kernel.dims[1] else 1);
    const KW: u32 = @intCast(kernel.dims[0]);
    const OH: u32 = @intCast(if (is_2d) dst.dims[2] else 1);
    const OW: u32 = @intCast(dst.dims[1]);
    const batch: u32 = @intCast(src1.dims[batch_dim_index]);
    const offset_delta: u32 = @intCast(strideInElements(src1.strides[channel_dim_index], src1_type_size));
    const batch_offset: u32 = @intCast(strideInElements(src1.strides[batch_dim_index], src1_type_size));
    const pelements: u32 = OW * KW * KH;

    const dst_info = getBufferInfo(dst, dev);
    var dst_addr: u64 = 0;
    if (dev.shader_int64 and dev.buffer_device_address) {
        const mutable_dst: *graph.GgmlTensor = @constCast(dst);
        const tensor_device_idx = buffer_context.getTensorDeviceIdx(mutable_dst) orelse return OpError.InvalidTensor;
        const dst_ctx = buffer_context.getContextForDevice(tensor_device_idx) orelse return OpError.InvalidTensor;
        const dst_buf = dst_ctx.getTensorBuffer(mutable_dst) orelse return OpError.InvalidTensor;
        dst_addr = dst_buf.bda_addr + dst_ctx.getTensorOffset(mutable_dst) + @as(u64, @intCast(dst.view_offs));
    }

    const pc = push_constants.OpIm2ColPushConstants{
        .dst_addr = dst_addr,
        .batch_offset = batch_offset,
        .offset_delta = offset_delta,
        .IC = IC,
        .IW = IW,
        .IH = IH,
        .OW = OW,
        .OH = OH,
        .KW = KW,
        .KH = KH,
        .pelements = pelements,
        .CHW = IC * KH * KW,
        .s0 = stride_x,
        .s1 = stride_y,
        .p0 = pad_x,
        .p1 = pad_y,
        .d0 = dil_x,
        .d1 = dil_y,
    };

    try dispatchPipeline(ctx, p, &.{
        getBufferInfo(src1, dev),
        dst_info,
    }, std.mem.asBytes(&pc), .{ pelements, OH, batch * IC });
}

/// Dispatch timestep embedding
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `ggml_vk_timestep_embedding`
pub fn dispatchTimestepEmbedding(
    ctx: *graph.GraphComputeContext,
    src0: ?*graph.GgmlTensor,
    dst: *graph.GgmlTensor,
) OpError!void {
    const s0 = src0 orelse return OpError.InvalidTensor;
    const dev = ctx.device orelse return OpError.NoDevice;
    const registry = &dev.pipeline_registry;

    const p = registry.getPipelineForOp(.timestep_embedding, toVkType(s0.type_)) orelse {
        return OpError.NoPipeline;
    };

    const dim: u32 = @intCast(dst.op_params[0]);
    const max_period: u32 = @intCast(dst.op_params[1]);
    const dst_type_size = getTypeSize(toVkType(dst.type_));

    const pc = push_constants.OpTimestepEmbeddingPushConstants{
        .nb1 = strideInElements(dst.strides[1], dst_type_size),
        .dim = dim,
        .max_period = max_period,
    };

    try dispatchPipeline(ctx, p, &.{
        getBufferInfo(s0, dev),
        getBufferInfo(dst, dev),
    }, std.mem.asBytes(&pc), .{ (dim + 1) / 2, @intCast(s0.dims[0]), 1 });
}

/// Dispatch pooling operation
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `ggml_vk_pool_2d`
pub fn dispatchPool(
    ctx: *graph.GraphComputeContext,
    src0: ?*graph.GgmlTensor,
    dst: *graph.GgmlTensor,
) OpError!void {
    const s0 = src0 orelse return OpError.InvalidTensor;
    const dev = ctx.device orelse return OpError.NoDevice;
    const registry = &dev.pipeline_registry;

    const p = registry.getPipelineForOp(.pool_2d, toVkType(s0.type_)) orelse {
        return OpError.NoPipeline;
    };

    const op_type: u32 = @intCast(dst.op_params[0]);
    const k1 = dst.op_params[1];
    const k0 = dst.op_params[2];
    const s1 = dst.op_params[3];
    const s0_param = dst.op_params[4];
    const p1 = dst.op_params[5];
    const p0 = dst.op_params[6];

    const IH: u32 = @intCast(s0.dims[1]);
    const IW: u32 = @intCast(s0.dims[0]);
    const N: u32 = @intCast(dst.dims[3]);
    const OC: u32 = @intCast(dst.dims[2]);
    const OH: u32 = @intCast(dst.dims[1]);
    const OW: u32 = @intCast(dst.dims[0]);
    const parallel_elements: u32 = N * OC * OH * OW;

    const pc = push_constants.OpPool2dPushConstants{
        .IW = IW,
        .IH = IH,
        .OW = OW,
        .OH = OH,
        .OC = OC,
        .pelements = parallel_elements,
        .op = op_type,
        .k0 = k0,
        .k1 = k1,
        .s0 = s0_param,
        .s1 = s1,
        .p0 = p0,
        .p1 = p1,
    };

    try dispatchPipeline(ctx, p, &.{
        getBufferInfo(s0, dev),
        getBufferInfo(dst, dev),
    }, std.mem.asBytes(&pc), .{ parallel_elements, 1, 1 });
}

/// Dispatch leaky ReLU
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `ggml_vk_leaky_relu` (line 10687)
pub fn dispatchLeakyRelu(
    ctx: *graph.GraphComputeContext,
    src0: ?*graph.GgmlTensor,
    dst: *graph.GgmlTensor,
) OpError!void {
    const s0 = src0 orelse return OpError.InvalidTensor;
    const dev = ctx.device orelse return OpError.NoDevice;
    const registry = &dev.pipeline_registry;

    // Get leaky_relu pipeline
    const p = registry.getPipelineForOp(.leaky_relu, toVkType(s0.type_)) orelse {
        return OpError.NoPipeline;
    };

    // Leaky ReLU negative slope from op_params
    const negative_slope = @as(f32, @bitCast(dst.op_params[0]));

    const ne = tensorNElements(s0);
    const pc = push_constants.OpPushConstants{
        .KX = @intCast(ne),
        .KY = 0,
        .param1 = negative_slope,
        .param2 = 0.0,
    };

    try dispatchPipeline(ctx, p, &.{
        getBufferInfo(s0, ctx.device.?),
        getBufferInfo(dst, ctx.device.?),
    }, std.mem.asBytes(&pc), .{ @intCast(ne), 1, 1 });
}

/// Dispatch RWKV WKV6 operation
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `ggml_vk_rwkv_wkv6`
/// Note: WKV kernels are specialized for RWKV models. Returns NoPipeline if not available.
pub fn dispatchRwkvWkv6(
    ctx: *graph.GraphComputeContext,
    src0: ?*graph.GgmlTensor,
    src1: ?*graph.GgmlTensor,
    src2: ?*graph.GgmlTensor,
    src3: ?*graph.GgmlTensor,
    dst: *graph.GgmlTensor,
) OpError!void {
    // RWKV WKV6 requires specialized kernel - fall back if not available
    _ = ctx;
    _ = src0;
    _ = src1;
    _ = src2;
    _ = src3;
    _ = dst;
    return OpError.NoPipeline;
}

/// Dispatch RWKV WKV7 operation
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `ggml_vk_rwkv_wkv7`
pub fn dispatchRwkvWkv7(
    ctx: *graph.GraphComputeContext,
    src0: ?*graph.GgmlTensor,
    src1: ?*graph.GgmlTensor,
    src2: ?*graph.GgmlTensor,
    src3: ?*graph.GgmlTensor,
    dst: *graph.GgmlTensor,
) OpError!void {
    // RWKV WKV7 requires specialized kernel - fall back if not available
    _ = ctx;
    _ = src0;
    _ = src1;
    _ = src2;
    _ = src3;
    _ = dst;
    return OpError.NoPipeline;
}

/// Dispatch SSM convolution
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `ggml_vk_ssm_conv`
/// Note: SSM kernels are specialized for Mamba models. Returns NoPipeline if not available.
pub fn dispatchSsmConv(
    ctx: *graph.GraphComputeContext,
    src0: ?*graph.GgmlTensor,
    src1: ?*graph.GgmlTensor,
    dst: *graph.GgmlTensor,
) OpError!void {
    // SSM conv requires specialized kernel - fall back if not available
    _ = ctx;
    _ = src0;
    _ = src1;
    _ = dst;
    return OpError.NoPipeline;
}

/// Dispatch SSM scan
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `ggml_vk_ssm_scan`
pub fn dispatchSsmScan(
    ctx: *graph.GraphComputeContext,
    src0: ?*graph.GgmlTensor,
    src1: ?*graph.GgmlTensor,
    src2: ?*graph.GgmlTensor,
    src3: ?*graph.GgmlTensor,
    dst: *graph.GgmlTensor,
) OpError!void {
    // SSM scan requires specialized kernel - fall back if not available
    _ = ctx;
    _ = src0;
    _ = src1;
    _ = src2;
    _ = src3;
    _ = dst;
    return OpError.NoPipeline;
}

/// Dispatch arange operation
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `ggml_vk_arange` (line 9720)
pub fn dispatchArange(
    ctx: *graph.GraphComputeContext,
    dst: *graph.GgmlTensor,
) OpError!void {
    const dev = ctx.device orelse return OpError.NoDevice;
    const registry = &dev.pipeline_registry;

    // Get arange pipeline
    const p = registry.getPipelineForOp(.arange, .f32) orelse {
        return OpError.NoPipeline;
    };

    // Arange parameters: start (param1) and step (param2) from op_params
    const start = @as(f32, @bitCast(dst.op_params[0]));
    const step = @as(f32, @bitCast(dst.op_params[2]));

    const ne = tensorNElements(dst);
    var pc = push_constants.OpPushConstants{};
    pc.KX = @intCast(ne);
    pc.KY = 1;
    pc.param1 = start;
    pc.param2 = step;

    try dispatchPipeline(ctx, p, &.{
        getBufferInfo(dst, ctx.device.?),
    }, std.mem.asBytes(&pc), .{ @intCast(ne), 1, 1 });
}

/// Dispatch fill operation
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `ggml_vk_fill` (line 9741)
pub fn dispatchFill(
    ctx: *graph.GraphComputeContext,
    dst: *graph.GgmlTensor,
) OpError!void {
    const dev = ctx.device orelse return OpError.NoDevice;
    const registry = &dev.pipeline_registry;

    // Get fill pipeline
    const p = registry.getPipelineForOp(.fill, .f32) orelse {
        return OpError.NoPipeline;
    };

    // Fill value from op_params
    const fill_value = @as(f32, @bitCast(dst.op_params[0]));

    const ne = tensorNElements(dst);
    var pc = push_constants.OpPushConstants{};
    pc.KX = @intCast(ne);
    pc.KY = 1;
    pc.param1 = fill_value;

    try dispatchPipeline(ctx, p, &.{
        getBufferInfo(dst, ctx.device.?),
    }, std.mem.asBytes(&pc), .{ @intCast(ne), 1, 1 });
}

/// Dispatch top-k operation
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `ggml_vk_topk`
pub fn dispatchTopK(
    ctx: *graph.GraphComputeContext,
    src0: ?*graph.GgmlTensor,
    dst: *graph.GgmlTensor,
) OpError!void {
    const s0 = src0 orelse return OpError.InvalidTensor;
    const dev = ctx.device orelse return OpError.NoDevice;
    const registry = &dev.pipeline_registry;
    const vkd = dev.vkd orelse return OpError.NoDevice;
    const compute_ctx = ctx.compute_ctx orelse return OpError.NoDevice;

    const ncols: u32 = @intCast(s0.dims[0]);
    const k: u32 = @intCast(dst.dims[0]);
    if (ncols == 0 or k == 0 or k > ncols) return OpError.InvalidTensor;

    const nrows: u32 = @intCast(tensorNElements(s0) / ncols);
    const max_groups_y: u32 = @intCast(dev.properties.limits.max_compute_work_group_count[1]);

    const pc = push_constants.OpTopkPushConstants{
        .orig_ncols = ncols,
        .ncols_input = ncols,
        .ncols_output = ncols,
        .k = k,
        .nrows = nrows,
        .first_pass = 0,
        .last_pass = 0,
    };

    if (ctx.prealloc_x_need_sync) {
        context_mod.sync_buffers(null, compute_ctx, false, vkd) catch return OpError.DispatchFailed;
        ctx.prealloc_x_need_sync = false;
    }

    var num_elements = ncols;
    var done_one_iter = false;
    var dbl_buf_index: u32 = 0;
    var dbl_buf_size: u64 = 0;

    while (num_elements > k or !done_one_iter) {
        var max_pipeline = constants.NUM_TOPK_PIPELINES - 1;
        const preferred_pipeline = @max(constants.NUM_TOPK_PIPELINES - 3, floorLog2(k) + 2);
        max_pipeline = @min(preferred_pipeline, max_pipeline);

        const min_pipeline = @max(floorLog2(k) + 1, dev.subgroup_size_log2);

        var pipeline_idx = ceilLog2(num_elements);
        pipeline_idx = @min(pipeline_idx, max_pipeline);
        pipeline_idx = @max(pipeline_idx, min_pipeline);

        if (num_elements > (@as(u32, 1) << @intCast(pipeline_idx))) {
            var idx = pipeline_idx;
            while (idx < constants.NUM_TOPK_PIPELINES) : (idx += 1) {
                if (num_elements <= (@as(u32, 1) << @intCast(idx))) {
                    pipeline_idx = idx;
                    break;
                }
            }
        }

        var p = registry.getOrCreateTopKPipeline(pipeline_idx);
        while (p == null) {
            if (pipeline_idx == min_pipeline) return OpError.NoPipeline;
            pipeline_idx -= 1;
            p = registry.getOrCreateTopKPipeline(pipeline_idx);
        }
        const pipeline_ptr = p.?;

        var pass_pc = pc;
        pass_pc.ncols_input = num_elements;

        const workgroup_width = pipeline_ptr.wg_denoms[0];
        const num_dst_elements: u32 = (num_elements / workgroup_width) * k + @min(k, num_elements % workgroup_width);
        pass_pc.ncols_output = num_dst_elements;

        if (!done_one_iter) {
            const raw_dbl_buf_size = @as(u64, num_dst_elements) * @as(u64, nrows) * 2 * @sizeOf(i32);
            const scratch_alignment = @max(@as(u64, 1), @as(u64, @intCast(dev.properties.limits.min_storage_buffer_offset_alignment)));
            dbl_buf_size = std.mem.alignForward(u64, raw_dbl_buf_size, scratch_alignment);

            _ = try ensureTopKScratchBuffer(ctx, dbl_buf_size * 2);
        }

        const scratch = ctx.prealloc_x orelse return OpError.OutOfMemory;
        const src_info = blk: {
            if (num_elements == ncols) {
                pass_pc.first_pass = 1;
                break :blk getBufferInfo(s0, dev);
            }
            break :blk descriptorInfoFromSubbuffer(
                scratch,
                @as(u64, dbl_buf_index) * dbl_buf_size,
                dbl_buf_size,
            );
        };

        const dst_info = blk: {
            if (num_dst_elements == k) {
                pass_pc.last_pass = 1;
                break :blk getBufferInfo(dst, dev);
            }
            break :blk descriptorInfoFromSubbuffer(
                scratch,
                @as(u64, dbl_buf_index ^ 1) * dbl_buf_size,
                dbl_buf_size,
            );
        };

        try dispatchPipeline(
            ctx,
            pipeline_ptr,
            &.{ src_info, dst_info },
            std.mem.asBytes(&pass_pc),
            .{ num_elements, @min(nrows, max_groups_y), 1 },
        );

        num_elements = num_dst_elements;
        dbl_buf_index ^= 1;
        if (num_elements > k) {
            context_mod.sync_buffers(null, compute_ctx, false, vkd) catch return OpError.DispatchFailed;
        }
        done_one_iter = true;
    }

    ctx.prealloc_x_need_sync = true;
}

/// Dispatch triangular matrix operation
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: tri shader
pub fn dispatchTri(
    ctx: *graph.GraphComputeContext,
    src0: ?*graph.GgmlTensor,
    dst: *graph.GgmlTensor,
) OpError!void {
    const s0 = src0 orelse return OpError.InvalidTensor;
    const dev = ctx.device orelse return OpError.NoDevice;
    const registry = &dev.pipeline_registry;

    // Get tri pipeline
    const p = registry.getPipelineForOp(.tri, toVkType(s0.type_)) orelse {
        return OpError.NoPipeline;
    };

    const ne = tensorNElements(s0);
    var pc = h.initUnaryPushConstants(s0, dst);

    try dispatchPipeline(ctx, p, &.{
        getBufferInfo(s0, ctx.device.?),
        getBufferInfo(dst, ctx.device.?),
    }, std.mem.asBytes(&pc), h.calcStandardElements(ne));
}

fn makeTestTensor(type_: @import("../../../../types.zig").ggml_type, dims: [4]i64) graph.GgmlTensor {
    const type_size = @as(usize, getTypeSize(toVkType(type_)));
    const dim0 = @as(usize, @intCast(if (dims[0] > 0) dims[0] else 1));
    const dim1 = @as(usize, @intCast(if (dims[1] > 0) dims[1] else 1));
    const dim2 = @as(usize, @intCast(if (dims[2] > 0) dims[2] else 1));

    return .{
        .type_ = type_,
        .buffer = null,
        .dims = dims,
        .strides = .{
            type_size,
            type_size * dim0,
            type_size * dim0 * dim1,
            type_size * dim0 * dim1 * dim2,
        },
        .op = .NONE,
        .op_params = @as([16]i32, @splat(0)),
        .flags = 0,
        .src = @as([10]?*graph.GgmlTensor, @splat(null)),
        .view_src = null,
        .view_offs = 0,
        .data = null,
        .name = @as([64]u8, @splat(0)),
        .extra = null,
        .padding = @as([8]u8, @splat(0)),
    };
}

// ============================================================================
// Tests
// ============================================================================

test "misc ops: validate sources and no-device fallbacks" {
    var ctx = graph.GraphComputeContext.init(std.testing.allocator);
    defer ctx.deinit();

    var src = makeTestTensor(.F32, .{ 8, 2, 1, 1 });
    var dst = makeTestTensor(.F32, .{ 8, 2, 1, 1 });

    try std.testing.expectError(OpError.InvalidTensor, dispatchSum(&ctx, null, &dst));
    try std.testing.expectError(OpError.NoDevice, dispatchSum(&ctx, &src, &dst));

    try std.testing.expectError(OpError.InvalidTensor, dispatchArgsort(&ctx, null, &dst));
    try std.testing.expectError(OpError.NoDevice, dispatchArgsort(&ctx, &src, &dst));

    try std.testing.expectError(OpError.InvalidTensor, dispatchIm2Col(&ctx, null, &dst));
    dst.src[1] = &src;
    try std.testing.expectError(OpError.NoDevice, dispatchIm2Col(&ctx, &src, &dst));

    try std.testing.expectError(OpError.InvalidTensor, dispatchTimestepEmbedding(&ctx, null, &dst));
    try std.testing.expectError(OpError.NoDevice, dispatchTimestepEmbedding(&ctx, &src, &dst));

    try std.testing.expectError(OpError.InvalidTensor, dispatchPool(&ctx, null, &dst));
    try std.testing.expectError(OpError.NoDevice, dispatchPool(&ctx, &src, &dst));

    try std.testing.expectError(OpError.InvalidTensor, dispatchLeakyRelu(&ctx, null, &dst));
    try std.testing.expectError(OpError.NoDevice, dispatchLeakyRelu(&ctx, &src, &dst));

    try std.testing.expectError(OpError.NoDevice, dispatchArange(&ctx, &dst));
    try std.testing.expectError(OpError.NoDevice, dispatchFill(&ctx, &dst));

    try std.testing.expectError(OpError.InvalidTensor, dispatchTopK(&ctx, null, &dst));
    try std.testing.expectError(OpError.NoDevice, dispatchTopK(&ctx, &src, &dst));

    try std.testing.expectError(OpError.InvalidTensor, dispatchTri(&ctx, null, &dst));
    try std.testing.expectError(OpError.NoDevice, dispatchTri(&ctx, &src, &dst));
}

test "misc ops: specialized kernels fall back to NoPipeline" {
    var ctx = graph.GraphComputeContext.init(std.testing.allocator);
    defer ctx.deinit();

    var src0 = makeTestTensor(.F32, .{ 8, 1, 1, 1 });
    var src1 = makeTestTensor(.F32, .{ 8, 1, 1, 1 });
    var src2 = makeTestTensor(.F32, .{ 8, 1, 1, 1 });
    var src3 = makeTestTensor(.F32, .{ 8, 1, 1, 1 });
    var dst = makeTestTensor(.F32, .{ 8, 1, 1, 1 });

    try std.testing.expectError(OpError.NoPipeline, dispatchAddId(&ctx, &src0, &src1, &src2, &dst));
    try std.testing.expectError(OpError.NoPipeline, dispatchRwkvWkv6(&ctx, &src0, &src1, &src2, &src3, &dst));
    try std.testing.expectError(OpError.NoPipeline, dispatchRwkvWkv7(&ctx, &src0, &src1, &src2, &src3, &dst));
    try std.testing.expectError(OpError.NoPipeline, dispatchSsmConv(&ctx, &src0, &src1, &dst));
    try std.testing.expectError(OpError.NoPipeline, dispatchSsmScan(&ctx, &src0, &src1, &src2, &src3, &dst));
}
