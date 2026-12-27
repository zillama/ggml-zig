// Matrix Multiplication Operations
//
// This module provides matrix multiplication (mul_mat, mul_mat_id) operations.
//
// The matmul code is ~2100 lines and includes:
// - Mat-vec path (mul_mat_vec kernels for N <= 8)
// - Mat-mat path (tiled GEMM for N > 8)
// - P021 permuted fastpath for attention
// - Non-contiguous fastpath
// - Scratch copy logic for misaligned tensors
// - Extensive debug tracing (GGML_CHECK_*, GGML_TRACE_*)
// - MoE expert routing (mul_mat_id)
//
// TODO: Remove the legacy mul_mat_id copy in op_impl.zig once this module has soaked.
const std = @import("std");
const h = @import("helpers.zig");

const env = h.env;
const vk = h.vk;
const ops = h.ops;
const context_mod = h.context_mod;
const buffer = h.buffer;
const buffer_context = h.buffer_context;
const push_constants = h.push_constants;
const graph = h.graph;
const device_mod = h.device_mod;
const pipeline = h.pipeline;
const pipeline_registry = h.pipeline_registry;
const OpError = h.OpError;
const dispatchCpy = @import("tensor.zig").dispatchCpy;
const utils = @import("../../utils.zig");

const toVkType = h.toVkType;
const getTypeSize = h.getTypeSize;
const tensorNElements = h.tensorNElements;
const strideInElements = h.strideInElements;
const computeMisalignInfo = h.computeMisalignInfo;
const packUnaryMisalign = h.packUnaryMisalign;
const initUnaryPushConstants = h.initUnaryPushConstants;
const calcStandardElements = h.calcStandardElements;
const getPipelineForMulMat = h.getPipelineForMulMat;
const getPipelineForMulMatId = h.getPipelineForMulMatId;
const getPipelineForMulMatVec = h.getPipelineForMulMatVec;
const getPipelineForMulMatVecWithOverride = h.getPipelineForMulMatVecWithOverride;
const getPipelineForCopy = h.getPipelineForCopy;
const getPipelineForCopyTensors = h.getPipelineForCopyTensors;
const getPipelineForQuantizeQ8_1 = h.getPipelineForQuantizeQ8_1;
const getPipelineForMulMatVecId = h.getPipelineForMulMatVecId;
const getPipelineForMulMatVecIdWithOverride = h.getPipelineForMulMatVecIdWithOverride;
const getPipelineForMulMatVecP021 = h.getPipelineForMulMatVecP021;
const getPipelineForMulMatVecNC = h.getPipelineForMulMatVecNC;
const getBufferInfo = h.getBufferInfo;
const minStorageAlignBytes = h.minStorageAlignBytes;
const dispatchPipeline = h.dispatchPipeline;

fn q8_1X4SupportsElements(ne: u64) bool {
    return ne > 0 and ne % 128 == 0;
}

fn pipelineHasFullOutputTiles(p: ?*pipeline.VkPipeline, m: u32, n: u32) bool {
    const matmul_pipeline = p orelse return false;
    const tile_m = matmul_pipeline.wg_denoms[0];
    const tile_n = matmul_pipeline.wg_denoms[1];
    return tile_m > 0 and tile_n > 0 and m % tile_m == 0 and n % tile_n == 0;
}

fn mulMatAllowsF16Acc(dst: *const graph.GgmlTensor) bool {
    return dst.op_params[0] != @backingInt(@import("../../../../types.zig").ggml_prec.F32);
}

// Limit verbose p021 tracing to keep logs readable.
var g_p021_trace_counter = std.atomic.Value(u32).init(0);
// Limit p021 selection tracing (can otherwise spam heavily during decode).
var g_p021_selected_trace_counter = std.atomic.Value(u32).init(0);

// Emitted-trace counter to prevent unbounded flooding when tracing mat-vec
// dispatches. Incremented on each emitted trace; tracing code only prints when
// this counter is below a small threshold.
var matvec_trace_emitted: u32 = 0;
// Emitted-trace counter for V@softmax-specific matvec tracing.
var vsoftmax_trace_emitted: u32 = 0;
// Emitted-trace counter for matrix-id decode-path tracing.
var matmul_id_trace_emitted: u32 = 0;

pub const MulMatIdRouteStats = struct {
    vec_id: u64 = 0,
    vec_id_fused: u64 = 0,
    vec_id_quantize_y: u64 = 0,
    vec_id_x_staged: u64 = 0,
    vec_id_ns: u64 = 0,
    vec_id_candidate_fallback: u64 = 0,
    per_batch_slice: u64 = 0,
    per_batch_slice_ns: u64 = 0,
    per_expert_slot: u64 = 0,
    per_expert_slot_ns: u64 = 0,
    direct: u64 = 0,
    direct_quantize_y: u64 = 0,
    direct_staged_lowp: u64 = 0,
    direct_ns: u64 = 0,
};

pub const MatVecScratchStats = struct {
    nc_direct_calls: u64 = 0,
    regular_noncontig_calls: u64 = 0,
    regular_x_staged: u64 = 0,
    regular_y_staged: u64 = 0,
    regular_dst_copyback: u64 = 0,
    regular_q8_1_y_quantized: u64 = 0,
    regular_x_stage_ns: u64 = 0,
    regular_q8_1_quantize_ns: u64 = 0,
    regular_x_reuse_sync_calls: u64 = 0,
    regular_x_reuse_sync_ns: u64 = 0,
    regular_y_reuse_sync_calls: u64 = 0,
    regular_y_reuse_sync_ns: u64 = 0,
    regular_z_reuse_sync_calls: u64 = 0,
    regular_z_reuse_sync_ns: u64 = 0,
    regular_pre_dispatch_sync_calls: u64 = 0,
    regular_pre_dispatch_sync_ns: u64 = 0,
    regular_pre_dispatch_sync_collapsed: u64 = 0,
    nc_cpu_upload_calls: u64 = 0,
    nc_cpu_x_upload: u64 = 0,
    nc_cpu_y_upload: u64 = 0,
    nc_cpu_dst_copyback: u64 = 0,
};

var mul_mat_id_route_stats: MulMatIdRouteStats = .{};
var matvec_scratch_stats: MatVecScratchStats = .{};

pub fn resetMulMatIdRouteStats() void {
    mul_mat_id_route_stats = .{};
}

pub fn snapshotMulMatIdRouteStats() MulMatIdRouteStats {
    return mul_mat_id_route_stats;
}

pub fn resetMatVecScratchStats() void {
    matvec_scratch_stats = .{};
}

pub fn snapshotMatVecScratchStats() MatVecScratchStats {
    return matvec_scratch_stats;
}

fn startMatVecScratchStatsTimer(ctx: *const graph.GraphComputeContext) ?utils.Timer {
    return if (ctx.trace.trace_matvec_scratch_stats) utils.Timer.start() else null;
}

fn recordMatVecRegularNonContigRoute(stage_x: bool, stage_y: bool, copy_back_dst: bool) void {
    matvec_scratch_stats.regular_noncontig_calls += 1;
    if (stage_x) matvec_scratch_stats.regular_x_staged += 1;
    if (stage_y) matvec_scratch_stats.regular_y_staged += 1;
    if (copy_back_dst) matvec_scratch_stats.regular_dst_copyback += 1;
}

fn recordMatVecNcDirectRoute() void {
    matvec_scratch_stats.nc_direct_calls += 1;
}

fn recordMatVecRegularQ8_1QuantizedY() void {
    matvec_scratch_stats.regular_q8_1_y_quantized += 1;
}

fn recordMatVecRegularXStageTime(timer: ?utils.Timer) void {
    if (timer) |t| {
        matvec_scratch_stats.regular_x_stage_ns += t.read();
    }
}

fn recordMatVecRegularQ8_1QuantizeTime(timer: ?utils.Timer) void {
    if (timer) |t| {
        matvec_scratch_stats.regular_q8_1_quantize_ns += t.read();
    }
}

fn recordMatVecRegularXReuseSyncTime(timer: ?utils.Timer) void {
    matvec_scratch_stats.regular_x_reuse_sync_calls += 1;
    if (timer) |t| {
        matvec_scratch_stats.regular_x_reuse_sync_ns += t.read();
    }
}

fn recordMatVecRegularYReuseSyncTime(timer: ?utils.Timer) void {
    matvec_scratch_stats.regular_y_reuse_sync_calls += 1;
    if (timer) |t| {
        matvec_scratch_stats.regular_y_reuse_sync_ns += t.read();
    }
}

fn recordMatVecRegularZReuseSyncTime(timer: ?utils.Timer) void {
    matvec_scratch_stats.regular_z_reuse_sync_calls += 1;
    if (timer) |t| {
        matvec_scratch_stats.regular_z_reuse_sync_ns += t.read();
    }
}

fn recordMatVecRegularPreDispatchSyncTime(timer: ?utils.Timer) void {
    matvec_scratch_stats.regular_pre_dispatch_sync_calls += 1;
    if (timer) |t| {
        matvec_scratch_stats.regular_pre_dispatch_sync_ns += t.read();
    }
}

fn recordMatVecRegularPreDispatchSyncCollapsed() void {
    matvec_scratch_stats.regular_pre_dispatch_sync_collapsed += 1;
}

fn recordMatVecNcCpuUploadRoute(stage_x: bool, stage_y: bool, copy_back_dst: bool) void {
    matvec_scratch_stats.nc_cpu_upload_calls += 1;
    if (stage_x) matvec_scratch_stats.nc_cpu_x_upload += 1;
    if (stage_y) matvec_scratch_stats.nc_cpu_y_upload += 1;
    if (copy_back_dst) matvec_scratch_stats.nc_cpu_dst_copyback += 1;
}

fn recordMulMatVecIdRoute(quantize_y: bool, x_non_contig: bool, fusion_flags: u32) void {
    mul_mat_id_route_stats.vec_id += 1;
    if (fusion_flags != 0) mul_mat_id_route_stats.vec_id_fused += 1;
    if (quantize_y) mul_mat_id_route_stats.vec_id_quantize_y += 1;
    if (x_non_contig) mul_mat_id_route_stats.vec_id_x_staged += 1;
}

fn recordMulMatVecIdRouteTime(timer: ?utils.Timer) void {
    if (timer) |t| {
        mul_mat_id_route_stats.vec_id_ns += t.read();
    }
}

fn recordMulMatIdVecIdCandidateFallback() void {
    mul_mat_id_route_stats.vec_id_candidate_fallback += 1;
}

fn recordMulMatIdPerBatchSliceRoute() void {
    mul_mat_id_route_stats.per_batch_slice += 1;
}

fn recordMulMatIdPerBatchSliceRouteTime(timer: ?utils.Timer) void {
    if (timer) |t| {
        mul_mat_id_route_stats.per_batch_slice_ns += t.read();
    }
}

fn recordMulMatIdPerExpertSlotRoute() void {
    mul_mat_id_route_stats.per_expert_slot += 1;
}

fn recordMulMatIdPerExpertSlotRouteTime(timer: ?utils.Timer) void {
    if (timer) |t| {
        mul_mat_id_route_stats.per_expert_slot_ns += t.read();
    }
}

fn recordMulMatIdDirectRoute(quantize_y: bool, staged_lowp: bool) void {
    mul_mat_id_route_stats.direct += 1;
    if (quantize_y) mul_mat_id_route_stats.direct_quantize_y += 1;
    if (staged_lowp) mul_mat_id_route_stats.direct_staged_lowp += 1;
}

fn recordMulMatIdDirectRouteTime(timer: ?utils.Timer) void {
    if (timer) |t| {
        mul_mat_id_route_stats.direct_ns += t.read();
    }
}

fn startMulMatIdStatsTimer(ctx: *const graph.GraphComputeContext) ?utils.Timer {
    return if (ctx.trace.trace_matmul_id_stats) utils.Timer.start() else null;
}

fn takeMulMatIdTraceSlot(ctx: *const graph.GraphComputeContext) bool {
    if (!ctx.trace.trace_matmul_id) return false;
    if (matmul_id_trace_emitted >= 48) return false;

    matmul_id_trace_emitted += 1;
    return true;
}

fn pipelineNameOrNone(p: ?*pipeline.VkPipeline) []const u8 {
    if (p) |pp| return pp.name;
    return "none";
}

fn offsetHostData(data: ?*anyopaque, byte_offset: usize) ?*anyopaque {
    const base = data orelse return null;
    return @as(*anyopaque, @ptrCast(@as([*]u8, @ptrCast(base)) + byte_offset));
}

fn makeDimensionChunkView(tensor: *graph.GgmlTensor, dim_index: usize, element_offset: usize, element_count: usize) graph.GgmlTensor {
    var view = tensor.*;
    const byte_offset = element_offset * tensor.strides[dim_index];

    view.dims[dim_index] = @intCast(element_count);
    view.view_src = tensor.view_src orelse tensor;
    view.view_offs = tensor.view_offs + byte_offset;
    view.data = offsetHostData(tensor.data, byte_offset);

    return view;
}

fn makeColumnChunkView(tensor: *graph.GgmlTensor, column_offset: usize, column_count: usize) graph.GgmlTensor {
    return makeDimensionChunkView(tensor, 1, column_offset, column_count);
}

fn makeRowChunkView(tensor: *graph.GgmlTensor, row_offset: usize, row_count: usize) graph.GgmlTensor {
    return makeDimensionChunkView(tensor, 0, row_offset, row_count);
}

fn makeMatmulMChunkView(tensor: *graph.GgmlTensor, m_offset: usize, m_count: usize) graph.GgmlTensor {
    return makeDimensionChunkView(tensor, 1, m_offset, m_count);
}

fn makeContigScratchAsType(tensor: *const graph.GgmlTensor, new_type: @TypeOf(tensor.type_)) graph.GgmlTensor {
    var out = tensor.*;
    out.type_ = new_type;
    out.view_src = null;
    out.view_offs = 0;
    out.buffer = null;
    out.data = null;

    const type_size: usize = out.type_.type_size();
    const block_size: i64 = out.type_.blck_size();

    out.strides[0] = type_size;
    out.strides[1] = type_size * @as(usize, @intCast(@divExact(out.dims[0], block_size)));
    out.strides[2] = out.strides[1] * @as(usize, @intCast(out.dims[1]));
    out.strides[3] = out.strides[2] * @as(usize, @intCast(out.dims[2]));

    return out;
}

fn makeContigScratchAsTypeWithPaddedDim1(
    tensor: *const graph.GgmlTensor,
    new_type: @TypeOf(tensor.type_),
    padded_dim1: i64,
) graph.GgmlTensor {
    var out = makeContigScratchAsType(tensor, new_type);
    std.debug.assert(padded_dim1 >= tensor.dims[1]);
    out.dims[1] = padded_dim1;
    out.strides[2] = out.strides[1] * @as(usize, @intCast(out.dims[1]));
    out.strides[3] = out.strides[2] * @as(usize, @intCast(out.dims[2]));
    return out;
}

fn descriptorInfoFromSubbuffer(buf: *buffer.VkBuffer, offset: u64, size: u64) vk.DescriptorBufferInfo {
    return .{
        .buffer = buf.buffer,
        .offset = offset,
        .range = size,
    };
}

fn waitAndRecreateReusableScratch(
    ctx: *graph.GraphComputeContext,
    current: ?*buffer.VkBuffer,
    size: u64,
) OpError!*buffer.VkBuffer {
    const dev = ctx.device orelse return OpError.NoDevice;

    if (current) |buf| {
        if (buf.size >= size) return buf;
    }

    const prev_size: u64 = if (current) |buf| buf.size else 0;
    const alloc_size = h.growScratchSize(prev_size, size);
    const new_buf = buffer.createBufferDevice(dev.allocator, dev, alloc_size) catch |err| switch (err) {
        error.OutOfMemory, error.AllocationFailed => return OpError.OutOfMemory,
        else => return OpError.DispatchFailed,
    };

    if (current) |buf| {
        buffer_context.deferDestroyBuffer(dev.idx, buf);
    }

    return new_buf;
}

fn ensureMulMatYScratchBuffer(ctx: *graph.GraphComputeContext, size: u64) OpError!*buffer.VkBuffer {
    if (ctx.prealloc_y) |scratch| {
        if (scratch.size >= size) {
            ctx.prealloc_size_y = size;
            return scratch;
        }
    }

    ctx.prealloc_size_y = size;
    ctx.clearPreallocYCache();
    ctx.prealloc_y = try waitAndRecreateReusableScratch(ctx, ctx.prealloc_y, size);
    return ctx.prealloc_y.?;
}

fn canReusePreallocYQ8_1(
    ctx: *const graph.GraphComputeContext,
    src: *const graph.GgmlTensor,
    src_info: vk.DescriptorBufferInfo,
    src_size: u64,
    scratch_size: u64,
    q8_pip: *pipeline.VkPipeline,
) bool {
    return ctx.prealloc_y != null and
        ctx.prealloc_y.?.size >= scratch_size and
        src_info.buffer != .null_handle and
        ctx.prealloc_y_last_was_q8_1 and
        ctx.prealloc_y_last_tensor == src and
        ctx.prealloc_y_last_vk_buffer == src_info.buffer and
        ctx.prealloc_y_last_offset == src_info.offset and
        ctx.prealloc_y_last_src_size == src_size and
        ctx.prealloc_y_last_size == scratch_size and
        ctx.prealloc_y_last_pipeline == q8_pip;
}

fn recordPreallocYQ8_1(
    ctx: *graph.GraphComputeContext,
    src: *graph.GgmlTensor,
    src_info: vk.DescriptorBufferInfo,
    src_size: u64,
    scratch_size: u64,
    q8_pip: *pipeline.VkPipeline,
) void {
    ctx.prealloc_y_last_tensor = src;
    ctx.prealloc_y_last_vk_buffer = src_info.buffer;
    ctx.prealloc_y_last_offset = src_info.offset;
    ctx.prealloc_y_last_src_size = src_size;
    ctx.prealloc_y_last_size = scratch_size;
    ctx.prealloc_y_last_pipeline = q8_pip;
    ctx.prealloc_y_last_was_q8_1 = true;
}

fn ensureMulMatZScratchBuffer(ctx: *graph.GraphComputeContext, size: u64) OpError!*buffer.VkBuffer {
    if (ctx.prealloc_z) |scratch| {
        if (scratch.size >= size) {
            ctx.prealloc_size_z = size;
            return scratch;
        }
    }

    ctx.prealloc_size_z = size;
    ctx.prealloc_z = try waitAndRecreateReusableScratch(ctx, ctx.prealloc_z, size);
    return ctx.prealloc_z.?;
}

fn ensureMulMatSplitKScratchBuffer(ctx: *graph.GraphComputeContext, size: u64) OpError!*buffer.VkBuffer {
    if (ctx.prealloc_split_k) |scratch| {
        if (scratch.size >= size) {
            ctx.prealloc_size_split_k = size;
            return scratch;
        }
    }

    ctx.prealloc_size_split_k = size;
    ctx.prealloc_split_k = try waitAndRecreateReusableScratch(ctx, ctx.prealloc_split_k, size);
    return ctx.prealloc_split_k.?;
}

const MulMatSplitKPlan = struct {
    split_k: u32,
    k_split: u32,
};

fn chooseMulMatSplitK(
    dev: *const device_mod.VkDevice,
    m: u32,
    n: u32,
    k: u32,
    batch: u32,
    tile_m: u32,
    tile_n: u32,
    dst_type: ops.GgmlType,
    stride_d: u32,
    batch_stride_d: u32,
    dst_contiguous: bool,
    reduce_wg_x: u32,
) MulMatSplitKPlan {
    if (dev.disable_split_k or reduce_wg_x == 0 or dst_type != .f32 or !dst_contiguous) {
        return .{ .split_k = 1, .k_split = k };
    }
    if (m == 0 or n == 0 or k < 512 or batch == 0 or tile_m == 0 or tile_n == 0) {
        return .{ .split_k = 1, .k_split = k };
    }
    const mn_u64 = std.math.mul(u64, m, n) catch return .{ .split_k = 1, .k_split = k };
    const total_elems = std.math.mul(u64, mn_u64, batch) catch return .{ .split_k = 1, .k_split = k };
    if (total_elems == 0 or total_elems > std.math.maxInt(u32)) return .{ .split_k = 1, .k_split = k };
    if (stride_d != m or @as(u64, batch_stride_d) != mn_u64) return .{ .split_k = 1, .k_split = k };
    if (dev.max_compute_work_group_count[2] > 0 and batch > dev.max_compute_work_group_count[2]) {
        return .{ .split_k = 1, .k_split = k };
    }

    const m_tiles: u64 = @intCast(utils.ceil_div(m, tile_m));
    const n_tiles: u64 = @intCast(utils.ceil_div(n, tile_n));
    const tiles: u64 = m_tiles * n_tiles * @as(u64, batch);

    var split_k: u32 = 1;
    if (dev.force_split_k == 1) {
        return .{ .split_k = 1, .k_split = k };
    } else if (dev.force_split_k > 1) {
        split_k = @min(dev.force_split_k, 8);
    } else if (k >= 2048) {
        if (dev.shader_core_count > 0) {
            const cores: u64 = dev.shader_core_count;
            if (tiles <= cores / 2 and tiles > 0) {
                split_k = @intCast(@min(@as(u64, 8), cores / tiles));
            } else if (tiles <= (cores * 2) / 3) {
                split_k = 3;
            }
        } else if (tiles <= 16 and k >= 4096) {
            split_k = 4;
        } else if (tiles <= 32) {
            split_k = 2;
        }
    }

    const reduce_wg = utils.ceil_div(@as(usize, @intCast(total_elems)), reduce_wg_x);
    if (dev.max_compute_work_group_count[0] > 0 and reduce_wg > dev.max_compute_work_group_count[0]) {
        return .{ .split_k = 1, .k_split = k };
    }

    while (split_k > 1) {
        const split_u64: u64 = split_k;
        const k_chunk = utils.ceil_div(@as(usize, k), @as(usize, split_k));
        const k_split_u64 = std.mem.alignForward(u64, @intCast(k_chunk), 256);
        const non_empty = k_split_u64 * (split_u64 - 1) < @as(u64, k);
        const wg_x_ok = m_tiles * split_u64 <= std.math.maxInt(u32) and
            (dev.max_compute_work_group_count[0] == 0 or m_tiles * split_u64 <= dev.max_compute_work_group_count[0]);
        const elems_x_ok = m_tiles * @as(u64, tile_m) * split_u64 <= std.math.maxInt(u32);
        const bytes_opt = std.math.mul(u64, total_elems * @sizeOf(f32), split_u64) catch null;
        const bytes_ok = if (bytes_opt) |b|
            (dev.max_storage_buffer_range == 0 or b <= dev.max_storage_buffer_range) and
                (dev.max_buffer_size == 0 or b <= dev.max_buffer_size)
        else
            false;

        if (non_empty and wg_x_ok and elems_x_ok and bytes_ok and k_split_u64 <= std.math.maxInt(u32)) {
            return .{ .split_k = split_k, .k_split = @intCast(k_split_u64) };
        }
        split_k -= 1;
    }

    return .{ .split_k = 1, .k_split = k };
}

fn ensureMulMatXScratchBuffer(ctx: *graph.GraphComputeContext, size: u64) OpError!*buffer.VkBuffer {
    if (ctx.prealloc_x) |scratch| {
        if (scratch.size >= size) {
            ctx.prealloc_size_x = size;
            return scratch;
        }
    }

    ctx.prealloc_size_x = size;
    ctx.prealloc_x = try waitAndRecreateReusableScratch(ctx, ctx.prealloc_x, size);
    return ctx.prealloc_x.?;
}

const MatVecIdFusion = struct {
    flags: u32 = 0,
    fuse0: ?*graph.GgmlTensor = null,
    fuse1: ?*graph.GgmlTensor = null,
};

fn dispatchCopyToScratchBuffer(
    ctx: *graph.GraphComputeContext,
    src: *graph.GgmlTensor,
    dst_meta: *const graph.GgmlTensor,
    dst_buf: *buffer.VkBuffer,
    dst_size: u64,
) OpError!void {
    const dev = ctx.device orelse return OpError.NoDevice;
    const pip = getPipelineForCopyTensors(ctx, src, dst_meta) orelse return OpError.NoPipeline;

    var pc = initUnaryPushConstants(src, dst_meta);
    var ne: u32 = @intCast(tensorNElements(src));
    if (toVkType(src.type_).isQuantized() and toVkType(dst_meta.type_).isQuantized()) {
        const blck_size = toVkType(src.type_).blockSize();
        const type_size = getTypeSize(toVkType(src.type_));
        ne /= blck_size;
        if ((type_size % 4) == 0) {
            ne *= type_size / 4;
        } else {
            ne *= type_size / 2;
        }
    }
    pc.ne = ne;

    const src_info = try computeMisalignInfo(src, dev, getTypeSize(toVkType(src.type_)));
    pc.misalign_offsets = try packUnaryMisalign(src_info.elem_offset, 0);

    const desc_infos = [_]vk.DescriptorBufferInfo{
        src_info.info,
        descriptorInfoFromSubbuffer(dst_buf, 0, dst_size),
    };

    try dispatchPipeline(ctx, pip, &desc_infos, std.mem.asBytes(&pc), calcStandardElements(ne));
}

fn dispatchCopyFromScratchBuffer(
    ctx: *graph.GraphComputeContext,
    src_meta: *const graph.GgmlTensor,
    src_buf: *buffer.VkBuffer,
    src_size: u64,
    dst: *graph.GgmlTensor,
) OpError!void {
    const dev = ctx.device orelse return OpError.NoDevice;
    const pip = getPipelineForCopyTensors(ctx, src_meta, dst) orelse return OpError.NoPipeline;

    var pc = initUnaryPushConstants(src_meta, dst);
    var ne: u32 = @intCast(tensorNElements(src_meta));
    if (toVkType(src_meta.type_).isQuantized() and toVkType(dst.type_).isQuantized()) {
        const blck_size = toVkType(src_meta.type_).blockSize();
        const type_size = getTypeSize(toVkType(src_meta.type_));
        ne /= blck_size;
        if ((type_size % 4) == 0) {
            ne *= type_size / 4;
        } else {
            ne *= type_size / 2;
        }
    }
    pc.ne = ne;

    const dst_info = try computeMisalignInfo(dst, dev, getTypeSize(toVkType(dst.type_)));
    pc.misalign_offsets = try packUnaryMisalign(0, dst_info.elem_offset);

    const desc_infos = [_]vk.DescriptorBufferInfo{
        descriptorInfoFromSubbuffer(src_buf, 0, src_size),
        dst_info.info,
    };

    try dispatchPipeline(ctx, pip, &desc_infos, std.mem.asBytes(&pc), calcStandardElements(ne));
}

fn dispatchQuantizeQ8_1ToScratchBuffer(
    ctx: *graph.GraphComputeContext,
    src: *graph.GgmlTensor,
    dst_buf: *buffer.VkBuffer,
    dst_size: u64,
) OpError!void {
    const dev = ctx.device orelse return OpError.NoDevice;

    const p = getPipelineForQuantizeQ8_1(ctx) orelse return OpError.NoPipeline;
    const pc = push_constants.QuantizeQ8_1PushConstants{
        .ne = @intCast(tensorNElements(src)),
    };
    const desc_infos = [_]vk.DescriptorBufferInfo{
        getBufferInfo(src, dev),
        descriptorInfoFromSubbuffer(dst_buf, 0, dst_size),
    };

    try dispatchPipeline(ctx, p, &desc_infos, std.mem.asBytes(&pc), .{ pc.ne, 1, 1 });
}

fn selectMatVecFallbackChunkCols(
    alignment_bytes: u64,
    src1_col_stride_bytes: usize,
    dst_col_stride_bytes: usize,
    allow_batch_cols: bool,
) u32 {
    const max_chunk_cols: u32 = if (allow_batch_cols) ops.MUL_MAT_VEC_MAX_COLS else 1;
    if (alignment_bytes <= 1) return max_chunk_cols;

    var cols = max_chunk_cols;
    while (cols >= 1) : (cols -= 1) {
        const src_step_bytes = @as(u64, cols) * @as(u64, @intCast(src1_col_stride_bytes));
        const dst_step_bytes = @as(u64, cols) * @as(u64, @intCast(dst_col_stride_bytes));
        if ((src_step_bytes % alignment_bytes) == 0 and (dst_step_bytes % alignment_bytes) == 0) {
            return cols;
        }
        if (cols == 1) break;
    }

    return 0;
}

fn isDim01ContiguousTensor(t: *const graph.GgmlTensor) bool {
    const ts: usize = t.type_.type_size();
    const bs: i64 = t.type_.blck_size();

    if (t.strides[0] != ts) return false;
    if (@mod(t.dims[0], bs) != 0) return false;

    const expected_nb1 = ts * @as(usize, @intCast(@divTrunc(t.dims[0], bs)));
    if (t.strides[1] != expected_nb1) return false;

    return t.dims[3] == 1 or t.strides[3] == t.strides[2] * @as(usize, @intCast(t.dims[2]));
}

fn isTensorPermutedConst(t: *const graph.GgmlTensor) bool {
    return t.strides[0] > t.strides[1] or
        t.strides[1] > t.strides[2] or
        t.strides[2] > t.strides[3];
}

fn isTensorTransposedConst(t: *const graph.GgmlTensor) bool {
    return t.strides[0] > t.strides[1];
}

fn isDecodeStyleMatVecNcSource0(t: *const graph.GgmlTensor) bool {
    // Decode-style V-cache views arrive as:
    //   view_4d(head_dim, n_head_kv, n_ctx, batch)
    //   -> permute(0, 2, 1, 3)
    //   -> permute(1, 0, 2, 3)
    // That produces a row-major per-token block where:
    // - dim0 walks tokens/sequence positions,
    // - dim1 is contiguous within a KV head,
    // - dim2 selects the KV head block.
    if (t.dims[1] <= 0 or t.dims[2] <= 0) return false;

    const elem_size = @sizeOf(f16);
    const dim1: usize = @intCast(t.dims[1]);
    const dim2: usize = @intCast(t.dims[2]);

    return t.strides[1] == elem_size and
        t.strides[2] == dim1 * elem_size and
        t.strides[0] == dim1 * dim2 * elem_size;
}

fn shouldUseMatVecNcPath(
    src0: *const graph.GgmlTensor,
    src1: *const graph.GgmlTensor,
    dst: *const graph.GgmlTensor,
    src0_type: ops.GgmlType,
    src1_type: ops.GgmlType,
    dst_type: ops.GgmlType,
) bool {
    return src0_type == .f16 and
        src1_type == .f32 and
        dst_type == .f32 and
        dst.dims[1] == 1 and
        !isDim01ContiguousTensor(src0) and
        !isTensorPermutedConst(src0) and
        !isTensorTransposedConst(src1) and
        !isTensorPermutedConst(src1);
}

fn matVecNcDispatchElements(ne01: i64, ne03: i64, ne12: i64) [3]u32 {
    // Shader contract:
    // - X = batch/i3 (`gl_WorkGroupID.x`)
    // - Y = output row (`gl_GlobalInvocationID.y`)
    // - Z = output channel (`gl_GlobalInvocationID.z`)
    std.debug.assert(ne01 >= 0);
    std.debug.assert(ne03 >= 0);
    std.debug.assert(ne12 >= 0);

    return .{
        @intCast(ne03),
        @intCast(ne01),
        @intCast(ne12),
    };
}

const device_profiles = @import("../../device/profiles.zig");
const supportsQ8_1MatVecSrcType = ops.supportsQ8_1MatVecSrcType;

fn mmvqLegal(dev: *const device_mod.VkDevice, src0_type: ops.GgmlType, k: u32) bool {
    return dev.supportsMmvqIntegerDot() and supportsQ8_1MatVecSrcType(src0_type) and
        k != 0 and k % src0_type.blockSize() == 0 and k % ops.GgmlType.q8_1.blockSize() == 0;
}

// Profile-controlled Q8_1 vector path with optional per-dtype and batch gates.
fn canTryMmvq(dev: *const device_mod.VkDevice, m: u32, n: u32, k: u32, src0_type: ops.GgmlType) bool {
    if (m == 0 or n == 0 or !mmvqLegal(dev, src0_type, k) or !dev.kernel.mmvq_types.has(src0_type)) return false;
    const shape_types = if (n == 1) dev.kernel.mmvq_n1_types else dev.kernel.mmvq_batch_types;
    if (!shape_types.has(src0_type)) return false;
    if (dev.kernel.mmvq_max_m) |max_m| {
        if (m > max_m) return false;
    }
    if (dev.kernel.mmvq_max_k) |max_k| {
        if (k > max_k) return false;
    }
    if (dev.kernel.mmvq_batch_override and n > 1) return true;
    if (n < (dev.kernel.mmvq_min_n orelse 0)) return false;
    if (m < (dev.kernel.mmvq_min_m orelse 0)) return false;
    if (dev.kernel.mmvq_always_types.has(src0_type)) return true;
    if (k < (dev.kernel.mmvq_min_k orelse 0)) return false;
    return true;
}

fn shouldUseMmvq(
    dev: *const device_mod.VkDevice,
    m: u32,
    n: u32,
    k: u32,
    src0_type: ops.GgmlType,
) bool {
    return canTryMmvq(dev, m, n, k, src0_type);
}

fn shouldUseMulMatVecIdPath(
    src0: *const graph.GgmlTensor,
    src1: *const graph.GgmlTensor,
    ids: *const graph.GgmlTensor,
    src0_type: ops.GgmlType,
    src1_type: ops.GgmlType,
    dst_type: ops.GgmlType,
    fused_ops: i32,
) bool {
    _ = src0;
    _ = src1;
    _ = fused_ops;

    // `ggml_vk_use_mul_mat_vec_id` plus the current Zig-supported runtime subset.
    const supports_q8_1_src0 = supportsQ8_1MatVecSrcType(src0_type);
    const supported_src1 = src1_type == .f32 or (src1_type == .q8_1 and supports_q8_1_src0);

    return ids.dims[1] == 1 and
        supported_src1 and
        dst_type == .f32 and
        (src0_type == .f32 or src0_type == .f16 or src0_type == .bf16 or src0_type.isQuantized());
}

fn shouldUseMulMatIdQuantizeY(
    dev: *const device_mod.VkDevice,
    src0_type: ops.GgmlType,
    m: u32,
    src1: *const graph.GgmlTensor,
    src1_type: ops.GgmlType,
    dst_type: ops.GgmlType,
) bool {
    // `ggml_vk_mul_mat_id_q_f16` quantize_y gate, with an extra row-alignment
    // guard so the current contiguous Q8_1 scratch layout stays well-defined.
    const q8_1_block_size: i64 = @intCast(ops.GgmlType.q8_1.blockSize());
    return canTryMmvq(dev, m, @intCast(src1.dims[2]), @intCast(src1.dims[0]), src0_type) and
        src0_type != .bf16 and
        src1_type == .f32 and
        dst_type == .f32 and
        @constCast(src1).is_contiguous() and
        isDim01ContiguousTensor(src1) and
        @mod(src1.dims[0], q8_1_block_size) == 0 and
        @mod(src1.dims[0] * src1.dims[1], 4) == 0 and
        q8_1X4SupportsElements(tensorNElements(src1));
}

fn shouldUseMulMatVecIdQuantizeY(
    dev: *const device_mod.VkDevice,
    src0_type: ops.GgmlType,
    m: u32,
    src1: *const graph.GgmlTensor,
    src1_type: ops.GgmlType,
) bool {
    // Quantize only when explicitly selected and the Q8_1 dispatch is legal.
    return src1_type == .f32 and
        @constCast(src1).is_contiguous() and
        isDim01ContiguousTensor(src1) and
        @mod(src1.dims[0] * src1.dims[1], 4) == 0 and
        q8_1X4SupportsElements(tensorNElements(src1)) and
        shouldUseMmvq(dev, m, @intCast(src1.dims[2]), @intCast(src1.dims[0]), src0_type);
}

fn shouldStageMulMatIdSrc1ToF16(
    src0_type: ops.GgmlType,
    src1: *const graph.GgmlTensor,
    src1_type: ops.GgmlType,
    direct_pipeline_available: bool,
    staged_f16_pipeline_available: bool,
) bool {
    // local subset of `ggml_vk_mul_mat_id_q_f16` y_non_contig / qy_needs_dequant
    // fallback, limited to the currently implemented F16 staging routes.
    if (src0_type == .bf16) return false;
    if (src1_type != .f32 and src1_type != .f16) return false;
    if (!staged_f16_pipeline_available) return false;
    if (src1.dims[2] != 1 or src1.dims[3] != 1) return false;

    if (src1_type == .f32) {
        return !isDim01ContiguousTensor(src1) or !direct_pipeline_available;
    }

    return !isDim01ContiguousTensor(src1);
}

fn shouldStageMulMatIdSrc1ToBf16(
    src0_type: ops.GgmlType,
    src1: *const graph.GgmlTensor,
    src1_type: ops.GgmlType,
    staged_bf16_pipeline_available: bool,
) bool {
    // current local subset of `ggml_vk_mul_mat_id_q_f16` where BF16 weights
    // normalize an F32 RHS through a padded BF16 scratch before matrix-id dispatch.
    return src0_type == .bf16 and
        src1_type == .f32 and
        staged_bf16_pipeline_available and
        src1.dims[2] == 1 and
        src1.dims[3] == 1;
}

fn shouldDispatchMulMatIdPerExpertSlot(
    src1: *const graph.GgmlTensor,
    ids: *const graph.GgmlTensor,
    dst: *const graph.GgmlTensor,
    src1_type: ops.GgmlType,
    direct_pipeline_available: bool,
    quantize_y_available: bool,
) bool {
    if (ids.dims[1] <= 1) return false;
    if (src1_type != .f32 and src1_type != .f16) return false;
    if (quantize_y_available) return false;
    if (src1.dims[2] != ids.dims[1] or src1.dims[3] != 1) return false;
    if (dst.dims[2] != ids.dims[1] or dst.dims[3] != 1) return false;

    return !direct_pipeline_available or !isDim01ContiguousTensor(src1);
}

fn shouldDispatchMulMatIdPerBatchSlice(
    src1: *const graph.GgmlTensor,
    ids: *const graph.GgmlTensor,
    dst: *const graph.GgmlTensor,
    src1_type: ops.GgmlType,
) bool {
    // Current Vulkan correctness coverage only validates single-batch matrix-id
    // execution directly. For MoE-style multi-token batches, replay each batch
    // slice through the already-covered single-batch path.
    if (ids.dims[1] <= 1) return false;
    if (src1_type != .f32 and src1_type != .f16) return false;
    if (src1.dims[1] != 1 or src1.dims[2] != ids.dims[1] or src1.dims[3] != 1) return false;
    if (dst.dims[1] != ids.dims[0] or dst.dims[2] != ids.dims[1] or dst.dims[3] != 1) return false;

    return true;
}

fn canDispatchMulMatIdSingleSlot(
    ctx: *graph.GraphComputeContext,
    dev: *const device_mod.VkDevice,
    src0: *graph.GgmlTensor,
    src1: *graph.GgmlTensor,
    ids: *graph.GgmlTensor,
    dst: *graph.GgmlTensor,
    src0_type: ops.GgmlType,
    src1_type: ops.GgmlType,
    dst_type: ops.GgmlType,
) bool {
    if (ids.dims[1] < 1) return false;

    var slot_src1 = makeDimensionChunkView(src1, 2, 0, 1);
    var slot_ids = makeDimensionChunkView(ids, 1, 0, 1);
    const slot_dst = makeDimensionChunkView(dst, 2, 0, 1);
    const slot_src1_dim01_contig = isDim01ContiguousTensor(&slot_src1);

    if (shouldUseMulMatVecIdPath(src0, &slot_src1, &slot_ids, src0_type, src1_type, dst_type, ctx.num_additional_fused_ops)) {
        return getPipelineForMulMatVecId(
            ctx,
            src0_type,
            src1_type,
            dst_type,
            @intCast(slot_dst.dims[0]),
            @intCast(src0.dims[0]),
        ) != null;
    }

    const allow_f16acc = mulMatAllowsF16Acc(dst);
    const direct_pipeline = getPipelineForMulMatId(
        ctx,
        src0_type,
        src1_type,
        @intCast(src0.dims[1]),
        @intCast(slot_ids.dims[1]),
        @intCast(slot_src1.dims[0]),
        allow_f16acc,
    );
    const global_buf_ctx = buffer_context.getGlobalContext();
    const wants_quantize_y = global_buf_ctx != null and
        shouldUseMulMatIdQuantizeY(dev, src0_type, @intCast(src0.dims[1]), &slot_src1, src1_type, dst_type) and
        getPipelineForQuantizeQ8_1(ctx) != null;
    const quantized_pipeline = if (wants_quantize_y)
        getPipelineForMulMatId(
            ctx,
            src0_type,
            .q8_1,
            @intCast(src0.dims[1]),
            @intCast(slot_ids.dims[1]),
            @intCast(slot_src1.dims[0]),
            false,
        )
    else
        null;

    if (wants_quantize_y and
        quantized_pipeline != null and
        pipelineHasFullOutputTiles(quantized_pipeline, @intCast(src0.dims[1]), @intCast(slot_ids.dims[1])))
    {
        return true;
    }

    const wants_bf16_stage = global_buf_ctx != null and
        shouldStageMulMatIdSrc1ToBf16(src0_type, &slot_src1, src1_type, true) and
        getPipelineForCopy(ctx, src1_type, .bf16) != null;
    const staged_bf16_pipeline = if (wants_bf16_stage)
        getPipelineForMulMatId(
            ctx,
            src0_type,
            .bf16,
            @intCast(src0.dims[1]),
            @intCast(slot_ids.dims[1]),
            @intCast(slot_src1.dims[0]),
            false,
        )
    else
        null;
    if (wants_bf16_stage and staged_bf16_pipeline != null) {
        return true;
    }

    const wants_f16_stage = global_buf_ctx != null and
        shouldStageMulMatIdSrc1ToF16(src0_type, &slot_src1, src1_type, direct_pipeline != null, true) and
        getPipelineForCopy(ctx, src1_type, .f16) != null;
    const staged_f16_pipeline = if (wants_f16_stage)
        getPipelineForMulMatId(
            ctx,
            src0_type,
            .f16,
            @intCast(src0.dims[1]),
            @intCast(slot_ids.dims[1]),
            @intCast(slot_src1.dims[0]),
            allow_f16acc,
        )
    else
        null;
    if (wants_f16_stage and staged_f16_pipeline != null) {
        return true;
    }

    if ((src1_type == .f16 or src1_type == .f32) and !slot_src1_dim01_contig) return false;

    return direct_pipeline != null;
}

fn dispatchMulMatIdPerExpertSlot(
    ctx: *graph.GraphComputeContext,
    dev: *const device_mod.VkDevice,
    src0: *graph.GgmlTensor,
    src1: *graph.GgmlTensor,
    ids: *graph.GgmlTensor,
    dst: *graph.GgmlTensor,
    src0_type: ops.GgmlType,
    src1_type: ops.GgmlType,
    dst_type: ops.GgmlType,
) OpError!void {
    if (!canDispatchMulMatIdSingleSlot(ctx, dev, src0, src1, ids, dst, src0_type, src1_type, dst_type)) {
        return OpError.NoPipeline;
    }

    const batch_slices: usize = @intCast(ids.dims[1]);
    var slice_index: usize = 0;
    while (slice_index < batch_slices) : (slice_index += 1) {
        var slot_src1 = makeDimensionChunkView(src1, 2, slice_index, 1);
        var slot_ids = makeDimensionChunkView(ids, 1, slice_index, 1);
        var slot_dst = makeDimensionChunkView(dst, 2, slice_index, 1);
        try dispatchMulMatId(ctx, src0, &slot_src1, &slot_ids, null, &slot_dst);
    }
}

fn paddedMulMatIdN(ne11: i64, wg_denom_y: u32) u32 {
    // `ROUNDUP_POW2(ne11, pipeline->wg_denoms[1])` for the staged Y path.
    const denom: usize = if (wg_denom_y <= 1) 1 else @as(usize, wg_denom_y);
    return @intCast(utils.roundup_pow2(@as(usize, @intCast(ne11)), denom));
}

fn dispatchMulMatFallbackChunks(
    ctx: *graph.GraphComputeContext,
    src0: *graph.GgmlTensor,
    src1: *graph.GgmlTensor,
    dst: *graph.GgmlTensor,
) OpError!void {
    const dev = ctx.device orelse return OpError.NoDevice;
    const allow_batch_cols = src1.dims[2] == 1 and src1.dims[3] == 1 and dst.dims[2] == 1 and dst.dims[3] == 1;
    const chunk_step_cols = selectMatVecFallbackChunkCols(
        minStorageAlignBytes(dev),
        src1.strides[1],
        dst.strides[1],
        allow_batch_cols,
    );

    if (chunk_step_cols == 0) return OpError.NoPipeline;

    const total_cols: usize = @intCast(src1.dims[1]);
    const chunk_step: usize = chunk_step_cols;
    var column_offset: usize = 0;
    while (column_offset < total_cols) : (column_offset += chunk_step) {
        const remaining_cols = total_cols - column_offset;
        const chunk_cols = @min(remaining_cols, chunk_step);
        var src1_chunk = makeColumnChunkView(src1, column_offset, chunk_cols);
        var dst_chunk = makeColumnChunkView(dst, column_offset, chunk_cols);
        try dispatchMulMat(ctx, src0, &src1_chunk, &dst_chunk);
    }
}

fn selectMulMatSplitRows(max_storage_buffer_range: u64, src0_row_stride_bytes: usize) u32 {
    // `ggml_vk_mul_mat` large-M split. Keep half the range available for
    // offsets and conservative headroom, and clamp to at least one row.
    if (max_storage_buffer_range == 0 or src0_row_stride_bytes == 0) return 0;

    const rows_fit = max_storage_buffer_range / (2 * @as(u64, @intCast(src0_row_stride_bytes)));
    return @intCast(@max(@as(u64, 1), rows_fit));
}

fn dispatchMulMatImpl(
    ctx: *graph.GraphComputeContext,
    src0: ?*graph.GgmlTensor,
    src1: ?*graph.GgmlTensor,
    dst: *graph.GgmlTensor,
    allow_m_split: bool,
) OpError!void {
    const s0 = src0 orelse return OpError.InvalidTensor;
    const s1 = src1 orelse return OpError.InvalidTensor;
    const dev = ctx.device orelse return OpError.NoDevice;

    if (allow_m_split) {
        const max_storage_buffer_range: u64 = @intCast(dev.properties.limits.max_storage_buffer_range);
        if (@as(u64, @intCast(s0.nbytes())) > max_storage_buffer_range) {
            const split_rows = selectMulMatSplitRows(max_storage_buffer_range, s0.strides[1]);
            if (split_rows == 0) return OpError.NoPipeline;

            const total_rows: usize = @intCast(dst.dims[0]);
            var row_offset: usize = 0;
            while (row_offset < total_rows) {
                const remaining_rows = total_rows - row_offset;
                const chunk_rows: usize = @min(remaining_rows, split_rows);
                var src0_chunk = makeMatmulMChunkView(s0, row_offset, chunk_rows);
                var dst_chunk = makeRowChunkView(dst, row_offset, chunk_rows);
                try dispatchMulMatImpl(ctx, &src0_chunk, s1, &dst_chunk, false);
                row_offset += chunk_rows;
            }
            return;
        }
    }

    return dispatchMulMatNoMSplit(ctx, s0, s1, dst);
}

/// Dispatch matrix multiplication
///
/// This handles both mat-mat (GEMM) and mat-vec cases. The vendor uses different
/// code paths based on matrix dimensions and types:
/// - Mat-vec (dst.dims[1] == 1): Uses optimized vector kernels
/// - Mat-mat: Uses tiled matrix multiplication with L/M/S variants
pub fn dispatchMulMat(
    ctx: *graph.GraphComputeContext,
    src0: ?*graph.GgmlTensor,
    src1: ?*graph.GgmlTensor,
    dst: *graph.GgmlTensor,
) OpError!void {
    return dispatchMulMatImpl(ctx, src0, src1, dst, true);
}

fn dispatchMulMatNoMSplit(
    ctx: *graph.GraphComputeContext,
    s0: *graph.GgmlTensor,
    s1: *graph.GgmlTensor,
    dst: *graph.GgmlTensor,
) OpError!void {
    const dev = ctx.device orelse return OpError.NoDevice;

    const global_buf_ctx = buffer_context.getGlobalContext();

    const makeContigScratch = struct {
        fn call(src: *const graph.GgmlTensor) graph.GgmlTensor {
            var out = src.*;
            out.view_src = null;
            out.view_offs = 0;
            out.buffer = null;
            out.data = null;

            const ts: usize = out.type_.type_size();
            const bs: i64 = out.type_.blck_size();
            out.strides[0] = ts;
            out.strides[1] = ts * @as(usize, @intCast(@divExact(out.dims[0], bs)));
            out.strides[2] = out.strides[1] * @as(usize, @intCast(out.dims[1]));
            out.strides[3] = out.strides[2] * @as(usize, @intCast(out.dims[2]));
            return out;
        }
    }.call;

    // Get tensor dimensions
    // src0: [K, M] weights (transposed for efficiency)
    // src1: [K, N] inputs
    // dst:  [M, N] outputs
    const ne00 = s0.dims[0]; // K
    const ne01 = s0.dims[1]; // M
    const ne02 = s0.dims[2]; // batch dim 2
    const ne03 = s0.dims[3]; // batch dim 3

    const ne10 = s1.dims[0]; // K
    const ne11 = s1.dims[1]; // N
    const ne12 = s1.dims[2]; // batch dim 2
    const ne13 = s1.dims[3]; // batch dim 3

    const ne0 = dst.dims[0]; // M
    const ne1 = dst.dims[1]; // N

    // Calculate broadcast ratios (vendor line 6990)
    const r2 = @divTrunc(ne12, ne02);
    const r3 = @divTrunc(ne13, ne03);

    // Get type info
    const src0_type = toVkType(s0.type_);
    const src1_type = toVkType(s1.type_);
    const dst_type = toVkType(dst.type_);

    // Calculate strides (in elements, not bytes)
    //
    // CRITICAL: For mul_mat_vec, the shader expects strides in ELEMENT counts,
    // not in byte strides divided by type size. The shader divides by QUANT_K
    // internally to get block indices for quantized types.
    //
    // Vendor uses: stride_a = ne10 (k dimension)
    //              batch_stride_a = ne00 * ne01 (elements per matrix)
    //
    // We only fall back to byte-stride calculation for non-contiguous tensors.
    const dst_type_size = getTypeSize(dst_type);

    // Stride for dst (output) - byte-stride conversion is correct for f32/f16 outputs.
    const stride_d_mat = strideInElements(dst.strides[1], dst_type_size);
    const batch_stride_d_mat = strideInElements(dst.strides[2], dst_type_size);

    // For src0 (weights), use element counts for contiguous tensors
    // The shader expects element counts, which it then divides by QUANT_K for quantized types
    //
    // IMPORTANT: For F32/F16 mat-mat, use actual tensor stride, not ne00!
    // For quantized types, ne00 is correct since they handle block layouts differently.
    const src0_type_size = getTypeSize(src0_type);
    const stride_a: u32 = if (src0_type == .f32 or src0_type == .f16)
        strideInElements(s0.strides[1], src0_type_size)
    else
        @intCast(ne00); // Quantized types use ne00
    // Use the actual stride for dim2 to support permuted/non-contiguous batches.
    // For contiguous tensors this equals ne00 * ne01.
    const batch_stride_a: u32 = strideInElements(s0.strides[2], src0_type_size);

    // DEBUG stride_a calculation
    if (src0_type == .f32 and ctx.trace.trace_stride) {
        std.debug.print("F32 mat-mat stride_a: ne00={} s0.strides[1]={} src0_type_size={} stride_a={}\n", .{
            ne00, s0.strides[1], src0_type_size, stride_a,
        });
    }

    // DEBUG: trace stride values a few times
    const trace_stride_once = struct {
        var count: u32 = 0;
    };
    if (trace_stride_once.count < 5 and ctx.trace.trace_stride) {
        trace_stride_once.count += 1;
        std.debug.print("stride-debug #{}: ne00={} ne01={} stride_a={} batch_stride_a={} src0_type={s}\n", .{
            trace_stride_once.count, ne00, ne01, stride_a, batch_stride_a, @tagName(src0_type),
        });
    }

    // Determine if this is mul_mat_vec or mat-mat.
    // `mul_mat_vec_max_cols` and ggml_vk_mul_mat() branching.
    //
    // Vendor behavior:
    // - Always use mul_mat_vec when N == 1
    // - Also use mul_mat_vec when N <= 8 and src1 has no extra batch dims (ne12*ne13 == 1)
    //   (treating N as the number of columns, up to 8)
    // Use mat-vec for small N (tokens in batch) only when src1 has no extra batch dims.
    // Vendor: (dst->ne[1] == 1 || (dst->ne[1] <= 8 && src1->ne[2] * src1->ne[3] == 1))
    const is_matvec = ne1 == 1 or (ne1 <= 8 and ne12 == 1 and ne13 == 1);
    const debug_logits_regular = ctx.trace.debug_logits_regular;

    if (is_matvec) {
        // DEBUG: Log KQ matmul entering matvec path
        if (ctx.trace.check_kq_matmul and ne00 == 128 and ne01 == 5 and ne10 == 128 and ne11 == 5) {
            std.debug.print("[KQ_MATVEC] Entering matvec path: ne00={} ne01={} ne10={} ne11={} dst.dims=[{},{},{},{}]\n", .{
                ne00, ne01, ne10, ne11, dst.dims[0], dst.dims[1], dst.dims[2], dst.dims[3],
            });
            std.debug.print("[KQ_MATVEC] types: src0={} src1={} dst={}\n", .{ src0_type, src1_type, dst_type });
        }

        // NOTE: In the vendor Vulkan backend, `vk_mat_vec_push_constants.stride_d` is the
        // logical number of output rows (M), not a byte-stride-derived value.
        // The shader uses it only for bounds (`first_row + NUM_ROWS <= p.stride_d`).
        // If we pass a 1D-ish stride here (e.g. 1), only row0 gets computed.

        // Vendor `batch_n` mode: when computing multiple vectors (N>1) with no extra
        // batch dims, the shader expects `batch_stride_b/d` to act as per-column strides.
        // GGML_DISABLE_BATCH_N: Force disable batching for testing
        const batch_n = (!ctx.trace.disable_batch_n) and (ne11 > 1);

        // DEBUG: Trace intermediate calculation for logits
        if (debug_logits_regular and ne01 == 151936 and !batch_n) {
            const product_u64 = ne00 * ne01;
            std.debug.print("DEBUG_MULT: s0.dims=[{},{},{},{}]\n", .{
                s0.dims[0],
                s0.dims[1],
                s0.dims[2],
                s0.dims[3],
            });
            std.debug.print("DEBUG_MULT: ne00={} ne01={} ne00*ne01(u64)={} as_u32={}\n", .{
                ne00,
                ne01,
                product_u64,
                @as(u32, @intCast(product_u64)),
            });
            std.debug.print("DEBUG_MULT: EXPECTED: 4096*151936={}\n", .{@as(u64, 4096) * @as(u64, 151936)});
        }

        const batch_stride_a_matvec: u32 = if (batch_n) 0 else @intCast(ne00 * ne01);
        const batch_stride_b_matvec: u32 = if (batch_n) @intCast(ne10) else @intCast(ne10 * ne11);
        const batch_stride_d_matvec: u32 = if (batch_n) @intCast(ne0) else @intCast(ne0 * ne1);

        // DEBUG: Trace batch_stride calculation for logits
        if (debug_logits_regular and ne01 == 151936) {
            std.debug.print("DEBUG_BATCH_STRIDE_CALC: ne00={} ne01={} batch_n={} batch_stride_a_matvec={}\n", .{
                ne00,
                ne01,
                batch_n,
                batch_stride_a_matvec,
            });
        }

        // Vendor lines 7130-7136: DEAD CODE - condition is logically impossible
        // Vendor checks: if (!dim01_contiguous(src0) && !qx_needs_dequant)
        // But qx_needs_dequant = x_non_contig (line 7030), so condition is:
        //   if (non_contiguous && contiguous) = always false!
        // CRITICAL FIX (Bug #19): Comment out this dead code path that should never execute
        // If enabled, it corrupts batch_stride_a for non-contiguous tensors!
        //
        // Original buggy code that we incorrectly ported:
        // const src0_contiguous = isDim01Contiguous(s0);
        // const src1_contiguous = isDim01Contiguous(s1);
        // if (!src0_contiguous) {
        //     batch_stride_a_matvec = @intCast(s0.strides[0] / src0_type_size);
        // }
        // if (!src1_contiguous) {
        //     batch_stride_b_matvec = @intCast(s1.strides[0] / src1_type_size);
        // }

        const trace_vsoftmax = ctx.trace.trace_vsoftmax;
        const is_vsoftmax_shape = (ne00 == 4096 and ne01 == 128 and ne10 == 4096 and ne11 == 1 and ne03 == 1 and ne13 == 1 and ne12 >= ne02);
        const do_vsoftmax_trace = trace_vsoftmax and is_vsoftmax_shape and vsoftmax_trace_emitted < 4;

        const trace_p021 = ctx.trace.trace_p021;
        const trace_p021_verbose = ctx.trace.trace_p021_verbose;
        const p021_check = @import("../p021_check.zig");

        // Keep a local alias to the permutation-check helper so that test code
        // can validate the same logic without importing heavy Vulkan modules.
        const isPermuted0213 = p021_check.isPermuted0213;

        // Permuted-0213 mat-vec fastpath.
        const p021_shape_ok = (ne11 == 1 and ne03 == 1 and ne13 == 1 and @mod(ne12, ne02) == 0);

        if (trace_p021_verbose) {
            const idx = g_p021_trace_counter.fetchAdd(1, .monotonic);
            if (idx < 32) {
                const p021_types_ok = (src0_type == .f16 and src1_type == .f32 and dst_type == .f32);
                const perm0 = isPermuted0213(s0);
                const perm1 = isPermuted0213(s1);
                const should = p021_types_ok and p021_check.shouldUseP021(s0, s1);

                std.debug.print(
                    "p021-why: shape_ok={} types_ok={} should={} Atype={s} Btype={s} Dtype={s} permA={} permB={} A.dims=({},{},{},{}) B.dims=({},{},{},{})\n",
                    .{
                        p021_shape_ok,
                        p021_types_ok,
                        should,
                        @tagName(src0_type),
                        @tagName(src1_type),
                        @tagName(dst_type),
                        perm0,
                        perm1,
                        ne00,
                        ne01,
                        ne02,
                        ne03,
                        ne10,
                        ne11,
                        ne12,
                        ne13,
                    },
                );
            }
        }
        if (src0_type == .f16 and src1_type == .f32 and dst_type == .f32 and
            !dev.disable_p021 and
            !ctx.trace.disable_p021 and
            !dev.kernel.p021_backends.isEmpty() and
            p021_check.shouldUseP021(s0, s1))
        {
            // DEBUG: Log KQ matmul using P021 path
            if (ctx.trace.check_kq_matmul and ne00 == 128 and ne01 == 5) {
                std.debug.print("[KQ_P021] Using P021 permuted fastpath! ne02={} ne12={}\n", .{ ne02, ne12 });
            }

            // `shouldUseP021` validates gqa ratio and shapes/size limits.
            const gqa_ratio: u32 = @intCast(@divTrunc(ne12, ne02));
            const p = getPipelineForMulMatVecP021(ctx, gqa_ratio) orelse return OpError.NoPipeline;

            if (trace_p021) {
                const idx = g_p021_selected_trace_counter.fetchAdd(1, .monotonic);
                if (idx < 32) {
                    std.debug.print(
                        "p021-trace: gqa_ratio={} A({},{},{},{}) nb=({},{},{},{}) | B({},{},{}) | D({},{},{},{}) nb=({},{},{},{})\n",
                        .{
                            gqa_ratio,
                            ne00,
                            ne01,
                            ne02,
                            ne03,
                            s0.strides[0],
                            s0.strides[1],
                            s0.strides[2],
                            s0.strides[3],
                            ne10,
                            ne11,
                            ne12,
                            dst.dims[0],
                            dst.dims[1],
                            dst.dims[2],
                            dst.dims[3],
                            dst.strides[0],
                            dst.strides[1],
                            dst.strides[2],
                            dst.strides[3],
                        },
                    );
                }
            }

            const pc = push_constants.MatVecP021PushConstants{
                .ncols_x = @intCast(ne00),
                .nrows_x = @intCast(ne01),
                .nchannels_x = @intCast(ne02),
                .nchannels_y = @intCast(ne12),
                .b_offset = 0,
                .d_offset = 0,
                .fusion_flags = 0,
            };

            const src0_buf = getBufferInfo(s0, dev);
            const src1_buf = getBufferInfo(s1, dev);
            const dst_buf = getBufferInfo(dst, dev);

            if (trace_p021) {
                std.debug.print("DEBUG_P021: ncols_x={} nrows_x={} nchannels_x={} nchannels_y={} gqa_ratio={}\n", .{
                    pc.ncols_x,
                    pc.nrows_x,
                    pc.nchannels_x,
                    pc.nchannels_y,
                    gqa_ratio,
                });
                std.debug.print("DEBUG_P021: src0_offset={} src1_offset={} dst_offset={}\n", .{
                    src0_buf.offset,
                    src1_buf.offset,
                    dst_buf.offset,
                });
            }

            const descriptor_infos = [_]vk.DescriptorBufferInfo{
                src0_buf,
                src1_buf,
                dst_buf,
                dst_buf, // Fuse0 (unused)
                dst_buf, // Fuse1 (unused)
            };

            var workgroups_z: u32 = @intCast(ne12);
            if (gqa_ratio > 1) {
                workgroups_z = @intCast(@divTrunc(ne12, gqa_ratio));
            }

            const elements = [3]u32{ 1, @intCast(ne01), workgroups_z };

            if (trace_p021) {
                std.debug.print("DEBUG_P021: elements=[{},{},{}]\n", .{ elements[0], elements[1], elements[2] });
            }

            try dispatchPipeline(ctx, p, &descriptor_infos, std.mem.asBytes(&pc), elements);

            // DEBUG: Check if P021 output is all zeros (decode bug investigation)
            if (ctx.trace.check_p021_output and ne01 == 1 and ne00 == 128) {
                const vkd = dev.vkd orelse return OpError.NoDevice;
                const subctx = ctx.compute_ctx orelse return OpError.NoDevice;

                // Force sync
                context_mod.ctx_end(subctx, vkd) catch |err| return h.logAndMapSyncError("matmul.p021_out.ctx_end", err);
                context_mod.submit(subctx, .null_handle, vkd, dev.compute_queue.queue) catch |err| return h.logAndMapSyncError("matmul.p021_out.submit", err);
                context_mod.deviceWaitIdleSerializedWithMutex(&dev.queue_api_mutex, vkd, dev.device) catch |err| return h.logAndMapSyncError("matmul.p021_out.deviceWaitIdle", err);

                if (global_buf_ctx) |buf_ctx| {
                    if (buf_ctx.getTensorBuffer(dst)) |dst_gpu_buf| {
                        const dst_offset = buf_ctx.getTensorOffset(dst);
                        var output_sample: [8]f32 = undefined;

                        buffer.bufferRead(dst_gpu_buf, dst_offset, std.mem.asBytes(&output_sample).ptr, 8 * 4) catch |err| {
                            context_mod.ctx_begin(subctx, dev.device, vkd) catch |begin_err| {
                                std.log.err("[P021_OUT] ctx_begin failed after read error: {s}", .{@errorName(begin_err)});
                            };
                            return h.logAndMapSyncError("matmul.p021_out.read", err);
                        };

                        std.debug.print("[P021_OUT] First 8 values: ", .{});
                        for (output_sample) |val| std.debug.print("{d:.6} ", .{val});
                        std.debug.print("\n", .{});

                        const all_zero = for (output_sample) |val| {
                            if (val != 0.0) break false;
                        } else true;

                        if (all_zero) {
                            std.debug.print("[P021_OUT] *** WARNING: All output values are ZERO! ***\n", .{});
                        }

                        // Restart context
                        context_mod.ctx_begin(subctx, dev.device, vkd) catch |err| return h.logAndMapSyncError("matmul.p021_out.ctx_begin", err);
                    }
                }
            }

            // Optional correctness spot-check for the p021 mat-vec fastpath.
            // This reads back a small slice and compares against a CPU reference dot product.
            // Enabled only for debugging because it synchronizes the device.
            const trace_p021_check_once = struct {
                var count: u32 = 0;
            };
            if (trace_p021_check_once.count < 4 and ctx.trace.check_p021) {
                trace_p021_check_once.count += 1;

                const trace_p021_dbg_once = struct {
                    var printed: bool = false;
                    var printed_a: bool = false;
                };

                // IMPORTANT: The op implementations record into the compute command buffer;
                // the buffer is submitted later by the graph runner. For readback-based
                // spot-checks we must explicitly end+submit+sync here, otherwise we will
                // read stale/undefined contents (often all zeros) and misdiagnose.
                const trace_dev2 = ctx.device orelse return OpError.NoDevice;
                const vkd2 = trace_dev2.vkd orelse return OpError.NoDevice;
                const compute_ctx2 = ctx.compute_ctx orelse return OpError.NoDevice;

                context_mod.ctx_end(compute_ctx2, vkd2) catch |err| return h.logAndMapSyncError("matmul.p021_check.ctx_end", err);
                context_mod.execute_staging_inputs(compute_ctx2);
                context_mod.submit(compute_ctx2, .null_handle, vkd2, trace_dev2.compute_queue.queue) catch |err| return h.logAndMapSyncError("matmul.p021_check.submit", err);
                context_mod.deviceWaitIdleSerializedWithMutex(&trace_dev2.queue_api_mutex, vkd2, trace_dev2.device) catch |err| return h.logAndMapSyncError("matmul.p021_check.deviceWaitIdle", err);
                context_mod.ctx_begin(compute_ctx2, trace_dev2.device, vkd2) catch |err| return h.logAndMapSyncError("matmul.p021_check.ctx_begin", err);
                context_mod.sync_buffers(null, compute_ctx2, false, vkd2) catch |err| return h.logAndMapSyncError("matmul.p021_check.sync_buffers", err);

                if (buffer_context.getGlobalContext()) |buf_ctx| {
                    const buf_a = buf_ctx.getTensorBuffer(s0) orelse return;
                    const buf_b = buf_ctx.getTensorBuffer(s1) orelse return;
                    const buf_d = buf_ctx.getTensorBuffer(dst) orelse return;

                    const base_a: u64 = buf_ctx.getTensorOffset(s0) + @as(u64, @intCast(s0.view_offs));
                    const base_b: u64 = buf_ctx.getTensorOffset(s1) + @as(u64, @intCast(s1.view_offs));
                    const base_d: u64 = buf_ctx.getTensorOffset(dst) + @as(u64, @intCast(dst.view_offs));

                    const K: usize = @intCast(ne00);
                    const M: usize = @intCast(ne01);
                    const channels_x: usize = @intCast(ne02);
                    const channels_y: usize = @intCast(ne12);
                    const gqa: usize = if (channels_x != 0) (channels_y / channels_x) else 1;

                    if (channels_x == 0 or channels_y == 0 or M == 0 or K == 0) return;

                    // Choose a non-trivial sample (cy,m) so the check is informative.
                    // Some early decode paths can produce zeros for certain channels/rows.
                    const cy_limit: usize = @min(channels_y, 4);
                    const probe_ms = [_]usize{ 0, 17, 123, if (M > 0) (M - 1) else 0 };

                    var picked_cy: ?usize = null;
                    var picked_m: usize = 0;
                    var picked_b_norm1: f32 = 0;
                    var picked_a_norm1: f32 = 0;

                    // Scratch buffers reused across probes.
                    const host_b = ctx.allocator.alloc(f32, K) catch |err| {
                        std.log.debug("matmul.p021_check: alloc host_b skipped: {s}", .{@errorName(err)});
                        return;
                    };
                    defer ctx.allocator.free(host_b);
                    const host_a = ctx.allocator.alloc(f16, K) catch |err| {
                        std.log.debug("matmul.p021_check: alloc host_a skipped: {s}", .{@errorName(err)});
                        return;
                    };
                    defer ctx.allocator.free(host_a);

                    for (0..cy_limit) |cy_probe| {
                        const cx_probe: usize = if (gqa != 0) (cy_probe / gqa) else 0;
                        if (cx_probe >= channels_x) continue;

                        const b_off = base_b + @as(u64, @intCast(cy_probe)) * @as(u64, @intCast(s1.strides[2]));
                        buffer.bufferRead(buf_b, b_off, @ptrCast(host_b.ptr), @as(u64, @intCast(K * @sizeOf(f32)))) catch |err| return h.logAndMapSyncError("matmul.p021_check.read_b", err);

                        var b_norm1: f32 = 0;
                        var b_min: f32 = host_b[0];
                        var b_max: f32 = host_b[0];
                        for (host_b) |v| b_norm1 += @abs(v);

                        if (!trace_p021_dbg_once.printed and cy_probe == 0 and b_norm1 < 1e-6) {
                            trace_p021_dbg_once.printed = true;
                            for (host_b) |v| {
                                b_min = @min(b_min, v);
                                b_max = @max(b_max, v);
                            }
                            std.debug.print(
                                "p021-check dbg: B(Q) near-zero? base_b={} view_offs={} stride0={} stride2={} b_off={} b_norm1={d:.6} b_min={d:.6} b_max={d:.6} b0=[{d:.6},{d:.6},{d:.6},{d:.6}]\n",
                                .{ base_b, s1.view_offs, s1.strides[0], s1.strides[2], b_off, b_norm1, b_min, b_max, host_b[0], host_b[1], host_b[2], host_b[3] },
                            );
                        }
                        if (b_norm1 < 1e-6) continue;

                        for (probe_ms) |m_probe| {
                            if (m_probe >= M) continue;
                            const a_off = base_a +
                                @as(u64, @intCast(m_probe)) * @as(u64, @intCast(s0.strides[1])) +
                                @as(u64, @intCast(cx_probe)) * @as(u64, @intCast(s0.strides[2]));
                            buffer.bufferRead(buf_a, a_off, @ptrCast(host_a.ptr), @as(u64, @intCast(K * @sizeOf(f16)))) catch |err| return h.logAndMapSyncError("matmul.p021_check.read_a", err);

                            var a_norm1: f32 = 0;
                            for (host_a) |v| a_norm1 += @abs(@as(f32, v));

                            if (!trace_p021_dbg_once.printed_a and b_norm1 >= 1e-6 and a_norm1 < 1e-6) {
                                trace_p021_dbg_once.printed_a = true;
                                var a_min: f32 = @as(f32, host_a[0]);
                                var a_max: f32 = @as(f32, host_a[0]);
                                for (host_a) |v| {
                                    const fv: f32 = @as(f32, v);
                                    a_min = @min(a_min, fv);
                                    a_max = @max(a_max, fv);
                                }
                                const s0_view_src_ptr: usize = if (s0.view_src) |vs| @intFromPtr(vs) else 0;
                                const s0_view_src2_ptr: usize = if (s0.view_src) |vs| if (vs.view_src) |vs2| @intFromPtr(vs2) else 0 else 0;

                                std.debug.print(
                                    "p021-check dbg: A(K) near-zero? op0={} base_a={} view_offs={} stride1={} stride2={} a_off={} a_norm1={d:.6} a_min={d:.6} a_max={d:.6} a0=[{d:.6},{d:.6},{d:.6},{d:.6}] (cy={} cx={} m={}) | buf_a={x} buf_b={x} buf_d={x} | s0_ptr={x} s0_view_src={x} s0_view_src2={x}\n",
                                    .{
                                        @backingInt(s0.op),
                                        base_a,
                                        s0.view_offs,
                                        s0.strides[1],
                                        s0.strides[2],
                                        a_off,
                                        a_norm1,
                                        a_min,
                                        a_max,
                                        @as(f32, host_a[0]),
                                        @as(f32, host_a[1]),
                                        @as(f32, host_a[2]),
                                        @as(f32, host_a[3]),
                                        cy_probe,
                                        cx_probe,
                                        m_probe,
                                        @backingInt(buf_a.buffer),
                                        @backingInt(buf_b.buffer),
                                        @backingInt(buf_d.buffer),
                                        @intFromPtr(s0),
                                        s0_view_src_ptr,
                                        s0_view_src2_ptr,
                                    },
                                );
                            }
                            if (a_norm1 < 1e-6) continue;

                            picked_cy = cy_probe;
                            picked_m = m_probe;
                            picked_b_norm1 = b_norm1;
                            picked_a_norm1 = a_norm1;
                            break;
                        }

                        if (picked_cy != null) break;
                    }

                    const cy = picked_cy orelse {
                        std.debug.print(
                            "p021-check #{d}: shader={s} K={} M={} channels_x={} channels_y={} (could not find non-zero probe)\n",
                            .{ trace_p021_check_once.count, p.name, K, M, channels_x, channels_y },
                        );
                        return;
                    };
                    const m = picked_m;
                    const cx: usize = if (gqa != 0) (cy / gqa) else 0;

                    // CPU dot for comparison (only f16/f32 path; quantized A not supported here)
                    var out_cpu: f32 = 0;
                    var i: usize = 0;
                    while (i < K) : (i += 1) {
                        out_cpu += @as(f32, host_a[i]) * host_b[i];
                    }

                    // Read GPU output for dst[m, cy]
                    const dst_off = base_d +
                        @as(u64, @intCast(m)) * @as(u64, @intCast(dst.strides[0])) +
                        @as(u64, @intCast(cy)) * @as(u64, @intCast(dst.strides[1]));
                    var out_gpu: f32 = 0;
                    buffer.bufferRead(buf_d, dst_off, @ptrCast(&out_gpu), @sizeOf(f32)) catch |err| return h.logAndMapSyncError("matmul.p021_check.read_d", err);

                    const diff = @abs(out_gpu - out_cpu);
                    std.debug.print(
                        "p021-check: cy={} cx={} m={} K={} b_norm1={d:.6} a_norm1={d:.6} gpu={d:.6} cpu={d:.6} diff={d:.6}\n",
                        .{ cy, cx, m, K, picked_b_norm1, picked_a_norm1, out_gpu, out_cpu, diff },
                    );
                }
            }
            return;
        }

        // For non-permuted mat-vec path: choose the appropriate mat-vec pipeline.
        // Use specialized quantized mat-vec for contiguous weights when available.
        const s0_contig = isDim01ContiguousTensor(s0);
        const s1_contig = isDim01ContiguousTensor(s1);
        const dst_contig = isDim01ContiguousTensor(dst);

        const use_nc_path = shouldUseMatVecNcPath(s0, s1, dst, src0_type, src1_type, dst_type);

        // DEBUG: Trace logits operation path selection
        if (debug_logits_regular and ne01 == 151936) {
            const s0_name = std.mem.sliceTo(&s0.name, 0);
            const s1_name = std.mem.sliceTo(&s1.name, 0);
            const dst_name = std.mem.sliceTo(&dst.name, 0);
            std.debug.print("DEBUG_LOGITS_PATH: s0='{s}' s1='{s}' dst='{s}'\n", .{ s0_name, s1_name, dst_name });
            std.debug.print("DEBUG_LOGITS_PATH: s1.op={}\n", .{s1.op});
            if (s1.src[0]) |src| {
                const src0_name = std.mem.sliceTo(&src.name, 0);
                std.debug.print("DEBUG_LOGITS_PATH: s1.src[0]='{s}' op={}\n", .{ src0_name, src.op });
            }
            if (s1.src[1]) |src| {
                const src1_name = std.mem.sliceTo(&src.name, 0);
                std.debug.print("DEBUG_LOGITS_PATH: s1.src[1]='{s}' op={}\n", .{ src1_name, src.op });
            }
            std.debug.print("DEBUG_LOGITS_PATH: s0_type={} s1_type={} dst_type={}\n", .{ src0_type, src1_type, dst_type });
            std.debug.print("DEBUG_LOGITS_PATH: s0_contig={} s1_contig={} dst_contig={} use_nc_path={}\n", .{ s0_contig, s1_contig, dst_contig, use_nc_path });
            std.debug.print("DEBUG_LOGITS_PATH: s0.dims=[{},{},{},{}] s0.strides=[{},{},{},{}]\n", .{
                s0.dims[0],    s0.dims[1],    s0.dims[2],    s0.dims[3],
                s0.strides[0], s0.strides[1], s0.strides[2], s0.strides[3],
            });
            // For Q6_K: expected strides[0]=210 bytes (one block), strides[1]=num_blocks_in_row*210
            const q6k_blocks_per_row: i64 = @divTrunc(s0.dims[0], 256); // 4096/256=16
            const q6k_expected_stride1: i64 = q6k_blocks_per_row * 210; // 16*210=3360
            std.debug.print("DEBUG_Q6K_STRIDE: expected_stride[1]={} actual_stride[1]={} MATCH={}\n", .{
                q6k_expected_stride1,
                s0.strides[1],
                q6k_expected_stride1 == s0.strides[1],
            });
            std.debug.print("DEBUG_LOGITS_PATH: s1.dims=[{},{},{},{}] s1.strides=[{},{},{},{}]\n", .{
                s1.dims[0],    s1.dims[1],    s1.dims[2],    s1.dims[3],
                s1.strides[0], s1.strides[1], s1.strides[2], s1.strides[3],
            });
            std.debug.print("DEBUG_LOGITS_PATH: dst.dims=[{},{},{},{}] dst.strides=[{},{},{},{}]\n", .{
                dst.dims[0],    dst.dims[1],    dst.dims[2],    dst.dims[3],
                dst.strides[0], dst.strides[1], dst.strides[2], dst.strides[3],
            });
        }

        // DEBUG: Show which shader pipeline was selected for logits
        if (ne01 == 151936 and ctx.trace.verify_weights) {
            // Verify weight data exists on CPU and try to read back from GPU
            if (s0.data) |cpu_data| {
                const cpu_bytes: [*]const u8 = @ptrCast(cpu_data);
                std.debug.print("DEBUG_WEIGHT_VERIFY: CPU data first 8 bytes: {x:0>2} {x:0>2} {x:0>2} {x:0>2} {x:0>2} {x:0>2} {x:0>2} {x:0>2}\n", .{
                    cpu_bytes[0],
                    cpu_bytes[1],
                    cpu_bytes[2],
                    cpu_bytes[3],
                    cpu_bytes[4],
                    cpu_bytes[5],
                    cpu_bytes[6],
                    cpu_bytes[7],
                });

                // Try to read back from GPU buffer to verify upload
                if (ctx.trace.verify_gpu_weights) {
                    if (buffer_context.getGlobalContext()) |buf_ctx| {
                        if (buf_ctx.getTensorBuffer(s0)) |gpu_buf| {
                            const offset: u64 = buf_ctx.getTensorOffset(s0);
                            var gpu_bytes: [8]u8 = undefined;
                            buffer.bufferRead(gpu_buf, offset, &gpu_bytes, 8) catch |err| {
                                std.debug.print("DEBUG_GPU_READ: Failed to read GPU buffer: {}\n", .{err});
                                return OpError.SyncFailed;
                            };
                            std.debug.print("DEBUG_GPU_VERIFY: GPU data first 8 bytes: {x:0>2} {x:0>2} {x:0>2} {x:0>2} {x:0>2} {x:0>2} {x:0>2} {x:0>2}\n", .{
                                gpu_bytes[0], gpu_bytes[1], gpu_bytes[2], gpu_bytes[3],
                                gpu_bytes[4], gpu_bytes[5], gpu_bytes[6], gpu_bytes[7],
                            });
                            const match = std.mem.eql(u8, cpu_bytes[0..8], &gpu_bytes);
                            std.debug.print("DEBUG_GPU_VERIFY: CPU==GPU: {}\n", .{match});
                        }
                    }
                }
            } else {
                std.debug.print("DEBUG_WEIGHT_VERIFY: CPU data is NULL!\n", .{});
            }

            // Also check input tensor (s1) - should have CPU data or be null (GPU-only)
            std.debug.print("DEBUG_INPUT_VERIFY: s1.data={?*} type={} dims=[{},{},{},{}]\n", .{
                s1.data,
                s1.type_,
                s1.dims[0],
                s1.dims[1],
                s1.dims[2],
                s1.dims[3],
            });
            const name_len = std.mem.indexOf(u8, &s1.name, &[_]u8{0}) orelse s1.name.len;
            std.debug.print("DEBUG_INPUT_SRC: s1.op={} s1.name={s}\n", .{
                s1.op,
                s1.name[0..name_len],
            });

            if (s1.data) |input_data| {
                const input_f32: [*]const f32 = @ptrCast(@alignCast(input_data));
                std.debug.print("DEBUG_INPUT_VERIFY: CPU first 8 f32 values: ", .{});
                const count: usize = @min(@as(usize, @intCast(ne10)), 8);
                for (0..count) |i| {
                    std.debug.print("{d:.4} ", .{input_f32[i]});
                }
                std.debug.print("\n", .{});
            }

            // Read back GPU input tensor to verify what the shader actually sees
            if (ctx.trace.verify_gpu_input) {
                if (buffer_context.getGlobalContext()) |buf_ctx| {
                    if (buf_ctx.getTensorBuffer(s1)) |gpu_input_buf| {
                        const input_offset: u64 = buf_ctx.getTensorOffset(s1);
                        const read_count: usize = @min(@as(usize, @intCast(ne10)), 16);
                        var gpu_input_f32: [16]f32 = undefined;
                        const byte_slice = std.mem.sliceAsBytes(gpu_input_f32[0..read_count]);
                        buffer.bufferRead(gpu_input_buf, input_offset, byte_slice.ptr, read_count * @sizeOf(f32)) catch |err| {
                            std.debug.print("DEBUG_GPU_INPUT_READ: Failed to read GPU input buffer: {}\n", .{err});
                            return OpError.SyncFailed;
                        };
                        std.debug.print("DEBUG_GPU_INPUT: buffer={x} offset={} tensor_ptr={x} First {} f32: ", .{ @intFromPtr(gpu_input_buf), input_offset, @intFromPtr(s1), read_count });
                        for (0..read_count) |i| {
                            std.debug.print("{d:.4} ", .{gpu_input_f32[i]});
                        }
                        std.debug.print("\n", .{});

                        // Check for NaN/Inf
                        var has_nan = false;
                        var has_inf = false;
                        for (0..read_count) |i| {
                            if (std.math.isNan(gpu_input_f32[i])) has_nan = true;
                            if (std.math.isInf(gpu_input_f32[i])) has_inf = true;
                        }
                        std.debug.print("DEBUG_GPU_INPUT: has_nan={} has_inf={}\n", .{ has_nan, has_inf });
                    }
                }
            }
        }

        const K = ne00;
        const cols: u32 = @intCast(ne11);

        // For NC path: compute strides in vendor format (elements for f16, bytes/sizeof for others)
        // NOTE: These will be recalculated later if using scratch buffers
        var row_stride_x = if (use_nc_path) @as(u32, @intCast(s0.strides[1] / @sizeOf(f16))) else 0;
        var channel_stride_x = if (use_nc_path) @as(u32, @intCast(s0.strides[2] / @sizeOf(f16))) else 0;
        var channel_stride_y = if (use_nc_path) @as(u32, @intCast(s1.strides[2] / @sizeOf(f32))) else 0;
        var nb03 = if (use_nc_path) @as(u32, @intCast(s0.strides[3] / @sizeOf(f16))) else 0;
        var nb13 = if (use_nc_path) @as(u32, @intCast(s1.strides[3] / @sizeOf(f32))) else 0;
        var nb23 = if (use_nc_path) @as(u32, @intCast(dst.strides[3] / @sizeOf(f32))) else 0;
        const channel_x_divisor = if (use_nc_path) @as(u32, @intCast(@divTrunc(ne12, ne02))) else 0;

        // Special handling for non-contiguous tensors: scratch copy into contiguous buffers.
        var s0_temp: graph.GgmlTensor = undefined;
        var s1_temp: graph.GgmlTensor = undefined;
        var dst_temp: graph.GgmlTensor = undefined;
        var have_s0_temp = false;
        var have_s1_temp = false;
        var have_dst_temp = false;

        defer {
            if (global_buf_ctx) |buf_ctx| {
                if (have_dst_temp) buf_ctx.deferFreeTensorBuffer(&dst_temp);
                if (have_s1_temp) buf_ctx.deferFreeTensorBuffer(&s1_temp);
                if (have_s0_temp) buf_ctx.deferFreeTensorBuffer(&s0_temp);
            }
        }

        // Determine batch_n_mode early to select correct NUM_COLS
        // batch_n_mode: when ne11 > 1, process all columns in one workgroup (requires ne12*ne13==1)
        // GGML_DISABLE_BATCH_N: Force disable batching for testing
        const will_use_batch_n_mode = (!ctx.trace.disable_batch_n) and (ne11 > 1 and ne12 * ne13 == 1);

        // DEBUG: Log KQ matmul path selection
        if (ctx.trace.check_kq_matmul and ne00 == 128 and ne01 == 5) {
            std.debug.print("[KQ_PATH] use_nc_path={} will_use_batch_n_mode={} ne11={} ne12={} ne13={}\n", .{
                use_nc_path, will_use_batch_n_mode, ne11, ne12, ne13,
            });
            std.debug.print("[KQ_PATH] s0_contig={} s1_contig={} dst_contig={}\n", .{
                s0_contig, s1_contig, dst_contig,
            });
        }

        // Get pipeline for mat-vec operation
        // When batch_n_mode=true: use min(ne11, 8) columns (shader processes all columns in one workgroup)
        // When batch_n_mode=false: use 1 column (each workgroup processes one column)
        const n_cols_for_pipeline: u32 = if (will_use_batch_n_mode)
            @min(cols, ops.MUL_MAT_VEC_MAX_COLS)
        else
            1;

        if (src1_type == .q8_1 and (use_nc_path or dst_type != .f32 or !s1.is_contiguous() or
            !mmvqLegal(dev, src0_type, @intCast(ne10)))) return OpError.NoPipeline;
        var effective_src1_type = src1_type;
        const can_q8_1_base = !use_nc_path and
            global_buf_ctx != null and
            src1_type == .f32 and
            dst_type == .f32 and
            s1.is_contiguous() and
            canTryMmvq(dev, @intCast(ne01), @intCast(ne11), @intCast(ne10), src0_type) and
            q8_1X4SupportsElements(tensorNElements(s1)) and
            @mod(ne11 * ne10, 4) == 0;
        const can_try_mmvq = can_q8_1_base and shouldUseMmvq(dev, @intCast(ne01), @intCast(ne11), @intCast(ne10), src0_type);
        var cached_q8_vec_pip: ?*pipeline.VkPipeline = null;
        var cached_q8_quant_pip: ?*pipeline.VkPipeline = null;
        if (can_try_mmvq) {
            const probed_vec = getPipelineForMulMatVecWithOverride(ctx, src0_type, .q8_1, dst_type, n_cols_for_pipeline, @intCast(ne0), @intCast(ne00), .{});
            if (probed_vec != null) {
                if (getPipelineForQuantizeQ8_1(ctx)) |probed_quant| {
                    effective_src1_type = .q8_1;
                    cached_q8_vec_pip = probed_vec;
                    cached_q8_quant_pip = probed_quant;
                }
            }
        }

        const p_vec = if (use_nc_path)
            getPipelineForMulMatVecNC(ctx, src0_type, src1_type) orelse {
                std.debug.print("ERROR: getMulMatVecNC returned null! src0_type={} src1_type={}\n", .{ src0_type, src1_type });
                return OpError.NoPipeline;
            }
        else if (cached_q8_vec_pip) |p|
            p
        else
            getPipelineForMulMatVecWithOverride(ctx, src0_type, effective_src1_type, dst_type, n_cols_for_pipeline, @intCast(ne0), @intCast(ne00), .{}) orelse {
                std.debug.print("ERROR: getMulMatVec returned null! src0_type={} src1_type={} dst_type={} n_cols_requested={}\n", .{ src0_type, effective_src1_type, dst_type, n_cols_for_pipeline });
                return OpError.NoPipeline;
            };

        // DEBUG: Log KQ matmul pipeline selection
        if (ctx.trace.check_kq_matmul and ne00 == 128 and ne01 == 5) {
            const pipeline_path = if (use_nc_path) "NC" else "REGULAR";
            std.debug.print("[KQ_PIPELINE] Using {s} matvec path, n_cols_for_pipeline={}\n", .{
                pipeline_path, n_cols_for_pipeline,
            });
        }

        var s0_buf = getBufferInfo(s0, dev);
        var s1_buf = getBufferInfo(s1, dev);
        var dst_buf = getBufferInfo(dst, dev);

        var use_scratch = false;
        var copy_back_dst = false;
        var need_regular_pre_dispatch_sync = false;
        var regular_x_reuse_pending = false;
        var regular_y_reuse_pending = false;
        var regular_z_reuse_pending = false;
        var used_regular_x_scratch = false;
        var used_regular_y_scratch = false;
        var used_regular_z_scratch = false;
        var regular_dst_scratch_buf: ?*buffer.VkBuffer = null;
        var regular_dst_scratch_size: u64 = 0;
        if (use_nc_path and global_buf_ctx != null) {
            // CRITICAL FIX: Only use scratch buffers for CPU tensors that need GPU upload
            // For GPU tensors (s0.buffer != null means already on GPU), use NC shader directly
            // with the proper strides - no need for scratch copy
            const buf_ctx = global_buf_ctx.?;
            const s0_on_gpu = buf_ctx.getTensorBuffer(s0) != null;
            const s1_on_gpu = buf_ctx.getTensorBuffer(s1) != null;
            use_scratch = !s0_on_gpu and !s1_on_gpu;

            if (!use_scratch and (s0_on_gpu or s1_on_gpu)) {
                // GPU tensors: NC shader will use original buffers with non-contiguous strides
                // No scratch needed - strides already calculated correctly from s0/s1
            } else if (use_scratch) {
                recordMatVecNcCpuUploadRoute(s0.dims[0] > 0, s1.dims[0] > 0, dst.dims[0] > 0);

                // CPU tensors: need scratch buffers and CPU-to-GPU upload
                // Create contiguous scratch versions for src0/src1/dst
                s0_temp = makeContigScratch(s0);
                s1_temp = makeContigScratch(s1);
                dst_temp = makeContigScratch(dst);

                s0_temp.buffer = null;
                s1_temp.buffer = null;
                dst_temp.buffer = null;

                if (s0_temp.dims[0] > 0) {
                    const s0_temp_buf = buf_ctx.allocateScratchForTensor(&s0_temp) catch |err| return h.logAndMapAllocError("mul_mat.s0_temp_alloc", err);
                    have_s0_temp = true;
                    if (s0.data) |src_ptr| {
                        // Write directly instead of allocateAndUpload so stack `&s0_temp` never enters `uploaded_params`/`tensor_owner`.
                        const s0_bytes: u64 = @intCast(s0_temp.nbytes());
                        if (s0_bytes > 0) {
                            buffer.bufferWrite(s0_temp_buf, 0, @ptrCast(src_ptr), s0_bytes) catch |err| return h.logAndMapSyncError("mul_mat.s0_temp_upload", err);
                        }
                    }
                }
                if (s1_temp.dims[0] > 0) {
                    const s1_temp_buf = buf_ctx.allocateScratchForTensor(&s1_temp) catch |err| return h.logAndMapAllocError("mul_mat.s1_temp_alloc", err);
                    have_s1_temp = true;
                    if (s1.data) |src_ptr| {
                        const s1_bytes: u64 = @intCast(s1_temp.nbytes());
                        if (s1_bytes > 0) {
                            buffer.bufferWrite(s1_temp_buf, 0, @ptrCast(src_ptr), s1_bytes) catch |err| return h.logAndMapSyncError("mul_mat.s1_temp_upload", err);
                        }
                    }
                }
                if (dst_temp.dims[0] > 0) {
                    _ = buf_ctx.allocateScratchForTensor(&dst_temp) catch |err| return h.logAndMapAllocError("mul_mat.dst_temp_alloc", err);
                    have_dst_temp = true;
                }

                s0_buf = getBufferInfo(&s0_temp, dev);
                s1_buf = getBufferInfo(&s1_temp, dev);
                dst_buf = getBufferInfo(&dst_temp, dev);

                // CRITICAL FIX: Recalculate strides from scratch buffers (contiguous layout)
                // The shader operates on scratch buffers, so it needs their strides, not the original tensor strides!
                row_stride_x = @as(u32, @intCast(s0_temp.strides[1] / @sizeOf(f16)));
                channel_stride_x = @as(u32, @intCast(s0_temp.strides[2] / @sizeOf(f16)));
                channel_stride_y = @as(u32, @intCast(s1_temp.strides[2] / @sizeOf(f32)));
                nb03 = @as(u32, @intCast(s0_temp.strides[3] / @sizeOf(f16)));
                nb13 = @as(u32, @intCast(s1_temp.strides[3] / @sizeOf(f32)));
                nb23 = @as(u32, @intCast(dst_temp.strides[3] / @sizeOf(f32)));
            }
        } else if (!use_nc_path and global_buf_ctx != null and (!s0_contig or !s1_contig or !dst_contig)) {
            // Non-contiguous decode-style views should be copied into contiguous scratch buffers
            // before using the regular mat-vec kernel. The NC kernel is not a generic fallback
            // for permuted tensors.
            recordMatVecRegularNonContigRoute(!s0_contig, !s1_contig, !dst_contig);

            var staged_any = false;

            if (!s0_contig) {
                s0_temp = makeContigScratch(s0);
                const scratch_size: u64 = @intCast(s0_temp.nbytes());
                const reuse_existing_x = ctx.prealloc_x != null and ctx.prealloc_x.?.size >= scratch_size;
                const scratch_buf = try ensureMulMatXScratchBuffer(ctx, scratch_size);
                if (reuse_existing_x and ctx.prealloc_x_need_sync) {
                    regular_x_reuse_pending = true;
                }

                const x_stage_timer = startMatVecScratchStatsTimer(ctx);
                try dispatchCopyToScratchBuffer(ctx, s0, &s0_temp, scratch_buf, scratch_size);
                recordMatVecRegularXStageTime(x_stage_timer);
                s0_buf = descriptorInfoFromSubbuffer(scratch_buf, 0, scratch_size);
                staged_any = true;
                need_regular_pre_dispatch_sync = true;
                used_regular_x_scratch = true;
            }

            if (!s1_contig and effective_src1_type != .q8_1) {
                s1_temp = makeContigScratch(s1);
                const scratch_size: u64 = @intCast(s1_temp.nbytes());
                const reuse_existing_y = ctx.prealloc_y != null and ctx.prealloc_y.?.size >= scratch_size;
                const scratch_buf = try ensureMulMatYScratchBuffer(ctx, scratch_size);
                if (reuse_existing_y and ctx.prealloc_y_need_sync) {
                    regular_y_reuse_pending = true;
                }

                ctx.clearPreallocYCache();
                try dispatchCopyToScratchBuffer(ctx, s1, &s1_temp, scratch_buf, scratch_size);
                s1_buf = descriptorInfoFromSubbuffer(scratch_buf, 0, scratch_size);
                staged_any = true;
                need_regular_pre_dispatch_sync = true;
                used_regular_y_scratch = true;
            }

            if (!dst_contig) {
                dst_temp = makeContigScratch(dst);
                regular_dst_scratch_size = @intCast(dst_temp.nbytes());
                const reuse_existing_z = ctx.prealloc_z != null and ctx.prealloc_z.?.size >= regular_dst_scratch_size;
                const scratch_buf = try ensureMulMatZScratchBuffer(ctx, regular_dst_scratch_size);
                if (reuse_existing_z and ctx.prealloc_z_need_sync) {
                    regular_z_reuse_pending = true;
                }

                regular_dst_scratch_buf = scratch_buf;
                dst_buf = descriptorInfoFromSubbuffer(scratch_buf, 0, regular_dst_scratch_size);
                copy_back_dst = true;
                need_regular_pre_dispatch_sync = need_regular_pre_dispatch_sync or regular_z_reuse_pending;
                used_regular_z_scratch = true;
            }

            use_scratch = staged_any or copy_back_dst;
        }

        if (cached_q8_quant_pip) |q8_pip| {
            recordMatVecRegularQ8_1QuantizedY();

            s1_temp = makeContigScratchAsType(s1, .Q8_1);
            const scratch_size: u64 = @intCast(s1_temp.nbytes());
            const s1_src_info = s1_buf;
            const s1_src_size: u64 = @intCast(s1.nbytes());
            const reuse_q8_1 = canReusePreallocYQ8_1(ctx, s1, s1_src_info, s1_src_size, scratch_size, q8_pip);
            const reuse_existing_y = ctx.prealloc_y != null and ctx.prealloc_y.?.size >= scratch_size;
            const scratch_buf = try ensureMulMatYScratchBuffer(ctx, scratch_size);
            if (!reuse_q8_1) {
                if (reuse_existing_y and ctx.prealloc_y_need_sync) {
                    regular_y_reuse_pending = true;
                }

                if (need_regular_pre_dispatch_sync) {
                    recordMatVecRegularPreDispatchSyncCollapsed();
                }

                const quantize_timer = startMatVecScratchStatsTimer(ctx);
                try dispatchQuantizeQ8_1ToScratchBuffer(ctx, s1, scratch_buf, scratch_size);
                recordMatVecRegularQ8_1QuantizeTime(quantize_timer);
                recordPreallocYQ8_1(ctx, s1, s1_src_info, s1_src_size, scratch_size, q8_pip);
                need_regular_pre_dispatch_sync = true;
                used_regular_y_scratch = true;
            }
            s1_buf = descriptorInfoFromSubbuffer(scratch_buf, 0, scratch_size);
            use_scratch = true;
        }

        if (!use_nc_path and need_regular_pre_dispatch_sync) {
            const sync_timer = startMatVecScratchStatsTimer(ctx);
            context_mod.sync_buffers(null, ctx.compute_ctx orelse return OpError.NoDevice, false, dev.vkd orelse return OpError.NoDevice) catch |err| return h.logAndMapSyncError("matmul.regular_pre_sync", err);
            const sync_elapsed_ns = if (sync_timer) |t| t.read() else 0;
            recordMatVecRegularPreDispatchSyncTime(null);
            matvec_scratch_stats.regular_pre_dispatch_sync_ns += sync_elapsed_ns;

            if (regular_x_reuse_pending) {
                recordMatVecRegularXReuseSyncTime(null);
                matvec_scratch_stats.regular_x_reuse_sync_ns += sync_elapsed_ns;
                ctx.prealloc_x_need_sync = false;
            }
            if (regular_y_reuse_pending) {
                recordMatVecRegularYReuseSyncTime(null);
                matvec_scratch_stats.regular_y_reuse_sync_ns += sync_elapsed_ns;
                ctx.prealloc_y_need_sync = false;
            }
            if (regular_z_reuse_pending) {
                recordMatVecRegularZReuseSyncTime(null);
                matvec_scratch_stats.regular_z_reuse_sync_ns += sync_elapsed_ns;
                ctx.prealloc_z_need_sync = false;
            }
        }

        // Build push constants based on path (NC or regular)
        if (use_nc_path) {
            recordMatVecNcDirectRoute();
            // NC path: use MatVecNcPushConstants with row/channel strides
            const pc = push_constants.MatVecNcPushConstants{
                .ncols_x = @intCast(K),
                .nrows_x = @intCast(ne01),
                .row_stride_x = row_stride_x,
                .channel_stride_x = channel_stride_x,
                .channel_stride_y = channel_stride_y,
                .channel_x_divisor = channel_x_divisor,
                .ne12 = @intCast(ne12),
                .b_offset = 0,
                .d_offset = 0,
                .nb03 = nb03,
                .nb13 = nb13,
                .nb23 = nb23,
                .fusion_flags = 0,
            };

            var descriptor_infos = [_]vk.DescriptorBufferInfo{
                s0_buf,
                s1_buf,
                dst_buf,
                dst_buf, // Fuse0 (unused)
                dst_buf, // Fuse1 (unused)
            };

            const elements = matVecNcDispatchElements(ne01, ne03, ne12);

            // DEBUG: Log KQ NC push constants
            if (ne00 == 128 and ne01 == 5 and ctx.trace.check_kq_matmul) {
                std.debug.print("[KQ_NC_PC] use_scratch={} ncols_x={} nrows_x={} K={}\n", .{ use_scratch, pc.ncols_x, pc.nrows_x, K });
                std.debug.print("[KQ_NC_PC] row_stride_x={} channel_stride_x={} channel_stride_y={}\n", .{
                    pc.row_stride_x,
                    pc.channel_stride_x,
                    pc.channel_stride_y,
                });
                std.debug.print("[KQ_NC_PC] channel_x_divisor={} ne12={} nb03={} nb13={} nb23={}\n", .{
                    pc.channel_x_divisor,
                    pc.ne12,
                    pc.nb03,
                    pc.nb13,
                    pc.nb23,
                });
                std.debug.print("[KQ_NC_PC] elements=[{},{},{}]\n", .{
                    elements[0],
                    elements[1],
                    elements[2],
                });
                std.debug.print("[KQ_NC_PC] s0.strides=[{},{},{},{}] s1.strides=[{},{},{},{}]\n", .{
                    s0.strides[0],
                    s0.strides[1],
                    s0.strides[2],
                    s0.strides[3],
                    s1.strides[0],
                    s1.strides[1],
                    s1.strides[2],
                    s1.strides[3],
                });
                if (use_scratch) {
                    std.debug.print("[KQ_NC_PC] s0_temp.strides=[{},{},{},{}] s1_temp.strides=[{},{},{},{}]\n", .{
                        s0_temp.strides[0],
                        s0_temp.strides[1],
                        s0_temp.strides[2],
                        s0_temp.strides[3],
                        s1_temp.strides[0],
                        s1_temp.strides[1],
                        s1_temp.strides[2],
                        s1_temp.strides[3],
                    });
                    std.debug.print("[KQ_NC_PC] STRIDE MISMATCH! Should use s0_temp strides but using s0 strides!\n", .{});
                    std.debug.print("[KQ_NC_PC] row_stride_x should be {} but is {}\n", .{
                        s0_temp.strides[1] / @sizeOf(f16),
                        row_stride_x,
                    });
                }
            }

            if (ne01 == 151936) {
                std.debug.print("DEBUG_NC_LOGITS: K={} nrows={} ne12={} ne13={}\n", .{ K, ne01, ne12, ne13 });
                std.debug.print("DEBUG_NC_LOGITS: row_stride_x={} channel_stride_x={} channel_stride_y={} channel_x_divisor={}\n", .{
                    row_stride_x,
                    channel_stride_x,
                    channel_stride_y,
                    channel_x_divisor,
                });
                std.debug.print("DEBUG_NC_LOGITS: elements=[{},{},{}]\n", .{ elements[0], elements[1], elements[2] });
                std.debug.print("DEBUG_NC_LOGITS: s0_offset={} s1_offset={} dst_offset={} use_scratch={}\n", .{ s0_buf.offset, s1_buf.offset, dst_buf.offset, use_scratch });
            }

            try dispatchPipeline(ctx, p_vec, &descriptor_infos, std.mem.asBytes(&pc), elements);

            // DEBUG: Check KQ attention scores for NC path
            if (ne00 == 128 and ne01 == 5 and ne10 == 128 and ne11 == 5 and ctx.trace.check_kq_matmul) {
                const vkd = dev.vkd orelse return OpError.NoDevice;
                const subctx = ctx.compute_ctx orelse return OpError.NoDevice;

                // Force sync
                context_mod.ctx_end(subctx, vkd) catch |err| return h.logAndMapSyncError("matmul.kq_nc.ctx_end", err);
                context_mod.submit(subctx, .null_handle, vkd, dev.compute_queue.queue) catch |err| return h.logAndMapSyncError("matmul.kq_nc.submit", err);
                context_mod.deviceWaitIdleSerializedWithMutex(&dev.queue_api_mutex, vkd, dev.device) catch |err| return h.logAndMapSyncError("matmul.kq_nc.deviceWaitIdle", err);

                // Read KQ scores for tokens 1 and 3 (head 0)
                // KQ tensor: [5, 5, 32, 1] with strides=[4, 20, 100, 3200]
                // Token 1 (dim1=1), head 0: starts at stride[1] * 1 = 20 bytes
                // Token 3 (dim1=3), head 0: starts at stride[1] * 3 = 60 bytes
                if (global_buf_ctx) |buf_ctx| {
                    if (buf_ctx.getTensorBuffer(dst)) |dst_gpu_buf| {
                        const dst_offset = buf_ctx.getTensorOffset(dst);
                        var tok1_scores: [5]f32 = undefined; // 5 KV positions for token 1
                        var tok3_scores: [5]f32 = undefined; // 5 KV positions for token 3

                        const tok1_offset: u64 = dst_offset + 20; // stride[1] * 1
                        const tok3_offset: u64 = dst_offset + 60; // stride[1] * 3

                        buffer.bufferRead(dst_gpu_buf, tok1_offset, std.mem.asBytes(&tok1_scores).ptr, 5 * 4) catch |err| {
                            context_mod.ctx_begin(subctx, dev.device, vkd) catch |begin_err| {
                                std.log.err("[KQ_SCORES_NC] ctx_begin failed after read error: {s}", .{@errorName(begin_err)});
                            };
                            return h.logAndMapSyncError("matmul.kq_nc.read_tok1", err);
                        };
                        buffer.bufferRead(dst_gpu_buf, tok3_offset, std.mem.asBytes(&tok3_scores).ptr, 5 * 4) catch |err| {
                            context_mod.ctx_begin(subctx, dev.device, vkd) catch |begin_err| {
                                std.log.err("[KQ_SCORES_NC] ctx_begin failed after read error: {s}", .{@errorName(begin_err)});
                            };
                            return h.logAndMapSyncError("matmul.kq_nc.read_tok3", err);
                        };

                        std.debug.print("[KQ_SCORES_NC] Token 1 scores (head 0): ", .{});
                        for (tok1_scores) |val| std.debug.print("{d:.6} ", .{val});
                        std.debug.print("\n", .{});

                        std.debug.print("[KQ_SCORES_NC] Token 3 scores (head 0): ", .{});
                        for (tok3_scores) |val| std.debug.print("{d:.6} ", .{val});
                        std.debug.print("\n", .{});

                        if (std.mem.eql(u8, std.mem.asBytes(&tok1_scores), std.mem.asBytes(&tok3_scores))) {
                            std.debug.print("[KQ_SCORES_NC] *** BUG FOUND: Tokens 1 and 3 have IDENTICAL attention scores! ***\n", .{});
                        } else {
                            std.debug.print("[KQ_SCORES_NC] Tokens 1 and 3 have DIFFERENT attention scores (correct)\n", .{});
                        }

                        // Restart context for subsequent operations
                        context_mod.ctx_begin(subctx, dev.device, vkd) catch |err| return h.logAndMapSyncError("matmul.kq_nc.ctx_begin", err);
                    }
                }
            }

            return;
        }

        // Regular (contiguous) mat-vec path using MatVecPushConstants
        // When using scratch buffers, recompute strides for contiguous layout
        // CRITICAL FIX (Bug #18): Use will_use_batch_n_mode instead of raw ne11 > 1 check
        // This ensures we respect GGML_DISABLE_BATCH_N env var and ne12*ne13 condition
        // Vendor: stride_batch_x = batch_n ? 0 : ne00*ne01 (line 7126)
        //         stride_batch_y = batch_n ? ne10 : ne10*ne11 (line 7127)
        //         stride_batch_d = batch_n ? ne20 : ne20*ne21 (line 7128)
        const actual_batch_stride_a = if (use_scratch)
            (if (will_use_batch_n_mode) 0 else @as(u32, @intCast(ne00 * ne01)))
        else
            batch_stride_a_matvec;
        const actual_batch_stride_b = if (use_scratch)
            (if (will_use_batch_n_mode) @as(u32, @intCast(ne10)) else @as(u32, @intCast(ne10 * ne11)))
        else
            batch_stride_b_matvec;
        const actual_batch_stride_d = if (use_scratch)
            (if (will_use_batch_n_mode) @as(u32, @intCast(ne0)) else @as(u32, @intCast(ne0 * ne1)))
        else
            batch_stride_d_matvec;

        // IMPORTANT: Vendor code passes ne10 for both stride_a and stride_b!
        // See vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp:7166
        // They pass: {ne00, ne10, ne10, ne01, ...} for {ncols, stride_a, stride_b, stride_d, ...}
        const vendor_stride_a: u32 = @intCast(ne10);
        const vendor_stride_b: u32 = @intCast(ne10);
        const vendor_stride_d: u32 = @intCast(ne01);

        const pc = push_constants.MatVecPushConstants{
            .ncols = @intCast(K),
            .stride_a = vendor_stride_a, // Vendor uses ne10
            .stride_b = vendor_stride_b, // Vendor uses ne10
            .stride_d = vendor_stride_d, // Vendor uses ne01
            .batch_stride_a = actual_batch_stride_a,
            .batch_stride_b = actual_batch_stride_b,
            .batch_stride_d = actual_batch_stride_d,
            .fusion_flags = 0,
            .ne02 = @intCast(ne02),
            .ne12 = @intCast(ne12),
            .broadcast2 = @intCast(r2),
            .broadcast3 = @intCast(r3),
        };

        var descriptor_infos = [_]vk.DescriptorBufferInfo{
            s0_buf, // Binding 0: weight matrix (A)
            s1_buf, // Binding 1: input vector (B)
            dst_buf, // Binding 2: output vector (D)
            dst_buf, // Binding 3: Fuse0 (unused)
            dst_buf, // Binding 4: Fuse1 (unused)
        };

        // DEBUG: Verify descriptor bindings for logits operation
        if (debug_logits_regular and ne01 == 151936) {
            std.debug.print("DEBUG_LOGITS_DESCRIPTORS: binding0(weight)={} binding1(input)={} binding2(output)={}\n", .{
                descriptor_infos[0].buffer,
                descriptor_infos[1].buffer,
                descriptor_infos[2].buffer,
            });
            std.debug.print("DEBUG_LOGITS_OFFSETS: binding0_off={} binding1_off={} binding2_off={}\n", .{
                descriptor_infos[0].offset,
                descriptor_infos[1].offset,
                descriptor_infos[2].offset,
            });
            std.debug.print("DEBUG_LOGITS_TENSOR_DIMS: s1(input)=[{},{},{},{}] s1_buffer={?*}\n", .{
                s1.dims[0], s1.dims[1], s1.dims[2], s1.dims[3], s1.buffer,
            });
            std.debug.print("DEBUG_LOGITS_VIEW_OFFS: s0.view_offs={} s1.view_offs={} dst.view_offs={}\n", .{
                s0.view_offs,
                s1.view_offs,
                dst.view_offs,
            });
            // Check buffer sizes
            const s1_expected_size = s1.dims[0] * s1.dims[1] * s1.dims[2] * s1.dims[3] * 4; // f32 = 4 bytes
            std.debug.print("DEBUG_LOGITS_BUFFER_SIZE: s1 expected_bytes={} ({}x{}x{}x{} f32)\n", .{
                s1_expected_size,
                s1.dims[0],
                s1.dims[1],
                s1.dims[2],
                s1.dims[3],
            });
            if (global_buf_ctx) |buf_ctx| {
                if (buf_ctx.getTensorBuffer(s1)) |s1_vk_buf| {
                    std.debug.print("DEBUG_LOGITS_BUFFER_SIZE: s1 actual_buffer_size={}\n", .{s1_vk_buf.size});

                    // DEBUG: Read input buffer to check for all-zero values
                    if (ctx.trace.debug_logits_input and ne01 == 151936 and ne11 == 1) {
                        // Decode step: check if logits input is all zeros
                        const s1_offset = buf_ctx.getTensorOffset(s1);
                        var input_sample: [16]f32 = undefined;

                        buffer.bufferRead(s1_vk_buf, s1_offset, std.mem.asBytes(&input_sample).ptr, 16 * 4) catch |err| return h.logAndMapSyncError("matmul.logits_input.read", err);

                        std.debug.print("DEBUG_LOGITS_INPUT: First 16 values: ", .{});
                        for (input_sample) |v| std.debug.print("{d:.4} ", .{v});
                        std.debug.print("\n", .{});

                        const all_zero = for (input_sample) |v| {
                            if (v != 0.0) break false;
                        } else true;

                        if (all_zero) {
                            std.debug.print("DEBUG_LOGITS_INPUT: *** INPUT IS ALL ZEROS! ***\n", .{});
                        }
                    }

                    // DEBUG: Read first 8 f32 values from columns 1 and 3 to check if they're identical
                    if (ctx.trace.debug_input_buffer and ne11 >= 4) {
                        const s1_offset = buf_ctx.getTensorOffset(s1);
                        var col1_data: [8]f32 = undefined;
                        var col3_data: [8]f32 = undefined;

                        // getTensorOffset returns u64, work with u64 throughout
                        const ne10_u64: u64 = @intCast(ne10);
                        const col1_offset: u64 = s1_offset + 1 * ne10_u64 * 4; // Column 1 starts at ne10 elements
                        const col3_offset: u64 = s1_offset + 3 * ne10_u64 * 4; // Column 3 starts at 3*ne10 elements

                        buffer.bufferRead(s1_vk_buf, col1_offset, std.mem.asBytes(&col1_data).ptr, 8 * 4) catch |err| return h.logAndMapSyncError("matmul.input_buf.read_col1", err);
                        buffer.bufferRead(s1_vk_buf, col3_offset, std.mem.asBytes(&col3_data).ptr, 8 * 4) catch |err| return h.logAndMapSyncError("matmul.input_buf.read_col3", err);

                        std.debug.print("DEBUG_INPUT_BUFFER: Column 1 first 8: ", .{});
                        for (col1_data) |v| std.debug.print("{d:.4} ", .{v});
                        std.debug.print("\n", .{});

                        std.debug.print("DEBUG_INPUT_BUFFER: Column 3 first 8: ", .{});
                        for (col3_data) |v| std.debug.print("{d:.4} ", .{v});
                        std.debug.print("\n", .{});

                        if (std.mem.eql(u8, std.mem.asBytes(&col1_data), std.mem.asBytes(&col3_data))) {
                            std.debug.print("DEBUG_INPUT_BUFFER: Columns 1 and 3 are IDENTICAL!\n", .{});
                        } else {
                            std.debug.print("DEBUG_INPUT_BUFFER: Columns 1 and 3 are DIFFERENT\n", .{});
                        }
                    }
                }
            }
        }

        const max_groups_x: u32 = dev.properties.limits.max_compute_work_group_count[0];
        var groups_x: u32 = @intCast(ne01);
        var groups_z: u32 = 1;
        if (groups_x > max_groups_x) {
            groups_z = 64;
            groups_x = @intCast((@as(u64, groups_x) + @as(u64, groups_z) - 1) / @as(u64, groups_z));
        }
        // CRITICAL FIX: Vendor ALWAYS dispatches with Y = ne12 * ne13, regardless of batch_n mode!
        // batch_n only affects batch strides in push constants, NOT dispatch dimensions.
        // See vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp:7183
        const batch_n_mode = will_use_batch_n_mode;
        const elements = [3]u32{ groups_x, @intCast(ne12 * ne13), groups_z };

        // DEBUG: Trace logits operation push constants (regular path)
        if (debug_logits_regular and ne01 == 151936) {
            std.debug.print("DEBUG_LOGITS_REGULAR: pipeline={s} batch_n_mode={}\n", .{ p_vec.name, batch_n_mode });
            std.debug.print("DEBUG_LOGITS_REGULAR: ncols={} stride_a={} stride_b={} stride_d={}\n", .{
                pc.ncols,
                pc.stride_a,
                pc.stride_b,
                pc.stride_d,
            });
            std.debug.print("DEBUG_LOGITS_REGULAR: batch_stride_a={} batch_stride_b={} batch_stride_d={}\n", .{
                pc.batch_stride_a,
                pc.batch_stride_b,
                pc.batch_stride_d,
            });
            std.debug.print("DEBUG_LOGITS_REGULAR: ne02={} ne12={} broadcast2={} broadcast3={}\n", .{
                pc.ne02,
                pc.ne12,
                pc.broadcast2,
                pc.broadcast3,
            });
            std.debug.print("DEBUG_LOGITS_REGULAR: elements=[{},{},{}] use_scratch={}\n", .{ elements[0], elements[1], elements[2], use_scratch });
            std.debug.print("DEBUG_LOGITS_REGULAR: s0_offset={} s1_offset={} dst_offset={}\n", .{ s0_buf.offset, s1_buf.offset, dst_buf.offset });
            std.debug.print("DEBUG_LOGITS_REGULAR: ne00={} ne01={} ne10={} ne11={}\n", .{ ne00, ne01, ne10, ne11 });
            std.debug.print("DEBUG_LOGITS_REGULAR: stride_a should be ne10={} but we pass stride_a={}\n", .{ ne10, pc.stride_a });
        }

        if (ctx.trace.trace_matmul and cols <= 64 and elements[1] <= 64 and matvec_trace_emitted < 8) {
            // Selective tracing for mat-vec: only print small cases to reduce noise.
            std.debug.print(
                "matvec-trace: shader={s} cols={} ncols={} stride_a={} stride_b={} stride_d={} batch_stride_a={} batch_stride_b={} batch_stride_d={} broadcast2={} broadcast3={} groups_x={} groups_z={} src1.off={} dst.off={} elements=({},{},{})\n",
                .{
                    p_vec.name,
                    cols,
                    pc.ncols,
                    pc.stride_a,
                    pc.stride_b,
                    pc.stride_d,
                    pc.batch_stride_a,
                    pc.batch_stride_b,
                    pc.batch_stride_d,
                    pc.broadcast2,
                    pc.broadcast3,
                    elements[0],
                    elements[2],
                    descriptor_infos[1].offset,
                    descriptor_infos[2].offset,
                    elements[0],
                    elements[1],
                    elements[2],
                },
            );
            matvec_trace_emitted += 1;
        }

        // Single dispatch with y-batching: elements[1]=ne11 means shader processes all columns
        // via gl_GlobalInvocationID.y (batch_idx from 0 to ne11-1)
        try dispatchPipeline(ctx, p_vec, &descriptor_infos, std.mem.asBytes(&pc), elements);

        if (copy_back_dst) {
            const scratch_buf = regular_dst_scratch_buf orelse return OpError.DispatchFailed;
            try dispatchCopyFromScratchBuffer(ctx, &dst_temp, scratch_buf, regular_dst_scratch_size, dst);
        }

        if (used_regular_x_scratch) {
            ctx.prealloc_x_need_sync = true;
        }
        if (used_regular_y_scratch) {
            ctx.prealloc_y_need_sync = true;
        }
        if (used_regular_z_scratch) {
            ctx.prealloc_z_need_sync = true;
        }

        // DEBUG: Check logits output immediately after dispatch
        if (ctx.trace.debug_logits_output and ne01 == 151936 and ne11 == 1) {
            const vkd = dev.vkd orelse return OpError.NoDevice;
            const subctx = ctx.compute_ctx orelse return OpError.NoDevice;

            // Force sync
            context_mod.ctx_end(subctx, vkd) catch |err| return h.logAndMapSyncError("matmul.logits_out.ctx_end", err);
            context_mod.submit(subctx, .null_handle, vkd, dev.compute_queue.queue) catch |err| return h.logAndMapSyncError("matmul.logits_out.submit", err);
            context_mod.deviceWaitIdleSerializedWithMutex(&dev.queue_api_mutex, vkd, dev.device) catch |err| return h.logAndMapSyncError("matmul.logits_out.deviceWaitIdle", err);

            if (global_buf_ctx) |buf_ctx| {
                if (buf_ctx.getTensorBuffer(dst)) |dst_gpu_buf| {
                    const dst_offset = buf_ctx.getTensorOffset(dst);
                    var logits_sample: [16]f32 = undefined;

                    buffer.bufferRead(dst_gpu_buf, dst_offset, std.mem.asBytes(&logits_sample).ptr, 16 * 4) catch |err| {
                        context_mod.ctx_begin(subctx, dev.device, vkd) catch |begin_err| {
                            std.log.err("DEBUG_LOGITS_OUTPUT: ctx_begin failed after read error: {s}", .{@errorName(begin_err)});
                        };
                        return h.logAndMapSyncError("matmul.logits_out.read", err);
                    };

                    std.debug.print("DEBUG_LOGITS_OUTPUT: First 16 logits: ", .{});
                    for (logits_sample) |v| std.debug.print("{d:.4} ", .{v});
                    std.debug.print("\n", .{});

                    const all_zero = for (logits_sample) |v| {
                        if (v != 0.0) break false;
                    } else true;

                    if (all_zero) {
                        std.debug.print("DEBUG_LOGITS_OUTPUT: *** LOGITS ARE ALL ZEROS AFTER DISPATCH! ***\n", .{});
                    }

                    // Restart context
                    context_mod.ctx_begin(subctx, dev.device, vkd) catch |err| return h.logAndMapSyncError("matmul.logits_out.ctx_begin", err);
                }
            }
        }

        // DEBUG: Check KQ attention scores matmul (K^T * Q)
        const kq_trace = struct {
            var printed: bool = false;
        };
        if (ctx.trace.check_kq_matmul and !kq_trace.printed and ne00 == 128 and ne01 == 5) {
            kq_trace.printed = true;
            std.debug.print("[KQ_MATMUL_SEARCH] ne00={} ne01={} ne10={} ne11={} dst.dims=[{},{},{},{}]\n", .{
                ne00, ne01, ne10, ne11, dst.dims[0], dst.dims[1], dst.dims[2], dst.dims[3],
            });
        }
        if (ne00 == 128 and ne01 == 5 and ne10 == 128 and ne11 == 5 and ctx.trace.check_kq_matmul) {
            const vkd = dev.vkd orelse return OpError.NoDevice;
            const subctx = ctx.compute_ctx orelse return OpError.NoDevice;

            // Force sync
            context_mod.ctx_end(subctx, vkd) catch |err| return h.logAndMapSyncError("matmul.kq.ctx_end", err);
            context_mod.submit(subctx, .null_handle, vkd, dev.compute_queue.queue) catch |err| return h.logAndMapSyncError("matmul.kq.submit", err);
            context_mod.deviceWaitIdleSerializedWithMutex(&dev.queue_api_mutex, vkd, dev.device) catch |err| return h.logAndMapSyncError("matmul.kq.deviceWaitIdle", err);

            // Read KQ scores for tokens 1 and 3 (head 0)
            // KQ tensor: [5, 5, 32, 1] with strides=[4, 20, 100, 3200]
            // Token 1 (dim1=1), head 0: starts at stride[1] * 1 = 20 bytes
            // Token 3 (dim1=3), head 0: starts at stride[1] * 3 = 60 bytes
            if (global_buf_ctx) |buf_ctx| {
                if (buf_ctx.getTensorBuffer(dst)) |dst_gpu_buf| {
                    const dst_offset: u64 = buf_ctx.getTensorOffset(dst) + @as(u64, @intCast(dst.view_offs));

                    var tok1_scores: [5]f32 = undefined; // 5 keys (dim0)
                    var tok3_scores: [5]f32 = undefined;

                    // Read token 1 scores: offset = 1 * stride[1] = 1 * 20 = 20 bytes
                    const tok1_offset = dst_offset + 20;
                    buffer.bufferRead(dst_gpu_buf, tok1_offset, std.mem.asBytes(&tok1_scores).ptr, 20) catch |err| {
                        std.debug.print("[KQ_MATMUL] Failed to read token 1 scores: {s}\n", .{@errorName(err)});
                        context_mod.ctx_begin(subctx, dev.device, vkd) catch |begin_err| {
                            std.log.err("[KQ_MATMUL] ctx_begin failed after read error: {s}", .{@errorName(begin_err)});
                        };
                        return OpError.SyncFailed;
                    };

                    // Read token 3 scores: offset = 3 * stride[1] = 3 * 20 = 60 bytes
                    const tok3_offset = dst_offset + 60;
                    buffer.bufferRead(dst_gpu_buf, tok3_offset, std.mem.asBytes(&tok3_scores).ptr, 20) catch |err| {
                        std.debug.print("[KQ_MATMUL] Failed to read token 3 scores: {s}\n", .{@errorName(err)});
                        context_mod.ctx_begin(subctx, dev.device, vkd) catch |begin_err| {
                            std.log.err("[KQ_MATMUL] ctx_begin failed after read error: {s}", .{@errorName(begin_err)});
                        };
                        return OpError.SyncFailed;
                    };

                    std.debug.print("[KQ_MATMUL] Token 1 attention scores (head 0, 5 keys): ", .{});
                    for (tok1_scores) |score| std.debug.print("{d:.4} ", .{score});
                    std.debug.print("\n[KQ_MATMUL] Token 3 attention scores (head 0, 5 keys): ", .{});
                    for (tok3_scores) |score| std.debug.print("{d:.4} ", .{score});
                    std.debug.print("\n", .{});

                    if (std.mem.eql(u8, std.mem.asBytes(&tok1_scores), std.mem.asBytes(&tok3_scores))) {
                        std.debug.print("[KQ_MATMUL] *** ATTENTION SCORES ARE IDENTICAL! BUG IN K^T*Q MATMUL! ***\n", .{});
                    } else {
                        std.debug.print("[KQ_MATMUL] Attention scores are DIFFERENT (correct!)\n", .{});
                    }

                    context_mod.ctx_begin(subctx, dev.device, vkd) catch |err| return h.logAndMapSyncError("matmul.kq.ctx_begin", err);
                }
            }
        }

        // DEBUG: Read back GPU output immediately after shader to verify results
        if (ne01 == 151936 and ne11 == 5 and ctx.trace.check_shader_output) {
            const vkd = dev.vkd orelse return OpError.NoDevice;
            const subctx = ctx.compute_ctx orelse return OpError.NoDevice;

            // Force sync to ensure shader completes
            context_mod.ctx_end(subctx, vkd) catch |err| return h.logAndMapSyncError("matmul.shader_out.ctx_end", err);
            context_mod.submit(subctx, .null_handle, vkd, dev.compute_queue.queue) catch |err| return h.logAndMapSyncError("matmul.shader_out.submit", err);
            context_mod.deviceWaitIdleSerializedWithMutex(&dev.queue_api_mutex, vkd, dev.device) catch |err| return h.logAndMapSyncError("matmul.shader_out.deviceWaitIdle", err);

            // Read back first 10 elements from each column
            if (global_buf_ctx) |buf_ctx| {
                if (buf_ctx.getTensorBuffer(dst)) |dst_gpu_buf| {
                    const dst_offset: u64 = buf_ctx.getTensorOffset(dst) + @as(u64, @intCast(dst.view_offs));
                    var output_samples: [10]f32 = undefined;

                    std.debug.print("SHADER_OUTPUT_CHECK (5 columns):\n", .{});
                    for (0..5) |col| {
                        const col_offset = dst_offset + col * 151936 * 4; // 151936 f32 per column
                        buffer.bufferRead(dst_gpu_buf, col_offset, std.mem.sliceAsBytes(output_samples[0..]).ptr, 10 * @sizeOf(f32)) catch |err| {
                            context_mod.ctx_begin(subctx, dev.device, vkd) catch |begin_err| {
                                std.log.err("SHADER_OUTPUT_CHECK: ctx_begin failed after read error: {s}", .{@errorName(begin_err)});
                            };
                            return h.logAndMapSyncError("matmul.shader_out.read", err);
                        };

                        std.debug.print("  Column {}: ", .{col});
                        for (0..10) |i| {
                            std.debug.print("{d:.4} ", .{output_samples[i]});
                        }
                        std.debug.print("\n", .{});
                    }
                }
            }

            // Restart context for next operations
            context_mod.ctx_begin(subctx, dev.device, vkd) catch |err| return h.logAndMapSyncError("matmul.shader_out.ctx_begin", err);
        }

        if (do_vsoftmax_trace) {
            vsoftmax_trace_emitted += 1;
            std.debug.print(
                "matvec-vsoftmax: A=({},{},{},{}) B=({},{},{},{}) D=({},{},{},{}) stride_a={} stride_b={} stride_d={} batch_stride_a={} batch_stride_b={} batch_stride_d={} broadcast2={} broadcast3={} groups_x={} groups_z={} elements=({},{},{})\n",
                .{
                    ne00,
                    ne01,
                    ne02,
                    ne03,
                    ne10,
                    ne11,
                    ne12,
                    ne13,
                    dst.dims[0],
                    dst.dims[1],
                    dst.dims[2],
                    dst.dims[3],
                    pc.stride_a,
                    pc.stride_b,
                    pc.stride_d,
                    pc.batch_stride_a,
                    pc.batch_stride_b,
                    pc.batch_stride_d,
                    pc.broadcast2,
                    pc.broadcast3,
                    elements[0],
                    elements[2],
                    elements[0],
                    elements[1],
                    elements[2],
                },
            );
        }

        return;
    }

    // Mat-mat (GEMM) path.
    //
    // Ported intent from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp:
    // generic mat-mat stages non-contiguous float inputs into contiguous compute buffers
    // before dispatch. The refactor lost that staging path, which leaves permuted
    // attention tensors feeding the GEMM shader with invalid strides and can wedge the GPU.
    const mat_s0_contig = isDim01ContiguousTensor(s0);
    const mat_s1_contig = isDim01ContiguousTensor(s1);
    const can_stage_float_matmat = dst_type == .f32 and
        (src0_type == .f16 or src0_type == .f32) and
        (src1_type == .f16 or src1_type == .f32);

    var effective_s0: *graph.GgmlTensor = s0;
    var effective_src0_buf: ?vk.DescriptorBufferInfo = null;
    var effective_s1: *graph.GgmlTensor = s1;
    var effective_src0_type = src0_type;
    var effective_src1_type = src1_type;
    var effective_src1_buf: ?vk.DescriptorBufferInfo = null;

    var scratch_s0: graph.GgmlTensor = undefined;
    var scratch_s1: graph.GgmlTensor = undefined;

    const allow_f16acc = mulMatAllowsF16Acc(dst);

    // Vendor parity: BF16 matmul kernels are BF16 x BF16 with F32 accumulate.
    // BF16 weights in Qwen4 (indexer/head projections) multiply F32 activations,
    // so convert the RHS to a contiguous BF16 scratch buffer first. Passing the
    // F32 activation bytes directly to the BF16 shader produced huge/NaN values.
    if (src0_type == .bf16 and dst_type == .f32) {
        effective_src0_type = .bf16;
        if (src1_type != .bf16 or !mat_s1_contig) {
            if (getPipelineForMulMat(ctx, .bf16, .bf16, @intCast(ne01), @intCast(ne11), @intCast(ne00), false) == null) {
                return dispatchMulMatFallbackChunks(ctx, s0, s1, dst);
            }
            _ = global_buf_ctx orelse return OpError.NoDevice;
            const vkd = dev.vkd orelse return OpError.NoDevice;
            const subctx = ctx.compute_ctx orelse return OpError.NoDevice;
            if (getPipelineForCopy(ctx, src1_type, .bf16) == null) {
                return OpError.NoPipeline;
            }
            scratch_s1 = makeContigScratchAsType(s1, .BF16);
            const scratch_size: u64 = @intCast(scratch_s1.nbytes());
            const scratch_buf = try ensureMulMatYScratchBuffer(ctx, scratch_size);
            if (ctx.prealloc_y_need_sync) {
                context_mod.sync_compute_buffers(subctx, vkd) catch |err| return h.logAndMapSyncError("matmul.sync_compute_buffers", err);
                ctx.prealloc_y_need_sync = false;
            }
            ctx.clearPreallocYCache();
            try dispatchCopyToScratchBuffer(ctx, s1, &scratch_s1, scratch_buf, scratch_size);
            effective_s1 = &scratch_s1;
            effective_src1_buf = descriptorInfoFromSubbuffer(scratch_buf, 0, scratch_size);
            effective_src1_type = .bf16;
            context_mod.sync_compute_buffers(subctx, vkd) catch |err| return h.logAndMapSyncError("matmul.sync_compute_buffers", err);
            if (ctx.trace.trace_matmul_stage) {
                std.debug.print(
                    "matmul-stage: staged_bf16_rhs A({s}, contig={}) -> {s}, B({s}, contig={}) -> {s}, dims A=({},{},{},{}), B=({},{},{},{})\n",
                    .{
                        @tagName(src0_type),
                        mat_s0_contig,
                        @tagName(effective_src0_type),
                        @tagName(src1_type),
                        mat_s1_contig,
                        @tagName(effective_src1_type),
                        ne00,
                        ne01,
                        ne02,
                        ne03,
                        ne10,
                        ne11,
                        ne12,
                        ne13,
                    },
                );
            }
        } else {
            effective_src1_type = .bf16;
        }
    }

    const stage_quant_f16_rhs = (src1_type == .f32 and ne11 > 1) or (src1_type == .f16 and !mat_s1_contig);
    if (dev.coopmat2 and dev.fp16 and src0_type.isQuantized() and stage_quant_f16_rhs and dst_type == .f32 and global_buf_ctx != null) {
        if (getPipelineForMulMat(ctx, src0_type, .f16, @intCast(ne01), @intCast(ne11), @intCast(ne00), allow_f16acc)) |f16_pip| {
            if (f16_pip.is_cm2) {
                if (getPipelineForCopy(ctx, src1_type, .f16) != null) {
                    const vkd = dev.vkd orelse return OpError.NoDevice;
                    const subctx = ctx.compute_ctx orelse return OpError.NoDevice;
                    scratch_s1 = makeContigScratchAsType(s1, .F16);
                    const scratch_size: u64 = @intCast(scratch_s1.nbytes());
                    const scratch_buf = try ensureMulMatYScratchBuffer(ctx, scratch_size);
                    if (ctx.prealloc_y_need_sync) {
                        context_mod.sync_compute_buffers(subctx, vkd) catch |err| return h.logAndMapSyncError("matmul.sync_compute_buffers", err);
                        ctx.prealloc_y_need_sync = false;
                    }
                    ctx.clearPreallocYCache();
                    try dispatchCopyToScratchBuffer(ctx, s1, &scratch_s1, scratch_buf, scratch_size);
                    effective_s1 = &scratch_s1;
                    effective_src1_buf = descriptorInfoFromSubbuffer(scratch_buf, 0, scratch_size);
                    effective_src1_type = .f16;
                    context_mod.sync_compute_buffers(subctx, vkd) catch |err| return h.logAndMapSyncError("matmul.sync_compute_buffers", err);
                } else if (src1_type == .f16 and !mat_s1_contig) {
                    // mul_mm_cm2 clears low 3 bits of stride_b when ALIGNED != 0; avoid unaligned F16 RHS.
                    return dispatchMulMatFallbackChunks(ctx, s0, s1, dst);
                }
            }
        }
    }

    if (can_stage_float_matmat and (!mat_s0_contig or !mat_s1_contig or src0_type != .f32 or src1_type != .f32)) {
        _ = global_buf_ctx orelse return OpError.NoDevice;
        const vkd = dev.vkd orelse return OpError.NoDevice;
        const subctx = ctx.compute_ctx orelse return OpError.NoDevice;
        var staged_any = false;

        if (src0_type != .f32 or !mat_s0_contig) {
            scratch_s0 = makeContigScratchAsType(s0, .F32);
            const scratch_size: u64 = @intCast(scratch_s0.nbytes());
            const scratch_buf = try ensureMulMatXScratchBuffer(ctx, scratch_size);

            if (ctx.prealloc_x_need_sync) {
                context_mod.sync_compute_buffers(subctx, vkd) catch |err| return h.logAndMapSyncError("matmul.sync_compute_buffers", err);
                ctx.prealloc_x_need_sync = false;
            }

            try dispatchCopyToScratchBuffer(ctx, s0, &scratch_s0, scratch_buf, scratch_size);
            effective_s0 = &scratch_s0;
            effective_src0_buf = descriptorInfoFromSubbuffer(scratch_buf, 0, scratch_size);
            effective_src0_type = .f32;
            staged_any = true;
        }

        if (src1_type != .f32 or !mat_s1_contig) {
            scratch_s1 = makeContigScratchAsType(s1, .F32);
            const scratch_size: u64 = @intCast(scratch_s1.nbytes());
            const scratch_buf = try ensureMulMatYScratchBuffer(ctx, scratch_size);

            if (ctx.prealloc_y_need_sync) {
                context_mod.sync_compute_buffers(subctx, vkd) catch |err| return h.logAndMapSyncError("matmul.sync_compute_buffers", err);
                ctx.prealloc_y_need_sync = false;
            }

            ctx.clearPreallocYCache();
            try dispatchCopyToScratchBuffer(ctx, s1, &scratch_s1, scratch_buf, scratch_size);
            effective_s1 = &scratch_s1;
            effective_src1_buf = descriptorInfoFromSubbuffer(scratch_buf, 0, scratch_size);
            effective_src1_type = .f32;
            staged_any = true;
        }

        if (staged_any) {
            context_mod.sync_compute_buffers(subctx, vkd) catch |err| return h.logAndMapSyncError("matmul.sync_compute_buffers", err);

            if (ctx.trace.trace_matmul_stage) {
                std.debug.print(
                    "matmul-stage: staged_float_matmat A({s}, contig={}) -> {s}, B({s}, contig={}) -> {s}, dims A=({},{},{},{}), B=({},{},{},{})\n",
                    .{
                        @tagName(src0_type),
                        mat_s0_contig,
                        @tagName(effective_src0_type),
                        @tagName(src1_type),
                        mat_s1_contig,
                        @tagName(effective_src1_type),
                        ne00,
                        ne01,
                        ne02,
                        ne03,
                        ne10,
                        ne11,
                        ne12,
                        ne13,
                    },
                );
            }
        }
    }

    const p_mat = getPipelineForMulMat(ctx, effective_src0_type, effective_src1_type, @intCast(ne01), @intCast(ne11), @intCast(ne00), allow_f16acc);
    if (p_mat == null) {
        dispatchMulMatFallbackChunks(ctx, s0, s1, dst) catch |err| {
            if (err == OpError.NoPipeline) {
                std.debug.print(
                    "ERROR: getPipelineForMulMat returned null and matvec fallback failed! src0_type={} ne01={} ne11={} stride_b_bytes={} stride_d_bytes={} align={}\n",
                    .{ src0_type, ne01, ne11, s1.strides[1], dst.strides[1], minStorageAlignBytes(dev) },
                );
            }
            return err;
        };
        return;
    }

    const p = p_mat.?;
    if (ctx.trace_ops) {
        const s0_name = std.mem.sliceTo(&s0.name, 0);
        const s1_name = std.mem.sliceTo(&s1.name, 0);
        const dst_name = std.mem.sliceTo(&dst.name, 0);
        std.log.debug(
            "vk matmul dispatch: shader={s} types={s}/{s}->{s} A='{s}' dims={any} strides={any} B='{s}' dims={any} strides={any} D='{s}' dims={any} dispatch=[{},{},{}]",
            .{
                p.name,
                @tagName(effective_src0_type),
                @tagName(effective_src1_type),
                @tagName(dst_type),
                s0_name,
                s0.dims,
                s0.strides,
                s1_name,
                s1.dims,
                s1.strides,
                dst_name,
                dst.dims,
                ne0,
                ne1,
                ne12 * ne13,
            },
        );
    }

    const effective_src0_type_size = getTypeSize(effective_src0_type);
    const effective_src1_type_size = getTypeSize(effective_src1_type);
    const effective_stride_a: u32 = if (effective_src0_type == .f32 or effective_src0_type == .f16 or effective_src0_type == .bf16)
        strideInElements(effective_s0.strides[1], effective_src0_type_size)
    else
        std.math.cast(u32, ne00) orelse return OpError.InvalidTensor;
    const effective_stride_b: u32 = strideInElements(effective_s1.strides[1], effective_src1_type_size);
    const effective_batch_stride_a: u32 = if (effective_src0_type == .f32 or effective_src0_type == .f16 or effective_src0_type == .bf16)
        strideInElements(effective_s0.strides[2], effective_src0_type_size)
    else
        std.math.cast(u32, std.math.mul(i64, ne00, ne01) catch return OpError.InvalidTensor) orelse return OpError.InvalidTensor; // quantized rows are block-packed: stride is in logical elements
    const effective_batch_stride_b: u32 = strideInElements(effective_s1.strides[2], effective_src1_type_size);

    // Initialize push constants
    const pc = push_constants.MatMatPushConstants{
        .M = @intCast(ne01),
        .N = @intCast(ne11),
        .K = @intCast(ne00),
        .stride_a = effective_stride_a,
        .stride_b = effective_stride_b,
        .stride_d = stride_d_mat,
        .batch_stride_a = effective_batch_stride_a,
        .batch_stride_b = effective_batch_stride_b,
        .batch_stride_d = batch_stride_d_mat,
        // Vendor sets k_split = K when split_k == 1 (see ggml_vk_matmul).
        .k_split = @intCast(ne00),
        .ne02 = @intCast(ne02),
        .ne12 = @intCast(ne12),
        .broadcast2 = @intCast(r2),
        .broadcast3 = @intCast(r3),
        .padded_N = @intCast(ne1), // Padding handled by shader
    };

    // Get buffer info
    const src0_buf = effective_src0_buf orelse getBufferInfo(effective_s0, dev);
    const src1_buf = effective_src1_buf orelse getBufferInfo(effective_s1, dev);
    const dst_buf = getBufferInfo(dst, dev);

    const m_u32: u32 = @intCast(ne01);
    const n_u32: u32 = @intCast(ne11);
    const k_u32: u32 = @intCast(ne00);
    const batch_u32: u32 = @intCast(ne12 * ne13);
    const reduce_p_opt = h.getPipelineForMulMatSplitKReduce(ctx);
    const split_plan = if (reduce_p_opt) |reduce_p|
        if (ne0 == ne01 and ne1 == ne11)
            chooseMulMatSplitK(
                dev,
                m_u32,
                n_u32,
                k_u32,
                batch_u32,
                p.wg_denoms[0],
                p.wg_denoms[1],
                dst_type,
                stride_d_mat,
                batch_stride_d_mat,
                dst.is_contiguous(),
                reduce_p.wg_denoms[0],
            )
        else
            MulMatSplitKPlan{ .split_k = 1, .k_split = k_u32 }
    else
        MulMatSplitKPlan{ .split_k = 1, .k_split = k_u32 };

    if (split_plan.split_k > 1) {
        const reduce_p = reduce_p_opt.?;
        const total_dst_elems: u64 = @as(u64, m_u32) * @as(u64, n_u32) * @as(u64, batch_u32);
        const split_k_bytes: u64 = total_dst_elems * @as(u64, split_plan.split_k) * @sizeOf(f32);
        const split_k_buf = try ensureMulMatSplitKScratchBuffer(ctx, split_k_bytes);
        const subctx = ctx.compute_ctx orelse return OpError.NoDevice;
        const vkd = dev.vkd orelse return OpError.NoDevice;
        if (ctx.prealloc_split_k_need_sync) {
            context_mod.sync_compute_buffers(subctx, vkd) catch |err| return h.logAndMapSyncError("matmul.split_k_pre_sync", err);
        }

        var pc_split = pc;
        pc_split.k_split = split_plan.k_split;
        const split_k_desc = vk.DescriptorBufferInfo{
            .buffer = split_k_buf.buffer,
            .offset = 0,
            .range = split_k_bytes,
        };
        const split_descs = [_]vk.DescriptorBufferInfo{
            src0_buf,
            src1_buf,
            split_k_desc,
        };
        const split_m_elems: u32 = @intCast(utils.ceil_div(m_u32, p.wg_denoms[0]) * p.wg_denoms[0] * split_plan.split_k);
        try dispatchPipeline(ctx, p, &split_descs, std.mem.asBytes(&pc_split), .{ split_m_elems, n_u32, batch_u32 });

        context_mod.sync_compute_buffers(subctx, vkd) catch |err| return h.logAndMapSyncError("matmul.split_k_reduce_sync", err);
        const reduce_pc = push_constants.MatMulSplitKReducePushConstants{
            .ne = @intCast(total_dst_elems),
            .k_num = split_plan.split_k,
        };
        const reduce_descs = [_]vk.DescriptorBufferInfo{
            split_k_desc,
            dst_buf,
        };
        try dispatchPipeline(ctx, reduce_p, &reduce_descs, std.mem.asBytes(&reduce_pc), .{ @intCast(total_dst_elems), 1, 1 });
        ctx.prealloc_split_k_need_sync = true;
    } else {
        const descriptor_infos = [_]vk.DescriptorBufferInfo{
            src0_buf,
            src1_buf,
            dst_buf,
        };

        // Calculate workgroup count based on tile size
        // Workgroups tile the output matrix
        // Vendor dispatch batches over src1's extra dims (ne12 * ne13), not src0's.
        // See vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: ggml_vk_matmul(..., batch = ne12*ne13).
        const elements = [3]u32{ @intCast(ne0), @intCast(ne1), batch_u32 };

        // Dispatch
        try dispatchPipeline(ctx, p, &descriptor_infos, std.mem.asBytes(&pc), elements);
    }

    if (effective_src0_buf != null) {
        ctx.prealloc_x_need_sync = true;
    }
    if (effective_src1_buf != null) {
        ctx.prealloc_y_need_sync = true;
    }
}

/// Dispatch matrix multiplication with expert routing (MoE)
///
/// This is used for Mixture of Experts (MoE) models where different tokens
/// are routed to different expert matrices based on routing indices.
pub fn dispatchMulMatId(
    ctx: *graph.GraphComputeContext,
    src0: ?*graph.GgmlTensor,
    src1: ?*graph.GgmlTensor,
    src2: ?*graph.GgmlTensor,
    src3: ?*graph.GgmlTensor,
    dst: *graph.GgmlTensor,
) OpError!void {
    const s0 = src0 orelse return OpError.InvalidTensor; // Expert weights [K, M, n_experts]
    const s1 = src1 orelse return OpError.InvalidTensor; // Input [K, N]
    const ids = src2 orelse return OpError.InvalidTensor; // Expert indices [N]
    _ = src3; // Optional mask

    const dev = ctx.device orelse return OpError.NoDevice;

    // Get dimensions
    const ne01 = s0.dims[1]; // M
    const ne02 = s0.dims[2]; // n_experts

    const ne10 = s1.dims[0]; // K
    const ne11 = s1.dims[1]; // N (number of tokens)

    const ne21 = dst.dims[1]; // output token dimension

    const nei0 = ids.dims[0]; // should be N
    const nei1 = ids.dims[1]; // number of experts per token

    // Get type info
    const src0_type = toVkType(s0.type_);
    const src1_type = toVkType(s1.type_);
    const dst_type = toVkType(dst.type_);
    const src1_dim01_contig = isDim01ContiguousTensor(s1);

    if (dst_type != .f32) return OpError.NoPipeline;
    if (src1_type != .f32 and src1_type != .f16 and src1_type != .bf16 and src1_type != .q8_1) return OpError.NoPipeline;
    if (src1_type == .bf16 and src0_type != .bf16) return OpError.NoPipeline;
    if ((src1_type == .bf16 or src1_type == .q8_1) and !src1_dim01_contig) return OpError.NoPipeline;

    const try_matvec_id_path = shouldUseMulMatVecIdPath(s0, s1, ids, src0_type, src1_type, dst_type, ctx.num_additional_fused_ops);
    if (try_matvec_id_path) {
        const route_timer = startMulMatIdStatsTimer(ctx);
        var vec_id_dispatched = true;
        dispatchMulMatVecId(ctx, s0, s1, ids, dst, src0_type, src1_type, dst_type, .{}) catch |err| switch (err) {
            OpError.NoPipeline => {
                vec_id_dispatched = false;
                recordMulMatIdVecIdCandidateFallback();
                if (takeMulMatIdTraceSlot(ctx)) {
                    std.debug.print(
                        "mul_mat_id-trace: vec_id_candidate_fallback src0={s} src1={s} dst={s} M={} K={} tokens={} experts={} ids_width={} fused_ops={} src1_batches=({},{})\n",
                        .{
                            @tagName(src0_type),
                            @tagName(src1_type),
                            @tagName(dst_type),
                            ne01,
                            ne10,
                            nei0,
                            ne02,
                            nei1,
                            ctx.num_additional_fused_ops,
                            ne11,
                            s1.dims[2],
                        },
                    );
                }
            },
            else => return err,
        };

        if (vec_id_dispatched) {
            recordMulMatVecIdRouteTime(route_timer);
            return;
        }
    }

    const dispatch_per_batch_slice = shouldDispatchMulMatIdPerBatchSlice(s1, ids, dst, src1_type);
    if (dispatch_per_batch_slice) {
        const route_timer = startMulMatIdStatsTimer(ctx);
        recordMulMatIdPerBatchSliceRoute();
        if (takeMulMatIdTraceSlot(ctx)) {
            std.debug.print(
                "mul_mat_id-trace: route=per_batch_slice src0={s} src1={s} dst={s} M={} K={} tokens={} experts={} ids_width={} src1_batches=({},{}) src1_contig={}\n",
                .{
                    @tagName(src0_type),
                    @tagName(src1_type),
                    @tagName(dst_type),
                    ne01,
                    ne10,
                    nei0,
                    ne02,
                    nei1,
                    ne11,
                    s1.dims[2],
                    src1_dim01_contig,
                },
            );
        }
        try dispatchMulMatIdPerExpertSlot(ctx, dev, s0, s1, ids, dst, src0_type, src1_type, dst_type);
        recordMulMatIdPerBatchSliceRouteTime(route_timer);
        return;
    }

    const global_buf_ctx = buffer_context.getGlobalContext();
    const allow_f16acc = mulMatAllowsF16Acc(dst);
    const direct_pipeline = getPipelineForMulMatId(ctx, src0_type, src1_type, @intCast(ne01), @intCast(nei1), @intCast(ne10), allow_f16acc);
    const wants_quantize_y = global_buf_ctx != null and
        shouldUseMulMatIdQuantizeY(dev, src0_type, @intCast(ne01), s1, src1_type, dst_type) and
        getPipelineForQuantizeQ8_1(ctx) != null;
    const quantized_pipeline = if (wants_quantize_y)
        getPipelineForMulMatId(ctx, src0_type, .q8_1, @intCast(ne01), @intCast(nei1), @intCast(ne10), false)
    else
        null;
    const quantize_y_available = wants_quantize_y and
        quantized_pipeline != null and
        pipelineHasFullOutputTiles(quantized_pipeline, @intCast(ne01), @intCast(nei1));
    const wants_bf16_stage = !quantize_y_available and
        global_buf_ctx != null and
        shouldStageMulMatIdSrc1ToBf16(src0_type, s1, src1_type, true) and
        getPipelineForCopy(ctx, src1_type, .bf16) != null;
    const staged_bf16_pipeline = if (wants_bf16_stage)
        getPipelineForMulMatId(ctx, src0_type, .bf16, @intCast(ne01), @intCast(nei1), @intCast(ne10), false)
    else
        null;
    const wants_f16_stage = !quantize_y_available and
        !wants_bf16_stage and
        global_buf_ctx != null and
        shouldStageMulMatIdSrc1ToF16(src0_type, s1, src1_type, direct_pipeline != null, true) and
        getPipelineForCopy(ctx, src1_type, .f16) != null;
    const staged_f16_pipeline = if (wants_f16_stage)
        getPipelineForMulMatId(ctx, src0_type, .f16, @intCast(ne01), @intCast(nei1), @intCast(ne10), allow_f16acc)
    else
        null;

    const dispatch_per_expert_slot = shouldDispatchMulMatIdPerExpertSlot(
        s1,
        ids,
        dst,
        src1_type,
        direct_pipeline != null,
        quantize_y_available,
    );
    if (dispatch_per_expert_slot) {
        const route_timer = startMulMatIdStatsTimer(ctx);
        recordMulMatIdPerExpertSlotRoute();
        if (takeMulMatIdTraceSlot(ctx)) {
            std.debug.print(
                "mul_mat_id-trace: route=per_expert_slot src0={s} src1={s} dst={s} M={} K={} tokens={} experts={} ids_width={} src1_batches=({},{}) src1_contig={} direct={s} q8={s} staged_f16={s} staged_bf16={s} qy_available={}\n",
                .{
                    @tagName(src0_type),
                    @tagName(src1_type),
                    @tagName(dst_type),
                    ne01,
                    ne10,
                    nei0,
                    ne02,
                    nei1,
                    ne11,
                    s1.dims[2],
                    src1_dim01_contig,
                    pipelineNameOrNone(direct_pipeline),
                    pipelineNameOrNone(quantized_pipeline),
                    pipelineNameOrNone(staged_f16_pipeline),
                    pipelineNameOrNone(staged_bf16_pipeline),
                    quantize_y_available,
                },
            );
        }
        try dispatchMulMatIdPerExpertSlot(ctx, dev, s0, s1, ids, dst, src0_type, src1_type, dst_type);
        recordMulMatIdPerExpertSlotRouteTime(route_timer);
        return;
    }

    const vkd = dev.vkd orelse return OpError.NoDevice;
    const subctx = ctx.compute_ctx orelse return OpError.NoDevice;
    const route_timer = startMulMatIdStatsTimer(ctx);

    var effective_s1: *graph.GgmlTensor = s1;
    var effective_src1_type = src1_type;
    var effective_src1_buf: ?vk.DescriptorBufferInfo = null;
    var scratch_s1: graph.GgmlTensor = undefined;
    var padded_n: i64 = ne11;
    var staged_src1_to_lowp = false;
    var selected_pipeline: ?*pipeline.VkPipeline = direct_pipeline;

    if (quantize_y_available) {
        // `ggml_vk_mul_mat_id_q_f16` quantize_y path for the current local
        // Q8_1-backed matrix-id family.
        scratch_s1 = makeContigScratchAsType(s1, .Q8_1);
        const scratch_size: u64 = @intCast(scratch_s1.nbytes());
        const q8_pip = getPipelineForQuantizeQ8_1(ctx) orelse return OpError.NoPipeline;
        const s1_src_info = getBufferInfo(s1, dev);
        const s1_src_size: u64 = @intCast(s1.nbytes());
        const reuse_q8_1 = canReusePreallocYQ8_1(ctx, s1, s1_src_info, s1_src_size, scratch_size, q8_pip);
        const scratch_buf = try ensureMulMatYScratchBuffer(ctx, scratch_size);
        if (!reuse_q8_1) {
            if (ctx.prealloc_y_need_sync) {
                context_mod.sync_compute_buffers(subctx, vkd) catch |err| return h.logAndMapSyncError("matmul.sync_compute_buffers", err);
                ctx.prealloc_y_need_sync = false;
            }
            try dispatchQuantizeQ8_1ToScratchBuffer(ctx, s1, scratch_buf, scratch_size);
            context_mod.sync_compute_buffers(subctx, vkd) catch |err| return h.logAndMapSyncError("matmul.sync_compute_buffers", err);
            recordPreallocYQ8_1(ctx, s1, s1_src_info, s1_src_size, scratch_size, q8_pip);
        }
        effective_s1 = &scratch_s1;
        effective_src1_type = .q8_1;
        effective_src1_buf = descriptorInfoFromSubbuffer(scratch_buf, 0, scratch_size);
        selected_pipeline = quantized_pipeline;
    } else if (global_buf_ctx != null and shouldStageMulMatIdSrc1ToBf16(
        src0_type,
        s1,
        src1_type,
        staged_bf16_pipeline != null,
    )) {
        // current local `y_non_contig` / `qy_needs_dequant` subset for
        // BF16-weight matrix-id when the RHS is F32 and must be normalized
        // into a padded BF16 scratch before dispatch.
        const staged_pipeline = staged_bf16_pipeline orelse return OpError.NoPipeline;
        padded_n = paddedMulMatIdN(ne11, staged_pipeline.wg_denoms[1]);
        scratch_s1 = makeContigScratchAsTypeWithPaddedDim1(s1, .BF16, padded_n);
        const scratch_size: u64 = @intCast(scratch_s1.nbytes());
        const scratch_buf = try ensureMulMatYScratchBuffer(ctx, scratch_size);
        if (ctx.prealloc_y_need_sync) {
            context_mod.sync_compute_buffers(subctx, vkd) catch |err| return h.logAndMapSyncError("matmul.sync_compute_buffers", err);
            ctx.prealloc_y_need_sync = false;
        }
        ctx.clearPreallocYCache();
        try dispatchCopyToScratchBuffer(ctx, s1, &scratch_s1, scratch_buf, scratch_size);
        context_mod.sync_compute_buffers(subctx, vkd) catch |err| return h.logAndMapSyncError("matmul.sync_compute_buffers", err);
        effective_s1 = &scratch_s1;
        effective_src1_type = .bf16;
        effective_src1_buf = descriptorInfoFromSubbuffer(scratch_buf, 0, scratch_size);
        staged_src1_to_lowp = true;
        selected_pipeline = staged_pipeline;
    } else if (global_buf_ctx != null and shouldStageMulMatIdSrc1ToF16(
        src0_type,
        s1,
        src1_type,
        direct_pipeline != null,
        staged_f16_pipeline != null,
    )) {
        // local `qy_needs_dequant` subset for matrix-id, using the existing
        // F16 copy path and padded-N scratch allocation.
        const staged_pipeline = staged_f16_pipeline orelse return OpError.NoPipeline;
        padded_n = paddedMulMatIdN(ne11, staged_pipeline.wg_denoms[1]);
        scratch_s1 = makeContigScratchAsTypeWithPaddedDim1(s1, .F16, padded_n);
        const scratch_size: u64 = @intCast(scratch_s1.nbytes());
        const scratch_buf = try ensureMulMatYScratchBuffer(ctx, scratch_size);
        if (ctx.prealloc_y_need_sync) {
            context_mod.sync_compute_buffers(subctx, vkd) catch |err| return h.logAndMapSyncError("matmul.sync_compute_buffers", err);
            ctx.prealloc_y_need_sync = false;
        }
        ctx.clearPreallocYCache();
        try dispatchCopyToScratchBuffer(ctx, s1, &scratch_s1, scratch_buf, scratch_size);
        context_mod.sync_compute_buffers(subctx, vkd) catch |err| return h.logAndMapSyncError("matmul.sync_compute_buffers", err);
        effective_s1 = &scratch_s1;
        effective_src1_type = .f16;
        effective_src1_buf = descriptorInfoFromSubbuffer(scratch_buf, 0, scratch_size);
        staged_src1_to_lowp = true;
        selected_pipeline = staged_pipeline;
    } else if ((src1_type == .f16 or src1_type == .f32) and !src1_dim01_contig) {
        return OpError.NoPipeline;
    }

    // Calculate strides
    const src0_type_size = getTypeSize(src0_type);
    const effective_src1_type_size = getTypeSize(effective_src1_type);
    const dst_type_size = getTypeSize(dst_type);
    const src0_is_quantized = src0_type.isQuantized();
    const effective_src1_is_quantized = effective_src1_type.isQuantized();
    // Vendor matmul-id shaders address A/B in logical elements even for
    // block-quantized types (Q8_1 RHS after quantize_y, quantized expert weights).
    // Dividing a block-packed stride by the block type_size yields blocks instead
    // of elements, so use the logical row/batch strides for quantized operands.
    const stride_a_id: u32 = if (src0_is_quantized)
        std.math.cast(u32, ne10) orelse return OpError.InvalidTensor
    else
        strideInElements(s0.strides[1], src0_type_size);
    const stride_b_id: u32 = if (effective_src1_is_quantized)
        std.math.cast(u32, ne10) orelse return OpError.InvalidTensor
    else
        strideInElements(effective_s1.strides[1], effective_src1_type_size);
    const stride_d_id = strideInElements(dst.strides[1], dst_type_size);
    const batch_stride_b_id: u32 = if (staged_src1_to_lowp or effective_src1_is_quantized)
        std.math.cast(u32, std.math.mul(i64, ne10, ne11) catch return OpError.InvalidTensor) orelse return OpError.InvalidTensor
    else
        strideInElements(effective_s1.strides[2], effective_src1_type_size);
    const batch_stride_a_id: u32 = if (src0_is_quantized)
        std.math.cast(u32, std.math.mul(i64, ne10, ne01) catch return OpError.InvalidTensor) orelse return OpError.InvalidTensor
    else
        strideInElements(s0.strides[2], src0_type_size);

    // Get pipeline for MoE matmul
    const p = selected_pipeline orelse
        return OpError.NoPipeline;

    if (takeMulMatIdTraceSlot(ctx)) {
        const mode: []const u8 = if (effective_src1_type == .q8_1)
            "quantize_y"
        else if (staged_src1_to_lowp)
            "staged_lowp"
        else
            "direct";
        std.debug.print(
            "mul_mat_id-trace: route=direct pipeline={s} mode={s} src0={s} src1={s} effective_src1={s} dst={s} M={} K={} tokens={} experts={} ids_width={} src1_batches=({},{}) src1_contig={} direct={s} q8={s} staged_f16={s} staged_bf16={s} padded_n={}\n",
            .{
                p.name,
                mode,
                @tagName(src0_type),
                @tagName(src1_type),
                @tagName(effective_src1_type),
                @tagName(dst_type),
                ne01,
                ne10,
                nei0,
                ne02,
                nei1,
                ne11,
                s1.dims[2],
                src1_dim01_contig,
                pipelineNameOrNone(direct_pipeline),
                pipelineNameOrNone(quantized_pipeline),
                pipelineNameOrNone(staged_f16_pipeline),
                pipelineNameOrNone(staged_bf16_pipeline),
                padded_n,
            },
        );
    }

    // Initialize push constants for mul_mat_id
    // Vendor dispatch: { m, nei1, n_as } where n_as = ne02 (expert count)
    // Vendor pc: { M, N, K, stride_a, stride_b, stride_d, batch_stride_a, batch_stride_b, batch_stride_d, nei0, nei1, nbi1, ne11, padded_N }
    const pc = push_constants.MatMatIdPushConstants{
        .M = @intCast(ne01),
        .N = @intCast(ne21),
        .K = @intCast(ne10),
        .stride_a = stride_a_id,
        .stride_b = stride_b_id,
        .stride_d = stride_d_id,
        .batch_stride_a = batch_stride_a_id, // Per-expert stride (logical elements)
        .batch_stride_b = batch_stride_b_id,
        .batch_stride_d = strideInElements(dst.strides[2], dst_type_size),
        .nei0 = @intCast(nei0),
        .nei1 = @intCast(nei1),
        .nbi1 = @intCast(ids.strides[1] / @sizeOf(i32)),
        .ne11 = @intCast(ne11),
        .padded_N = @intCast(padded_n),
    };

    // Get buffer info
    const src0_buf = getBufferInfo(s0, dev);
    const src1_buf = effective_src1_buf orelse getBufferInfo(effective_s1, dev);
    const ids_buf = getBufferInfo(ids, dev);
    const dst_buf = getBufferInfo(dst, dev);

    const descriptor_infos = [_]vk.DescriptorBufferInfo{
        src0_buf,
        src1_buf,
        dst_buf,
        ids_buf,
    };

    // Dispatch
    // Vendor dispatch: { M, nei1, ne02 } where ne02 is expert count
    const elements = [3]u32{ @intCast(ne01), @intCast(nei1), @intCast(ne02) };
    try dispatchPipeline(ctx, p, &descriptor_infos, std.mem.asBytes(&pc), elements);

    if (effective_src1_buf != null) {
        ctx.prealloc_y_need_sync = true;
    }

    recordMulMatIdDirectRoute(effective_src1_type == .q8_1, staged_src1_to_lowp);
    recordMulMatIdDirectRouteTime(route_timer);
}

pub fn dispatchMulMatIdFused(
    ctx: *graph.GraphComputeContext,
    cgraph: *const graph.ComputationGraph,
    node_idx: usize,
) OpError!void {
    const base_ptr = cgraph.getNode(node_idx) orelse return OpError.InvalidTensor;
    const base_node: *graph.GgmlTensor = @ptrCast(@alignCast(base_ptr));
    if (base_node.op != .MUL_MAT_ID) return OpError.InvalidTensor;

    const s0 = base_node.src[0] orelse return OpError.InvalidTensor;
    const s1 = base_node.src[1] orelse return OpError.InvalidTensor;
    const ids = base_node.src[2] orelse return OpError.InvalidTensor;

    var fusion = MatVecIdFusion{};
    var final_dst: *graph.GgmlTensor = base_node;

    switch (ctx.num_additional_fused_ops) {
        1 => {
            const next_ptr = cgraph.getNode(node_idx + 1) orelse return OpError.InvalidTensor;
            const next_node: *graph.GgmlTensor = @ptrCast(@alignCast(next_ptr));
            final_dst = next_node;

            switch (next_node.op) {
                .ADD_ID => {
                    fusion.fuse0 = next_node.src[1] orelse return OpError.InvalidTensor;
                    fusion.flags = push_constants.MatVecFusionFlags.Bias0.toInt();
                },
                .MUL => {
                    fusion.fuse0 = if (next_node.src[0] == base_node)
                        next_node.src[1]
                    else if (next_node.src[1] == base_node)
                        next_node.src[0]
                    else
                        null;
                    if (fusion.fuse0 == null) return OpError.InvalidTensor;
                    fusion.flags = push_constants.MatVecFusionFlags.Scale0.toInt();
                },
                else => return OpError.NoPipeline,
            }
        },
        2 => {
            const add_ptr = cgraph.getNode(node_idx + 1) orelse return OpError.InvalidTensor;
            const mul_ptr = cgraph.getNode(node_idx + 2) orelse return OpError.InvalidTensor;
            const add_node: *graph.GgmlTensor = @ptrCast(@alignCast(add_ptr));
            const mul_node: *graph.GgmlTensor = @ptrCast(@alignCast(mul_ptr));

            if (add_node.op != .ADD_ID or mul_node.op != .MUL) return OpError.NoPipeline;

            fusion.fuse0 = add_node.src[1] orelse return OpError.InvalidTensor;
            fusion.fuse1 = if (mul_node.src[0] == add_node)
                mul_node.src[1]
            else if (mul_node.src[1] == add_node)
                mul_node.src[0]
            else
                null;
            if (fusion.fuse1 == null) return OpError.InvalidTensor;

            fusion.flags = (@as(push_constants.MatVecFusionFlags, .{ .bias0 = true, .scale1 = true })).toInt();
            final_dst = mul_node;
        },
        else => return OpError.NoPipeline,
    }

    return dispatchMulMatVecId(
        ctx,
        s0,
        s1,
        ids,
        final_dst,
        toVkType(s0.type_),
        toVkType(s1.type_),
        toVkType(final_dst.type_),
        fusion,
    );
}

fn dispatchMulMatVecId(
    ctx: *graph.GraphComputeContext,
    s0: *graph.GgmlTensor,
    s1: *graph.GgmlTensor,
    ids: *graph.GgmlTensor,
    dst: *graph.GgmlTensor,
    src0_type: ops.GgmlType,
    src1_type: ops.GgmlType,
    dst_type: ops.GgmlType,
    fusion: MatVecIdFusion,
) OpError!void {
    const dev = ctx.device orelse return OpError.NoDevice;
    const vkd = dev.vkd orelse return OpError.NoDevice;
    const subctx = ctx.compute_ctx orelse return OpError.NoDevice;
    const route_timer = startMulMatIdStatsTimer(ctx);

    const ne00 = s0.dims[0];
    const ne01 = s0.dims[1];
    const ne10 = s1.dims[0];
    const ne11 = s1.dims[1];
    const nei0 = ids.dims[0];
    const nei1 = ids.dims[1];
    const ne20 = dst.dims[0];
    const ne21 = dst.dims[1];

    if (nei1 != 1 or dst_type != .f32) return OpError.NoPipeline;
    if (src1_type == .q8_1 and !mmvqLegal(dev, src0_type, @intCast(ne10))) return OpError.NoPipeline;

    var effective_s0: *graph.GgmlTensor = s0;
    var effective_src0_buf: ?vk.DescriptorBufferInfo = null;
    var effective_s1: *graph.GgmlTensor = s1;
    var effective_src1_type = src1_type;
    var effective_src1_buf: ?vk.DescriptorBufferInfo = null;

    const x_non_contig = !isDim01ContiguousTensor(s0);
    if (x_non_contig) {
        var scratch_s0 = makeContigScratchAsType(s0, s0.type_);
        const scratch_size: u64 = @intCast(scratch_s0.nbytes());
        const scratch_buf = try ensureMulMatXScratchBuffer(ctx, scratch_size);

        if (ctx.prealloc_x_need_sync) {
            context_mod.sync_compute_buffers(subctx, vkd) catch |err| return h.logAndMapSyncError("matmul.sync_compute_buffers", err);
            ctx.prealloc_x_need_sync = false;
        }

        try dispatchCopyToScratchBuffer(ctx, s0, &scratch_s0, scratch_buf, scratch_size);
        context_mod.sync_compute_buffers(subctx, vkd) catch |err| return h.logAndMapSyncError("matmul.sync_compute_buffers", err);
        effective_s0 = &scratch_s0;
        effective_src0_buf = descriptorInfoFromSubbuffer(scratch_buf, 0, scratch_size);
    }

    const can_q8_1_id = src1_type == .f32 and
        canTryMmvq(dev, @intCast(ne01), @intCast(s1.dims[2]), @intCast(ne10), src0_type) and
        @constCast(s1).is_contiguous() and
        isDim01ContiguousTensor(s1) and
        @mod(s1.dims[0] * s1.dims[1], 4) == 0 and
        q8_1X4SupportsElements(tensorNElements(s1));
    const wants_quantize_y = can_q8_1_id and shouldUseMulMatVecIdQuantizeY(dev, src0_type, @intCast(ne01), s1, src1_type);

    const q8_quant = if (wants_quantize_y) getPipelineForQuantizeQ8_1(ctx) else null;
    const q8_vec = if (q8_quant != null)
        getPipelineForMulMatVecIdWithOverride(ctx, src0_type, .q8_1, dst_type, @intCast(ne20), @intCast(ne00), .{})
    else
        null;
    const quantize_y = q8_vec != null;
    if (quantize_y) {
        var scratch_s1 = makeContigScratchAsType(s1, .Q8_1);
        const scratch_size: u64 = @intCast(scratch_s1.nbytes());
        const q8_pip = q8_quant.?;
        const s1_src_info = getBufferInfo(s1, dev);
        const s1_src_size: u64 = @intCast(s1.nbytes());
        const reuse_q8_1 = canReusePreallocYQ8_1(ctx, s1, s1_src_info, s1_src_size, scratch_size, q8_pip);
        const scratch_buf = try ensureMulMatYScratchBuffer(ctx, scratch_size);

        if (!reuse_q8_1) {
            if (ctx.prealloc_y_need_sync) {
                context_mod.sync_compute_buffers(subctx, vkd) catch |err| return h.logAndMapSyncError("matmul.sync_compute_buffers", err);
                ctx.prealloc_y_need_sync = false;
            }

            try dispatchQuantizeQ8_1ToScratchBuffer(ctx, s1, scratch_buf, scratch_size);
            context_mod.sync_compute_buffers(subctx, vkd) catch |err| return h.logAndMapSyncError("matmul.sync_compute_buffers", err);
            recordPreallocYQ8_1(ctx, s1, s1_src_info, s1_src_size, scratch_size, q8_pip);
        }
        effective_s1 = &scratch_s1;
        effective_src1_type = .q8_1;
        effective_src1_buf = descriptorInfoFromSubbuffer(scratch_buf, 0, scratch_size);
    }

    const p = q8_vec orelse getPipelineForMulMatVecIdWithOverride(ctx, src0_type, effective_src1_type, dst_type, @intCast(ne20), @intCast(ne00), .{}) orelse
        return OpError.NoPipeline;

    const src1_type_size = getTypeSize(effective_src1_type);
    var stride_batch_y: u32 = @intCast(ne10 * ne11);
    if (!isDim01ContiguousTensor(effective_s1) and effective_src1_type != .q8_1) {
        stride_batch_y = strideInElements(effective_s1.strides[0], src1_type_size);
    }

    const pc = push_constants.MatVecIdPushConstants{
        .ncols = @intCast(ne00),
        .stride_a = @intCast(ne10),
        .stride_b = @intCast(ne10),
        .stride_d = @intCast(ne01),
        .batch_stride_a = @intCast(ne00 * ne01),
        .batch_stride_b = stride_batch_y,
        .batch_stride_d = @intCast(ne20 * ne21),
        .fusion_flags = fusion.flags,
        .nei0 = @intCast(nei0),
        .ne11 = @intCast(ne11),
    };

    const src0_buf = effective_src0_buf orelse getBufferInfo(effective_s0, dev);
    const src1_buf = effective_src1_buf orelse getBufferInfo(effective_s1, dev);
    const dst_buf = getBufferInfo(dst, dev);
    const fuse0_buf = if (fusion.fuse0) |t| getBufferInfo(t, dev) else dst_buf;
    const fuse1_buf = if (fusion.fuse1) |t| getBufferInfo(t, dev) else dst_buf;
    const ids_buf = getBufferInfo(ids, dev);

    const descriptor_infos = [_]vk.DescriptorBufferInfo{
        src0_buf,
        src1_buf,
        dst_buf,
        fuse0_buf,
        fuse1_buf,
        ids_buf,
    };

    const max_groups_x: u32 = dev.properties.limits.max_compute_work_group_count[0];
    var groups_x: u32 = @intCast(ne01);
    var groups_z: u32 = 1;
    if (groups_x > max_groups_x) {
        groups_z = 64;
        groups_x = @intCast((@as(u64, groups_x) + @as(u64, groups_z) - 1) / @as(u64, groups_z));
    }

    const elements = [3]u32{ groups_x, @intCast(nei0), groups_z };
    if (takeMulMatIdTraceSlot(ctx)) {
        std.debug.print(
            "mul_mat_vec_id-trace: pipeline={s} src0={s} src1={s} effective_src1={s} dst={s} M={} K={} tokens={} ids_width={} src1_batches=({},{}) qy={} x_non_contig={} fusion_flags=0x{x} stride_batch_y={} groups_x={} groups_z={}\n",
            .{
                p.name,
                @tagName(src0_type),
                @tagName(src1_type),
                @tagName(effective_src1_type),
                @tagName(dst_type),
                ne20,
                ne00,
                nei0,
                nei1,
                ne11,
                s1.dims[2],
                quantize_y,
                x_non_contig,
                fusion.flags,
                stride_batch_y,
                groups_x,
                groups_z,
            },
        );
    }
    try dispatchPipeline(ctx, p, &descriptor_infos, std.mem.asBytes(&pc), elements);

    if (effective_src0_buf != null) {
        ctx.prealloc_x_need_sync = true;
    }
    if (effective_src1_buf != null) {
        ctx.prealloc_y_need_sync = true;
    }

    recordMulMatVecIdRoute(quantize_y, x_non_contig, fusion.flags);
    recordMulMatVecIdRouteTime(route_timer);
}

fn dispatchQuantizeQ8_1(
    ctx: *graph.GraphComputeContext,
    src: *graph.GgmlTensor,
    dst: *graph.GgmlTensor,
) OpError!void {
    const dev = ctx.device orelse return OpError.NoDevice;
    const vkd = dev.vkd orelse return OpError.NoDevice;
    const subctx = ctx.compute_ctx orelse return OpError.NoDevice;

    const p = getPipelineForQuantizeQ8_1(ctx) orelse return OpError.NoPipeline;
    const src_buf = getBufferInfo(src, dev);
    const dst_buf = getBufferInfo(dst, dev);
    const pc = push_constants.QuantizeQ8_1PushConstants{
        .ne = @intCast(tensorNElements(src)),
    };
    const descriptor_infos = [_]vk.DescriptorBufferInfo{
        src_buf,
        dst_buf,
    };

    try dispatchPipeline(ctx, p, &descriptor_infos, std.mem.asBytes(&pc), .{ pc.ne, 1, 1 });
    context_mod.sync_compute_buffers(subctx, vkd) catch |err| return h.logAndMapSyncError("quantize_q8_1.sync_compute_buffers", err);
}

// ============================================================================
// Tests
// ============================================================================

const testing = std.testing;
const backend_mod = @import("../../backend.zig");
const ggml = @import("../../../../ggml.zig");
const instance = @import("../../device/instance.zig");
const device_init = @import("../../device/device_init.zig");

test "isDim01ContiguousTensor matches vendor stride contract" {
    const allocator = testing.allocator;
    const ctx = try ggml.ggml_init(allocator, .{ .mem_size = 1024 * 1024, .no_alloc = false, .pool_allocator = null });
    defer ggml.ggml_free(ctx);

    const base = ggml.ggml_new_tensor_4d(ctx, .F32, 4, 1, 2, 2);
    try testing.expect(isDim01ContiguousTensor(base));

    var bad_nb1 = base.*;
    bad_nb1.strides[1] += @sizeOf(f32);
    try testing.expect(!isDim01ContiguousTensor(&bad_nb1));

    var bad_nb3 = base.*;
    bad_nb3.strides[3] -= @sizeOf(f32);
    try testing.expect(!isDim01ContiguousTensor(&bad_nb3));

    const q = ggml.ggml_new_tensor_2d(ctx, .Q4_0, 32, 2);
    try testing.expect(isDim01ContiguousTensor(q));

    var bad_q_nb0 = q.*;
    bad_q_nb0.strides[0] += 1;
    try testing.expect(!isDim01ContiguousTensor(&bad_q_nb0));

    var bad_q_ne0 = q.*;
    bad_q_ne0.dims[0] += 1;
    try testing.expect(!isDim01ContiguousTensor(&bad_q_ne0));
}

test "shouldUseMatVecNcPath rejects permuted decode-style source0" {
    const allocator = testing.allocator;
    const ctx = try ggml.ggml_init(allocator, .{ .mem_size = 1024 * 1024, .no_alloc = false, .pool_allocator = null });
    defer ggml.ggml_free(ctx);

    const head_dim: i64 = 8;
    const n_ctx: i64 = 8;

    const v_cache = ggml.ggml_new_tensor_3d(ctx, .F16, head_dim, n_ctx, 1);
    const probs = ggml.ggml_new_tensor_2d(ctx, .F32, n_ctx, 1);

    const nb1 = @as(usize, @intCast(head_dim)) * @sizeOf(f16);
    const nb2 = nb1;
    const nb3 = v_cache.*.strides[2];

    const v_cache_view = ggml.ggml_view_4d(ctx, v_cache, head_dim, 1, n_ctx, 1, nb1, nb2, nb3, 0);
    const v_seq = ggml.ggml_permute(ctx, v_cache_view, 0, 2, 1, 3);
    const v_perm = ggml.ggml_permute(ctx, v_seq, 1, 0, 2, 3);
    const out = ggml.ggml_mul_mat(ctx, v_perm, probs);

    try testing.expect(isTensorPermutedConst(v_perm));
    try testing.expect(isDecodeStyleMatVecNcSource0(v_perm));
    try testing.expect(!shouldUseMatVecNcPath(v_perm, probs, out, .f16, .f32, .f32));
}

test "shouldUseMatVecNcPath rejects unrelated permuted source0" {
    const allocator = testing.allocator;
    const ctx = try ggml.ggml_init(allocator, .{ .mem_size = 1024 * 1024, .no_alloc = false, .pool_allocator = null });
    defer ggml.ggml_free(ctx);

    const base = ggml.ggml_new_tensor_4d(ctx, .F16, 4, 8, 2, 1);
    const src0 = ggml.ggml_permute(ctx, base, 1, 0, 2, 3);
    const src1 = ggml.ggml_new_tensor_4d(ctx, .F32, 8, 1, 4, 1);
    const dst = ggml.ggml_mul_mat(ctx, src0, src1);

    try testing.expect(isTensorPermutedConst(src0));
    try testing.expect(!isDecodeStyleMatVecNcSource0(src0));
    try testing.expect(!shouldUseMatVecNcPath(src0, src1, dst, .f16, .f32, .f32));
}

test "matVecNcDispatchElements matches vendor contract" {
    try testing.expectEqual(@as([3]u32, .{ 1, 5, 1 }), matVecNcDispatchElements(5, 1, 1));
    try testing.expectEqual(@as([3]u32, .{ 3, 64, 8 }), matVecNcDispatchElements(64, 3, 8));
}

test "Q8_1 x4 quantization only accepts complete 128-element packs" {
    try std.testing.expect(q8_1X4SupportsElements(128));
    try std.testing.expect(q8_1X4SupportsElements(256));
    try std.testing.expect(!q8_1X4SupportsElements(160));
    try std.testing.expect(!q8_1X4SupportsElements(0));
}

test "Q8_1 matrix routes require complete output tiles" {
    var quantized_pipeline = pipeline.VkPipeline{
        .name = "matmul_q5_k_q8_1",
        .push_constant_size = 0,
        .parameter_count = 0,
        .wg_denoms = .{ 32, 32, 1 },
        .alignment = 1,
    };

    try std.testing.expect(pipelineHasFullOutputTiles(&quantized_pipeline, 8192, 32));
    try std.testing.expect(!pipelineHasFullOutputTiles(&quantized_pipeline, 8192, 12));
    try std.testing.expect(!pipelineHasFullOutputTiles(&quantized_pipeline, 8193, 32));
    try std.testing.expect(!pipelineHasFullOutputTiles(null, 8192, 32));
}

test "selectMatVecFallbackChunkCols honors alignment and batch gating" {
    try testing.expectEqual(@as(u32, ops.MUL_MAT_VEC_MAX_COLS), selectMatVecFallbackChunkCols(1, 4, 4, true));
    try testing.expectEqual(@as(u32, 0), selectMatVecFallbackChunkCols(16, 4, 4, false));
    try testing.expectEqual(@as(u32, 0), selectMatVecFallbackChunkCols(64, 4, 12, true));
}

test "makeColumnChunkView preserves source offsets" {
    const allocator = testing.allocator;
    const ggml_ctx = try ggml.ggml_init(allocator, .{ .mem_size = 1024 * 1024, .no_alloc = false, .pool_allocator = null });
    defer ggml.ggml_free(ggml_ctx);

    const tensor = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, 4, 5);
    const host = try allocator.alloc(f32, 20);
    defer allocator.free(host);
    tensor.data = @ptrCast(host.ptr);

    const view = makeColumnChunkView(tensor, 2, 2);
    const expected_offs = 2 * tensor.strides[1];
    const expected_data = offsetHostData(tensor.data, expected_offs);

    try testing.expectEqual(@as(i64, 4), view.dims[0]);
    try testing.expectEqual(@as(i64, 2), view.dims[1]);
    try testing.expectEqual(expected_offs, view.view_offs);
    try testing.expect(view.view_src == tensor);
    try testing.expectEqual(@intFromPtr(expected_data.?), @intFromPtr(view.data.?));
}

test "makeRowChunkView preserves source offsets" {
    const allocator = testing.allocator;
    const ggml_ctx = try ggml.ggml_init(allocator, .{ .mem_size = 1024 * 1024, .no_alloc = false, .pool_allocator = null });
    defer ggml.ggml_free(ggml_ctx);

    const tensor = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, 5, 4);
    const host = try allocator.alloc(f32, 20);
    defer allocator.free(host);
    tensor.data = @ptrCast(host.ptr);

    const view = makeRowChunkView(tensor, 2, 2);
    const expected_offs = 2 * tensor.strides[0];
    const expected_data = offsetHostData(tensor.data, expected_offs);

    try testing.expectEqual(@as(i64, 2), view.dims[0]);
    try testing.expectEqual(@as(i64, 4), view.dims[1]);
    try testing.expectEqual(expected_offs, view.view_offs);
    try testing.expect(view.view_src == tensor);
    try testing.expectEqual(@intFromPtr(expected_data.?), @intFromPtr(view.data.?));
}

test "makeDimensionChunkView preserves expert-slot offsets" {
    const allocator = testing.allocator;
    const ggml_ctx = try ggml.ggml_init(allocator, .{ .mem_size = 1024 * 1024, .no_alloc = false, .pool_allocator = null });
    defer ggml.ggml_free(ggml_ctx);

    const tensor = ggml.ggml_new_tensor_3d(ggml_ctx, .F32, 4, 3, 2);
    const host = try allocator.alloc(f32, 24);
    defer allocator.free(host);
    tensor.data = @ptrCast(host.ptr);

    const view = makeDimensionChunkView(tensor, 2, 1, 1);
    const expected_offs = tensor.strides[2];
    const expected_data = offsetHostData(tensor.data, expected_offs);

    try testing.expectEqual(@as(i64, 4), view.dims[0]);
    try testing.expectEqual(@as(i64, 3), view.dims[1]);
    try testing.expectEqual(@as(i64, 1), view.dims[2]);
    try testing.expectEqual(expected_offs, view.view_offs);
    try testing.expect(view.view_src == tensor);
    try testing.expectEqual(@intFromPtr(expected_data.?), @intFromPtr(view.data.?));
}

test "selectMulMatSplitRows mirrors vendor headroom rule" {
    try testing.expectEqual(@as(u32, 2), selectMulMatSplitRows(64, 16));
    try testing.expectEqual(@as(u32, 1), selectMulMatSplitRows(64, 40));
    try testing.expectEqual(@as(u32, 0), selectMulMatSplitRows(0, 16));
    try testing.expectEqual(@as(u32, 0), selectMulMatSplitRows(64, 0));
}

test "shouldUseMulMatVecIdPath accepts supported Q8_1 source family" {
    const allocator = testing.allocator;
    const ctx = try ggml.ggml_init(allocator, .{ .mem_size = 1024 * 1024, .no_alloc = false, .pool_allocator = null });
    defer ggml.ggml_free(ctx);

    const src0 = ggml.ggml_new_tensor_2d(ctx, .Q4_0, 32, 4);
    const src1 = ggml.ggml_new_tensor_2d(ctx, .Q8_1, 32, 1);
    const ids = ggml.ggml_new_tensor_2d(ctx, .I32, 1, 1);

    try testing.expect(shouldUseMulMatVecIdPath(src0, src1, ids, .q4_0, .q8_1, .f32, 0));
}

test "shouldUseMulMatVecIdPath allows non-contiguous src0 for staged route" {
    const allocator = testing.allocator;
    const ctx = try ggml.ggml_init(allocator, .{ .mem_size = 1024 * 1024, .no_alloc = false, .pool_allocator = null });
    defer ggml.ggml_free(ctx);

    const src0 = ggml.ggml_new_tensor_2d(ctx, .Q4_0, 32, 4);
    const src1 = ggml.ggml_new_tensor_2d(ctx, .F32, 32, 1);
    const ids = ggml.ggml_new_tensor_2d(ctx, .I32, 1, 1);

    var noncontig_src0 = src0.*;
    noncontig_src0.strides[1] += noncontig_src0.type_.type_size();

    try testing.expect(shouldUseMulMatVecIdPath(&noncontig_src0, src1, ids, .q4_0, .f32, .f32, 0));
}

test "shouldUseMulMatVecIdPath ignores fused op count" {
    const allocator = testing.allocator;
    const ctx = try ggml.ggml_init(allocator, .{ .mem_size = 1024 * 1024, .no_alloc = false, .pool_allocator = null });
    defer ggml.ggml_free(ctx);

    const src0 = ggml.ggml_new_tensor_2d(ctx, .Q4_0, 32, 4);
    const src1 = ggml.ggml_new_tensor_2d(ctx, .F32, 32, 1);
    const ids = ggml.ggml_new_tensor_2d(ctx, .I32, 1, 1);

    try testing.expect(shouldUseMulMatVecIdPath(src0, src1, ids, .q4_0, .f32, .f32, 2));
}

test "mul_mat_id route stats capture routing modes" {
    resetMulMatIdRouteStats();

    recordMulMatVecIdRoute(true, true, 1);
    recordMulMatIdVecIdCandidateFallback();
    recordMulMatIdPerBatchSliceRoute();
    recordMulMatIdPerExpertSlotRoute();
    recordMulMatIdDirectRoute(true, true);

    const stats = snapshotMulMatIdRouteStats();
    try testing.expectEqual(@as(u64, 1), stats.vec_id);
    try testing.expectEqual(@as(u64, 1), stats.vec_id_fused);
    try testing.expectEqual(@as(u64, 1), stats.vec_id_quantize_y);
    try testing.expectEqual(@as(u64, 1), stats.vec_id_x_staged);
    try testing.expectEqual(@as(u64, 1), stats.vec_id_candidate_fallback);
    try testing.expectEqual(@as(u64, 1), stats.per_batch_slice);
    try testing.expectEqual(@as(u64, 1), stats.per_expert_slot);
    try testing.expectEqual(@as(u64, 1), stats.direct);
    try testing.expectEqual(@as(u64, 1), stats.direct_quantize_y);
    try testing.expectEqual(@as(u64, 1), stats.direct_staged_lowp);

    resetMulMatIdRouteStats();
    const cleared = snapshotMulMatIdRouteStats();
    try testing.expectEqual(@as(u64, 0), cleared.vec_id);
    try testing.expectEqual(@as(u64, 0), cleared.direct);
}

test "matvec scratch stats capture routes" {
    resetMatVecScratchStats();

    recordMatVecNcDirectRoute();
    recordMatVecRegularNonContigRoute(true, false, true);
    recordMatVecRegularQ8_1QuantizedY();
    recordMatVecRegularXStageTime(null);
    recordMatVecRegularQ8_1QuantizeTime(null);
    recordMatVecRegularXReuseSyncTime(null);
    recordMatVecRegularYReuseSyncTime(null);
    recordMatVecRegularZReuseSyncTime(null);
    recordMatVecRegularPreDispatchSyncTime(null);
    recordMatVecRegularPreDispatchSyncCollapsed();
    recordMatVecNcCpuUploadRoute(true, true, false);

    const stats = snapshotMatVecScratchStats();
    try testing.expectEqual(@as(u64, 1), stats.nc_direct_calls);
    try testing.expectEqual(@as(u64, 1), stats.regular_noncontig_calls);
    try testing.expectEqual(@as(u64, 1), stats.regular_x_staged);
    try testing.expectEqual(@as(u64, 0), stats.regular_y_staged);
    try testing.expectEqual(@as(u64, 1), stats.regular_dst_copyback);
    try testing.expectEqual(@as(u64, 1), stats.regular_q8_1_y_quantized);
    try testing.expectEqual(@as(u64, 1), stats.regular_x_reuse_sync_calls);
    try testing.expectEqual(@as(u64, 1), stats.regular_y_reuse_sync_calls);
    try testing.expectEqual(@as(u64, 1), stats.regular_z_reuse_sync_calls);
    try testing.expectEqual(@as(u64, 1), stats.regular_pre_dispatch_sync_calls);
    try testing.expectEqual(@as(u64, 1), stats.regular_pre_dispatch_sync_collapsed);
    try testing.expectEqual(@as(u64, 1), stats.nc_cpu_upload_calls);
    try testing.expectEqual(@as(u64, 1), stats.nc_cpu_x_upload);
    try testing.expectEqual(@as(u64, 1), stats.nc_cpu_y_upload);
    try testing.expectEqual(@as(u64, 0), stats.nc_cpu_dst_copyback);

    resetMatVecScratchStats();
    const cleared = snapshotMatVecScratchStats();
    try testing.expectEqual(@as(u64, 0), cleared.nc_direct_calls);
    try testing.expectEqual(@as(u64, 0), cleared.regular_noncontig_calls);
    try testing.expectEqual(@as(u64, 0), cleared.nc_cpu_upload_calls);
}

test "shouldUseMulMatVecIdPath rejects unsupported Q8_1 source family" {
    const allocator = testing.allocator;
    const ctx = try ggml.ggml_init(allocator, .{ .mem_size = 1024 * 1024, .no_alloc = false, .pool_allocator = null });
    defer ggml.ggml_free(ctx);

    const src0 = ggml.ggml_new_tensor_2d(ctx, .BF16, 32, 4);
    const src1 = ggml.ggml_new_tensor_2d(ctx, .Q8_1, 32, 1);
    const ids = ggml.ggml_new_tensor_2d(ctx, .I32, 1, 1);

    try testing.expect(!shouldUseMulMatVecIdPath(src0, src1, ids, .bf16, .q8_1, .f32, 0));
}

test "MMVQ profile respects hardware, minima, shader and block requirements" {
    var dev = device_mod.VkDevice.init(testing.allocator, 0);
    dev.kernel.mmvq_types = .all;
    dev.kernel.mmvq_min_k = 4096;
    dev.kernel.mmvq_min_m = 512;
    dev.integer_dot_product = false;
    try testing.expect(!shouldUseMmvq(&dev, 32, 1, 128, .q4_0));
    dev.integer_dot_product = true;
    try testing.expect(!shouldUseMmvq(&dev, 32, 1, 128, .q4_0));
    dev.integer_dot_product_4x8_signed_accelerated = true;
    try testing.expect(!shouldUseMmvq(&dev, 32, 1, 128, .q4_0));
    dev.kernel.mmvq_min_k = 0;
    dev.kernel.mmvq_min_m = 0;
    try testing.expect(shouldUseMmvq(&dev, 32, 1, 128, .q4_0));
    try testing.expect(!shouldUseMmvq(&dev, 32, 1, 128, .f32));
    try testing.expect(!shouldUseMmvq(&dev, 32, 4, 4096, .iq4_xs));
    try testing.expect(!shouldUseMmvq(&dev, 32, 8, 48, .q4_0));
    try testing.expect(!shouldUseMmvq(&dev, 32, 1, 128, .q6_k));
    try testing.expect(!shouldUseMmvq(&dev, 32, 1, 0, .q4_0));

    dev.kernel.mmvq_types = .empty;
    try testing.expect(!shouldUseMmvq(&dev, 4096, 4, 8192, .q4_0));
}

test "MMVQ is off by default and profile enables supported work" {
    var dev = device_mod.VkDevice.init(testing.allocator, 0);
    dev.integer_dot_product = true;
    try testing.expect(!shouldUseMmvq(&dev, 4096, 4, 8192, .q4_0));
    dev.integer_dot_product_4x8_signed_accelerated = true;
    dev.kernel.mmvq_types = .all;
    try testing.expect(shouldUseMmvq(&dev, 32, 1, 128, .q4_0));
    try testing.expect(shouldUseMmvq(&dev, 128, 1, 256, .q6_k));
    try testing.expect(shouldUseMmvq(&dev, 128, 1, 32, .q8_0));
    dev.kernel.mmvq_types = .empty;
    try testing.expect(!shouldUseMmvq(&dev, 128, 1, 8192, .q4_0));
}

test "MMVQ decode and batched masks select independent type sets" {
    var dev = device_mod.VkDevice.init(testing.allocator, 0);
    dev.integer_dot_product = true;
    dev.integer_dot_product_4x8_signed_accelerated = true;
    dev.kernel.mmvq_types = .all;
    dev.kernel.mmvq_n1_types = device_profiles.QuantTypeMask.bit(.q4_0);
    dev.kernel.mmvq_batch_types = device_profiles.QuantTypeMask.bit(.q6_k);

    try testing.expect(shouldUseMmvq(&dev, 128, 1, 4096, .q4_0));
    try testing.expect(!shouldUseMmvq(&dev, 128, 1, 4096, .q6_k));
    try testing.expect(!shouldUseMmvq(&dev, 128, 4, 4096, .q4_0));
    try testing.expect(shouldUseMmvq(&dev, 128, 4, 4096, .q6_k));
}

test "MMVQ profile minima constrain batches" {
    var dev = device_mod.VkDevice.init(testing.allocator, 0);
    dev.integer_dot_product = true;
    dev.integer_dot_product_4x8_signed_accelerated = true;
    dev.kernel.mmvq_types = .all;
    dev.kernel.mmvq_min_k = 1024;
    try testing.expect(shouldUseMmvq(&dev, 128, 1, 1024, .q4_0));
    try testing.expect(shouldUseMmvq(&dev, 64, 1, 1024, .q4_0));
    dev.kernel.mmvq_min_m = 64;
    try testing.expect(shouldUseMmvq(&dev, 64, 1, 1024, .q4_0));
    try testing.expect(!shouldUseMmvq(&dev, 63, 4, 1024, .q4_0));
    try testing.expect(!shouldUseMmvq(&dev, 64, 4, 992, .q4_0));
}

test "MMVQ type and maximum dimensions constrain batch overrides" {
    var dev = device_mod.VkDevice.init(testing.allocator, 0);
    dev.integer_dot_product = true;
    dev.integer_dot_product_4x8_signed_accelerated = true;
    dev.kernel.mmvq_types = .all;
    dev.kernel.mmvq_batch_override = true;
    dev.kernel.mmvq_min_k = 4096;
    dev.kernel.mmvq_types = device_profiles.QuantTypeMask.fromRaw(
        device_profiles.QuantTypeMask.bit(.q4_0).toRaw() |
            device_profiles.QuantTypeMask.bit(.q6_k).toRaw(),
    );
    dev.kernel.mmvq_max_m = 256;
    dev.kernel.mmvq_max_k = 8192;

    try testing.expect(shouldUseMmvq(&dev, 128, 4, 1024, .q4_0));
    try testing.expect(!shouldUseMmvq(&dev, 128, 4, 1024, .q8_0));
    try testing.expect(!shouldUseMmvq(&dev, 257, 4, 4096, .q4_0));
    try testing.expect(!shouldUseMmvq(&dev, 128, 4, 8448, .q4_0));

    dev.kernel.mmvq_types = .empty;
    try testing.expect(!shouldUseMmvq(&dev, 128, 4, 4096, .q4_0));
}

test "shouldUseMulMatIdQuantizeY follows explicit MMVQ profile and legality" {
    const allocator = testing.allocator;
    const ctx = try ggml.ggml_init(allocator, .{ .mem_size = 1024 * 1024, .no_alloc = false, .pool_allocator = null });
    defer ggml.ggml_free(ctx);

    // 128 elements keeps the local Q8_1 X4 scratch constraint (ne % 128 == 0) satisfied so
    // this test exercises only the vendor base restrictions.
    const src1 = ggml.ggml_new_tensor_3d(ctx, .F32, 32, 4, 1);
    var dev = device_mod.VkDevice.init(testing.allocator, 0);
    defer dev.deinit();
    dev.integer_dot_product = true;
    dev.integer_dot_product_4x8_signed_accelerated = true;
    dev.coopmat2 = false;
    dev.kernel.mmvq_types = .all;

    try testing.expect(shouldUseMulMatIdQuantizeY(&dev, .q4_0, 2, src1, .f32, .f32));

    dev.coopmat2 = true;
    try testing.expect(shouldUseMulMatIdQuantizeY(&dev, .q4_0, 2, src1, .f32, .f32));

    dev.coopmat2 = false;
    try testing.expect(!shouldUseMulMatIdQuantizeY(&dev, .bf16, 2, src1, .f32, .f32));

    dev.integer_dot_product = false;
    try testing.expect(!shouldUseMulMatIdQuantizeY(&dev, .q4_0, 2, src1, .f32, .f32));
}

test "shouldUseMulMatIdQuantizeY keeps local q8_1 row alignment guard" {
    const allocator = testing.allocator;
    const ctx = try ggml.ggml_init(allocator, .{ .mem_size = 1024 * 1024, .no_alloc = false, .pool_allocator = null });
    defer ggml.ggml_free(ctx);

    const misaligned_src1 = ggml.ggml_new_tensor_3d(ctx, .F32, 36, 1, 1);
    var dev = device_mod.VkDevice.init(testing.allocator, 0);
    defer dev.deinit();
    dev.integer_dot_product = true;
    dev.integer_dot_product_4x8_signed_accelerated = true;
    dev.coopmat2 = false;
    dev.kernel.mmvq_types = .all;

    try testing.expect(!shouldUseMulMatIdQuantizeY(&dev, .q4_0, 1, misaligned_src1, .f32, .f32));
}

test "shouldUseMulMatIdQuantizeY does not depend on MMVQ batch heuristic" {
    const allocator = testing.allocator;
    const ctx = try ggml.ggml_init(allocator, .{ .mem_size = 1024 * 1024, .no_alloc = false, .pool_allocator = null });
    defer ggml.ggml_free(ctx);

    const src1_single = ggml.ggml_new_tensor_3d(ctx, .F32, 1024, 1, 1);
    const src1_multi = ggml.ggml_new_tensor_3d(ctx, .F32, 1024, 1, 4);

    var dev = device_mod.VkDevice.init(testing.allocator, 0);
    defer dev.deinit();
    dev.integer_dot_product = true;
    dev.integer_dot_product_4x8_signed_accelerated = true;
    dev.kernel.mmvq_types = .all;
    dev.kernel.mmvq_min_k = 0;
    try testing.expect(shouldUseMulMatIdQuantizeY(&dev, .q4_0, 1024, src1_single, .f32, .f32));
    try testing.expect(shouldUseMulMatIdQuantizeY(&dev, .q4_0, 1024, src1_multi, .f32, .f32));
}

test "shouldUseMulMatIdQuantizeY allows q6_k with explicit profile" {
    const allocator = testing.allocator;
    const ctx = try ggml.ggml_init(allocator, .{ .mem_size = 1024 * 1024, .no_alloc = false, .pool_allocator = null });
    defer ggml.ggml_free(ctx);

    const src1 = ggml.ggml_new_tensor_3d(ctx, .F32, 256, 1, 1);
    var dev = device_mod.VkDevice.init(testing.allocator, 0);
    dev.integer_dot_product = true;
    dev.integer_dot_product_4x8_signed_accelerated = true;
    dev.kernel.mmvq_types = .all;
    try testing.expect(shouldUseMulMatIdQuantizeY(&dev, .q6_k, 8, src1, .f32, .f32));
}

test "shouldUseMulMatVecIdQuantizeY uses explicit profile for either batch shape" {
    const allocator = testing.allocator;
    const ctx = try ggml.ggml_init(allocator, .{ .mem_size = 1024 * 1024, .no_alloc = false, .pool_allocator = null });
    defer ggml.ggml_free(ctx);

    const src1_single = ggml.ggml_new_tensor_3d(ctx, .F32, 1024, 1, 1);
    const src1_multi = ggml.ggml_new_tensor_3d(ctx, .F32, 1024, 1, 4);

    var dev = device_mod.VkDevice.init(testing.allocator, 0);
    dev.integer_dot_product = true;
    dev.integer_dot_product_4x8_signed_accelerated = true;
    dev.kernel.mmvq_types = .all;
    try testing.expect(shouldUseMulMatVecIdQuantizeY(&dev, .q4_0, 1024, src1_single, .f32));
    try testing.expect(shouldUseMulMatVecIdQuantizeY(&dev, .q4_0, 1024, src1_multi, .f32));
    dev.kernel.mmvq_min_k = 2048;
    try testing.expect(!shouldUseMulMatVecIdQuantizeY(&dev, .q4_0, 1024, src1_multi, .f32));
}

test "shouldStageMulMatIdSrc1ToF16 matches local staged fallback subset" {
    const allocator = testing.allocator;
    const ctx = try ggml.ggml_init(allocator, .{ .mem_size = 1024 * 1024, .no_alloc = false, .pool_allocator = null });
    defer ggml.ggml_free(ctx);

    const contig_src1 = ggml.ggml_new_tensor_3d(ctx, .F32, 32, 2, 1);
    const multi_batch_src1 = ggml.ggml_new_tensor_4d(ctx, .F32, 32, 2, 2, 1);

    var noncontig_src1 = contig_src1.*;
    noncontig_src1.strides[1] += @sizeOf(f32);

    try testing.expect(shouldStageMulMatIdSrc1ToF16(.q4_0, &noncontig_src1, .f32, true, true));
    try testing.expect(shouldStageMulMatIdSrc1ToF16(.q4_0, contig_src1, .f32, false, true));
    try testing.expect(!shouldStageMulMatIdSrc1ToF16(.q4_0, contig_src1, .f32, true, true));
    try testing.expect(!shouldStageMulMatIdSrc1ToF16(.bf16, contig_src1, .f32, false, true));
    try testing.expect(!shouldStageMulMatIdSrc1ToF16(.q4_0, multi_batch_src1, .f32, false, true));
}

test "shouldStageMulMatIdSrc1ToBf16 matches local staged fallback subset" {
    const allocator = testing.allocator;
    const ctx = try ggml.ggml_init(allocator, .{ .mem_size = 1024 * 1024, .no_alloc = false, .pool_allocator = null });
    defer ggml.ggml_free(ctx);

    const contig_src1 = ggml.ggml_new_tensor_3d(ctx, .F32, 32, 2, 1);
    const multi_batch_src1 = ggml.ggml_new_tensor_4d(ctx, .F32, 32, 2, 2, 1);

    var noncontig_src1 = contig_src1.*;
    noncontig_src1.strides[1] += @sizeOf(f32);

    try testing.expect(shouldStageMulMatIdSrc1ToBf16(.bf16, contig_src1, .f32, true));
    try testing.expect(shouldStageMulMatIdSrc1ToBf16(.bf16, &noncontig_src1, .f32, true));
    try testing.expect(!shouldStageMulMatIdSrc1ToBf16(.bf16, contig_src1, .f32, false));
    try testing.expect(!shouldStageMulMatIdSrc1ToBf16(.q4_0, contig_src1, .f32, true));
    try testing.expect(!shouldStageMulMatIdSrc1ToBf16(.bf16, contig_src1, .f16, true));
    try testing.expect(!shouldStageMulMatIdSrc1ToBf16(.bf16, multi_batch_src1, .f32, true));
}

test "shouldDispatchMulMatIdPerExpertSlot matches multi-slot fallback subset" {
    const allocator = testing.allocator;
    const ctx = try ggml.ggml_init(allocator, .{ .mem_size = 1024 * 1024, .no_alloc = false, .pool_allocator = null });
    defer ggml.ggml_free(ctx);

    const src1 = ggml.ggml_new_tensor_3d(ctx, .F32, 32, 2, 3);
    const ids = ggml.ggml_new_tensor_2d(ctx, .I32, 2, 3);
    const dst = ggml.ggml_new_tensor_4d(ctx, .F32, 4, 2, 3, 1);

    try testing.expect(shouldDispatchMulMatIdPerExpertSlot(src1, ids, dst, .f32, false, false));
    try testing.expect(!shouldDispatchMulMatIdPerExpertSlot(src1, ids, dst, .f32, true, true));
    try testing.expect(!shouldDispatchMulMatIdPerExpertSlot(src1, ids, dst, .bf16, false, false));

    var noncontig_src1 = src1.*;
    noncontig_src1.strides[1] += @sizeOf(f32);
    try testing.expect(shouldDispatchMulMatIdPerExpertSlot(&noncontig_src1, ids, dst, .f16, true, false));

    const mismatched_dst = ggml.ggml_new_tensor_4d(ctx, .F32, 4, 2, 2, 1);
    try testing.expect(!shouldDispatchMulMatIdPerExpertSlot(src1, ids, mismatched_dst, .f32, false, false));
}

test "shouldDispatchMulMatIdPerBatchSlice catches MoE-style multi-token batches" {
    const allocator = testing.allocator;
    const ctx = try ggml.ggml_init(allocator, .{ .mem_size = 1024 * 1024, .no_alloc = false, .pool_allocator = null });
    defer ggml.ggml_free(ctx);

    const src1 = ggml.ggml_new_tensor_3d(ctx, .F32, 32, 1, 3);
    const ids = ggml.ggml_new_tensor_2d(ctx, .I32, 2, 3);
    const dst = ggml.ggml_new_tensor_4d(ctx, .F32, 4, 2, 3, 1);

    try testing.expect(shouldDispatchMulMatIdPerBatchSlice(src1, ids, dst, .f32));
    try testing.expect(shouldDispatchMulMatIdPerBatchSlice(src1, ids, dst, .f16));
    try testing.expect(!shouldDispatchMulMatIdPerBatchSlice(src1, ids, dst, .bf16));

    const single_batch_ids = ggml.ggml_new_tensor_2d(ctx, .I32, 2, 1);
    try testing.expect(!shouldDispatchMulMatIdPerBatchSlice(src1, single_batch_ids, dst, .f32));

    const wrong_src1 = ggml.ggml_new_tensor_3d(ctx, .F32, 32, 2, 3);
    try testing.expect(!shouldDispatchMulMatIdPerBatchSlice(wrong_src1, ids, dst, .f32));
}

test "makeContigScratchAsTypeWithPaddedDim1 grows dim1 layout" {
    const allocator = testing.allocator;
    const ctx = try ggml.ggml_init(allocator, .{ .mem_size = 1024 * 1024, .no_alloc = false, .pool_allocator = null });
    defer ggml.ggml_free(ctx);

    const src1 = ggml.ggml_new_tensor_3d(ctx, .F32, 32, 3, 1);
    const padded = makeContigScratchAsTypeWithPaddedDim1(src1, .F16, 4);

    try testing.expectEqual(@as(i64, 32), padded.dims[0]);
    try testing.expectEqual(@as(i64, 4), padded.dims[1]);
    try testing.expectEqual(@as(usize, 2), padded.strides[0]);
    try testing.expectEqual(@as(usize, 64), padded.strides[1]);
    try testing.expectEqual(@as(usize, 256), padded.strides[2]);
}

test "paddedMulMatIdN rounds up to pipeline workgroup width" {
    try testing.expectEqual(@as(u32, 64), paddedMulMatIdN(33, 64));
    try testing.expectEqual(@as(u32, 64), paddedMulMatIdN(64, 64));
    try testing.expectEqual(@as(u32, 17), paddedMulMatIdN(17, 1));
}

test "dispatchMulMat: missing source returns InvalidTensor" {
    const allocator = testing.allocator;
    var compute_ctx = graph.GraphComputeContext.init(allocator);
    defer compute_ctx.deinit();

    const ggml_ctx = try ggml.ggml_init(allocator, .{ .mem_size = 1024 * 1024, .no_alloc = false, .pool_allocator = null });
    defer ggml.ggml_free(ggml_ctx);

    const rhs = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, 4, 1);
    const dst = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, 3, 1);

    try testing.expectError(OpError.InvalidTensor, dispatchMulMat(&compute_ctx, null, rhs, dst));
}

test "dispatchMulMat: missing device returns NoDevice" {
    const allocator = testing.allocator;
    var compute_ctx = graph.GraphComputeContext.init(allocator);
    defer compute_ctx.deinit();

    const ggml_ctx = try ggml.ggml_init(allocator, .{ .mem_size = 1024 * 1024, .no_alloc = false, .pool_allocator = null });
    defer ggml.ggml_free(ggml_ctx);

    const lhs = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, 4, 3);
    const rhs = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, 4, 1);
    const dst = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, 3, 1);

    try testing.expectError(OpError.NoDevice, dispatchMulMat(&compute_ctx, lhs, rhs, dst));
}

test "dispatchMulMatId: missing ids returns InvalidTensor" {
    const allocator = testing.allocator;
    var compute_ctx = graph.GraphComputeContext.init(allocator);
    defer compute_ctx.deinit();

    const ggml_ctx = try ggml.ggml_init(allocator, .{ .mem_size = 1024 * 1024, .no_alloc = false, .pool_allocator = null });
    defer ggml.ggml_free(ggml_ctx);

    const weights = ggml.ggml_new_tensor_3d(ggml_ctx, .F32, 4, 2, 2);
    const input = ggml.ggml_new_tensor_3d(ggml_ctx, .F32, 4, 1, 1);
    const dst = ggml.ggml_new_tensor_4d(ggml_ctx, .F32, 2, 1, 1, 1);

    try testing.expectError(OpError.InvalidTensor, dispatchMulMatId(&compute_ctx, weights, input, null, null, dst));
}

test "dispatchMulMatId: missing device returns NoDevice" {
    const allocator = testing.allocator;
    var compute_ctx = graph.GraphComputeContext.init(allocator);
    defer compute_ctx.deinit();

    const ggml_ctx = try ggml.ggml_init(allocator, .{ .mem_size = 1024 * 1024, .no_alloc = false, .pool_allocator = null });
    defer ggml.ggml_free(ggml_ctx);

    const weights = ggml.ggml_new_tensor_3d(ggml_ctx, .F32, 4, 2, 2);
    const input = ggml.ggml_new_tensor_3d(ggml_ctx, .F32, 4, 1, 1);
    const ids = ggml.ggml_new_tensor_2d(ggml_ctx, .I32, 1, 1);
    const dst = ggml.ggml_new_tensor_4d(ggml_ctx, .F32, 2, 1, 1, 1);

    try testing.expectError(OpError.NoDevice, dispatchMulMatId(&compute_ctx, weights, input, ids, null, dst));
}

const TestContext = struct {
    allocator: std.mem.Allocator,
    buf_ctx: *buffer_context.BufferContext,
    ggml_ctx: *ggml.ggml_context,
    vk_backend: *backend_mod.VkBackendContext,

    fn init(allocator: std.mem.Allocator) !TestContext {
        instance.instanceInit(allocator) catch return error.SkipZigTest;
        errdefer instance.instanceDeinit();

        _ = backend_mod.getRegistry(allocator) catch {
            instance.instanceDeinit();
            return error.SkipZigTest;
        };
        errdefer backend_mod.deinitRegistry();

        if (buffer_context.getGlobalContext() == null) {
            const dev = device_init.getDevice(allocator, 0) catch {
                backend_mod.deinitRegistry();
                instance.instanceDeinit();
                return error.SkipZigTest;
            };
            buffer_context.initGlobalContext(allocator, dev) catch {
                backend_mod.deinitRegistry();
                instance.instanceDeinit();
                return error.SkipZigTest;
            };
        }
        const buf_ctx = buffer_context.getGlobalContext() orelse {
            backend_mod.deinitRegistry();
            instance.instanceDeinit();
            return error.SkipZigTest;
        };

        const ggml_ctx = ggml.ggml_init(allocator, .{
            .mem_size = 64 * 1024 * 1024,
            .no_alloc = false,
            .pool_allocator = null,
        }) catch {
            backend_mod.deinitRegistry();
            instance.instanceDeinit();
            return error.SkipZigTest;
        };
        errdefer ggml.ggml_free(ggml_ctx);

        const vk_backend = backend_mod.backendVkInit(allocator, 0) catch {
            backend_mod.deinitRegistry();
            instance.instanceDeinit();
            return error.SkipZigTest;
        };

        return .{
            .allocator = allocator,
            .buf_ctx = buf_ctx,
            .ggml_ctx = ggml_ctx,
            .vk_backend = vk_backend,
        };
    }

    fn deinit(self: *TestContext) void {
        backend_mod.backendVkFree(self.allocator, self.vk_backend);
        ggml.ggml_free(self.ggml_ctx);
        backend_mod.deinitRegistry();
        instance.instanceDeinit();
    }

    fn executeGraph(self: *TestContext, output: *ggml.ggml_tensor_struct) !void {
        var cgraph = try ggml.ggml_cgraph.init(self.allocator, 64);
        defer cgraph.deinit(self.allocator);
        try cgraph.build_forward_expand(output);
        try backend_mod.backendGraphCompute(self.vk_backend, @ptrCast(&cgraph));
    }

    fn readF32(self: *TestContext, tensor: *ggml.ggml_tensor_struct) ![]f32 {
        const buf = self.buf_ctx.getTensorBuffer(tensor) orelse return error.BufferNotFound;
        const n = @as(usize, @intCast(tensor.dims[0] * tensor.dims[1] * tensor.dims[2] * tensor.dims[3]));
        const result = try self.allocator.alloc(f32, n);
        errdefer self.allocator.free(result);
        const base: u64 = self.buf_ctx.getTensorOffset(tensor) + @as(u64, @intCast(tensor.view_offs));
        buffer.bufferRead(buf, base, @ptrCast(result.ptr), @intCast(n * @sizeOf(f32))) catch return error.ReadFailed;
        return result;
    }
};

// Test mat-vec multiplication: y = A @ x where A is [K, M] and x is [K, 1]
// Result y is [M, 1]
test "dispatchMulMat mat-vec basic" {
    const allocator = testing.allocator;
    var ctx = TestContext.init(allocator) catch |err| {
        if (err == error.VulkanUnavailable or err == error.GgmlInitFailed) return;
        return err;
    };
    defer ctx.deinit();

    // Create weight matrix A [K=4, M=3] and input vector x [K=4, N=1]
    const K: i64 = 4;
    const M: i64 = 3;
    const a = ggml.ggml_new_tensor_2d(ctx.ggml_ctx, .F32, K, M);
    const x = ggml.ggml_new_tensor_2d(ctx.ggml_ctx, .F32, K, 1);

    // Allocate host memory for tensors
    const host_a = try allocator.alloc(f32, @intCast(K * M));
    defer allocator.free(host_a);
    const host_x = try allocator.alloc(f32, @intCast(K));
    defer allocator.free(host_x);

    // Initialize weights: A[m,k] = (m+1) * (k+1)
    // A = [[1, 2, 3, 4],
    //      [2, 4, 6, 8],
    //      [3, 6, 9, 12]]
    for (0..@intCast(M)) |m| {
        for (0..@intCast(K)) |k| {
            host_a[m * @as(usize, @intCast(K)) + k] = @as(f32, @floatFromInt((m + 1) * (k + 1)));
        }
    }
    a.data = @ptrCast(host_a.ptr);

    // Initialize input vector: x = [1, 2, 3, 4]
    for (0..@intCast(K)) |k| {
        host_x[k] = @as(f32, @floatFromInt(k + 1));
    }
    x.data = @ptrCast(host_x.ptr);

    // Allocate and upload to GPU
    _ = try ctx.buf_ctx.allocateAndUpload(a);
    _ = try ctx.buf_ctx.allocateAndUpload(x);

    // Compute y = A @ x
    const y = ggml.ggml_mul_mat(ctx.ggml_ctx, a, x);
    _ = try ctx.buf_ctx.allocateForTensor(y);

    try ctx.executeGraph(y);

    const result = try ctx.readF32(y);
    defer allocator.free(result);

    // Expected: y[m] = sum_k(A[m,k] * x[k])
    // y[0] = 1*1 + 2*2 + 3*3 + 4*4 = 1 + 4 + 9 + 16 = 30
    // y[1] = 2*1 + 4*2 + 6*3 + 8*4 = 2 + 8 + 18 + 32 = 60
    // y[2] = 3*1 + 6*2 + 9*3 + 12*4 = 3 + 12 + 27 + 48 = 90
    const expected = [_]f32{ 30.0, 60.0, 90.0 };
    for (expected, 0..) |exp, i| {
        const diff = @abs(result[i] - exp);
        if (diff > 0.01) {
            std.debug.print("Mat-vec mismatch at {}: got {d:.4}, expected {d:.4}\n", .{ i, result[i], exp });
            return error.TestFailed;
        }
    }
}

// Test mat-vec with N > 1 (batch_n path)
test "dispatchMulMat mat-vec batch" {
    const allocator = testing.allocator;
    var ctx = TestContext.init(allocator) catch |err| {
        if (err == error.VulkanUnavailable or err == error.GgmlInitFailed) return;
        return err;
    };
    defer ctx.deinit();

    // A [K=4, M=3], X [K=4, N=2]
    const K: i64 = 4;
    const M: i64 = 3;
    const N: i64 = 2;
    const a = ggml.ggml_new_tensor_2d(ctx.ggml_ctx, .F32, K, M);
    const x = ggml.ggml_new_tensor_2d(ctx.ggml_ctx, .F32, K, N);

    // Allocate host memory for tensors
    const host_a = try allocator.alloc(f32, @intCast(K * M));
    defer allocator.free(host_a);
    const host_x = try allocator.alloc(f32, @intCast(K * N));
    defer allocator.free(host_x);

    // Initialize A: identity-ish pattern
    for (0..@intCast(M)) |m| {
        for (0..@intCast(K)) |k| {
            host_a[m * @as(usize, @intCast(K)) + k] = if (m == k) 1.0 else 0.0;
        }
    }
    a.data = @ptrCast(host_a.ptr);
    // Since K=4, M=3, the matrix is effectively:
    // A = [[1, 0, 0, 0],
    //      [0, 1, 0, 0],
    //      [0, 0, 1, 0]]

    // Initialize X: two columns
    // Column 0: [1, 2, 3, 4]
    host_x[0] = 1.0;
    host_x[1] = 2.0;
    host_x[2] = 3.0;
    host_x[3] = 4.0;
    // Column 1: [5, 6, 7, 8]
    host_x[4] = 5.0;
    host_x[5] = 6.0;
    host_x[6] = 7.0;
    host_x[7] = 8.0;
    x.data = @ptrCast(host_x.ptr);

    // Allocate and upload to GPU
    _ = try ctx.buf_ctx.allocateAndUpload(a);
    _ = try ctx.buf_ctx.allocateAndUpload(x);

    const y = ggml.ggml_mul_mat(ctx.ggml_ctx, a, x);
    _ = try ctx.buf_ctx.allocateForTensor(y);

    try ctx.executeGraph(y);

    const result = try ctx.readF32(y);
    defer allocator.free(result);

    // Y = A @ X: [M, N] = [3, 2]
    // Column 0: [1, 2, 3] (first 3 elements of X col 0)
    // Column 1: [5, 6, 7] (first 3 elements of X col 1)
    const expected = [_]f32{ 1.0, 2.0, 3.0, 5.0, 6.0, 7.0 };
    for (expected, 0..) |exp, i| {
        const diff = @abs(result[i] - exp);
        if (diff > 0.01) {
            std.debug.print("Mat-vec batch mismatch at {}: got {d:.4}, expected {d:.4}\n", .{ i, result[i], exp });
            return error.TestFailed;
        }
    }
}

// Test mat-mat multiplication: Y = A @ X where N > 8 (uses GEMM path)
test "dispatchMulMat mat-mat GEMM" {
    const allocator = testing.allocator;
    var ctx = TestContext.init(allocator) catch |err| {
        if (err == error.VulkanUnavailable or err == error.GgmlInitFailed) return;
        return err;
    };
    defer ctx.deinit();

    // A [K=8, M=4], X [K=8, N=16] -> Y [M=4, N=16]
    // N=16 forces the GEMM path (> 8)
    const K: i64 = 8;
    const M: i64 = 4;
    const N: i64 = 16;
    const a = ggml.ggml_new_tensor_2d(ctx.ggml_ctx, .F32, K, M);
    const x = ggml.ggml_new_tensor_2d(ctx.ggml_ctx, .F32, K, N);

    // Allocate host memory for tensors
    const host_a = try allocator.alloc(f32, @intCast(K * M));
    defer allocator.free(host_a);
    const host_x = try allocator.alloc(f32, @intCast(K * N));
    defer allocator.free(host_x);

    // Initialize A: simple pattern A[m,k] = 1.0 for all
    for (0..@intCast(M * K)) |i| {
        host_a[i] = 1.0;
    }
    a.data = @ptrCast(host_a.ptr);

    // Initialize X: X[k,n] = 1.0 for all
    for (0..@intCast(K * N)) |i| {
        host_x[i] = 1.0;
    }
    x.data = @ptrCast(host_x.ptr);

    // Allocate and upload to GPU
    _ = try ctx.buf_ctx.allocateAndUpload(a);
    _ = try ctx.buf_ctx.allocateAndUpload(x);

    const y = ggml.ggml_mul_mat(ctx.ggml_ctx, a, x);
    _ = try ctx.buf_ctx.allocateForTensor(y);

    try ctx.executeGraph(y);

    const result = try ctx.readF32(y);
    defer allocator.free(result);

    // Each element of Y should be K (sum of K ones)
    const expected_val: f32 = @floatFromInt(K);
    for (result, 0..) |val, i| {
        const diff = @abs(val - expected_val);
        if (diff > 0.01) {
            std.debug.print("Mat-mat mismatch at {}: got {d:.4}, expected {d:.4}\n", .{ i, val, expected_val });
            return error.TestFailed;
        }
    }
}

test "dispatchMulMat mat-mat forced large-M split" {
    const allocator = testing.allocator;
    var ctx = TestContext.init(allocator) catch |err| {
        if (err == error.VulkanUnavailable or err == error.GgmlInitFailed) return;
        return err;
    };
    defer ctx.deinit();

    const K: i64 = 8;
    const M: i64 = 8;
    const N: i64 = 16;
    const a = ggml.ggml_new_tensor_2d(ctx.ggml_ctx, .F32, K, M);
    const x = ggml.ggml_new_tensor_2d(ctx.ggml_ctx, .F32, K, N);

    const host_a = try allocator.alloc(f32, @intCast(K * M));
    defer allocator.free(host_a);
    const host_x = try allocator.alloc(f32, @intCast(K * N));
    defer allocator.free(host_x);

    @memset(host_a, 1.0);
    @memset(host_x, 1.0);
    a.data = @ptrCast(host_a.ptr);
    x.data = @ptrCast(host_x.ptr);

    _ = try ctx.buf_ctx.allocateAndUpload(a);
    _ = try ctx.buf_ctx.allocateAndUpload(x);

    const y = ggml.ggml_mul_mat(ctx.ggml_ctx, a, x);
    _ = try ctx.buf_ctx.allocateForTensor(y);

    try testing.expect(a.nbytes() > 64);

    const original_max_storage_range = ctx.buf_ctx.device.properties.limits.max_storage_buffer_range;
    defer ctx.buf_ctx.device.properties.limits.max_storage_buffer_range = original_max_storage_range;
    ctx.buf_ctx.device.properties.limits.max_storage_buffer_range = 64;

    try ctx.executeGraph(y);

    const result = try ctx.readF32(y);
    defer allocator.free(result);

    const expected_val: f32 = @floatFromInt(K);
    for (result, 0..) |val, i| {
        const diff = @abs(val - expected_val);
        if (diff > 0.01) {
            std.debug.print("Forced split mat-mat mismatch at {}: got {d:.4}, expected {d:.4}\n", .{ i, val, expected_val });
            return error.TestFailed;
        }
    }
}

// Test larger mat-mat with varying values
test "dispatchMulMat mat-mat varying" {
    const allocator = testing.allocator;
    var ctx = TestContext.init(allocator) catch |err| {
        if (err == error.VulkanUnavailable or err == error.GgmlInitFailed) return;
        return err;
    };
    defer ctx.deinit();

    // A [K=4, M=2], X [K=4, N=12] -> Y [M=2, N=12]
    const K: i64 = 4;
    const M: i64 = 2;
    const N: i64 = 12;
    const a = ggml.ggml_new_tensor_2d(ctx.ggml_ctx, .F32, K, M);
    const x = ggml.ggml_new_tensor_2d(ctx.ggml_ctx, .F32, K, N);

    // Allocate host memory for tensors
    const host_a = try allocator.alloc(f32, @intCast(K * M));
    defer allocator.free(host_a);
    const host_x = try allocator.alloc(f32, @intCast(K * N));
    defer allocator.free(host_x);

    // A = [[1, 0, 0, 0],
    //      [0, 1, 0, 0]]
    @memset(host_a, 0.0);
    host_a[0] = 1.0; // A[0,0] = 1
    host_a[5] = 1.0; // A[1,1] = 1
    a.data = @ptrCast(host_a.ptr);

    // X: each column n has x[k] = n + k
    for (0..@intCast(N)) |n| {
        for (0..@intCast(K)) |k| {
            host_x[n * @as(usize, @intCast(K)) + k] = @as(f32, @floatFromInt(n + k));
        }
    }
    x.data = @ptrCast(host_x.ptr);

    // Allocate and upload to GPU
    _ = try ctx.buf_ctx.allocateAndUpload(a);
    _ = try ctx.buf_ctx.allocateAndUpload(x);

    const y = ggml.ggml_mul_mat(ctx.ggml_ctx, a, x);
    _ = try ctx.buf_ctx.allocateForTensor(y);

    try ctx.executeGraph(y);

    const result = try ctx.readF32(y);
    defer allocator.free(result);

    // Y[m,n] = sum_k(A[m,k] * X[k,n])
    // Y[0,n] = X[0,n] = n (since A[0,0]=1 and rest are 0)
    // Y[1,n] = X[1,n] = n+1 (since A[1,1]=1 and rest are 0)
    for (0..@intCast(N)) |n| {
        const y0 = result[n * @as(usize, @intCast(M)) + 0];
        const y1 = result[n * @as(usize, @intCast(M)) + 1];
        const exp0: f32 = @floatFromInt(n);
        const exp1: f32 = @floatFromInt(n + 1);

        if (@abs(y0 - exp0) > 0.01 or @abs(y1 - exp1) > 0.01) {
            std.debug.print("Mat-mat varying mismatch at n={}: got ({d:.4}, {d:.4}), expected ({d:.4}, {d:.4})\n", .{ n, y0, y1, exp0, exp1 });
            return error.TestFailed;
        }
    }
}

test "dispatchMulMat mat-mat q6_kxf32" {
    const allocator = testing.allocator;
    var ctx = TestContext.init(allocator) catch |err| {
        if (err == error.VulkanUnavailable or err == error.GgmlInitFailed) return;
        return err;
    };
    defer ctx.deinit();

    const K: usize = 256;
    const M: usize = 8;
    const N: usize = 33;

    const w = ggml.ggml_new_tensor_2d(ctx.ggml_ctx, .Q6_K, @intCast(K), @intCast(M));
    const x = ggml.ggml_new_tensor_2d(ctx.ggml_ctx, .F32, @intCast(K), @intCast(N));
    const y = ggml.ggml_mul_mat(ctx.ggml_ctx, w, x);
    // All-positive inputs reach ~700 across K=256; pin F32 accumulation for strict 0.2 abs check.
    y.mul_mat_set_prec(.F32);

    const row_bytes: usize = ggml.ggml_type.row_size(.Q6_K, @intCast(K));
    try testing.expectEqual(@as(usize, 210), row_bytes);

    const host_w = try allocator.alloc(u8, row_bytes * M);
    defer allocator.free(host_w);
    const host_x = try allocator.alloc(f32, K * N);
    defer allocator.free(host_x);

    for (0..N) |n| {
        for (0..K) |k| {
            host_x[n * K + k] = @as(f32, @floatFromInt(k)) * 0.001 + @as(f32, @floatFromInt(n)) * 0.01;
        }
    }

    const BlockQ6K = @import("../../../../types.zig").BlockQ6_K;

    for (0..M) |m| {
        const row = host_w[m * row_bytes ..][0..row_bytes];
        @memset(row, 0);
        var blk: *BlockQ6K = @ptrCast(@alignCast(row.ptr));

        blk.d = @as(f16, 1.0);
        for (&blk.scales) |*s| s.* = 1;

        for (0..2) |chunk128| {
            const base_k: usize = chunk128 * 128;
            for (0..32) |l| {
                const k1: usize = base_k + l;
                const k2: usize = base_k + l + 32;
                const k3: usize = base_k + l + 64;
                const k4: usize = base_k + l + 96;

                const q1_raw: u8 = 32 + @as(u8, @intCast((k1 + m) & 0xF));
                const q2_raw: u8 = 32 + @as(u8, @intCast((k2 + m) & 0xF));
                const q3_raw: u8 = 32 + @as(u8, @intCast((k3 + m) & 0xF));
                const q4_raw: u8 = 32 + @as(u8, @intCast((k4 + m) & 0xF));

                const qh_byte: u8 = ((q1_raw >> 4) & 0x3) |
                    (((q2_raw >> 4) & 0x3) << 2) |
                    (((q3_raw >> 4) & 0x3) << 4) |
                    (((q4_raw >> 4) & 0x3) << 6);

                blk.qh[chunk128 * 32 + l] = qh_byte;
                blk.ql[chunk128 * 64 + l] = (q1_raw & 0xF) | ((q3_raw & 0xF) << 4);
                blk.ql[chunk128 * 64 + 32 + l] = (q2_raw & 0xF) | ((q4_raw & 0xF) << 4);
            }
        }
    }

    w.data = @ptrCast(host_w.ptr);
    x.data = @ptrCast(host_x.ptr);

    _ = try ctx.buf_ctx.allocateAndUpload(w);
    _ = try ctx.buf_ctx.allocateAndUpload(x);
    _ = try ctx.buf_ctx.allocateForTensor(y);

    try ctx.executeGraph(y);

    const result = try ctx.readF32(y);
    defer allocator.free(result);

    for (0..N) |n| {
        for (0..M) |m| {
            var acc: f32 = 0;
            for (0..K) |k| {
                const wv: f32 = @floatFromInt((k + m) & 0xF);
                const xv: f32 = host_x[n * K + k];
                acc += wv * xv;
            }
            const idx = n * M + m;
            try testing.expectApproxEqAbs(acc, result[idx], 2e-1);
        }
    }
}

// Test large mat-vec for stress testing
test "dispatchMulMat mat-vec large" {
    const allocator = testing.allocator;
    var ctx = TestContext.init(allocator) catch |err| {
        if (err == error.VulkanUnavailable or err == error.GgmlInitFailed) return;
        return err;
    };
    defer ctx.deinit();

    // A [K=256, M=128], x [K=256, N=1]
    const K: i64 = 256;
    const M: i64 = 128;
    const a = ggml.ggml_new_tensor_2d(ctx.ggml_ctx, .F32, K, M);
    const x = ggml.ggml_new_tensor_2d(ctx.ggml_ctx, .F32, K, 1);

    // Allocate host memory for tensors
    const host_a = try allocator.alloc(f32, @intCast(K * M));
    defer allocator.free(host_a);
    const host_x = try allocator.alloc(f32, @intCast(K));
    defer allocator.free(host_x);

    // Initialize A: A[m,k] = 1/K (so each row sums to 1 when multiplied by ones)
    const scale: f32 = 1.0 / @as(f32, @floatFromInt(K));
    for (0..@intCast(M * K)) |i| {
        host_a[i] = scale;
    }
    a.data = @ptrCast(host_a.ptr);

    // Initialize x: all ones
    for (0..@intCast(K)) |i| {
        host_x[i] = 1.0;
    }
    x.data = @ptrCast(host_x.ptr);

    // Allocate and upload to GPU
    _ = try ctx.buf_ctx.allocateAndUpload(a);
    _ = try ctx.buf_ctx.allocateAndUpload(x);

    const y = ggml.ggml_mul_mat(ctx.ggml_ctx, a, x);
    _ = try ctx.buf_ctx.allocateForTensor(y);

    try ctx.executeGraph(y);

    const result = try ctx.readF32(y);
    defer allocator.free(result);

    // Each element should be 1.0 (sum of K * (1/K) * 1)
    for (result, 0..) |val, i| {
        const diff = @abs(val - 1.0);
        if (diff > 0.01) {
            std.debug.print("Mat-vec large mismatch at {}: got {d:.6}, expected 1.0\n", .{ i, val });
            return error.TestFailed;
        }
    }
}

test "dispatchMulMatId: unsupported activation family returns NoPipeline" {
    const allocator = testing.allocator;
    var ctx = TestContext.init(allocator) catch |err| {
        if (err == error.VulkanUnavailable or err == error.GgmlInitFailed) return;
        return err;
    };
    defer ctx.deinit();

    var compute_ctx = graph.GraphComputeContext.init(allocator);
    defer compute_ctx.deinit();
    compute_ctx.device = ctx.buf_ctx.device;

    const K: i64 = 4;
    const M: i64 = 2;
    const N: i64 = 2;
    const expert_count: i64 = 2;
    const expert_slots: i64 = 1;

    const weights = ggml.ggml_new_tensor_3d(ctx.ggml_ctx, .F32, K, M, expert_count);
    const input = ggml.ggml_new_tensor_3d(ctx.ggml_ctx, .BF16, K, N, expert_slots);
    const ids = ggml.ggml_new_tensor_2d(ctx.ggml_ctx, .I32, N, expert_slots);
    const dst = ggml.ggml_mul_mat_id(ctx.ggml_ctx, weights, input, ids);

    try testing.expectError(OpError.NoPipeline, dispatchMulMatId(&compute_ctx, weights, input, ids, null, dst));
}

test "dispatchMulMatId builder shape matches backend contract" {
    const allocator = testing.allocator;
    const ggml_ctx = try ggml.ggml_init(allocator, .{ .mem_size = 1024 * 1024, .no_alloc = false, .pool_allocator = null });
    defer ggml.ggml_free(ggml_ctx);

    const K: i64 = 4;
    const M: i64 = 2;
    const N: i64 = 2;
    const expert_count: i64 = 2;
    const expert_slots: i64 = 1;

    const weights = ggml.ggml_new_tensor_3d(ggml_ctx, .F32, K, M, expert_count);
    const input = ggml.ggml_new_tensor_3d(ggml_ctx, .F32, K, N, expert_slots);
    const ids = ggml.ggml_new_tensor_2d(ggml_ctx, .I32, N, expert_slots);
    const out = ggml.ggml_mul_mat_id(ggml_ctx, weights, input, ids);

    try testing.expectEqual(@as(i64, M), out.dims[0]);
    try testing.expectEqual(@as(i64, N), out.dims[1]);
    try testing.expectEqual(@as(i64, expert_slots), out.dims[2]);
    try testing.expectEqual(@as(i64, 1), out.dims[3]);
    try testing.expect(out.src[0] == weights);
    try testing.expect(out.src[1] == input);
    try testing.expect(out.src[2] == ids);
}

test "prealloc_y Q8_1 cache validates tensor, buffer, sizes, pipeline, and clear" {
    const allocator = testing.allocator;
    const ggml_ctx = try ggml.ggml_init(allocator, .{ .mem_size = 1024 * 1024, .no_alloc = false, .pool_allocator = null });
    defer ggml.ggml_free(ggml_ctx);

    var ctx = graph.GraphComputeContext.init(allocator);
    defer ctx.deinit();

    var scratch = buffer.VkBuffer{ .size = 128 };
    ctx.prealloc_y = &scratch;
    defer ctx.prealloc_y = null;

    const src_a = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, 32);
    const src_b = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, 32);
    var pip_a = pipeline.VkPipeline{
        .name = "quantize_q8_1_x4",
        .push_constant_size = 4,
        .parameter_count = 2,
        .wg_denoms = .{ 32, 1, 1 },
        .alignment = 1,
    };
    var pip_b = pipeline.VkPipeline{
        .name = "quantize_q8_1_x4_subgroup",
        .push_constant_size = 4,
        .parameter_count = 2,
        .wg_denoms = .{ 32, 1, 1 },
        .alignment = 1,
    };

    const buf_a: vk.Buffer = @fromBackingInt(@intCast(101));
    const buf_b: vk.Buffer = @fromBackingInt(@intCast(102));
    const info_a = vk.DescriptorBufferInfo{ .buffer = buf_a, .offset = 64, .range = vk.WHOLE_SIZE };

    recordPreallocYQ8_1(&ctx, src_a, info_a, 128, 36, &pip_a);
    try testing.expect(canReusePreallocYQ8_1(&ctx, src_a, info_a, 128, 36, &pip_a));

    // Reject mismatches across every cache key dimension.
    try testing.expect(!canReusePreallocYQ8_1(&ctx, src_b, info_a, 128, 36, &pip_a));
    try testing.expect(!canReusePreallocYQ8_1(&ctx, src_a, .{ .buffer = buf_b, .offset = 64, .range = vk.WHOLE_SIZE }, 128, 36, &pip_a));
    try testing.expect(!canReusePreallocYQ8_1(&ctx, src_a, .{ .buffer = buf_a, .offset = 128, .range = vk.WHOLE_SIZE }, 128, 36, &pip_a));
    try testing.expect(!canReusePreallocYQ8_1(&ctx, src_a, .{ .buffer = .null_handle, .offset = 64, .range = vk.WHOLE_SIZE }, 128, 36, &pip_a));
    try testing.expect(!canReusePreallocYQ8_1(&ctx, src_a, info_a, 256, 36, &pip_a));
    try testing.expect(!canReusePreallocYQ8_1(&ctx, src_a, info_a, 128, 72, &pip_a));
    try testing.expect(!canReusePreallocYQ8_1(&ctx, src_a, info_a, 128, 36, &pip_b));
    try testing.expect(!canReusePreallocYQ8_1(&ctx, src_a, info_a, 128, 256, &pip_a));

    ctx.clearPreallocYCache();
    try testing.expect(!canReusePreallocYQ8_1(&ctx, src_a, info_a, 128, 36, &pip_a));
}

test "chooseMulMatSplitK enforces alignment, contiguity, and limits" {
    var dev = device_mod.VkDevice.init(testing.allocator, 0);
    dev.max_compute_work_group_count = .{ 65535, 65535, 65535 };
    dev.max_storage_buffer_range = 64 * 1024 * 1024;
    dev.max_buffer_size = 64 * 1024 * 1024;

    const p4 = chooseMulMatSplitK(&dev, 64, 32, 4096, 1, 64, 64, .f32, 64, 64 * 32, true, 1024);
    try testing.expectEqual(@as(u32, 4), p4.split_k);
    try testing.expectEqual(@as(u32, 1024), p4.k_split);

    // Non-contiguous or non-F32 output disables split-K.
    const non_contig = chooseMulMatSplitK(&dev, 64, 32, 4096, 1, 64, 64, .f32, 64, 64 * 32, false, 1024);
    try testing.expectEqual(@as(u32, 1), non_contig.split_k);
    const non_f32 = chooseMulMatSplitK(&dev, 64, 32, 4096, 1, 64, 64, .f16, 64, 64 * 32, true, 1024);
    try testing.expectEqual(@as(u32, 1), non_f32.split_k);

    // Explicit disable wins over force_split_k.
    dev.force_split_k = 4;
    dev.disable_split_k = true;
    const disabled = chooseMulMatSplitK(&dev, 64, 32, 4096, 1, 64, 64, .f32, 64, 64 * 32, true, 1024);
    try testing.expectEqual(@as(u32, 1), disabled.split_k);

    // Explicit force_split_k == 1 disables heuristic split-K.
    dev.disable_split_k = false;
    dev.force_split_k = 1;
    const forced_one = chooseMulMatSplitK(&dev, 64, 32, 4096, 1, 64, 64, .f32, 64, 64 * 32, true, 1024);
    try testing.expectEqual(@as(u32, 1), forced_one.split_k);

    // Shrinks split_k so every 256-aligned split remains non-empty.
    dev.disable_split_k = false;
    dev.force_split_k = 8;
    const shrunk = chooseMulMatSplitK(&dev, 64, 32, 1024, 1, 64, 64, .f32, 64, 64 * 32, true, 1024);
    try testing.expectEqual(@as(u32, 4), shrunk.split_k);
    try testing.expectEqual(@as(u32, 256), shrunk.k_split);

    // Tight storage buffer range shrinks split_k cleanly.
    dev.force_split_k = 4;
    dev.max_storage_buffer_range = 64 * 32 * 4 * 2;
    const capped = chooseMulMatSplitK(&dev, 64, 32, 4096, 1, 64, 64, .f32, 64, 64 * 32, true, 1024);
    try testing.expectEqual(@as(u32, 2), capped.split_k);
}

test "dispatchMulMat q4_0 f16acc matches f32acc and CPU reference" {
    const allocator = testing.allocator;
    var ctx = TestContext.init(allocator) catch |err| {
        if (err == error.VulkanUnavailable or err == error.GgmlInitFailed) return;
        return err;
    };
    defer ctx.deinit();

    const dev = ctx.vk_backend.device orelse return error.SkipZigTest;
    const gctx = ctx.vk_backend.compute_ctx orelse return error.SkipZigTest;
    const expects_f16acc = @import("../../pipeline/registry.zig").PipelineRegistry.shouldUseMatmulF16Acc(dev, .q4_0, .f32, true);

    const K: i64 = 256;
    const M: i64 = 64;
    const N: i64 = 32;
    const blocks_per_row: usize = @intCast(@divExact(K, 32));
    const total_blocks: usize = blocks_per_row * @as(usize, @intCast(M));

    const host_a = try allocator.alloc(ggml.BlockQ4_0, total_blocks);
    defer allocator.free(host_a);
    const host_a_f32 = try allocator.alloc(f32, @intCast(K * M));
    defer allocator.free(host_a_f32);
    const host_x = try allocator.alloc(f32, @intCast(K * N));
    defer allocator.free(host_x);

    for (0..@intCast(M)) |m| {
        for (0..blocks_per_row) |b| {
            const bi = m * blocks_per_row + b;
            const scale: f32 = 0.0625 * @as(f32, @floatFromInt(((m + b) % 3) + 1));
            host_a[bi].d = @floatCast(scale);
            for (0..16) |j| {
                const lo: u8 = @intCast((m + b + j) % 16);
                const hi: u8 = @intCast((m * 3 + b + j + 5) % 16);
                host_a[bi].qs[j] = lo | (hi << 4);
                const base_k = b * 32;
                host_a_f32[m * @as(usize, @intCast(K)) + base_k + j] = scale * (@as(f32, @floatFromInt(lo)) - 8.0);
                host_a_f32[m * @as(usize, @intCast(K)) + base_k + j + 16] = scale * (@as(f32, @floatFromInt(hi)) - 8.0);
            }
        }
    }
    for (0..@intCast(N)) |n| {
        for (0..@intCast(K)) |k| {
            const v: i32 = @as(i32, @intCast((n * 7 + k * 3) % 11)) - 5;
            host_x[n * @as(usize, @intCast(K)) + k] = @as(f32, @floatFromInt(v)) * 0.05;
        }
    }

    const p_default = getPipelineForMulMat(gctx, .q4_0, .f32, @intCast(M), @intCast(N), @intCast(K), true) orelse return error.NoPipeline;
    const p_f32acc = getPipelineForMulMat(gctx, .q4_0, .f32, @intCast(M), @intCast(N), @intCast(K), false) orelse return error.NoPipeline;
    if (expects_f16acc) {
        try testing.expect(std.mem.endsWith(u8, p_default.name, "_f16acc"));
    } else {
        try testing.expect(!std.mem.endsWith(u8, p_default.name, "_f16acc"));
    }
    try testing.expect(!std.mem.endsWith(u8, p_f32acc.name, "_f16acc"));

    const a = ggml.ggml_new_tensor_2d(ctx.ggml_ctx, .Q4_0, K, M);
    const x = ggml.ggml_new_tensor_2d(ctx.ggml_ctx, .F32, K, N);
    a.data = @ptrCast(host_a.ptr);
    x.data = @ptrCast(host_x.ptr);
    _ = try ctx.buf_ctx.allocateAndUpload(a);
    _ = try ctx.buf_ctx.allocateAndUpload(x);

    const y_default = ggml.ggml_mul_mat(ctx.ggml_ctx, a, x);
    _ = try ctx.buf_ctx.allocateForTensor(y_default);
    const y_f32acc = ggml.ggml_mul_mat(ctx.ggml_ctx, a, x);
    y_f32acc.mul_mat_set_prec(.F32);
    _ = try ctx.buf_ctx.allocateForTensor(y_f32acc);

    try ctx.executeGraph(y_default);
    try ctx.executeGraph(y_f32acc);

    const out_default = try ctx.readF32(y_default);
    defer allocator.free(out_default);
    const out_f32acc = try ctx.readF32(y_f32acc);
    defer allocator.free(out_f32acc);

    var max_diff_ref: f32 = 0.0;
    var max_diff_f32: f32 = 0.0;
    for (0..@intCast(N)) |n| {
        for (0..@intCast(M)) |m| {
            var expected: f32 = 0.0;
            for (0..@intCast(K)) |k| {
                expected += host_a_f32[m * @as(usize, @intCast(K)) + k] * host_x[n * @as(usize, @intCast(K)) + k];
            }
            const idx = n * @as(usize, @intCast(M)) + m;
            max_diff_ref = @max(max_diff_ref, @abs(out_default[idx] - expected));
            max_diff_f32 = @max(max_diff_f32, @abs(out_default[idx] - out_f32acc[idx]));
        }
    }
    try testing.expect(max_diff_ref < 0.05);
    try testing.expect(max_diff_f32 < 0.05);
}

fn q5kGetScaleMin(j: usize, q: []const u8) struct { d: u8, m: u8 } {
    if (j < 4) {
        return .{ .d = q[j] & 63, .m = q[j + 4] & 63 };
    }
    return .{
        .d = (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4),
        .m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
    };
}

fn verifyDispatchMulMatQ5KShape(
    allocator: std.mem.Allocator,
    ctx: *TestContext,
    M: i64,
    N: i64,
    K: i64,
) !void {
    const gctx = ctx.vk_backend.compute_ctx orelse return error.SkipZigTest;
    const BlockQ5K = @import("../../../../types.zig").BlockQ5_K;
    const blocks_per_row: usize = @intCast(@divExact(K, 256));
    const total_blocks: usize = blocks_per_row * @as(usize, @intCast(M));

    const host_a = try allocator.alloc(BlockQ5K, total_blocks);
    defer allocator.free(host_a);
    const host_a_f32 = try allocator.alloc(f32, @intCast(K * M));
    defer allocator.free(host_a_f32);
    const host_x = try allocator.alloc(f32, @intCast(K * N));
    defer allocator.free(host_x);

    for (0..@intCast(M)) |m| {
        for (0..blocks_per_row) |b| {
            const bi = m * blocks_per_row + b;
            const d: f32 = 0.03125 * @as(f32, @floatFromInt(((m + b) % 3) + 1));
            const dmin: f32 = 0.015625 * @as(f32, @floatFromInt(((m * 2 + b) % 3) + 1));
            host_a[bi].d = @floatCast(d);
            host_a[bi].dmin = @floatCast(dmin);
            for (0..12) |si| {
                host_a[bi].scales[si] = @intCast((m * 17 + b * 29 + si * 13 + 7) & 0x3f);
            }
            for (0..32) |l| {
                host_a[bi].qh[l] = @intCast((m * 11 + b * 7 + l * 31 + 3) & 0xff);
            }
            for (0..128) |qi| {
                host_a[bi].qs[qi] = @intCast((m * 23 + b * 19 + qi * 11 + 5) & 0xff);
            }
            const d_f: f32 = @floatCast(host_a[bi].d);
            const dmin_f: f32 = @floatCast(host_a[bi].dmin);
            var is_idx: usize = 0;
            for (0..4) |group| {
                const sm0 = q5kGetScaleMin(is_idx, &host_a[bi].scales);
                const sm1 = q5kGetScaleMin(is_idx + 1, &host_a[bi].scales);
                const d1 = d_f * @as(f32, @floatFromInt(sm0.d));
                const m1 = dmin_f * @as(f32, @floatFromInt(sm0.m));
                const d2 = d_f * @as(f32, @floatFromInt(sm1.d));
                const m2 = dmin_f * @as(f32, @floatFromInt(sm1.m));
                const qh_mask0: u8 = @as(u8, 1) << @intCast(group * 2);
                const qh_mask1: u8 = qh_mask0 << 1;
                const row_base = m * @as(usize, @intCast(K)) + b * 256 + group * 64;
                for (0..32) |l| {
                    const q_byte = host_a[bi].qs[group * 32 + l];
                    const h_byte = host_a[bi].qh[l];
                    const q0: f32 = @floatFromInt((q_byte & 0x0f) + @as(u8, if ((h_byte & qh_mask0) != 0) 16 else 0));
                    const q1: f32 = @floatFromInt((q_byte >> 4) + @as(u8, if ((h_byte & qh_mask1) != 0) 16 else 0));
                    host_a_f32[row_base + l] = d1 * q0 - m1;
                    host_a_f32[row_base + 32 + l] = d2 * q1 - m2;
                }
                is_idx += 2;
            }
        }
    }
    for (0..@intCast(N)) |n| {
        for (0..@intCast(K)) |k| {
            const v: i32 = @as(i32, @intCast((n * 7 + k * 3) % 13)) - 6;
            host_x[n * @as(usize, @intCast(K)) + k] = @as(f32, @floatFromInt(v)) * 0.02;
        }
    }

    const p = getPipelineForMulMat(gctx, .q5_k, .f32, @intCast(M), @intCast(N), @intCast(K), false) orelse return error.NoPipeline;
    try testing.expect(std.mem.indexOf(u8, p.name, "q5_k") != null);

    const a = ggml.ggml_new_tensor_2d(ctx.ggml_ctx, .Q5_K, K, M);
    const x = ggml.ggml_new_tensor_2d(ctx.ggml_ctx, .F32, K, N);
    a.data = @ptrCast(host_a.ptr);
    x.data = @ptrCast(host_x.ptr);
    _ = try ctx.buf_ctx.allocateAndUpload(a);
    _ = try ctx.buf_ctx.allocateAndUpload(x);

    const y = ggml.ggml_mul_mat(ctx.ggml_ctx, a, x);
    y.mul_mat_set_prec(.F32);
    _ = try ctx.buf_ctx.allocateForTensor(y);

    try ctx.executeGraph(y);
    const out = try ctx.readF32(y);
    defer allocator.free(out);

    var max_diff: f32 = 0.0;
    for (0..@intCast(N)) |n| {
        for (0..@intCast(M)) |m| {
            var expected: f32 = 0.0;
            for (0..@intCast(K)) |k| {
                expected += host_a_f32[m * @as(usize, @intCast(K)) + k] * host_x[n * @as(usize, @intCast(K)) + k];
            }
            const idx = n * @as(usize, @intCast(M)) + m;
            max_diff = @max(max_diff, @abs(out[idx] - expected));
        }
    }
    try testing.expect(max_diff < 0.05);
}

test "dispatchMulMat mat-mat q5_k matches CPU reference" {
    const allocator = testing.allocator;
    var ctx = TestContext.init(allocator) catch |err| {
        if (err == error.VulkanUnavailable or err == error.GgmlInitFailed) return;
        return err;
    };
    defer ctx.deinit();

    if (ctx.vk_backend.device == null) return error.SkipZigTest;

    try verifyDispatchMulMatQ5KShape(allocator, &ctx, 128, 128, 512);
    try verifyDispatchMulMatQ5KShape(allocator, &ctx, 97, 35, 256);
}

test "dispatchCpy contig_cpy_f32_f32 handles unrolled and tail elements" {
    const allocator = testing.allocator;
    var ctx = TestContext.init(allocator) catch |err| {
        if (err == error.VulkanUnavailable or err == error.GgmlInitFailed) return;
        return err;
    };
    defer ctx.deinit();

    const dev = ctx.vk_backend.device orelse return error.SkipZigTest;
    const ne: usize = 600;
    const host_src = try allocator.alloc(f32, ne);
    defer allocator.free(host_src);
    for (host_src, 0..) |*v, idx| {
        v.* = @as(f32, @floatFromInt(idx)) * 0.5 - 10.0;
    }

    const src = ggml.ggml_new_tensor_1d(ctx.ggml_ctx, .F32, @intCast(ne));
    src.data = @ptrCast(host_src.ptr);
    _ = try ctx.buf_ctx.allocateAndUpload(src);

    const dst = ggml.ggml_cont(ctx.ggml_ctx, src);
    _ = try ctx.buf_ctx.allocateForTensor(dst);

    const pre_exec_dev_idx = buffer_context.getTensorDeviceIdx(dst) orelse dev.idx;
    const pre_exec_dev = try device_init.getDevice(allocator, pre_exec_dev_idx);
    const had_strided_cpy = pre_exec_dev.pipeline_registry.pipelines.pipeline_cpy_f32_f32 != null;

    try ctx.executeGraph(dst);
    const exec_dev_idx = buffer_context.getTensorDeviceIdx(dst) orelse dev.idx;
    const exec_dev = try device_init.getDevice(allocator, exec_dev_idx);
    try testing.expect(exec_dev.pipeline_registry.pipelines.pipeline_contig_cpy_f32_f32 != null);
    if (exec_dev_idx == pre_exec_dev_idx and !had_strided_cpy) {
        try testing.expect(exec_dev.pipeline_registry.pipelines.pipeline_cpy_f32_f32 == null);
    }

    const out = try ctx.readF32(dst);
    defer allocator.free(out);
    for (host_src, out) |exp, got| {
        try testing.expectEqual(exp, got);
    }
}

test "dispatchCpy cpy_transpose_32 handles unaligned batched transpose" {
    const allocator = testing.allocator;
    var ctx = TestContext.init(allocator) catch |err| {
        if (err == error.VulkanUnavailable or err == error.GgmlInitFailed) return;
        return err;
    };
    defer ctx.deinit();

    const dev = ctx.vk_backend.device orelse return error.SkipZigTest;
    const ne0: usize = 41;
    const ne1: usize = 37;
    const ne2: usize = 2;
    const total = ne0 * ne1 * ne2;
    const host_src = try allocator.alloc(f32, total);
    defer allocator.free(host_src);
    for (host_src, 0..) |*v, idx| {
        v.* = @as(f32, @floatFromInt(idx)) * 0.25 - 3.0;
    }

    const src = ggml.ggml_new_tensor_3d(ctx.ggml_ctx, .F32, @intCast(ne0), @intCast(ne1), @intCast(ne2));
    src.data = @ptrCast(host_src.ptr);
    _ = try ctx.buf_ctx.allocateAndUpload(src);

    const transposed = ggml.ggml_transpose(ctx.ggml_ctx, src);
    const dst = ggml.ggml_cont(ctx.ggml_ctx, transposed);
    _ = try ctx.buf_ctx.allocateForTensor(dst);

    const pre_exec_dev_idx = buffer_context.getTensorDeviceIdx(dst) orelse dev.idx;
    const pre_exec_dev = try device_init.getDevice(allocator, pre_exec_dev_idx);
    const had_strided_cpy = pre_exec_dev.pipeline_registry.pipelines.pipeline_cpy_f32_f32 != null;

    try ctx.executeGraph(dst);
    const exec_dev_idx = buffer_context.getTensorDeviceIdx(dst) orelse dev.idx;
    const exec_dev = try device_init.getDevice(allocator, exec_dev_idx);
    try testing.expect(exec_dev.pipeline_registry.pipelines.pipeline_cpy_transpose_32 != null);
    if (exec_dev_idx == pre_exec_dev_idx and !had_strided_cpy) {
        try testing.expect(exec_dev.pipeline_registry.pipelines.pipeline_cpy_f32_f32 == null);
    }

    const out = try ctx.readF32(dst);
    defer allocator.free(out);
    for (0..ne2) |batch| {
        for (0..ne0) |row| {
            for (0..ne1) |col| {
                const exp = host_src[batch * ne0 * ne1 + col * ne0 + row];
                const got = out[batch * ne0 * ne1 + row * ne1 + col];
                try testing.expectEqual(exp, got);
            }
        }
    }
}

test "dispatchCpy cpy_transpose_16 handles unaligned batched f16 transpose" {
    const allocator = testing.allocator;
    var ctx = TestContext.init(allocator) catch |err| {
        if (err == error.VulkanUnavailable or err == error.GgmlInitFailed) return;
        return err;
    };
    defer ctx.deinit();

    const dev = ctx.vk_backend.device orelse return error.SkipZigTest;
    const ne0: usize = 35;
    const ne1: usize = 33;
    const ne2: usize = 2;
    const total = ne0 * ne1 * ne2;
    const host_src = try allocator.alloc(u16, total);
    defer allocator.free(host_src);
    for (host_src, 0..) |*v, idx| {
        v.* = @intCast((idx * 17 + 5) & 0x7bff);
    }

    const src = ggml.ggml_new_tensor_3d(ctx.ggml_ctx, .F16, @intCast(ne0), @intCast(ne1), @intCast(ne2));
    src.data = @ptrCast(host_src.ptr);
    _ = try ctx.buf_ctx.allocateAndUpload(src);

    const transposed = ggml.ggml_transpose(ctx.ggml_ctx, src);
    const dst = ggml.ggml_cont(ctx.ggml_ctx, transposed);
    _ = try ctx.buf_ctx.allocateForTensor(dst);

    const pre_exec_dev_idx = buffer_context.getTensorDeviceIdx(dst) orelse dev.idx;
    const pre_exec_dev = try device_init.getDevice(allocator, pre_exec_dev_idx);
    const had_strided_cpy = pre_exec_dev.pipeline_registry.pipelines.pipeline_cpy_f16_f16 != null;

    try ctx.executeGraph(dst);
    const exec_dev_idx = buffer_context.getTensorDeviceIdx(dst) orelse dev.idx;
    const exec_dev = try device_init.getDevice(allocator, exec_dev_idx);
    try testing.expect(exec_dev.pipeline_registry.pipelines.pipeline_cpy_transpose_16 != null);
    if (exec_dev_idx == pre_exec_dev_idx and !had_strided_cpy) {
        try testing.expect(exec_dev.pipeline_registry.pipelines.pipeline_cpy_f16_f16 == null);
    }

    const buf = ctx.buf_ctx.getTensorBuffer(dst) orelse return error.BufferNotFound;
    const base_off: u64 = ctx.buf_ctx.getTensorOffset(dst) + @as(u64, @intCast(dst.view_offs));
    const out = try allocator.alloc(u16, total);
    defer allocator.free(out);
    try buffer.bufferRead(buf, base_off, @ptrCast(out.ptr), total * @sizeOf(u16));

    for (0..ne2) |batch| {
        for (0..ne0) |row| {
            for (0..ne1) |col| {
                const exp = host_src[batch * ne0 * ne1 + col * ne0 + row];
                const got = out[batch * ne0 * ne1 + row * ne1 + col];
                try testing.expectEqual(exp, got);
            }
        }
    }
}
