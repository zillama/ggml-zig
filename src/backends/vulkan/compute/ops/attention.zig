// Attention Operation Implementations
//
// diag_mask_inf, softmax, rope, flash_attn
//
// Refactor: moved attention dispatchers from `src/ggml/backends/vulkan/compute/op_impl.zig` -> `src/ggml/backends/vulkan/compute/ops/attention.zig`
// Reason: isolate attention-related ops and shrink `op_impl.zig` for incremental extraction.
// Diff: no functional changes; code moved and now uses `ops/helpers.zig` utilities.

const std = @import("std");
const h = @import("helpers.zig");

const graph = h.graph;
const env = h.env;
const ops = h.ops;
const vk = h.vk;
const buffer = h.buffer;
const buffer_context = h.buffer_context;
const context_mod = h.context_mod;
const push_constants = h.push_constants;
const OpError = h.OpError;

const toVkType = h.toVkType;
const tensorNElements = h.tensorNElements;
const tensorNRows = h.tensorNRows;
const getTypeSize = h.getTypeSize;
const strideInElements = h.strideInElements;
const calcRowElements = h.calcRowElements;
const minStorageAlignBytes = h.minStorageAlignBytes;
const getPipelineForAttention = h.getPipelineForAttention;
const getPipelineForRope = h.getPipelineForRope;
const getOrCreateFlashAttnPipeline = h.getOrCreateFlashAttnPipeline;
const getBufferInfo = h.getBufferInfo;
const dispatchPipeline = h.dispatchPipeline;
const opDispatchF32 = h.opDispatchF32;

/// Dispatch diagonal mask operation
pub fn dispatchDiagMaskInf(
    ctx: *graph.GraphComputeContext,
    src0: ?*graph.GgmlTensor,
    dst: *graph.GgmlTensor,
) OpError!void {
    const s0 = src0 orelse return OpError.InvalidTensor;

    // n_past is stored in op_params[0]
    const n_past: i32 = @intCast(dst.op_params[0]);

    // Simple n_past trace
    const npast_trace = struct {
        var count: u32 = 0;
    };
    if (ctx.trace.trace_npast) {
        npast_trace.count += 1;
        if (npast_trace.count <= 60) {
            std.debug.print("[NPAST #{}] n_past={} s0.dims=[{},{},{},{}]\n", .{
                npast_trace.count, n_past, s0.dims[0], s0.dims[1], s0.dims[2], s0.dims[3],
            });
        }
    }

    const diagmask_trace_once = struct {
        var changes_printed: u32 = 0;
        var last_n_past: i32 = std.math.minInt(i32);
    };
    const do_trace: bool = diagmask_trace_once.changes_printed < 12 and
        ctx.trace.trace_diagmask and
        n_past != diagmask_trace_once.last_n_past;

    // Vendor parity:
    // vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `ggml_vk_diag_mask_inf`
    // elements = { ggml_nrows(src0), src0->ne[0], 1 }
    var pc = push_constants.DiagMaskPushConstants{
        .ncols = @intCast(s0.dims[0]),
        .rows_per_channel = @intCast(s0.dims[1]),
        .n_past = n_past,
    };

    // Trace push constants
    const pc_trace = struct {
        var count: u32 = 0;
    };
    if (ctx.trace.trace_diagmask_pc) {
        pc_trace.count += 1;
        if (pc_trace.count <= 10) {
            std.debug.print("[DIAGMASK_PC #{}] ncols={} rows_per_channel={} n_past={}\n", .{
                pc_trace.count, pc.ncols, pc.rows_per_channel, pc.n_past,
            });
        }
    }

    const elements: [3]u32 = .{ @intCast(tensorNRows(s0)), @intCast(s0.dims[0]), 1 };

    const pip = getPipelineForAttention(ctx, .diag_mask_inf, toVkType(s0.type_)) orelse {
        return OpError.NoPipeline;
    };

    const trace_diagmask_bufs = struct {
        var count: u32 = 0;
    };
    if (trace_diagmask_bufs.count < 16 and ctx.trace.trace_diagmask_bufs) {
        trace_diagmask_bufs.count += 1;
        if (ctx.device) |dev| {
            const align_b = minStorageAlignBytes(dev);
            const s0_type_size: u64 = @intCast(getTypeSize(toVkType(s0.type_)));
            const d_type_size: u64 = @intCast(getTypeSize(toVkType(dst.type_)));
            const s0_contig_2d = (@as(u64, @intCast(s0.strides[0])) == s0_type_size) and
                (@as(u64, @intCast(s0.strides[1])) == @as(u64, @intCast(s0.dims[0])) * s0_type_size);
            const d_contig_2d = (@as(u64, @intCast(dst.strides[0])) == d_type_size) and
                (@as(u64, @intCast(dst.strides[1])) == @as(u64, @intCast(dst.dims[0])) * d_type_size);
            const s0_info = getBufferInfo(s0, dev);
            const d_info = getBufferInfo(dst, dev);
            std.debug.print(
                "[DIAGMASK_BUFS #{d}] align={} s0(off={} mod={}) d(off={} mod={}) view_offs s0={} d={} s0.dims=({},{},{},{}) s0.nb=({},{},{},{}) contig2d={} d.dims=({},{},{},{}) d.nb=({},{},{},{}) contig2d={}\n",
                .{
                    trace_diagmask_bufs.count,
                    align_b,
                    s0_info.offset,
                    if (align_b == 0) 0 else (s0_info.offset % align_b),
                    d_info.offset,
                    if (align_b == 0) 0 else (d_info.offset % align_b),
                    s0.view_offs,
                    dst.view_offs,
                    s0.dims[0],
                    s0.dims[1],
                    s0.dims[2],
                    s0.dims[3],
                    s0.strides[0],
                    s0.strides[1],
                    s0.strides[2],
                    s0.strides[3],
                    s0_contig_2d,
                    dst.dims[0],
                    dst.dims[1],
                    dst.dims[2],
                    dst.dims[3],
                    dst.strides[0],
                    dst.strides[1],
                    dst.strides[2],
                    dst.strides[3],
                    d_contig_2d,
                },
            );
        }
    }

    const pc_bytes = std.mem.asBytes(&pc);
    try opDispatchF32(ctx, pip, s0, null, dst, pc_bytes, elements);

    if (do_trace) {
        diagmask_trace_once.last_n_past = n_past;
        diagmask_trace_once.changes_printed += 1;
        std.debug.print(
            "diagmask(n_past change)#{d}: n_past={} src0.dims=[{},{},{},{}]\n",
            .{ diagmask_trace_once.changes_printed, n_past, s0.dims[0], s0.dims[1], s0.dims[2], s0.dims[3] },
        );

        // Optional: validate the mask output row has the expected finite span.
        if (ctx.trace.trace_diagmask_row) {
            const trace_dev = ctx.device orelse return OpError.NoDevice;
            const vkd = trace_dev.vkd orelse return OpError.NoDevice;
            const compute_ctx = ctx.compute_ctx orelse return OpError.NoDevice;

            context_mod.ctx_end(compute_ctx, vkd) catch |err| return h.logAndMapSyncError("diagmask.ctx_end", err);
            context_mod.execute_staging_inputs(compute_ctx);
            context_mod.submit(compute_ctx, .null_handle, vkd, trace_dev.compute_queue.queue) catch |err| return h.logAndMapSyncError("diagmask.submit", err);
            context_mod.deviceWaitIdleSerializedWithMutex(&trace_dev.queue_api_mutex, vkd, trace_dev.device) catch |err| return h.logAndMapSyncError("diagmask.deviceWaitIdle", err);
            context_mod.ctx_begin(compute_ctx, trace_dev.device, vkd) catch |err| return h.logAndMapSyncError("diagmask.ctx_begin", err);
            context_mod.sync_buffers(null, compute_ctx, false, vkd) catch |err| return h.logAndMapSyncError("diagmask.sync_buffers", err);

            const dst_type = toVkType(dst.type_);
            if (!(dst_type == .f32 or dst_type == .f16)) return;

            if (buffer_context.getGlobalContext()) |buf_ctx| {
                const buf_d = buf_ctx.getTensorBuffer(dst) orelse return;
                const base_d: u64 = getBufferInfo(dst, trace_dev).offset;

                const K: usize = @intCast(dst.dims[0]);
                if (K == 0) return;

                var host = ctx.allocator.alloc(f32, K) catch |err| {
                    std.log.debug("diagmask.trace: alloc host skipped: {s}", .{@errorName(err)});
                    return;
                };
                defer ctx.allocator.free(host);

                // Check all heads for position 0 value
                const n_heads: u64 = @intCast(dst.dims[2]);
                var pos0_vals = ctx.allocator.alloc(f32, @intCast(n_heads)) catch |err| {
                    std.log.debug("diagmask.trace: alloc pos0_vals skipped: {s}", .{@errorName(err)});
                    return;
                };
                defer ctx.allocator.free(pos0_vals);

                for (0..@intCast(n_heads)) |head_idx| {
                    const head_base: u64 = base_d + @as(u64, @intCast(head_idx)) * @as(u64, @intCast(dst.strides[2]));
                    const dst_elem: u64 = if (dst_type == .f16) 2 else 4;
                    if (@as(u64, @intCast(dst.strides[0])) == dst_elem) {
                        if (dst_type == .f32) {
                            buffer.bufferRead(buf_d, head_base, @ptrCast(&pos0_vals[head_idx]), @sizeOf(f32)) catch |err| return h.logAndMapSyncError("diagmask.read_pos0_f32", err);
                        } else {
                            var hv: u16 = 0;
                            buffer.bufferRead(buf_d, head_base, @ptrCast(&hv), @sizeOf(u16)) catch |err| return h.logAndMapSyncError("diagmask.read_pos0_f16", err);
                            pos0_vals[head_idx] = @as(f32, @floatCast(@as(f16, @bitCast(hv))));
                        }
                    }
                }

                std.debug.print("diagmask-row: n_past={} K={} n_heads={} pos0_per_head=[", .{ n_past, K, n_heads });
                for (pos0_vals, 0..) |v, i| {
                    if (i > 0) std.debug.print(",", .{});
                    std.debug.print("{d:.2}", .{v});
                }
                std.debug.print("]\n", .{});

                // Also read full row for head 0 for detailed trace
                const head_u64: u64 = 0;
                const row_base: u64 = base_d +
                    head_u64 * @as(u64, @intCast(dst.strides[2]));

                const dst_elem: u64 = if (dst_type == .f16) 2 else 4;
                if (@as(u64, @intCast(dst.strides[0])) == dst_elem) {
                    if (dst_type == .f32) {
                        buffer.bufferRead(buf_d, row_base, @ptrCast(host.ptr), @as(u64, @intCast(K * @sizeOf(f32)))) catch |err| return h.logAndMapSyncError("diagmask.read_row_f32", err);
                    } else {
                        const tmp = ctx.allocator.alloc(u16, K) catch |err| {
                            std.log.debug("diagmask.trace: alloc tmp skipped: {s}", .{@errorName(err)});
                            return;
                        };
                        defer ctx.allocator.free(tmp);
                        buffer.bufferRead(buf_d, row_base, @ptrCast(tmp.ptr), @as(u64, @intCast(K * @sizeOf(u16)))) catch |err| return h.logAndMapSyncError("diagmask.read_row_f16", err);
                        for (tmp, 0..) |hval, i| host[i] = @as(f32, @floatCast(@as(f16, @bitCast(hval))));
                    }
                } else {
                    var i: usize = 0;
                    while (i < K) : (i += 1) {
                        const off = row_base + @as(u64, @intCast(i)) * @as(u64, @intCast(dst.strides[0]));
                        if (dst_type == .f32) {
                            buffer.bufferRead(buf_d, off, @ptrCast(&host[i]), @sizeOf(f32)) catch |err| return h.logAndMapSyncError("diagmask.read_strided_f32", err);
                        } else {
                            var hval: u16 = 0;
                            buffer.bufferRead(buf_d, off, @ptrCast(&hval), @sizeOf(u16)) catch |err| return h.logAndMapSyncError("diagmask.read_strided_f16", err);
                            host[i] = @as(f32, @floatCast(@as(f16, @bitCast(hval))));
                        }
                    }
                }

                var finite: u32 = 0;
                var neg_inf: u32 = 0;
                var nan: u32 = 0;
                for (host) |v| {
                    if (std.math.isNan(v)) {
                        nan += 1;
                    } else if (v == -std.math.inf(f32)) {
                        neg_inf += 1;
                    } else if (std.math.isFinite(v)) {
                        finite += 1;
                    }
                }

                const n_past_u32: u32 = if (n_past > 0) @intCast(n_past) else 0;
                const expected_finite: u32 = @min(@as(u32, @intCast(K)), n_past_u32 + 1);
                const expected_neg_inf: u32 = @as(u32, @intCast(K)) - expected_finite;

                std.debug.print(
                    "diagmask-row: n_past={} K={} finite={} neg_inf={} nan={} expected_finite={} expected_neg_inf={} first4=[{d:.6},{d:.6},{d:.6},{d:.6}]\n",
                    .{ n_past, K, finite, neg_inf, nan, expected_finite, expected_neg_inf, host[0], host[1], host[2], host[3] },
                );
            }
        }
    }
}

fn alibiHeadLog2(n_head_kv: u32) OpError!u32 {
    if (n_head_kv == 0) return OpError.InvalidTensor;
    return std.math.floorPowerOfTwo(u32, n_head_kv);
}

const FlashAttnMaskNHeadLog2 = packed struct(u32) {
    n_head_log2: u16,
    has_mask: bool,
    _pad17_23: u7 = 0,
    has_sinks: bool,
    _pad25_31: u7 = 0,
};

fn packFlashAttnMaskNHeadLog2(n_head_log2: u32, has_mask: bool, has_sinks: bool) OpError!u32 {
    if (n_head_log2 > std.math.maxInt(u16)) return OpError.InvalidTensor;
    return @bitCast(FlashAttnMaskNHeadLog2{
        .n_head_log2 = @intCast(n_head_log2),
        .has_mask = has_mask,
        .has_sinks = has_sinks,
    });
}

/// Dispatch softmax operation
pub fn dispatchSoftMax(
    ctx: *graph.GraphComputeContext,
    src0: ?*graph.GgmlTensor,
    src1: ?*graph.GgmlTensor,
    src2: ?*graph.GgmlTensor,
    dst: *graph.GgmlTensor,
) OpError!void {
    const s0 = src0 orelse return OpError.InvalidTensor;

    const trace_softmax_bufs = struct {
        var count: u32 = 0;
    };
    if (trace_softmax_bufs.count < 16 and ctx.trace.trace_softmax_bufs) {
        trace_softmax_bufs.count += 1;
        if (ctx.device) |dev| {
            const align_b = minStorageAlignBytes(dev);
            const s0_type_size: u64 = @intCast(getTypeSize(toVkType(s0.type_)));
            const d_type_size: u64 = @intCast(getTypeSize(toVkType(dst.type_)));
            const s0_contig_2d = (@as(u64, @intCast(s0.strides[0])) == s0_type_size) and
                (@as(u64, @intCast(s0.strides[1])) == @as(u64, @intCast(s0.dims[0])) * s0_type_size);
            const d_contig_2d = (@as(u64, @intCast(dst.strides[0])) == d_type_size) and
                (@as(u64, @intCast(dst.strides[1])) == @as(u64, @intCast(dst.dims[0])) * d_type_size);
            const s0_info = getBufferInfo(s0, dev);
            const s1_info = if (src1) |s1| getBufferInfo(s1, dev) else vk.DescriptorBufferInfo{ .buffer = .null_handle, .offset = 0, .range = vk.WHOLE_SIZE };
            const s2_info = if (src2) |s2| getBufferInfo(s2, dev) else vk.DescriptorBufferInfo{ .buffer = .null_handle, .offset = 0, .range = vk.WHOLE_SIZE };
            const d_info = getBufferInfo(dst, dev);
            std.debug.print(
                "[SOFTMAX_BUFS #{d}] align={} s0(off={} mod={}) s1.null={} s2.null={} d(off={} mod={}) view_offs s0={} d={} s0.dims=({},{},{},{}) s0.nb=({},{},{},{}) contig2d={} d.dims=({},{},{},{}) d.nb=({},{},{},{}) contig2d={}\n",
                .{
                    trace_softmax_bufs.count,
                    align_b,
                    s0_info.offset,
                    if (align_b == 0) 0 else (s0_info.offset % align_b),
                    @backingInt(s1_info.buffer) == 0,
                    @backingInt(s2_info.buffer) == 0,
                    d_info.offset,
                    if (align_b == 0) 0 else (d_info.offset % align_b),
                    s0.view_offs,
                    dst.view_offs,
                    s0.dims[0],
                    s0.dims[1],
                    s0.dims[2],
                    s0.dims[3],
                    s0.strides[0],
                    s0.strides[1],
                    s0.strides[2],
                    s0.strides[3],
                    s0_contig_2d,
                    dst.dims[0],
                    dst.dims[1],
                    dst.dims[2],
                    dst.dims[3],
                    dst.strides[0],
                    dst.strides[1],
                    dst.strides[2],
                    dst.strides[3],
                    d_contig_2d,
                },
            );
        }
    }

    // Extract softmax parameters from op_params
    const scale: f32 = @bitCast(dst.op_params[0]);
    const max_bias: f32 = @bitCast(dst.op_params[1]);

    const ncols: u32 = @intCast(s0.dims[0]);
    const nrows_x: u32 = @intCast(tensorNRows(s0));
    const nrows_y: u32 = @intCast(s0.dims[1]);

    // ALiBi parameters
    const n_head_kv: u32 = @intCast(s0.dims[2]);
    const n_head_log2: u32 = try alibiHeadLog2(n_head_kv);
    const m0 = std.math.pow(f32, 2.0, -max_bias / @as(f32, @floatFromInt(n_head_log2)));
    const m1 = std.math.pow(f32, 2.0, -(max_bias / 2.0) / @as(f32, @floatFromInt(n_head_log2)));

    // Source 1 shape parameters (mask)
    var ne12: u32 = 0;
    var ne13: u32 = 0;
    var nb11: u32 = 0;
    var nb12: u32 = 0;
    var nb13: u32 = 0;

    if (src1) |s1| {
        ne12 = @intCast(s1.dims[2]);
        ne13 = @intCast(s1.dims[3]);
        // CRITICAL FIX: Vendor divides by nb[0], NOT type_size!
        // See vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp:10104-10106
        // For non-contiguous tensors, nb[0] may differ from type_size.
        const nb0: u32 = @intCast(s1.strides[0]);
        nb11 = @intCast(@divExact(s1.strides[1], nb0));
        nb12 = @intCast(@divExact(s1.strides[2], nb0));
        nb13 = @intCast(@divExact(s1.strides[3], nb0));
    }

    var pc = push_constants.SoftMaxPushConstants{
        .ncols = ncols,
        .nrows_y = if (src1 != null) nrows_y else 0,
        .ne00 = @intCast(s0.dims[0]),
        .ne01 = @intCast(s0.dims[1]),
        .ne02 = @intCast(s0.dims[2]),
        .ne12 = ne12,
        .ne13 = ne13,
        .nb11 = nb11,
        .nb12 = nb12,
        .nb13 = nb13,
        .scale = scale,
        .max_bias = max_bias,
        .m0 = m0,
        .m1 = m1,
        .n_head_log2 = n_head_log2,
        .nrows_x = nrows_x,
        .has_sinks = if (src2 != null) 1 else 0, // vendor: has_sinks = (src2 != nullptr)
    };

    // Vendor parity: softmax uses the generic row-dispatch tiling logic
    // (x/y/z decomposition) rather than a simple {nrows,1,1} dispatch.
    const elements = calcRowElements(@intCast(nrows_x));

    const pip = getPipelineForAttention(ctx, .soft_max, toVkType(s0.type_)) orelse {
        return OpError.NoPipeline;
    };

    // IMPORTANT: softmax shaders use fixed descriptor bindings (src0, src1, src2, dst).
    // If we compress bindings when src1/src2 are null, we shift `dst` into the wrong
    // binding slot and the shader will write to the wrong buffer.
    const dev = ctx.device orelse return OpError.NoDevice;
    const src0_info = getBufferInfo(s0, dev);
    const src1_info = if (src1) |s1| getBufferInfo(s1, dev) else src0_info;
    const src2_info = if (src2) |s2| getBufferInfo(s2, dev) else src0_info;
    const dst_info = getBufferInfo(dst, dev);

    const pc_bytes = std.mem.asBytes(&pc);
    switch (pip.parameter_count) {
        4 => try dispatchPipeline(ctx, pip, &.{ src0_info, src1_info, src2_info, dst_info }, pc_bytes, elements),
        3 => try dispatchPipeline(ctx, pip, &.{ src0_info, src1_info, dst_info }, pc_bytes, elements),
        else => try opDispatchF32(ctx, pip, s0, src1, dst, pc_bytes, elements),
    }

    // Debug-only invariant check: softmax output row should be finite, non-negative, and sum ~ 1.
    const softmax_check_once = struct {
        var count: u32 = 0;
    };
    if (softmax_check_once.count < 250 and ctx.trace.check_softmax) {
        softmax_check_once.count += 1;

        const trace_dev = ctx.device orelse return;
        const vkd = trace_dev.vkd orelse return;
        const compute_ctx = ctx.compute_ctx orelse return;

        context_mod.ctx_end(compute_ctx, vkd) catch |err| return h.logAndMapSyncError("softmax.check.ctx_end", err);
        context_mod.execute_staging_inputs(compute_ctx);
        context_mod.submit(compute_ctx, .null_handle, vkd, trace_dev.compute_queue.queue) catch |err| return h.logAndMapSyncError("softmax.check.submit", err);
        context_mod.deviceWaitIdleSerializedWithMutex(&trace_dev.queue_api_mutex, vkd, trace_dev.device) catch |err| return h.logAndMapSyncError("softmax.check.deviceWaitIdle", err);
        context_mod.ctx_begin(compute_ctx, trace_dev.device, vkd) catch |err| return h.logAndMapSyncError("softmax.check.ctx_begin", err);
        context_mod.sync_buffers(null, compute_ctx, false, vkd) catch |err| return h.logAndMapSyncError("softmax.check.sync_buffers", err);

        const src_type = toVkType(s0.type_);
        const dst_type = toVkType(dst.type_);
        if (!((src_type == .f32 or src_type == .f16) and (dst_type == .f32 or dst_type == .f16))) return;

        if (buffer_context.getGlobalContext()) |buf_ctx| {
            const buf_s = buf_ctx.getTensorBuffer(s0) orelse return;
            const buf_d = buf_ctx.getTensorBuffer(dst) orelse return;
            const base_s: u64 = getBufferInfo(s0, trace_dev).offset;
            const base_d: u64 = getBufferInfo(dst, trace_dev).offset;

            const K: usize = @intCast(dst.dims[0]);
            if (K == 0) return;

            var host_x = ctx.allocator.alloc(f32, K) catch |err| {
                std.log.debug("softmax.check: alloc host_x skipped: {s}", .{@errorName(err)});
                return;
            };
            defer ctx.allocator.free(host_x);
            var host_y = ctx.allocator.alloc(f32, K) catch |err| {
                std.log.debug("softmax.check: alloc host_y skipped: {s}", .{@errorName(err)});
                return;
            };
            defer ctx.allocator.free(host_y);

            const src_elem: u64 = if (src_type == .f16) 2 else 4;
            const dst_elem: u64 = if (dst_type == .f16) 2 else 4;

            // Read the last logical row (r = nrows_x - 1) of softmax input/output.
            // Row index maps to (i1,i2,i3) with i0 varying fastest.
            const ne01_u64: u64 = @intCast(s0.dims[1]);
            const ne02_u64: u64 = @intCast(s0.dims[2]);
            const ne03_u64: u64 = @intCast(s0.dims[3]);
            _ = ne03_u64;

            const r_u64: u64 = if (nrows_x > 0) (@as(u64, @intCast(nrows_x)) - 1) else 0;
            const i1_u64: u64 = if (ne01_u64 != 0) (r_u64 % ne01_u64) else 0;
            const t_u64: u64 = if (ne01_u64 != 0) (r_u64 / ne01_u64) else 0;
            const i2_u64: u64 = if (ne02_u64 != 0) (t_u64 % ne02_u64) else 0;
            const i3_u64: u64 = if (ne02_u64 != 0) (t_u64 / ne02_u64) else 0;

            const row_base_s: u64 = base_s +
                i1_u64 * @as(u64, @intCast(s0.strides[1])) +
                i2_u64 * @as(u64, @intCast(s0.strides[2])) +
                i3_u64 * @as(u64, @intCast(s0.strides[3]));
            const row_base_d: u64 = base_d +
                i1_u64 * @as(u64, @intCast(dst.strides[1])) +
                i2_u64 * @as(u64, @intCast(dst.strides[2])) +
                i3_u64 * @as(u64, @intCast(dst.strides[3]));

            if (@as(u64, @intCast(s0.strides[0])) == src_elem) {
                if (src_type == .f32) {
                    buffer.bufferRead(buf_s, row_base_s, @ptrCast(host_x.ptr), @as(u64, @intCast(K * @sizeOf(f32)))) catch |err| return h.logAndMapSyncError("softmax.check.read_src_f32", err);
                } else {
                    const tmp = ctx.allocator.alloc(u16, K) catch |err| {
                        std.log.debug("softmax.check: alloc src tmp skipped: {s}", .{@errorName(err)});
                        return;
                    };
                    defer ctx.allocator.free(tmp);
                    buffer.bufferRead(buf_s, row_base_s, @ptrCast(tmp.ptr), @as(u64, @intCast(K * @sizeOf(u16)))) catch |err| return h.logAndMapSyncError("softmax.check.read_src_f16", err);
                    for (tmp, 0..) |hval, i| host_x[i] = @as(f32, @floatCast(@as(f16, @bitCast(hval))));
                }
            } else {
                var i: usize = 0;
                while (i < K) : (i += 1) {
                    const off = row_base_s + @as(u64, @intCast(i)) * @as(u64, @intCast(s0.strides[0]));
                    if (src_type == .f32) {
                        buffer.bufferRead(buf_s, off, @ptrCast(&host_x[i]), @sizeOf(f32)) catch |err| return h.logAndMapSyncError("softmax.check.read_src_strided_f32", err);
                    } else {
                        var hval: u16 = 0;
                        buffer.bufferRead(buf_s, off, @ptrCast(&hval), @sizeOf(u16)) catch |err| return h.logAndMapSyncError("softmax.check.read_src_strided_f16", err);
                        host_x[i] = @as(f32, @floatCast(@as(f16, @bitCast(hval))));
                    }
                }
            }

            if (@as(u64, @intCast(dst.strides[0])) == dst_elem) {
                if (dst_type == .f32) {
                    buffer.bufferRead(buf_d, row_base_d, @ptrCast(host_y.ptr), @as(u64, @intCast(K * @sizeOf(f32)))) catch |err| return h.logAndMapSyncError("softmax.check.read_dst_f32", err);
                } else {
                    const tmp = ctx.allocator.alloc(u16, K) catch |err| {
                        std.log.debug("softmax.check: alloc dst tmp skipped: {s}", .{@errorName(err)});
                        return;
                    };
                    defer ctx.allocator.free(tmp);
                    buffer.bufferRead(buf_d, row_base_d, @ptrCast(tmp.ptr), @as(u64, @intCast(K * @sizeOf(u16)))) catch |err| return h.logAndMapSyncError("softmax.check.read_dst_f16", err);
                    for (tmp, 0..) |hval, i| host_y[i] = @as(f32, @floatCast(@as(f16, @bitCast(hval))));
                }
            } else {
                var i: usize = 0;
                while (i < K) : (i += 1) {
                    const off = row_base_d + @as(u64, @intCast(i)) * @as(u64, @intCast(dst.strides[0]));
                    if (dst_type == .f32) {
                        buffer.bufferRead(buf_d, off, @ptrCast(&host_y[i]), @sizeOf(f32)) catch |err| return h.logAndMapSyncError("softmax.check.read_dst_strided_f32", err);
                    } else {
                        var hval: u16 = 0;
                        buffer.bufferRead(buf_d, off, @ptrCast(&hval), @sizeOf(u16)) catch |err| return h.logAndMapSyncError("softmax.check.read_dst_strided_f16", err);
                        host_y[i] = @as(f32, @floatCast(@as(f16, @bitCast(hval))));
                    }
                }
            }

            var x_min: f32 = host_x[0];
            var x_max: f32 = host_x[0];
            var x_neg_inf: u32 = 0;
            var x_nan: u32 = 0;
            var x_inf: u32 = 0;
            var x_finite: u32 = 0;
            for (host_x) |v| {
                if (std.math.isNan(v)) {
                    x_nan += 1;
                    continue;
                }
                if (!std.math.isFinite(v)) {
                    x_inf += 1;
                    if (v < 0) x_neg_inf += 1;
                    continue;
                }
                x_finite += 1;
                x_min = @min(x_min, v);
                x_max = @max(x_max, v);
            }

            // A quick CPU-side sanity: if there is at least one finite input, the output should sum to ~1.
            // If all inputs are -inf, sumExp will be 0 and output can degenerate to all zeros.
            var sum_exp_scaled: f32 = 0;
            var x_max_finite: f32 = 0;
            var have_finite: bool = false;
            for (host_x) |v| {
                if (std.math.isFinite(v)) {
                    if (!have_finite or v > x_max_finite) x_max_finite = v;
                    have_finite = true;
                }
            }
            if (have_finite) {
                for (host_x) |v| {
                    if (!std.math.isFinite(v)) continue;
                    sum_exp_scaled += @exp((v - x_max_finite) * scale);
                }
            }

            var sum: f32 = 0;
            var minv: f32 = host_y[0];
            var maxv: f32 = host_y[0];
            var neg: u32 = 0;
            var nan: u32 = 0;
            var inf: u32 = 0;
            for (host_y) |v| {
                if (std.math.isNan(v)) nan += 1;
                if (!std.math.isFinite(v)) inf += 1;
                if (v < 0) neg += 1;
                sum += v;
                minv = @min(minv, v);
                maxv = @max(maxv, v);
            }

            std.debug.print(
                "softmax-check#{d}: K={} nrows_x={} scale={d:.6} y_sum={d:.6} y_min={d:.6} y_max={d:.6} y_neg={} y_nan={} y_inf={} x_finite={} x_neg_inf={} x_nan={} x_inf={} x_min={d:.6} x_max={d:.6} sumExp={d:.6} x0=[{d:.6},{d:.6},{d:.6},{d:.6}] y0=[{d:.6},{d:.6},{d:.6},{d:.6}]\n",
                .{ softmax_check_once.count, K, nrows_x, scale, sum, minv, maxv, neg, nan, inf, x_finite, x_neg_inf, x_nan, x_inf, x_min, x_max, sum_exp_scaled, host_x[0], host_x[1], host_x[2], host_x[3], host_y[0], host_y[1], host_y[2], host_y[3] },
            );
        }
    }
}

/// Dispatch RoPE operation
pub fn dispatchRope(
    ctx: *graph.GraphComputeContext,
    src0: ?*graph.GgmlTensor,
    src1: ?*graph.GgmlTensor,
    src2: ?*graph.GgmlTensor,
    dst: *graph.GgmlTensor,
) OpError!void {
    const s0 = src0 orelse return OpError.InvalidTensor;
    const s1 = src1 orelse return OpError.InvalidTensor; // positions tensor

    // Extract rope parameters from op_params
    const n_dims: i32 = @intCast(dst.op_params[1]);
    const mode: i32 = @intCast(dst.op_params[2]);
    const n_ctx_orig: i32 = @intCast(dst.op_params[4]);
    const freq_base: f32 = @bitCast(dst.op_params[5]);
    const freq_scale: f32 = @bitCast(dst.op_params[6]);
    const ext_factor: f32 = @bitCast(dst.op_params[7]);
    const attn_factor: f32 = @bitCast(dst.op_params[8]);
    const beta_fast: f32 = @bitCast(dst.op_params[9]);
    const beta_slow: f32 = @bitCast(dst.op_params[10]);

    // Trace RoPE parameters for debugging
    const trace_rope = struct {
        var count: u32 = 0;
    };
    if (trace_rope.count < 5 and ctx.trace.trace_rope_params) {
        trace_rope.count += 1;
        std.debug.print("[ROPE] #{d} dims=[{d},{d},{d},{d}] n_dims={d} mode={d} n_ctx_orig={d}\n", .{
            trace_rope.count, s0.dims[0], s0.dims[1], s0.dims[2], s0.dims[3],
            n_dims,           mode,       n_ctx_orig,
        });
        std.debug.print("[ROPE]      freq_base={d:.2} freq_scale={d:.6} ext_factor={d:.6}\n", .{
            freq_base, freq_scale, ext_factor,
        });
        std.debug.print("[ROPE]      attn_factor={d:.6} beta_fast={d:.2} beta_slow={d:.2}\n", .{
            attn_factor, beta_fast, beta_slow,
        });
        // Calculate and show corr_dims
        const corr_dims_trace = calcRopeYarnCorrDims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow);
        std.debug.print("[ROPE]      corr_dims=[{d:.2},{d:.2}]\n", .{
            corr_dims_trace[0], corr_dims_trace[1],
        });
    }

    // Check for multi-rope mode sections
    var sections: [4]i32 = .{ 0, 0, 0, 0 };
    const GGML_ROPE_TYPE_MROPE: i32 = 8; // From vendor
    if ((mode & GGML_ROPE_TYPE_MROPE) != 0) {
        sections[0] = @intCast(dst.op_params[11]);
        sections[1] = @intCast(dst.op_params[12]);
        sections[2] = @intCast(dst.op_params[13]);
        sections[3] = @intCast(dst.op_params[14]);
    }

    // Calculate correction dimensions for YaRN
    const corr_dims = calcRopeYarnCorrDims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow);

    // Calculate theta_scale from freq_base
    const n_dims_u: u32 = @intCast(n_dims);
    const theta_scale: f32 = std.math.pow(f32, freq_base, -2.0 / @as(f32, @floatFromInt(n_dims)));

    const type_size: u32 = getTypeSize(toVkType(s0.type_));
    const nb01: u32 = @intCast(strideInElements(s0.strides[1], type_size));
    const nb02: u32 = @intCast(strideInElements(s0.strides[2], type_size));

    const GGML_ROPE_TYPE_IMROPE: i32 = 40;

    // Use OpRopePushConstants which matches the shader layout
    var pc = push_constants.OpRopePushConstants{
        .rope_mode = @as(u32, @bitCast(mode)),
        .ncols = @intCast(s0.dims[0]),
        .n_dims = n_dims_u,
        .freq_scale = freq_scale,
        .p_delta_rows = @intCast(s0.dims[1]),
        .freq_base = freq_base,
        .ext_factor = ext_factor,
        .attn_factor = attn_factor,
        .corr_dims = corr_dims,
        .theta_scale = theta_scale,
        .has_ff = if (src2 != null) 1 else 0,
        .ne02 = @intCast(s0.dims[2]),
        .s1 = nb01,
        .s2 = nb02,
        .sections = sections,
        .is_imrope = if (mode == GGML_ROPE_TYPE_IMROPE) 1 else 0,
        .is_back = 0,
        .set_rows_stride = 0,
    };

    // DEBUG: Trace p_delta_rows and position tensor dimensions
    if (trace_rope.count <= 2 and ctx.trace.trace_rope_params) {
        std.debug.print("[ROPE]      p_delta_rows={} ne02={} s1={} s2={}\n", .{
            pc.p_delta_rows, pc.ne02, pc.s1, pc.s2,
        });
        std.debug.print("[ROPE]      pos_tensor dims=[{},{},{},{}] type={}\n", .{
            s1.dims[0], s1.dims[1], s1.dims[2], s1.dims[3], s1.type_,
        });
    }

    // Dispatch dimensions must match vendor (and shader indexing):
    // elements = { ggml_nrows(src0), ne00, 1 }.
    const nrows_u64: u64 = @intCast(s0.dims[1] * s0.dims[2] * s0.dims[3]);
    const ncols_u64: u64 = @intCast(s0.dims[0]);
    const elements: [3]u32 = .{ @intCast(nrows_u64), @intCast(ncols_u64), 1 };

    // DEBUG: Log RoPE dispatch for batched prefill
    if (ctx.trace.trace_rope_dispatch and s0.dims[2] == 5) {
        std.debug.print("[ROPE_DISPATCH] elements=[{},{},{}] nrows={} ncols={} p_delta_rows={}\n", .{
            elements[0], elements[1], elements[2], nrows_u64, ncols_u64, pc.p_delta_rows,
        });
    }

    const pip = getPipelineForRope(ctx, mode, toVkType(s0.type_)) orelse {
        return OpError.NoPipeline;
    };

    // Vendor rope pipelines use 5 bindings:
    //   0=data, 1=pos, 2=ff, 3=dst, 4=indices (set_rows)
    const src0_info = getBufferInfo(s0, ctx.device.?);
    const src1_info = getBufferInfo(s1, ctx.device.?);
    const src2_info = if (src2) |s2| getBufferInfo(s2, ctx.device.?) else src0_info;
    const dst_info = getBufferInfo(dst, ctx.device.?);
    const indices_info = src0_info; // unused for plain ROPE; keep valid

    const pc_bytes = std.mem.asBytes(&pc);
    switch (pip.parameter_count) {
        5 => try dispatchPipeline(ctx, pip, &.{ src0_info, src1_info, src2_info, dst_info, indices_info }, pc_bytes, elements),
        3 => {
            // Fallback for older/partial ports.
            try opDispatchF32(ctx, pip, s0, s1, dst, pc_bytes, elements);
        },
        else => return OpError.NoPipeline,
    }

    // DEBUG: Check if RoPE produces different outputs for tokens 1 and 3
    if (ctx.trace.check_rope_output and s0.dims[2] == 5 and s0.dims[1] == 8) {
        const trace_dev = ctx.device orelse return OpError.NoDevice;
        const vkd = trace_dev.vkd orelse return OpError.NoDevice;
        const compute_ctx = ctx.compute_ctx orelse return;

        // Sync GPU
        context_mod.ctx_end(compute_ctx, vkd) catch |err| return h.logAndMapSyncError("rope.out.ctx_end", err);
        context_mod.execute_staging_inputs(compute_ctx);
        context_mod.submit(compute_ctx, .null_handle, vkd, trace_dev.compute_queue.queue) catch |err| return h.logAndMapSyncError("rope.out.submit", err);
        context_mod.deviceWaitIdleSerializedWithMutex(&trace_dev.queue_api_mutex, vkd, trace_dev.device) catch |err| return h.logAndMapSyncError("rope.out.deviceWaitIdle", err);

        if (buffer_context.getGlobalContext()) |buf_ctx| {
            if (buf_ctx.getTensorBuffer(dst)) |out_buf| {
                const out_offset = buf_ctx.getTensorOffset(dst);

                // Read first 4 f16 values from token 1 (head 0) and token 3 (head 0)
                // Token 1 is at row 8 (8 heads * 1), token 3 is at row 24 (8 heads * 3)
                const head_dim: u64 = @intCast(dst.dims[0]); // 128
                const row1_offset: u64 = out_offset + 8 * head_dim * 2; // row 8, f16=2 bytes
                const row3_offset: u64 = out_offset + 24 * head_dim * 2; // row 24

                var tok1_data: [4]u16 = undefined; // f16 as u16
                var tok3_data: [4]u16 = undefined;

                buffer.bufferRead(out_buf, row1_offset, std.mem.asBytes(&tok1_data).ptr, 8) catch |err| {
                    std.log.err("[ROPE_OUTPUT] Failed to read token 1: {s}", .{@errorName(err)});
                    context_mod.ctx_begin(compute_ctx, trace_dev.device, vkd) catch |begin_err| {
                        std.log.err("[ROPE_OUTPUT] ctx_begin failed after read error: {s}", .{@errorName(begin_err)});
                    };
                    return OpError.SyncFailed;
                };
                buffer.bufferRead(out_buf, row3_offset, std.mem.asBytes(&tok3_data).ptr, 8) catch |err| {
                    std.log.err("[ROPE_OUTPUT] Failed to read token 3: {s}", .{@errorName(err)});
                    context_mod.ctx_begin(compute_ctx, trace_dev.device, vkd) catch |begin_err| {
                        std.log.err("[ROPE_OUTPUT] ctx_begin failed after read error: {s}", .{@errorName(begin_err)});
                    };
                    return OpError.SyncFailed;
                };

                std.debug.print("[ROPE_OUTPUT] Token 1 (head 0, row 8) first 4 f16: ", .{});
                for (tok1_data) |v| std.debug.print("{x:0>4} ", .{v});
                std.debug.print("\n[ROPE_OUTPUT] Token 3 (head 0, row 24) first 4 f16: ", .{});
                for (tok3_data) |v| std.debug.print("{x:0>4} ", .{v});
                std.debug.print("\n", .{});

                if (std.mem.eql(u8, std.mem.asBytes(&tok1_data), std.mem.asBytes(&tok3_data))) {
                    std.debug.print("[ROPE_OUTPUT] *** ROPE outputs are IDENTICAL for tokens 1 and 3! ***\n", .{});
                } else {
                    std.debug.print("[ROPE_OUTPUT] ROPE outputs are DIFFERENT for tokens 1 and 3 (correct!)\n", .{});
                }

                context_mod.ctx_begin(compute_ctx, trace_dev.device, vkd) catch |err| return h.logAndMapSyncError("rope.out.ctx_begin", err);
            }
        }
    }

    // Debug-only CPU reference check (run multiple times).
    const rope_ref_check_once = struct {
        var count: u32 = 0;
    };
    if (rope_ref_check_once.count < 50 and ctx.trace.check_rope_ref) {
        // Prefer reading positions from the host input tensor to avoid stalling the GPU on pos==0.
        const pos_count_host: usize = @intCast(s1.dims[0] * s1.dims[1] * s1.dims[2] * s1.dims[3]);
        if (pos_count_host > 0) {
            if (s1.get_data()) |raw_pos| {
                const pos_slice: [*]const i32 = @ptrCast(@alignCast(raw_pos));
                const pos_i32_host: i32 = pos_slice[pos_count_host - 1];
                if (pos_i32_host <= 0) return;
            }
        }

        const trace_dev = ctx.device orelse return;
        const vkd = trace_dev.vkd orelse return;
        const compute_ctx = ctx.compute_ctx orelse return;

        // Flush recorded work so we can read back src/dst buffers.
        context_mod.ctx_end(compute_ctx, vkd) catch |err| return h.logAndMapSyncError("rope.ref.ctx_end", err);
        context_mod.execute_staging_inputs(compute_ctx);
        context_mod.submit(compute_ctx, .null_handle, vkd, trace_dev.compute_queue.queue) catch |err| return h.logAndMapSyncError("rope.ref.submit", err);
        context_mod.deviceWaitIdleSerializedWithMutex(&trace_dev.queue_api_mutex, vkd, trace_dev.device) catch |err| return h.logAndMapSyncError("rope.ref.deviceWaitIdle", err);
        context_mod.ctx_begin(compute_ctx, trace_dev.device, vkd) catch |err| return h.logAndMapSyncError("rope.ref.ctx_begin", err);
        context_mod.sync_buffers(null, compute_ctx, false, vkd) catch |err| return h.logAndMapSyncError("rope.ref.sync_buffers", err);

        const src_type = toVkType(s0.type_);
        const dst_type = toVkType(dst.type_);
        if (!((src_type == .f32 or src_type == .f16) and (dst_type == .f32 or dst_type == .f16))) return;

        // Read the position id. For batched prefill this is a vector of positions; use the last entry.
        var pos_i32: i32 = 0;
        const pos_count: usize = @intCast(s1.dims[0] * s1.dims[1] * s1.dims[2] * s1.dims[3]);
        if (s1.get_data()) |raw_pos| {
            if (pos_count == 0) return;
            const pos_slice: [*]const i32 = @ptrCast(@alignCast(raw_pos));
            pos_i32 = pos_slice[pos_count - 1];
        } else if (buffer_context.getGlobalContext()) |buf_ctx| {
            const buf_pos = buf_ctx.getTensorBuffer(s1) orelse return;
            var tmp: [4]u8 align(4) = undefined;
            const pos_idx: usize = if (pos_count == 0) 0 else (pos_count - 1);
            const pos_off: u64 = src1_info.offset + @as(u64, @intCast(pos_idx)) * @as(u64, @intCast(s1.strides[0]));
            buffer.bufferRead(buf_pos, pos_off, &tmp, 4) catch |err| return h.logAndMapSyncError("rope.ref.read_pos", err);
            pos_i32 = (@as(*const i32, @ptrCast(&tmp))).*;
        }

        if (pos_i32 <= 0) return;
        rope_ref_check_once.count += 1;

        const K: usize = @intCast(s0.dims[0]);
        if (K == 0) return;
        const n_dims_i: i32 = n_dims;
        if (n_dims_i <= 0) return;
        const n_dims_usize: usize = @intCast(@min(@as(i32, @intCast(K)), n_dims_i));
        if (n_dims_usize % 2 != 0) return;

        // Only implement a direct reference for the common NORMAL(0) and NEOX(2) modes.
        const mode_i: i32 = mode;
        if (!(mode_i == 0 or mode_i == 2)) {
            std.debug.print("rope-ref-check: skipping unsupported mode={} pos={} K={} n_dims={}\n", .{ mode_i, pos_i32, K, n_dims_i });
            return;
        }

        if (buffer_context.getGlobalContext()) |buf_ctx| {
            const buf_s = buf_ctx.getTensorBuffer(s0) orelse return;
            const buf_d = buf_ctx.getTensorBuffer(dst) orelse return;

            var base_s: u64 = src0_info.offset;
            var base_d: u64 = dst_info.offset;

            // If src/dst include a token dimension matching the pos vector, compare the last token slice.
            if (pos_count > 1 and @as(usize, @intCast(s0.dims[2])) == pos_count and @as(usize, @intCast(dst.dims[2])) == pos_count) {
                const tok_idx: u64 = @intCast(pos_count - 1);
                base_s += tok_idx * @as(u64, @intCast(s0.strides[2]));
                base_d += tok_idx * @as(u64, @intCast(dst.strides[2]));
            }

            var host_x = ctx.allocator.alloc(f32, K) catch |err| {
                std.log.debug("rope.check: alloc host_x skipped: {s}", .{@errorName(err)});
                return;
            };
            defer ctx.allocator.free(host_x);
            var host_y = ctx.allocator.alloc(f32, K) catch |err| {
                std.log.debug("rope.check: alloc host_y skipped: {s}", .{@errorName(err)});
                return;
            };
            defer ctx.allocator.free(host_y);

            const src_elem: u64 = if (src_type == .f16) 2 else 4;
            const dst_elem: u64 = if (dst_type == .f16) 2 else 4;

            if (@as(u64, @intCast(s0.strides[0])) == src_elem) {
                if (src_type == .f32) {
                    buffer.bufferRead(buf_s, base_s, @ptrCast(host_x.ptr), @as(u64, @intCast(K * @sizeOf(f32)))) catch |err| return h.logAndMapSyncError("rope.check.read_src_f32", err);
                } else {
                    const tmp = ctx.allocator.alloc(u16, K) catch |err| {
                        std.log.debug("rope.check: alloc src tmp skipped: {s}", .{@errorName(err)});
                        return;
                    };
                    defer ctx.allocator.free(tmp);
                    buffer.bufferRead(buf_s, base_s, @ptrCast(tmp.ptr), @as(u64, @intCast(K * @sizeOf(u16)))) catch |err| return h.logAndMapSyncError("rope.check.read_src_f16", err);
                    for (tmp, 0..) |hval, i| host_x[i] = @as(f32, @floatCast(@as(f16, @bitCast(hval))));
                }
            } else {
                var i: usize = 0;
                while (i < K) : (i += 1) {
                    const off = base_s + @as(u64, @intCast(i)) * @as(u64, @intCast(s0.strides[0]));
                    if (src_type == .f32) {
                        buffer.bufferRead(buf_s, off, @ptrCast(&host_x[i]), @sizeOf(f32)) catch |err| return h.logAndMapSyncError("rope.check.read_src_strided_f32", err);
                    } else {
                        var hval: u16 = 0;
                        buffer.bufferRead(buf_s, off, @ptrCast(&hval), @sizeOf(u16)) catch |err| return h.logAndMapSyncError("rope.check.read_src_strided_f16", err);
                        host_x[i] = @as(f32, @floatCast(@as(f16, @bitCast(hval))));
                    }
                }
            }

            if (@as(u64, @intCast(dst.strides[0])) == dst_elem) {
                if (dst_type == .f32) {
                    buffer.bufferRead(buf_d, base_d, @ptrCast(host_y.ptr), @as(u64, @intCast(K * @sizeOf(f32)))) catch |err| return h.logAndMapSyncError("rope.check.read_dst_f32", err);
                } else {
                    const tmp = ctx.allocator.alloc(u16, K) catch |err| {
                        std.log.debug("rope.check: alloc dst tmp skipped: {s}", .{@errorName(err)});
                        return;
                    };
                    defer ctx.allocator.free(tmp);
                    buffer.bufferRead(buf_d, base_d, @ptrCast(tmp.ptr), @as(u64, @intCast(K * @sizeOf(u16)))) catch |err| return h.logAndMapSyncError("rope.check.read_dst_f16", err);
                    for (tmp, 0..) |hval, i| host_y[i] = @as(f32, @floatCast(@as(f16, @bitCast(hval))));
                }
            } else {
                var i: usize = 0;
                while (i < K) : (i += 1) {
                    const off = base_d + @as(u64, @intCast(i)) * @as(u64, @intCast(dst.strides[0]));
                    if (dst_type == .f32) {
                        buffer.bufferRead(buf_d, off, @ptrCast(&host_y[i]), @sizeOf(f32)) catch |err| return h.logAndMapSyncError("rope.check.read_dst_strided_f32", err);
                    } else {
                        var hval: u16 = 0;
                        buffer.bufferRead(buf_d, off, @ptrCast(&hval), @sizeOf(u16)) catch |err| return h.logAndMapSyncError("rope.check.read_dst_strided_f16", err);
                        host_y[i] = @as(f32, @floatCast(@as(f16, @bitCast(hval))));
                    }
                }
            }

            // Reference (subset) from vendor ggml-cpu/ops.cpp: ggml_rope_cache_init + rotate_pairs.
            // Extended to include YaRN interpolation/extrapolation when ext_factor != 0.
            const freq_base_f: f32 = freq_base;
            const freq_scale_f: f32 = freq_scale;
            const theta_scale_ref: f32 = @exp(@log(freq_base_f) * (-2.0 / @as(f32, @floatFromInt(n_dims_i))));

            const n_offset: usize = if (mode_i == 0) 1 else (n_dims_usize / 2);
            const is_neox: bool = mode_i != 0;

            // Only check the first two rotary pairs.
            var max_abs: f32 = 0;
            var y_ref0: [4]f32 = .{ 0, 0, 0, 0 };
            var y_gpu0: [4]f32 = .{ 0, 0, 0, 0 };

            for (0..2) |pair_idx| {
                const idx0: f32 = @floatFromInt(@as(u32, @intCast(2 * pair_idx)));
                const theta_base = @as(f32, @floatFromInt(pos_i32)) * std.math.pow(f32, theta_scale_ref, @floatFromInt(pair_idx));

                // YaRN port parity with `rope_funcs.glsl: rope_yarn`:
                // - theta_extrap is the "unscaled" angle
                // - theta_interp applies freq_scale
                // - ramp_mix interpolates between them, with corrected dims window
                // - mscale adjusts amplitude when ext_factor != 0
                const theta_extrap: f32 = theta_base; // freq_factor assumed 1.0 in this check path
                const theta_interp: f32 = freq_scale_f * theta_extrap;

                var ramp_mix: f32 = 0.0;
                var theta: f32 = theta_interp;
                var mscale: f32 = attn_factor;
                if (ext_factor != 0.0) {
                    const low = corr_dims[0];
                    const high = corr_dims[1];
                    const denom = @max(@as(f32, 0.001), high - low);
                    const y = (idx0 / 2.0 - low) / denom;
                    const ramp = 1.0 - @min(@as(f32, 1.0), @max(@as(f32, 0.0), y));
                    ramp_mix = ramp * ext_factor;
                    theta = theta_interp * (1.0 - ramp_mix) + theta_extrap * ramp_mix;

                    // amplitude correction for interpolation
                    mscale *= 1.0 + 0.1 * @log(1.0 / freq_scale_f);
                }

                const cos_theta = @cos(theta) * mscale;
                const sin_theta = @sin(theta) * mscale;

                const ic: usize = if (is_neox) pair_idx else (2 * pair_idx);
                if (ic + n_offset >= K) break;
                const x0 = host_x[ic];
                const x1 = host_x[ic + n_offset];
                const ref0 = x0 * cos_theta - x1 * sin_theta;
                const ref1 = x0 * sin_theta + x1 * cos_theta;

                const gpu0 = host_y[ic];
                const gpu1 = host_y[ic + n_offset];

                max_abs = @max(max_abs, @abs(gpu0 - ref0));
                max_abs = @max(max_abs, @abs(gpu1 - ref1));

                if (pair_idx == 0) {
                    y_ref0 = .{ ref0, ref1, 0, 0 };
                    y_gpu0 = .{ gpu0, gpu1, 0, 0 };
                } else if (pair_idx == 1) {
                    // second pair reference/gpu at the next ic.
                    y_ref0[2] = ref0;
                    y_ref0[3] = ref1;
                    y_gpu0[2] = gpu0;
                    y_gpu0[3] = gpu1;
                }
            }

            std.debug.print(
                "rope-ref-check #{d}: name={s} mode={} pos={} K={} n_dims={} n_offset={} max_abs={d:.6} gpu_pairs=[{d:.6},{d:.6},{d:.6},{d:.6}] ref_pairs=[{d:.6},{d:.6},{d:.6},{d:.6}]\n",
                .{ rope_ref_check_once.count, s0.name, mode_i, pos_i32, K, n_dims_i, n_offset, max_abs, y_gpu0[0], y_gpu0[1], y_gpu0[2], y_gpu0[3], y_ref0[0], y_ref0[1], y_ref0[2], y_ref0[3] },
            );
        }
    }

    // Debug-only invariant check: rotary pairs should preserve norm, and non-rotary tail should pass through.
    const rope_check_once = struct {
        var count: u32 = 0;
    };
    if (rope_check_once.count < 1 and ctx.trace.check_rope_invariant) {
        rope_check_once.count += 1;

        const trace_dev = ctx.device orelse return;
        const vkd = trace_dev.vkd orelse return;
        const compute_ctx = ctx.compute_ctx orelse return;

        context_mod.ctx_end(compute_ctx, vkd) catch |err| return h.logAndMapSyncError("rope.inv.ctx_end", err);
        context_mod.execute_staging_inputs(compute_ctx);
        context_mod.submit(compute_ctx, .null_handle, vkd, trace_dev.compute_queue.queue) catch |err| return h.logAndMapSyncError("rope.inv.submit", err);
        context_mod.deviceWaitIdleSerializedWithMutex(&trace_dev.queue_api_mutex, vkd, trace_dev.device) catch |err| return h.logAndMapSyncError("rope.inv.deviceWaitIdle", err);
        context_mod.ctx_begin(compute_ctx, trace_dev.device, vkd) catch |err| return h.logAndMapSyncError("rope.inv.ctx_begin", err);
        context_mod.sync_buffers(null, compute_ctx, false, vkd) catch |err| return h.logAndMapSyncError("rope.inv.sync_buffers", err);

        const src_type = toVkType(s0.type_);
        const dst_type = toVkType(dst.type_);
        if (!((src_type == .f32 or src_type == .f16) and (dst_type == .f32 or dst_type == .f16))) return;

        if (buffer_context.getGlobalContext()) |buf_ctx| {
            const buf_s = buf_ctx.getTensorBuffer(s0) orelse return;
            const buf_d = buf_ctx.getTensorBuffer(dst) orelse return;

            const base_s: u64 = src0_info.offset;
            const base_d: u64 = dst_info.offset;

            const K: usize = @intCast(s0.dims[0]);
            if (K == 0) return;

            var host_x = ctx.allocator.alloc(f32, K) catch |err| {
                std.log.debug("rope.check: alloc host_x skipped: {s}", .{@errorName(err)});
                return;
            };
            defer ctx.allocator.free(host_x);
            var host_y = ctx.allocator.alloc(f32, K) catch |err| {
                std.log.debug("rope.check: alloc host_y skipped: {s}", .{@errorName(err)});
                return;
            };
            defer ctx.allocator.free(host_y);

            const src_elem: u64 = if (src_type == .f16) 2 else 4;
            const dst_elem: u64 = if (dst_type == .f16) 2 else 4;

            if (@as(u64, @intCast(s0.strides[0])) == src_elem) {
                if (src_type == .f32) {
                    buffer.bufferRead(buf_s, base_s, @ptrCast(host_x.ptr), @as(u64, @intCast(K * @sizeOf(f32)))) catch |err| return h.logAndMapSyncError("rope.check.read_src_f32", err);
                } else {
                    const tmp = ctx.allocator.alloc(u16, K) catch |err| {
                        std.log.debug("rope.check: alloc src tmp skipped: {s}", .{@errorName(err)});
                        return;
                    };
                    defer ctx.allocator.free(tmp);
                    buffer.bufferRead(buf_s, base_s, @ptrCast(tmp.ptr), @as(u64, @intCast(K * @sizeOf(u16)))) catch |err| return h.logAndMapSyncError("rope.check.read_src_f16", err);
                    for (tmp, 0..) |hval, i| host_x[i] = @as(f32, @floatCast(@as(f16, @bitCast(hval))));
                }
            } else {
                var i: usize = 0;
                while (i < K) : (i += 1) {
                    const off = base_s + @as(u64, @intCast(i)) * @as(u64, @intCast(s0.strides[0]));
                    if (src_type == .f32) {
                        buffer.bufferRead(buf_s, off, @ptrCast(&host_x[i]), @sizeOf(f32)) catch |err| return h.logAndMapSyncError("rope.check.read_src_strided_f32", err);
                    } else {
                        var hval: u16 = 0;
                        buffer.bufferRead(buf_s, off, @ptrCast(&hval), @sizeOf(u16)) catch |err| return h.logAndMapSyncError("rope.check.read_src_strided_f16", err);
                        host_x[i] = @as(f32, @floatCast(@as(f16, @bitCast(hval))));
                    }
                }
            }

            if (@as(u64, @intCast(dst.strides[0])) == dst_elem) {
                if (dst_type == .f32) {
                    buffer.bufferRead(buf_d, base_d, @ptrCast(host_y.ptr), @as(u64, @intCast(K * @sizeOf(f32)))) catch |err| return h.logAndMapSyncError("rope.check.read_dst_f32", err);
                } else {
                    const tmp = ctx.allocator.alloc(u16, K) catch |err| {
                        std.log.debug("rope.check: alloc dst tmp skipped: {s}", .{@errorName(err)});
                        return;
                    };
                    defer ctx.allocator.free(tmp);
                    buffer.bufferRead(buf_d, base_d, @ptrCast(tmp.ptr), @as(u64, @intCast(K * @sizeOf(u16)))) catch |err| return h.logAndMapSyncError("rope.check.read_dst_f16", err);
                    for (tmp, 0..) |hval, i| host_y[i] = @as(f32, @floatCast(@as(f16, @bitCast(hval))));
                }
            } else {
                var i: usize = 0;
                while (i < K) : (i += 1) {
                    const off = base_d + @as(u64, @intCast(i)) * @as(u64, @intCast(dst.strides[0]));
                    if (dst_type == .f32) {
                        buffer.bufferRead(buf_d, off, @ptrCast(&host_y[i]), @sizeOf(f32)) catch |err| return h.logAndMapSyncError("rope.check.read_dst_strided_f32", err);
                    } else {
                        var hval: u16 = 0;
                        buffer.bufferRead(buf_d, off, @ptrCast(&hval), @sizeOf(u16)) catch |err| return h.logAndMapSyncError("rope.check.read_dst_strided_f16", err);
                        host_y[i] = @as(f32, @floatCast(@as(f16, @bitCast(hval))));
                    }
                }
            }

            const n_dims_i: i32 = n_dims;
            const n_dims_usize: usize = if (n_dims_i <= 0) 0 else @intCast(@min(@as(i32, @intCast(K)), n_dims_i));
            const pair_count: usize = n_dims_usize / 2;
            var max_rel: f32 = 0;
            var max_pair: usize = 0;
            for (0..pair_count) |pi| {
                const idx0 = 2 * pi;
                const idx1 = idx0 + 1;
                const in_norm = host_x[idx0] * host_x[idx0] + host_x[idx1] * host_x[idx1];
                const out_norm = host_y[idx0] * host_y[idx0] + host_y[idx1] * host_y[idx1];
                const denom = @max(@as(f32, 1e-12), in_norm);
                const rel = @abs(out_norm - in_norm) / denom;
                if (rel > max_rel) {
                    max_rel = rel;
                    max_pair = pi;
                }
            }

            var tail_max_abs: f32 = 0;
            if (n_dims_usize < K) {
                const tail_check: usize = @min(K - n_dims_usize, 16);
                for (0..tail_check) |ti| {
                    const idx = n_dims_usize + ti;
                    tail_max_abs = @max(tail_max_abs, @abs(host_y[idx] - host_x[idx]));
                }
            }

            std.debug.print(
                "rope-check: K={} n_dims={} pair_max_rel={d:.6} at_pair={} tail_max_abs={d:.6} x0=[{d:.6},{d:.6},{d:.6},{d:.6}] y0=[{d:.6},{d:.6},{d:.6},{d:.6}]\n",
                .{ K, n_dims_i, max_rel, max_pair, tail_max_abs, host_x[0], host_x[1], host_x[2], host_x[3], host_y[0], host_y[1], host_y[2], host_y[3] },
            );
        }
    }
}

/// Calculate YaRN correction dimensions
pub fn calcRopeYarnCorrDims(n_dims: i32, n_ctx_orig: i32, freq_base: f32, beta_fast: f32, beta_slow: f32) [2]f32 {
    const n_dims_f: f32 = @floatFromInt(n_dims);
    const n_ctx_orig_f: f32 = @floatFromInt(n_ctx_orig);

    // Low and high correction dimensions
    const low = n_dims_f * @log(n_ctx_orig_f / (beta_fast * 2.0 * std.math.pi)) / (2.0 * @log(freq_base));
    const high = n_dims_f * @log(n_ctx_orig_f / (beta_slow * 2.0 * std.math.pi)) / (2.0 * @log(freq_base));

    return .{
        @max(0.0, @floor(low)),
        @min(n_dims_f - 1.0, @ceil(high)),
    };
}

/// Build ROPE push constants matching vendor packing and shader expectations.
pub fn makeRopePushConstants(
    src0: *graph.GgmlTensor,
    rope_node: *graph.GgmlTensor,
    has_ff: bool,
    is_back: bool,
    set_rows_stride: u32,
) push_constants.OpRopePushConstants {
    const n_dims: i32 = @intCast(rope_node.op_params[1]);
    const mode: i32 = @intCast(rope_node.op_params[2]);
    const n_ctx_orig: i32 = @intCast(rope_node.op_params[4]);
    const freq_base: f32 = @bitCast(rope_node.op_params[5]);
    const freq_scale: f32 = @bitCast(rope_node.op_params[6]);
    const ext_factor: f32 = @bitCast(rope_node.op_params[7]);
    const attn_factor: f32 = @bitCast(rope_node.op_params[8]);
    const beta_fast: f32 = @bitCast(rope_node.op_params[9]);
    const beta_slow: f32 = @bitCast(rope_node.op_params[10]);

    var sections: [4]i32 = .{ 0, 0, 0, 0 };
    const GGML_ROPE_TYPE_MROPE: i32 = 8;
    if ((mode & GGML_ROPE_TYPE_MROPE) != 0) {
        sections[0] = @intCast(rope_node.op_params[11]);
        sections[1] = @intCast(rope_node.op_params[12]);
        sections[2] = @intCast(rope_node.op_params[13]);
        sections[3] = @intCast(rope_node.op_params[14]);
    }

    const corr_dims = calcRopeYarnCorrDims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow);
    const n_dims_u: u32 = @intCast(n_dims);
    const theta_scale: f32 = std.math.pow(f32, freq_base, -2.0 / @as(f32, @floatFromInt(n_dims)));

    const type_size: u32 = getTypeSize(toVkType(src0.type_));
    const nb01: u32 = @intCast(strideInElements(src0.strides[1], type_size));
    const nb02: u32 = @intCast(strideInElements(src0.strides[2], type_size));

    const GGML_ROPE_TYPE_IMROPE: i32 = 40;

    return push_constants.OpRopePushConstants{
        .rope_mode = @as(u32, @bitCast(mode)),
        .ncols = @intCast(src0.dims[0]),
        .n_dims = n_dims_u,
        .freq_scale = freq_scale,
        .p_delta_rows = @intCast(src0.dims[1]),
        .freq_base = freq_base,
        .ext_factor = ext_factor,
        .attn_factor = attn_factor,
        .corr_dims = corr_dims,
        .theta_scale = theta_scale,
        .has_ff = if (has_ff) 1 else 0,
        .ne02 = @intCast(src0.dims[2]),
        .s1 = nb01,
        .s2 = nb02,
        .sections = sections,
        .is_imrope = if (mode == GGML_ROPE_TYPE_IMROPE) 1 else 0,
        .is_back = if (is_back) 1 else 0,
        .set_rows_stride = set_rows_stride,
    };
}

/// Dispatch flash attention
// Refactor: simplified path selection vs vendor (no coopmat/split-k variants yet)
// Reason: current Zig Vulkan pipeline registry only exposes a single flash-attn pipeline per kv type
// Diff: omits vendor's split-k prealloc + reduce pipeline and coopmat path selection
///
/// Flash attention computes: softmax(Q @ K^T * scale) @ V
/// src0 = Q (query), src1 = K (key), src2 = V (value), src3 = mask (optional), src4 = sinks (optional)
pub fn dispatchFlashAttn(
    ctx: *graph.GraphComputeContext,
    src0: ?*graph.GgmlTensor,
    src1: ?*graph.GgmlTensor,
    src2: ?*graph.GgmlTensor,
    src3: ?*graph.GgmlTensor,
    src4: ?*graph.GgmlTensor,
    dst: *graph.GgmlTensor,
) OpError!void {
    const q = src0 orelse return OpError.InvalidTensor;
    const k = src1 orelse return OpError.InvalidTensor;
    const v = src2 orelse return OpError.InvalidTensor;
    const mask = src3;
    const sinks = src4;

    const dev = ctx.device orelse return OpError.NoDevice;

    // Vendor assumptions (kept for compatibility with existing shader):
    // - q, dst are f32
    // - k, v have same type (f16 or f32)
    if (toVkType(dst.type_) != .f32 or toVkType(q.type_) != .f32) {
        return OpError.InvalidType;
    }
    if (toVkType(k.type_) != toVkType(v.type_)) {
        return OpError.InvalidType;
    }

    // Get tensor dimensions
    // Q: [HSK, n_tokens, n_heads, batch]
    // K: [HSK, kv_len, n_kv_heads, batch]
    // V: [HSV, kv_len, n_kv_heads, batch]
    const neq0 = q.dims[0];
    const neq1 = q.dims[1];
    const neq2 = q.dims[2];
    const neq3 = q.dims[3];

    const nek0 = k.dims[0];
    const nek1 = k.dims[1];
    const nek2 = k.dims[2];
    const nek3 = k.dims[3];

    const nev0 = v.dims[0];
    const nev1 = v.dims[1];
    const nev2 = v.dims[2];
    const nev3 = v.dims[3];

    const ne0 = dst.dims[0];
    const ne1 = dst.dims[1];
    const ne2 = dst.dims[2];
    const ne3 = dst.dims[3];

    const nem1: u32 = if (mask) |m| @intCast(m.dims[1]) else 0;
    const nem2: u32 = if (mask) |m| @intCast(m.dims[2]) else 0;
    const nem3: u32 = if (mask) |m| @intCast(m.dims[3]) else 0;

    const HSV: u32 = @intCast(nev0);
    var N: u32 = @intCast(neq1);
    const KV: u32 = @intCast(nek1);

    // Basic shape validation (mirrors key vendor assertions)
    if (neq0 != nek0) return OpError.InvalidTensor;
    if (nev1 != nek1) return OpError.InvalidTensor;
    if (ne0 != @as(i64, @intCast(HSV))) return OpError.InvalidTensor;
    if (ne2 != @as(i64, @intCast(N))) return OpError.InvalidTensor;
    if (ne3 != neq3) return OpError.InvalidTensor;
    if (nek3 != neq3 or nev3 != neq3) return OpError.InvalidTensor;
    if (nev2 != nek2) return OpError.InvalidTensor;

    // Strides in elements
    const q_type_size = getTypeSize(toVkType(q.type_));
    const k_type_size = getTypeSize(toVkType(k.type_));
    const v_type_size = getTypeSize(toVkType(v.type_));

    const q_stride: u32 = @intCast(q.strides[1] / q_type_size);
    var k_stride: u32 = @intCast(k.strides[1] / k_type_size);
    var v_stride: u32 = @intCast(v.strides[1] / v_type_size);

    // For F32, shader treats it as vec4 blocks
    if (toVkType(k.type_) == .f32) k_stride /= 4;
    if (toVkType(v.type_) == .f32) v_stride /= 4;

    // Parse op_params for scale, max_bias, logit_softcap
    var scale: f32 = @bitCast(dst.op_params[0]);
    const max_bias: f32 = @bitCast(dst.op_params[1]);
    const logit_softcap: f32 = @bitCast(dst.op_params[2]);
    if (logit_softcap != 0.0) {
        scale /= logit_softcap;
    }

    // GQA (grouped query attention) (simplified)
    var gqa_ratio: u32 = 1;
    const qk_ratio: u32 = @intCast(@divTrunc(neq2, nek2));
    var workgroups_y: u32 = @intCast(neq2);
    const workgroups_z: u32 = @intCast(neq3);

    // Allow limited GQA batching when N==1
    if (N == 1 and qk_ratio > 1 and qk_ratio <= 32 and
        qk_ratio * @as(u32, @intCast(nek2)) == @as(u32, @intCast(neq2)) and
        nek2 == nev2 and nem2 <= 1)
    {
        gqa_ratio = qk_ratio;
        N = gqa_ratio;
        workgroups_y /= N;
    }

    // ALiBi parameters (matches vendor math)
    const n_head_kv: u32 = @intCast(neq2);
    const n_head_log2: u32 = try alibiHeadLog2(n_head_kv);
    const m0: f32 = std.math.pow(f32, 2.0, -max_bias / @as(f32, @floatFromInt(n_head_log2)));
    const m1: f32 = std.math.pow(f32, 2.0, -(max_bias / 2.0) / @as(f32, @floatFromInt(n_head_log2)));

    const mask_n_head_log2: u32 = try packFlashAttnMaskNHeadLog2(n_head_log2, mask != null, sinks != null);

    const split_kv: u32 = KV;
    const k_num: u32 = 1;

    // Select shape-specialized pipeline (coopmat1/f16acc/scalar)
    const f32acc = dst.op_params[3] == @backingInt(@import("../../../../types.zig").ggml_prec.F32);
    const pip = getOrCreateFlashAttnPipeline(ctx, toVkType(k.type_), @intCast(neq0), HSV, N, KV, f32acc) orelse return OpError.NoPipeline;
    const workgroups_x: u32 = N;

    // Buffers
    const q_buf = getBufferInfo(q, dev);
    const k_buf = getBufferInfo(k, dev);
    const v_buf = getBufferInfo(v, dev);
    const dst_buf = getBufferInfo(dst, dev);
    const mask_buf = if (mask) |m| getBufferInfo(m, dev) else q_buf;
    const sinks_buf = if (sinks) |s| getBufferInfo(s, dev) else q_buf;

    const pc = push_constants.FlashAttnPushConstants{
        .N = N,
        .KV = KV,
        .ne1 = @intCast(ne1),
        .ne2 = @intCast(ne2),
        .ne3 = @intCast(ne3),
        .neq2 = @intCast(neq2),
        .neq3 = @intCast(neq3),
        .nek2 = @intCast(nek2),
        .nek3 = @intCast(nek3),
        .nev2 = @intCast(nev2),
        .nev3 = @intCast(nev3),
        .nem1 = nem1,
        .nem2 = nem2,
        .nem3 = nem3,
        .nb01 = q_stride,
        .nb02 = @intCast(q.strides[2]),
        .nb03 = @intCast(q.strides[3]),
        .nb11 = k_stride,
        .nb12 = @intCast(k.strides[2]),
        .nb13 = @intCast(k.strides[3]),
        .nb21 = v_stride,
        .nb22 = @intCast(v.strides[2]),
        .nb23 = @intCast(v.strides[3]),
        .scale = scale,
        .max_bias = max_bias,
        .logit_softcap = logit_softcap,
        .mask_n_head_log2 = mask_n_head_log2,
        .m0 = m0,
        .m1 = m1,
        .gqa_ratio = gqa_ratio,
        .split_kv = split_kv,
        .k_num = k_num,
    };

    const descriptor_infos = [_]vk.DescriptorBufferInfo{
        q_buf,
        k_buf,
        v_buf,
        mask_buf,
        sinks_buf,
        dst_buf,
    };

    try dispatchPipeline(ctx, pip, &descriptor_infos, std.mem.asBytes(&pc), .{ workgroups_x, workgroups_y, workgroups_z });

    // DEBUG: Check if attention produces different outputs for tokens 1 and 3
    const trace_attn = struct {
        var count: u32 = 0;
    };
    if (ctx.trace.check_attn_output and trace_attn.count < 3) {
        trace_attn.count += 1;
        std.debug.print("[ATTN_OUTPUT] #{} dims: Q=[{},{},{},{}] K=[{},{},{},{}] dst=[{},{},{},{}]\n", .{
            trace_attn.count, neq0, neq1, neq2, neq3, nek0, nek1, nek2, nek3, ne0, ne1, ne2, ne3,
        });
    }
    if (ctx.trace.check_attn_output and neq1 == 5 and neq2 == 16) {
        const vkd = dev.vkd orelse return OpError.NoDevice;
        const compute_ctx = ctx.compute_ctx orelse return;

        // Sync GPU
        context_mod.ctx_end(compute_ctx, vkd) catch |err| return h.logAndMapSyncError("attn.out.ctx_end", err);
        context_mod.execute_staging_inputs(compute_ctx);
        context_mod.submit(compute_ctx, .null_handle, vkd, dev.compute_queue.queue) catch |err| return h.logAndMapSyncError("attn.out.submit", err);
        context_mod.deviceWaitIdleSerializedWithMutex(&dev.queue_api_mutex, vkd, dev.device) catch |err| return h.logAndMapSyncError("attn.out.deviceWaitIdle", err);

        if (buffer_context.getGlobalContext()) |buf_ctx| {
            if (buf_ctx.getTensorBuffer(dst)) |out_buf| {
                const out_offset = buf_ctx.getTensorOffset(dst);

                // Attention output is [head_dim, n_tokens, n_heads, batch]
                // Token 1 is at column 1, token 3 is at column 3
                const head_dim: u64 = @intCast(dst.dims[0]); // 128
                const tok1_offset: u64 = out_offset + 1 * head_dim * 4; // column 1, f32=4 bytes
                const tok3_offset: u64 = out_offset + 3 * head_dim * 4; // column 3

                var tok1_data: [4]f32 = undefined;
                var tok3_data: [4]f32 = undefined;

                buffer.bufferRead(out_buf, tok1_offset, std.mem.asBytes(&tok1_data).ptr, 16) catch |err| {
                    std.log.err("[ATTN_OUTPUT] Failed to read token 1: {s}", .{@errorName(err)});
                    context_mod.ctx_begin(compute_ctx, dev.device, vkd) catch |begin_err| {
                        std.log.err("[ATTN_OUTPUT] ctx_begin failed after read error: {s}", .{@errorName(begin_err)});
                    };
                    return OpError.SyncFailed;
                };
                buffer.bufferRead(out_buf, tok3_offset, std.mem.asBytes(&tok3_data).ptr, 16) catch |err| {
                    std.log.err("[ATTN_OUTPUT] Failed to read token 3: {s}", .{@errorName(err)});
                    context_mod.ctx_begin(compute_ctx, dev.device, vkd) catch |begin_err| {
                        std.log.err("[ATTN_OUTPUT] ctx_begin failed after read error: {s}", .{@errorName(begin_err)});
                    };
                    return OpError.SyncFailed;
                };

                std.debug.print("[ATTN_OUTPUT] Token 1 (head 0) first 4 f32: ", .{});
                for (tok1_data) |val| std.debug.print("{d:.4} ", .{val});
                std.debug.print("\n[ATTN_OUTPUT] Token 3 (head 0) first 4 f32: ", .{});
                for (tok3_data) |val| std.debug.print("{d:.4} ", .{val});
                std.debug.print("\n", .{});

                if (std.mem.eql(u8, std.mem.asBytes(&tok1_data), std.mem.asBytes(&tok3_data))) {
                    std.debug.print("[ATTN_OUTPUT] *** ATTENTION outputs are IDENTICAL! BUG FOUND! ***\n", .{});
                } else {
                    std.debug.print("[ATTN_OUTPUT] Attention outputs are DIFFERENT (correct!)\n", .{});
                }

                context_mod.ctx_begin(compute_ctx, dev.device, vkd) catch |err| return h.logAndMapSyncError("attn.out.ctx_begin", err);
            }
        }
    }
}

// ============================================================================
// Tests
// ============================================================================

const testing = std.testing;
const backend_mod = @import("../../backend.zig");
const ggml = @import("../../../../ggml.zig");
const instance = @import("../../device/instance.zig");
const device_init = @import("../../device/device_init.zig");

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

// Test calcRopeYarnCorrDims calculation (pure function, no GPU needed)
test "calcRopeYarnCorrDims basic" {
    // Standard YaRN parameters
    const result = calcRopeYarnCorrDims(128, 8192, 10000.0, 32.0, 1.0);

    // The correction dimensions should be within valid range [0, n_dims-1]
    try testing.expect(result[0] >= 0.0);
    try testing.expect(result[1] <= 127.0);
    try testing.expect(result[0] <= result[1]);
}

test "calcRopeYarnCorrDims edge cases" {
    // Small dimensions
    const small = calcRopeYarnCorrDims(32, 2048, 10000.0, 32.0, 1.0);
    try testing.expect(small[0] >= 0.0);
    try testing.expect(small[1] <= 31.0);

    // Large dimensions
    const large = calcRopeYarnCorrDims(256, 32768, 10000.0, 32.0, 1.0);
    try testing.expect(large[0] >= 0.0);
    try testing.expect(large[1] <= 255.0);
}

// Test softmax operation
test "dispatchSoftMax basic" {
    const allocator = testing.allocator;
    var ctx = TestContext.init(allocator) catch |err| {
        if (err == error.VulkanUnavailable or err == error.GgmlInitFailed) return;
        return err;
    };
    defer ctx.deinit();

    // Create input tensor [8] (single row)
    const input = ggml.ggml_new_tensor_1d(ctx.ggml_ctx, .F32, 8);

    // Allocate host memory
    const host_input = try allocator.alloc(f32, 8);
    defer allocator.free(host_input);

    // Initialize with simple values: [0, 1, 2, 3, 4, 5, 6, 7]
    for (0..8) |i| {
        host_input[i] = @floatFromInt(i);
    }
    input.data = @ptrCast(host_input.ptr);

    // Allocate and upload to GPU
    _ = try ctx.buf_ctx.allocateAndUpload(input);

    // Compute softmax
    const output = ggml.ggml_soft_max(ctx.ggml_ctx, input);
    _ = try ctx.buf_ctx.allocateForTensor(output);

    try ctx.executeGraph(output);

    const result = try ctx.readF32(output);
    defer allocator.free(result);

    // Verify softmax properties:
    // 1. All values should be positive
    // 2. Values should sum to 1.0
    // 3. Larger inputs should have larger outputs
    var sum: f32 = 0;
    for (result) |val| {
        if (val <= 0) {
            std.debug.print("Softmax produced non-positive value: {d:.6}\n", .{val});
            return error.TestFailed;
        }
        sum += val;
    }

    // Sum should be ~1.0
    if (@abs(sum - 1.0) > 0.01) {
        std.debug.print("Softmax sum {d:.6} != 1.0\n", .{sum});
        return error.TestFailed;
    }

    // Monotonicity: result[i] < result[i+1] for increasing inputs
    for (0..7) |i| {
        if (result[i] >= result[i + 1]) {
            std.debug.print("Softmax not monotonic at {}: {d:.6} >= {d:.6}\n", .{ i, result[i], result[i + 1] });
            return error.TestFailed;
        }
    }
}

// Test softmax with 2D tensor
test "dispatchSoftMax multi-row" {
    const allocator = testing.allocator;
    var ctx = TestContext.init(allocator) catch |err| {
        if (err == error.VulkanUnavailable or err == error.GgmlInitFailed) return;
        return err;
    };
    defer ctx.deinit();

    // Create input tensor [4, 3] (3 rows of 4 elements)
    const input = ggml.ggml_new_tensor_2d(ctx.ggml_ctx, .F32, 4, 3);

    // Allocate host memory
    const host_input = try allocator.alloc(f32, 12);
    defer allocator.free(host_input);

    // Row 0: [1, 2, 3, 4]
    host_input[0] = 1.0;
    host_input[1] = 2.0;
    host_input[2] = 3.0;
    host_input[3] = 4.0;
    // Row 1: [0, 0, 0, 0] - uniform
    host_input[4] = 0.0;
    host_input[5] = 0.0;
    host_input[6] = 0.0;
    host_input[7] = 0.0;
    // Row 2: [-1, -1, -1, 10] - one dominant
    host_input[8] = -1.0;
    host_input[9] = -1.0;
    host_input[10] = -1.0;
    host_input[11] = 10.0;
    input.data = @ptrCast(host_input.ptr);

    // Allocate and upload to GPU
    _ = try ctx.buf_ctx.allocateAndUpload(input);

    const output = ggml.ggml_soft_max(ctx.ggml_ctx, input);
    _ = try ctx.buf_ctx.allocateForTensor(output);

    try ctx.executeGraph(output);

    const result = try ctx.readF32(output);
    defer allocator.free(result);

    // Check each row sums to 1.0
    for (0..3) |row| {
        var row_sum: f32 = 0;
        for (0..4) |col| {
            row_sum += result[row * 4 + col];
        }
        if (@abs(row_sum - 1.0) > 0.01) {
            std.debug.print("Softmax row {} sum {d:.6} != 1.0\n", .{ row, row_sum });
            return error.TestFailed;
        }
    }

    // Row 1 (uniform input) should have uniform output (~0.25 each)
    for (0..4) |i| {
        if (@abs(result[4 + i] - 0.25) > 0.01) {
            std.debug.print("Uniform softmax at {} = {d:.6}, expected ~0.25\n", .{ i, result[4 + i] });
            return error.TestFailed;
        }
    }

    // Row 2: last element should dominate (close to 1.0)
    if (result[11] < 0.99) {
        std.debug.print("Dominant element softmax = {d:.6}, expected ~1.0\n", .{result[11]});
        return error.TestFailed;
    }
}

// Test diagonal mask infinity
test "dispatchDiagMaskInf basic" {
    const allocator = testing.allocator;
    var ctx = TestContext.init(allocator) catch |err| {
        if (err == error.VulkanUnavailable or err == error.GgmlInitFailed) return;
        return err;
    };
    defer ctx.deinit();

    // Create attention scores matrix [4, 4] (4x4 attention)
    const input = ggml.ggml_new_tensor_2d(ctx.ggml_ctx, .F32, 4, 4);

    // Allocate host memory
    const host_input = try allocator.alloc(f32, 16);
    defer allocator.free(host_input);

    // Initialize with all ones
    for (0..16) |i| {
        host_input[i] = 1.0;
    }
    input.data = @ptrCast(host_input.ptr);

    // Allocate and upload to GPU
    _ = try ctx.buf_ctx.allocateAndUpload(input);

    // Apply diagonal mask with n_past=0 (causal mask for position 0)
    const output = ggml.ggml_diag_mask_inf(ctx.ggml_ctx, input, 0);
    _ = try ctx.buf_ctx.allocateForTensor(output);

    try ctx.executeGraph(output);

    const result = try ctx.readF32(output);
    defer allocator.free(result);

    // With n_past=0, only position [0,0] should be finite, rest should be -inf
    // Row 0: [finite, -inf, -inf, -inf]
    // Row 1: [finite, finite, -inf, -inf]
    // etc.
    for (0..4) |row| {
        for (0..4) |col| {
            const idx = row * 4 + col;
            const is_causal = col <= row;
            if (is_causal) {
                if (!std.math.isFinite(result[idx])) {
                    std.debug.print("DiagMask: position [{},{}] should be finite but got {d}\n", .{ row, col, result[idx] });
                    return error.TestFailed;
                }
            } else {
                if (result[idx] != -std.math.inf(f32)) {
                    std.debug.print("DiagMask: position [{},{}] should be -inf but got {d}\n", .{ row, col, result[idx] });
                    return error.TestFailed;
                }
            }
        }
    }
}

// Test diagonal mask with non-zero n_past
test "dispatchDiagMaskInf with n_past" {
    const allocator = testing.allocator;
    var ctx = TestContext.init(allocator) catch |err| {
        if (err == error.VulkanUnavailable or err == error.GgmlInitFailed) return;
        return err;
    };
    defer ctx.deinit();

    // Create attention scores matrix [6, 2] (6 keys, 2 queries)
    const input = ggml.ggml_new_tensor_2d(ctx.ggml_ctx, .F32, 6, 2);

    // Allocate host memory for input
    const host_input = try allocator.alloc(f32, 12);
    defer allocator.free(host_input);
    for (0..12) |i| {
        host_input[i] = 1.0;
    }
    input.data = @ptrCast(host_input.ptr);

    // Upload to GPU
    _ = try ctx.buf_ctx.allocateAndUpload(input);

    // n_past=3 means positions 0-3 are in the past, current position starts at 4
    const output = ggml.ggml_diag_mask_inf(ctx.ggml_ctx, input, 3);
    _ = try ctx.buf_ctx.allocateForTensor(output);

    try ctx.executeGraph(output);

    const result = try ctx.readF32(output);
    defer allocator.free(result);

    // With n_past=3:
    // Row 0 (query pos 0 relative to current): can attend to positions 0..3 (n_past+0+1=4)
    // Row 1 (query pos 1 relative to current): can attend to positions 0..4 (n_past+1+1=5)
    for (0..2) |row| {
        const visible_count = 3 + @as(usize, @intCast(row)) + 1; // n_past + row + 1
        for (0..6) |col| {
            const idx = row * 6 + col;
            const should_be_visible = col < visible_count;
            if (should_be_visible) {
                if (!std.math.isFinite(result[idx])) {
                    std.debug.print("DiagMask n_past=3: position [{},{}] should be finite\n", .{ row, col });
                    return error.TestFailed;
                }
            } else {
                if (result[idx] != -std.math.inf(f32)) {
                    std.debug.print("DiagMask n_past=3: position [{},{}] should be -inf\n", .{ row, col });
                    return error.TestFailed;
                }
            }
        }
    }
}

// Test softmax with scale parameter
test "dispatchSoftMax with scale" {
    const allocator = testing.allocator;
    var ctx = TestContext.init(allocator) catch |err| {
        if (err == error.VulkanUnavailable or err == error.GgmlInitFailed) return;
        return err;
    };
    defer ctx.deinit();

    // Create input tensor
    const input = ggml.ggml_new_tensor_1d(ctx.ggml_ctx, .F32, 4);

    // Allocate host memory
    const host_input = try allocator.alloc(f32, 4);
    defer allocator.free(host_input);
    host_input[0] = 0.0;
    host_input[1] = 1.0;
    host_input[2] = 2.0;
    host_input[3] = 3.0;
    input.data = @ptrCast(host_input.ptr);

    // Upload to GPU
    _ = try ctx.buf_ctx.allocateAndUpload(input);

    // Use scaled softmax (scale=0.5 should make distribution more uniform)
    const output = ggml.ggml_soft_max_ext(ctx.ggml_ctx, input, null, 0.5, 0.0);
    _ = try ctx.buf_ctx.allocateForTensor(output);

    try ctx.executeGraph(output);

    const result = try ctx.readF32(output);
    defer allocator.free(result);

    // Verify sum is 1.0
    var sum: f32 = 0;
    for (result) |val| {
        sum += val;
    }
    if (@abs(sum - 1.0) > 0.01) {
        std.debug.print("Scaled softmax sum {d:.6} != 1.0\n", .{sum});
        return error.TestFailed;
    }

    // With scale=0.5, the distribution should be more uniform than scale=1.0
    // The ratio between max and min should be smaller
    var min_val: f32 = result[0];
    var max_val: f32 = result[0];
    for (result) |val| {
        min_val = @min(min_val, val);
        max_val = @max(max_val, val);
    }

    // The ratio should be reasonable (not too extreme)
    const ratio = max_val / min_val;
    if (ratio > 20.0) { // With scale=0.5, ratio should be much less than with scale=1.0
        std.debug.print("Scaled softmax ratio {d:.6} too high, expected more uniform\n", .{ratio});
        return error.TestFailed;
    }
}

test "alibiHeadLog2 and packFlashAttnMaskNHeadLog2 validate bounds and bit positions" {
    try testing.expectError(OpError.InvalidTensor, alibiHeadLog2(0));
    try testing.expectEqual(@as(u32, 1), try alibiHeadLog2(1));
    try testing.expectEqual(@as(u32, 4), try alibiHeadLog2(6));
    try testing.expectEqual(@as(u32, 32), try alibiHeadLog2(32));

    try testing.expectEqual(@as(u32, 8), try packFlashAttnMaskNHeadLog2(8, false, false));
    try testing.expectEqual(@as(u32, (1 << 16) | 8), try packFlashAttnMaskNHeadLog2(8, true, false));
    try testing.expectEqual(@as(u32, (1 << 24) | (1 << 16) | 0xFFFF), try packFlashAttnMaskNHeadLog2(0xFFFF, true, true));
    try testing.expectError(OpError.InvalidTensor, packFlashAttnMaskNHeadLog2(0x10000, false, false));
}

test "dispatchFlashAttn: f32 KV scalar and coopmat1 match CPU reference" {
    const allocator = testing.allocator;
    var ctx = TestContext.init(allocator) catch |err| {
        if (err == error.VulkanUnavailable or err == error.GgmlInitFailed) return;
        return err;
    };
    defer ctx.deinit();

    const dev = ctx.vk_backend.device orelse return error.SkipZigTest;
    const cases = [_]struct { n: usize, kv: usize, prec: i32 }{
        .{ .n = 1, .kv = 32, .prec = 10 }, // scalar f32acc
        .{ .n = 16, .kv = 64, .prec = 10 }, // coopmat1 f32acc (when supported)
        .{ .n = 16, .kv = 64, .prec = 0 }, // coopmat1 f16acc (when supported)
    };
    const hsk: usize = 64;
    const n_heads: usize = 2;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hsk)));

    for (cases) |tc| {
        const q = ggml.ggml_new_tensor_4d(ctx.ggml_ctx, .F32, @intCast(hsk), @intCast(tc.n), @intCast(n_heads), 1);
        const k = ggml.ggml_new_tensor_4d(ctx.ggml_ctx, .F32, @intCast(hsk), @intCast(tc.kv), @intCast(n_heads), 1);
        const v = ggml.ggml_new_tensor_4d(ctx.ggml_ctx, .F32, @intCast(hsk), @intCast(tc.kv), @intCast(n_heads), 1);
        const out = ggml.ggml_new_tensor_4d(ctx.ggml_ctx, .F32, @intCast(hsk), @intCast(n_heads), @intCast(tc.n), 1);
        out.op = .FLASH_ATTN;
        out.src[0] = q;
        out.src[1] = k;
        out.src[2] = v;
        out.op_params[0] = @bitCast(scale);
        out.op_params[1] = @bitCast(@as(f32, 0.0));
        out.op_params[2] = @bitCast(@as(f32, 0.0));
        out.op_params[3] = tc.prec;

        const q_host = try allocator.alloc(f32, hsk * tc.n * n_heads);
        defer allocator.free(q_host);
        const k_host = try allocator.alloc(f32, hsk * tc.kv * n_heads);
        defer allocator.free(k_host);
        const v_host = try allocator.alloc(f32, hsk * tc.kv * n_heads);
        defer allocator.free(v_host);

        for (q_host, 0..) |*x, idx| x.* = @as(f32, @floatFromInt(@as(i32, @intCast((idx * 13 + 3) % 41)) - 20)) * 0.05;
        for (k_host, 0..) |*x, idx| x.* = @as(f32, @floatFromInt(@as(i32, @intCast((idx * 7 + 11) % 37)) - 18)) * 0.05;
        for (v_host, 0..) |*x, idx| x.* = @as(f32, @floatFromInt(@as(i32, @intCast((idx * 19 + 1) % 29)) - 14)) * 0.05;

        q.data = @ptrCast(q_host.ptr);
        k.data = @ptrCast(k_host.ptr);
        v.data = @ptrCast(v_host.ptr);

        _ = try ctx.buf_ctx.allocateAndUpload(q);
        _ = try ctx.buf_ctx.allocateAndUpload(k);
        _ = try ctx.buf_ctx.allocateAndUpload(v);
        _ = try ctx.buf_ctx.allocateForTensor(out);

        const pip = dev.pipeline_registry.getOrCreateFlashAttnPipeline(.f32, @intCast(hsk), @intCast(hsk), @intCast(tc.n), @intCast(tc.kv), tc.prec == 10) orelse return error.MissingFlashAttnPipeline;
        try testing.expect(pip.compiled.load(.acquire));

        try ctx.executeGraph(out);

        const result = try ctx.readF32(out);
        defer allocator.free(result);

        const scores = try allocator.alloc(f32, tc.kv);
        defer allocator.free(scores);

        const tol: f32 = if (tc.prec == 0) 2e-2 else 2e-3;
        for (0..n_heads) |head| {
            for (0..tc.n) |qi| {
                var max_s: f32 = -std.math.inf(f32);
                for (0..tc.kv) |ki| {
                    var dot: f32 = 0;
                    for (0..hsk) |d| {
                        const qv = q_host[(head * tc.n + qi) * hsk + d];
                        const kv_val = k_host[(head * tc.kv + ki) * hsk + d];
                        dot += qv * kv_val;
                    }
                    scores[ki] = dot * scale;
                    max_s = @max(max_s, scores[ki]);
                }
                var sum_e: f32 = 0;
                for (scores) |*s| {
                    s.* = @exp(s.* - max_s);
                    sum_e += s.*;
                }
                for (0..hsk) |d| {
                    var acc: f32 = 0;
                    for (0..tc.kv) |ki| {
                        acc += (scores[ki] / sum_e) * v_host[(head * tc.kv + ki) * hsk + d];
                    }
                    const got = result[(qi * n_heads + head) * hsk + d];
                    try testing.expectApproxEqAbs(acc, got, tol);
                }
            }
        }
    }
}
