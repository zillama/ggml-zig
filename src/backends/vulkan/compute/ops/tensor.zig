// Tensor & Shape Operation Implementations
//
// repeat, repeat_back, acc, concat, cpy, pad, upscale, roll
//
// Refactor: moved tensor/shape dispatchers from `src/ggml/backends/vulkan/compute/op_impl.zig` -> `src/ggml/backends/vulkan/compute/ops/tensor.zig`
// Reason: group tensor-shape ops and shrink `op_impl.zig` for incremental extraction.
// Diff: no functional changes; code moved and now uses `ops/helpers.zig` utilities.

const std = @import("std");
const h = @import("helpers.zig");

const graph = h.graph;
const env = h.env;
const buffer = h.buffer;
const buffer_context = h.buffer_context;
const context_mod = h.context_mod;
const push_constants = h.push_constants;
const OpError = h.OpError;
const vk = h.vk;

const computeMisalignInfo = h.computeMisalignInfo;
const packUnaryMisalign = h.packUnaryMisalign;
const toVkType = h.toVkType;
const tensorNElements = h.tensorNElements;
const initUnaryPushConstants = h.initUnaryPushConstants;
const getTypeSize = h.getTypeSize;
const strideInElements = h.strideInElements;
const calcStandardElements = h.calcStandardElements;
const getPipelineForOp = h.getPipelineForOp;
const getPipelineForCopy = h.getPipelineForCopy;
const getPipelineForCopyContig = h.getPipelineForCopyContig;
const getPipelineForCopyTranspose = h.getPipelineForCopyTranspose;
const getPipelineForCopyTensors = h.getPipelineForCopyTensors;
const dispatchPipeline = h.dispatchPipeline;
const opDispatchUnaryPc = h.opDispatchUnaryPc;
const opDispatchF32 = h.opDispatchF32;

pub const RepeatScratchStats = struct {
    f16_fallback_calls: u64 = 0,
    src_scratch_bytes: u64 = 0,
    dst_scratch_bytes: u64 = 0,
};

var repeat_scratch_stats: RepeatScratchStats = .{};

pub fn resetRepeatScratchStats() void {
    repeat_scratch_stats = .{};
}

pub fn snapshotRepeatScratchStats() RepeatScratchStats {
    return repeat_scratch_stats;
}

fn recordRepeatScratchFallback(src_scratch_bytes: u64, dst_scratch_bytes: u64) void {
    repeat_scratch_stats.f16_fallback_calls += 1;
    repeat_scratch_stats.src_scratch_bytes += src_scratch_bytes;
    repeat_scratch_stats.dst_scratch_bytes += dst_scratch_bytes;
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

fn ensureRepeatSrcScratchBuffer(ctx: *graph.GraphComputeContext, size: u64) OpError!*buffer.VkBuffer {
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

fn ensureRepeatDstScratchBuffer(ctx: *graph.GraphComputeContext, size: u64) OpError!*buffer.VkBuffer {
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

/// Dispatch repeat operation
pub fn dispatchRepeat(
    ctx: *graph.GraphComputeContext,
    src0: ?*graph.GgmlTensor,
    dst: *graph.GgmlTensor,
) OpError!void {
    const s0 = src0 orelse return OpError.InvalidTensor;

    // ENTRY trace to see call order
    const entry_trace = struct {
        var n: u32 = 0;
    };
    if (ctx.trace.trace_order) {
        entry_trace.n += 1;
        if (entry_trace.n <= 4) {
            // Get command buffer handle to trace
            const compute_ctx = ctx.compute_ctx orelse null;
            const cmd_buf: u64 = if (compute_ctx) |cc| blk: {
                if (cc.s) |submission| {
                    break :blk @backingInt(submission.buffer);
                }
                break :blk 0;
            } else 0;
            std.debug.print("[ORDER] REPEAT entry #{} compute_ctx={x} cmd_buf={x}\n", .{ entry_trace.n, @intFromPtr(compute_ctx), cmd_buf });
        }
    }

    const src_type = toVkType(s0.type_);
    const dst_type = toVkType(dst.type_);

    const ne: u32 = @intCast(tensorNElements(dst));

    var pc = initUnaryPushConstants(s0, dst);
    pc.ne = ne;

    // CRITICAL FIX: Vendor uses CEIL_DIV logic to spread work across X/Y/Z (line 9122-9128)
    // NOT hardcoded { ne, 1, 1 }
    const elements: [3]u32 = calcStandardElements(ne);

    // Fast path: repeat_f32 pipeline.
    if (src_type == .f32 and dst_type == .f32) {
        const pip = getPipelineForOp(ctx, .repeat, src_type, dst_type) orelse {
            return OpError.NoPipeline;
        };

        // REPEAT uses generic_unary_head.glsl and relies on misalign_offsets to
        // compensate for view offsets that are not aligned to
        // minStorageBufferOffsetAlignment.
        // Ported behavior from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp:
        // `ggml_vk_op_f32` / `get_tensor_offset` + `generic_unary_head.glsl` packing.
        try opDispatchUnaryPc(ctx, pip, s0, dst, &pc, elements);

        const trace_repeat_once = struct {
            var count: u32 = 0;
        };
        if (ctx.trace.check_repeat and trace_repeat_once.count < 4) {
            trace_repeat_once.count += 1;

            const dev = ctx.device orelse return;
            const vkd = dev.vkd orelse return;
            const compute_ctx = ctx.compute_ctx orelse return;

            // Flush recorded work so far so readbacks observe post-dispatch data.
            context_mod.ctx_end(compute_ctx, vkd) catch |err| return h.logAndMapSyncError("repeat.check.ctx_end", err);
            context_mod.execute_staging_inputs(compute_ctx);
            context_mod.submit(compute_ctx, .null_handle, vkd, dev.compute_queue.queue) catch |err| return h.logAndMapSyncError("repeat.check.submit", err);
            context_mod.deviceWaitIdleSerializedWithMutex(&dev.queue_api_mutex, vkd, dev.device) catch |err| return h.logAndMapSyncError("repeat.check.deviceWaitIdle", err);
            context_mod.ctx_begin(compute_ctx, dev.device, vkd) catch |err| return h.logAndMapSyncError("repeat.check.ctx_begin", err);
            context_mod.sync_buffers(null, compute_ctx, false, vkd) catch |err| return h.logAndMapSyncError("repeat.check.sync_buffers", err);

            const buf_ctx = buffer_context.getGlobalContext() orelse return;
            const buf_a = buf_ctx.getTensorBuffer(s0) orelse return;
            const buf_d = buf_ctx.getTensorBuffer(dst) orelse return;

            const base_a: u64 = buf_ctx.getTensorOffset(s0) + @as(u64, @intCast(s0.view_offs));
            const base_d: u64 = buf_ctx.getTensorOffset(dst) + @as(u64, @intCast(dst.view_offs));

            const ne_d0: u64 = @intCast(dst.dims[0]);
            const ne_d1: u64 = @intCast(dst.dims[1]);
            const ne_d2: u64 = @intCast(dst.dims[2]);
            const ne_d3: u64 = @intCast(dst.dims[3]);
            const ne_a0: u64 = @intCast(s0.dims[0]);
            const ne_a1: u64 = @intCast(s0.dims[1]);
            const ne_a2: u64 = @intCast(s0.dims[2]);
            const ne_a3: u64 = @intCast(s0.dims[3]);

            const nb_a0: u64 = s0.strides[0];
            const nb_a1: u64 = s0.strides[1];
            const nb_a2: u64 = s0.strides[2];
            const nb_a3: u64 = s0.strides[3];
            const nb_d0: u64 = dst.strides[0];
            const nb_d1: u64 = dst.strides[1];
            const nb_d2: u64 = dst.strides[2];
            const nb_d3: u64 = dst.strides[3];

            const ne_total: u64 = tensorNElements(dst);
            const samples: [8]u64 = .{
                0,
                if (ne_total > 1) 1 else 0,
                if (ne_d0 > 1) 1 else 0,
                if (ne_d0 > 0 and ne_d1 > 1) ne_d0 else 0,
                if (ne_d0 > 0 and ne_d1 > 0 and ne_d2 > 1) ne_d0 * ne_d1 else 0,
                if (ne_d0 > 0 and ne_d1 > 0 and ne_d2 > 0 and ne_d3 > 1) ne_d0 * ne_d1 * ne_d2 else 0,
                if (ne_total > 0) ne_total - 1 else 0,
                if (ne_total > 7) (ne_total * 7) / 8 else 0,
            };

            var mismatches: u32 = 0;
            for (samples) |lin| {
                if (lin >= ne_total) continue;

                // Convert linear index to (i0,i1,i2,i3) assuming contiguous logical order.
                const di0: u64 = if (ne_d0 == 0) 0 else (lin % ne_d0);
                const q1: u64 = if (ne_d0 == 0) 0 else (lin / ne_d0);
                const di1: u64 = if (ne_d1 == 0) 0 else (q1 % ne_d1);
                const q2: u64 = if (ne_d1 == 0) 0 else (q1 / ne_d1);
                const di2: u64 = if (ne_d2 == 0) 0 else (q2 % ne_d2);
                const di3: u64 = if (ne_d2 == 0) 0 else (q2 / ne_d2);

                const ai0: u64 = if (ne_a0 == 0) 0 else (di0 % ne_a0);
                const ai1: u64 = if (ne_a1 == 0) 0 else (di1 % ne_a1);
                const ai2: u64 = if (ne_a2 == 0) 0 else (di2 % ne_a2);
                const ai3: u64 = if (ne_a3 == 0) 0 else (di3 % ne_a3);

                const off_a: u64 = base_a + ai0 * nb_a0 + ai1 * nb_a1 + ai2 * nb_a2 + ai3 * nb_a3;
                const off_d: u64 = base_d + di0 * nb_d0 + di1 * nb_d1 + di2 * nb_d2 + di3 * nb_d3;

                var va: f32 = 0;
                var vd: f32 = 0;
                buffer.bufferRead(buf_a, off_a, @ptrCast(&va), @sizeOf(f32)) catch |err| return h.logAndMapSyncError("repeat.check.read_src", err);
                buffer.bufferRead(buf_d, off_d, @ptrCast(&vd), @sizeOf(f32)) catch |err| return h.logAndMapSyncError("repeat.check.read_dst", err);

                const diff = @abs(va - vd);
                if (!(diff <= 1e-4 or (std.math.isNan(va) and std.math.isNan(vd)))) {
                    mismatches += 1;
                    if (mismatches <= 8) {
                        std.debug.print(
                            "[REPEAT check] lin={} d=({}, {}, {}, {}) a=({}, {}, {}, {}) va={d} vd={d} diff={d} base_a={} base_d={} (view_offs a={} d={})\n",
                            .{ lin, di0, di1, di2, di3, ai0, ai1, ai2, ai3, va, vd, diff, base_a, base_d, s0.view_offs, dst.view_offs },
                        );
                    }
                }
            }

            if (mismatches == 0) {
                std.debug.print(
                    "[REPEAT check] ok ne={} dims_a=({}, {}, {}, {}) dims_d=({}, {}, {}, {}) view_offs a={} d={}\n",
                    .{ ne_total, s0.dims[0], s0.dims[1], s0.dims[2], s0.dims[3], dst.dims[0], dst.dims[1], dst.dims[2], dst.dims[3], s0.view_offs, dst.view_offs },
                );
            } else {
                std.debug.print("[REPEAT check] mismatches={}\n", .{mismatches});
            }
        }
        return;
    }

    // Fallback: convert f16 -> f32, run repeat_f32, convert back.
    // Needed because the vendored shader pack only provides repeat_f32 / repeat_back_f32.
    if (src_type != .f16) return OpError.NoPipeline;

    // Debug trace for F16 repeat
    if (ctx.trace.trace_repeat_f16) {
        const trace_count = struct {
            var n: u32 = 0;
        };
        trace_count.n += 1;
        if (trace_count.n <= 3) {
            std.debug.print("[REPEAT_F16 #{}] src0 dims=[{},{},{},{}] strides=[{},{},{},{}] type={s}\n", .{
                trace_count.n,
                s0.dims[0],
                s0.dims[1],
                s0.dims[2],
                s0.dims[3],
                s0.strides[0],
                s0.strides[1],
                s0.strides[2],
                s0.strides[3],
                @tagName(s0.type_),
            });
            std.debug.print("[REPEAT_F16 #{}] dst dims=[{},{},{},{}] view_offs={}\n", .{
                trace_count.n,
                dst.dims[0],
                dst.dims[1],
                dst.dims[2],
                dst.dims[3],
                s0.view_offs,
            });
            // Check buffer via buffer_context
            if (buffer_context.getGlobalContext()) |buf_ctx2| {
                const mutable_s0: *graph.GgmlTensor = @constCast(s0);
                if (buf_ctx2.getTensorBuffer(mutable_s0)) |buf| {
                    const base_off = buf_ctx2.getTensorOffset(mutable_s0);
                    std.debug.print("[REPEAT_F16 #{}] src buf_ctx: buffer={x} base_off={} view_offs={} size={}\n", .{
                        trace_count.n,
                        @backingInt(buf.buffer),
                        base_off,
                        s0.view_offs,
                        buf.size,
                    });
                }
                // Also check the dst buffer
                if (buf_ctx2.getTensorBuffer(dst)) |dst_buf| {
                    std.debug.print("[REPEAT_F16 #{}] dst buf_ctx: buffer={x} size={}\n", .{
                        trace_count.n,
                        @backingInt(dst_buf.buffer),
                        dst_buf.size,
                    });
                }
            }
        }
    }

    const dst_ne: u64 = @intCast(tensorNElements(dst));

    const buf_ctx = buffer_context.getGlobalContext() orelse return OpError.NoPipeline;

    const makeContigStrides = struct {
        fn call(dims: [4]i64, elem_size: usize) [4]usize {
            var nb: [4]usize = .{ 0, 0, 0, 0 };
            nb[0] = elem_size;
            nb[1] = @as(usize, @intCast(dims[0])) * nb[0];
            nb[2] = @as(usize, @intCast(dims[1])) * nb[1];
            nb[3] = @as(usize, @intCast(dims[2])) * nb[2];
            return nb;
        }
    }.call;

    // DEBUG: Verify source KV cache data BEFORE copying
    if (ctx.trace.check_repeat_src) {
        const check_count = struct {
            var n: u32 = 0;
        };
        check_count.n += 1;
        if (check_count.n <= 120) {
            // Flush any pending GPU work first
            const dev_check = ctx.device orelse return OpError.NoDevice;
            const vkd_check = dev_check.vkd orelse return OpError.NoDevice;
            const compute_check = ctx.compute_ctx orelse return OpError.NoDevice;

            // Check if we have an active submission
            const has_submission = compute_check.s != null;
            const cmd_buf_before: u64 = if (compute_check.s) |s| @backingInt(s.buffer) else 0;
            const seqs_len = compute_check.submission_count;
            std.debug.print("[CHECK_REPEAT_SRC #{}] BEFORE flush: has_submission={} cmd_buf={x} seqs_len={}\n", .{
                check_count.n, has_submission, cmd_buf_before, seqs_len,
            });

            context_mod.ctx_end(compute_check, vkd_check) catch |e| {
                std.debug.print("[CHECK_REPEAT_SRC #{}] ctx_end error: {}\n", .{ check_count.n, e });
                return OpError.SyncFailed;
            };
            context_mod.execute_staging_inputs(compute_check);

            const seqs_after_end = compute_check.submission_count;
            std.debug.print("[CHECK_REPEAT_SRC #{}] AFTER ctx_end: seqs_len={}\n", .{
                check_count.n, seqs_after_end,
            });

            context_mod.submit(compute_check, .null_handle, vkd_check, dev_check.compute_queue.queue) catch |e| {
                std.debug.print("[CHECK_REPEAT_SRC #{}] submit error: {}\n", .{ check_count.n, e });
                return OpError.SyncFailed;
            };
            context_mod.deviceWaitIdleSerializedWithMutex(&dev_check.queue_api_mutex, vkd_check, dev_check.device) catch |err| return h.logAndMapSyncError("repeat.src_check.deviceWaitIdle", err);
            context_mod.ctx_begin(compute_check, dev_check.device, vkd_check) catch |err| return h.logAndMapSyncError("repeat.src_check.ctx_begin", err);
            context_mod.sync_buffers(null, compute_check, false, vkd_check) catch |err| return h.logAndMapSyncError("repeat.src_check.sync_buffers", err);

            // Trace tensor hierarchy
            const src_name = std.mem.sliceTo(s0.name[0..], 0);
            const dst_name = std.mem.sliceTo(dst.name[0..], 0);
            std.debug.print("[CHECK_REPEAT_SRC #{}] src='{s}' {s} dims=[{},{},{},{}] strides=[{},{},{},{}] view_offs={}\n", .{
                check_count.n, src_name,      @tagName(s0.type_),
                s0.dims[0],    s0.dims[1],    s0.dims[2],
                s0.dims[3],    s0.strides[0], s0.strides[1],
                s0.strides[2], s0.strides[3], s0.view_offs,
            });
            std.debug.print("[CHECK_REPEAT_SRC #{}] dst='{s}' {s} dims=[{},{},{},{}]\n", .{
                check_count.n, dst_name,    @tagName(dst.type_),
                dst.dims[0],   dst.dims[1], dst.dims[2],
                dst.dims[3],
            });

            // Trace src0 ancestry
            if (s0.src[0]) |parent| {
                const pname = std.mem.sliceTo(parent.name[0..], 0);
                std.debug.print("[CHECK_REPEAT_SRC #{}] src.parent='{s}' op={s} dims=[{},{},{},{}] strides=[{},{},{},{}] view_offs={}\n", .{
                    check_count.n,     pname,             @tagName(parent.op),
                    parent.dims[0],    parent.dims[1],    parent.dims[2],
                    parent.dims[3],    parent.strides[0], parent.strides[1],
                    parent.strides[2], parent.strides[3], parent.view_offs,
                });
                if (parent.src[0]) |gp| {
                    const gpname = std.mem.sliceTo(gp.name[0..], 0);
                    std.debug.print("[CHECK_REPEAT_SRC #{}] src.grandparent='{s}' op={s} dims=[{},{},{},{}] strides=[{},{},{},{}] view_offs={}\n", .{
                        check_count.n, gpname,        @tagName(gp.op),
                        gp.dims[0],    gp.dims[1],    gp.dims[2],
                        gp.dims[3],    gp.strides[0], gp.strides[1],
                        gp.strides[2], gp.strides[3], gp.view_offs,
                    });
                }
            }

            // Read source buffer data at positions 0 and 1
            const mutable_s0: *graph.GgmlTensor = @constCast(s0);
            if (buf_ctx.getTensorBuffer(mutable_s0)) |src_buf| {
                const base_off = buf_ctx.getTensorOffset(mutable_s0);
                const view_off: u64 = @intCast(s0.view_offs);
                const total_off = base_off + view_off;

                std.debug.print("[CHECK_REPEAT_SRC #{}] src buffer={x} base_off={} view_off={} total={} host_visible={}\n", .{
                    check_count.n, @backingInt(src_buf.buffer), base_off, view_off, total_off, src_buf.isHostVisible(),
                });

                // Read position 0 (4 F16 values = 8 bytes)
                var pos0_data: [4]f16 = undefined;
                buffer.bufferRead(src_buf, total_off, std.mem.asBytes(&pos0_data), 8) catch |err| {
                    std.debug.print("[CHECK_REPEAT_SRC #{}] failed to read pos0: {s}\n", .{ check_count.n, @errorName(err) });
                    return OpError.SyncFailed;
                };
                std.debug.print("[CHECK_REPEAT_SRC #{}] pos0 (off={}): [{d:.4}, {d:.4}, {d:.4}, {d:.4}]\n", .{
                    check_count.n, total_off, pos0_data[0], pos0_data[1], pos0_data[2], pos0_data[3],
                });

                // Position 1 depends on strides - for permuted tensor, use stride[1]
                const pos1_off_bytes: u64 = @intCast(s0.strides[1]);
                var pos1_data: [4]f16 = undefined;
                buffer.bufferRead(src_buf, total_off + pos1_off_bytes, std.mem.asBytes(&pos1_data), 8) catch |err| {
                    std.debug.print("[CHECK_REPEAT_SRC #{}] failed to read pos1: {s}\n", .{ check_count.n, @errorName(err) });
                    return OpError.SyncFailed;
                };
                std.debug.print("[CHECK_REPEAT_SRC #{}] pos1 (off={} = total+stride1={}): [{d:.4}, {d:.4}, {d:.4}, {d:.4}]\n", .{
                    check_count.n, total_off + pos1_off_bytes, pos1_off_bytes, pos1_data[0], pos1_data[1], pos1_data[2], pos1_data[3],
                });

                // Also read from the grandparent (underlying cache) at offset 512 directly
                if (s0.src[0]) |parent| {
                    if (parent.src[0]) |gp| {
                        const mutable_gp: *graph.GgmlTensor = @constCast(gp);
                        if (buf_ctx.getTensorBuffer(mutable_gp)) |gp_buf| {
                            const gp_base = buf_ctx.getTensorOffset(mutable_gp);
                            const gp_view: u64 = @intCast(gp.view_offs);
                            var gp_pos1: [4]f16 = undefined;
                            buffer.bufferRead(gp_buf, gp_base + gp_view + 512, std.mem.asBytes(&gp_pos1), 8) catch |err| return h.logAndMapSyncError("repeat.src_check.read_gp", err);
                            std.debug.print("[CHECK_REPEAT_SRC #{}] grandparent pos1 (off={}): [{d:.4}, {d:.4}, {d:.4}, {d:.4}] buf={x}\n", .{
                                check_count.n,              gp_base + gp_view + 512, gp_pos1[0], gp_pos1[1], gp_pos1[2], gp_pos1[3],
                                @backingInt(gp_buf.buffer),
                            });
                        }
                    }
                }
            }
        }
    }

    // 1) Convert src f16 -> tmp_src f32
    var tmp_src_t: graph.GgmlTensor = std.mem.zeroes(graph.GgmlTensor);
    tmp_src_t.type_ = .F32;
    tmp_src_t.dims = s0.dims;
    tmp_src_t.strides = makeContigStrides(s0.dims, 4);

    const dev = ctx.device orelse return OpError.NoDevice;
    const vkd = dev.vkd orelse return OpError.NoDevice;
    const compute_ctx = ctx.compute_ctx orelse return OpError.NoDevice;

    const tmp_src_bytes: u64 = @intCast(tmp_src_t.nbytes());

    // 2) repeat_f32: tmp_src -> tmp_dst
    var tmp_dst_t: graph.GgmlTensor = std.mem.zeroes(graph.GgmlTensor);
    tmp_dst_t.type_ = .F32;
    tmp_dst_t.dims = dst.dims;
    tmp_dst_t.strides = makeContigStrides(dst.dims, 4);

    const tmp_dst_bytes: u64 = @intCast(tmp_dst_t.nbytes());

    if (ctx.prealloc_x_need_sync or ctx.prealloc_y_need_sync) {
        context_mod.sync_buffers(null, compute_ctx, false, vkd) catch |err| return h.logAndMapSyncError("repeat.scratch_sync", err);
        ctx.prealloc_x_need_sync = false;
        ctx.prealloc_y_need_sync = false;
    }

    const tmp_src_buf = try ensureRepeatSrcScratchBuffer(ctx, tmp_src_bytes);
    const tmp_dst_buf = try ensureRepeatDstScratchBuffer(ctx, tmp_dst_bytes);

    recordRepeatScratchFallback(tmp_src_bytes, tmp_dst_bytes);

    // Debug trace the copy push constants
    if (ctx.trace.trace_repeat_cpy) {
        const trace_cpy = struct {
            var n: u32 = 0;
        };
        trace_cpy.n += 1;
        if (trace_cpy.n <= 2) {
            // Compute what push constants the copy will use
            const src_type_size: u32 = 2; // F16
            const dst_type_size: u32 = 4; // F32
            std.debug.print("[REPEAT_CPY #{}] f16->f32 copy:\n", .{trace_cpy.n});
            std.debug.print("  src dims=[{},{},{},{}] strides=[{},{},{},{}]\n", .{
                s0.dims[0],    s0.dims[1],    s0.dims[2],    s0.dims[3],
                s0.strides[0], s0.strides[1], s0.strides[2], s0.strides[3],
            });
            std.debug.print("  dst dims=[{},{},{},{}] strides=[{},{},{},{}]\n", .{
                tmp_src_t.dims[0],    tmp_src_t.dims[1],    tmp_src_t.dims[2],    tmp_src_t.dims[3],
                tmp_src_t.strides[0], tmp_src_t.strides[1], tmp_src_t.strides[2], tmp_src_t.strides[3],
            });
            // Element-based strides
            std.debug.print("  src nb_elem=[{},{},{},{}]\n", .{
                s0.strides[0] / src_type_size, s0.strides[1] / src_type_size,
                s0.strides[2] / src_type_size, s0.strides[3] / src_type_size,
            });
            std.debug.print("  dst nb_elem=[{},{},{},{}]\n", .{
                tmp_src_t.strides[0] / dst_type_size, tmp_src_t.strides[1] / dst_type_size,
                tmp_src_t.strides[2] / dst_type_size, tmp_src_t.strides[3] / dst_type_size,
            });
            // Show what the src0_idx function will compute
            // For idx=128 (second row of contiguous output), logical pos should be (0,1,0,0)
            // src offset should be 0*nb03 + 0*nb02 + 1*nb01 + 0*nb00 = nb01
            const ne00: u32 = @intCast(s0.dims[0]);
            const ne01: u32 = @intCast(s0.dims[1]);
            const ne02: u32 = @intCast(s0.dims[2]);
            const nb00: u32 = @intCast(s0.strides[0] / src_type_size);
            const nb01: u32 = @intCast(s0.strides[1] / src_type_size);
            const nb02: u32 = @intCast(s0.strides[2] / src_type_size);
            const nb03: u32 = @intCast(s0.strides[3] / src_type_size);
            std.debug.print("  PC: ne00={} ne01={} ne02={} nb00={} nb01={} nb02={} nb03={}\n", .{
                ne00, ne01, ne02, nb00, nb01, nb02, nb03,
            });
            // For linear idx=128 (dst row 1), compute what src offset should be
            const idx: u32 = 128;
            const d3 = idx / (ne02 * ne01 * ne00);
            const off3 = d3 * ne02 * ne01 * ne00;
            const d2 = (idx - off3) / (ne01 * ne00);
            const off2 = d2 * ne01 * ne00;
            const d1 = (idx - off3 - off2) / ne00;
            const d0 = idx - off3 - off2 - d1 * ne00;
            const src_off = d3 * nb03 + d2 * nb02 + d1 * nb01 + d0 * nb00;
            std.debug.print("  For idx={}: i=[{},{},{},{}] -> src_off={}\n", .{
                idx, d0, d1, d2, d3, src_off,
            });
        }
    }

    try dispatchCopyToScratchBuffer(ctx, s0, &tmp_src_t, tmp_src_buf, tmp_src_bytes);

    var pc_f32 = initUnaryPushConstants(&tmp_src_t, &tmp_dst_t);
    pc_f32.ne = @intCast(dst_ne);
    pc_f32.misalign_offsets = 0;

    ctx.clearPreallocYCache();
    const pip_repeat = getPipelineForOp(ctx, .repeat, .f32, .f32) orelse return OpError.NoPipeline;
    const repeat_desc_infos = [_]vk.DescriptorBufferInfo{
        descriptorInfoFromSubbuffer(tmp_src_buf, 0, tmp_src_bytes),
        descriptorInfoFromSubbuffer(tmp_dst_buf, 0, tmp_dst_bytes),
    };
    try dispatchPipeline(ctx, pip_repeat, &repeat_desc_infos, std.mem.asBytes(&pc_f32), .{ @intCast(dst_ne), 1, 1 });

    // 3) Convert tmp_dst f32 -> dst
    try dispatchCopyFromScratchBuffer(ctx, &tmp_dst_t, tmp_dst_buf, tmp_dst_bytes, dst);

    ctx.prealloc_x_need_sync = true;
    ctx.prealloc_y_need_sync = true;

    // Check F16 REPEAT output
    if (ctx.trace.check_repeat_f16_out) {
        // Debug-only: force completion so readbacks observe post-dispatch values.
        const trace_dev2 = ctx.device orelse return;
        const vkd2 = trace_dev2.vkd orelse return;
        const compute_ctx2 = ctx.compute_ctx orelse return;

        context_mod.ctx_end(compute_ctx2, vkd2) catch |err| return h.logAndMapSyncError("repeat.f16_check.ctx_end", err);
        context_mod.execute_staging_inputs(compute_ctx2);
        context_mod.submit(compute_ctx2, .null_handle, vkd2, trace_dev2.compute_queue.queue) catch |err| return h.logAndMapSyncError("repeat.f16_check.submit", err);
        context_mod.deviceWaitIdleSerializedWithMutex(&trace_dev2.queue_api_mutex, vkd2, trace_dev2.device) catch |err| return h.logAndMapSyncError("repeat.f16_check.deviceWaitIdle", err);
        context_mod.ctx_begin(compute_ctx2, trace_dev2.device, vkd2) catch |err| return h.logAndMapSyncError("repeat.f16_check.ctx_begin", err);
        context_mod.sync_buffers(null, compute_ctx2, false, vkd2) catch |err| return h.logAndMapSyncError("repeat.f16_check.sync_buffers", err);

        const check_f16_out = struct {
            var n: u32 = 0;
        };
        check_f16_out.n += 1;
        if (check_f16_out.n <= 3) {
            // Read destination (F16) at head 0 and head 6 (should be same due to GQA repeat)
            if (buf_ctx.getTensorBuffer(dst)) |dst_buf| {
                const base_d: u64 = buf_ctx.getTensorOffset(dst) + @as(u64, @intCast(dst.view_offs));
                const stride2: u64 = @intCast(dst.strides[2]);

                // Read first 4 F16 values of head 0
                var h0_vals: [4]u16 = .{ 0, 0, 0, 0 };
                buffer.bufferRead(dst_buf, base_d, @ptrCast(&h0_vals), 8) catch |err| return h.logAndMapSyncError("repeat.f16_check.read_h0", err);

                // Read first 4 F16 values of head 6 (should duplicate head 0)
                var h6_vals: [4]u16 = .{ 0, 0, 0, 0 };
                buffer.bufferRead(dst_buf, base_d + 6 * stride2, @ptrCast(&h6_vals), 8) catch |err| return h.logAndMapSyncError("repeat.f16_check.read_h6", err);

                // Read first 4 F16 values of head 1
                var h1_vals: [4]u16 = .{ 0, 0, 0, 0 };
                buffer.bufferRead(dst_buf, base_d + 1 * stride2, @ptrCast(&h1_vals), 8) catch |err| return h.logAndMapSyncError("repeat.f16_check.read_h1", err);

                const h0f: [4]f32 = .{
                    @as(f32, @floatCast(@as(f16, @bitCast(h0_vals[0])))),
                    @as(f32, @floatCast(@as(f16, @bitCast(h0_vals[1])))),
                    @as(f32, @floatCast(@as(f16, @bitCast(h0_vals[2])))),
                    @as(f32, @floatCast(@as(f16, @bitCast(h0_vals[3])))),
                };
                const h6f: [4]f32 = .{
                    @as(f32, @floatCast(@as(f16, @bitCast(h6_vals[0])))),
                    @as(f32, @floatCast(@as(f16, @bitCast(h6_vals[1])))),
                    @as(f32, @floatCast(@as(f16, @bitCast(h6_vals[2])))),
                    @as(f32, @floatCast(@as(f16, @bitCast(h6_vals[3])))),
                };
                const h1f: [4]f32 = .{
                    @as(f32, @floatCast(@as(f16, @bitCast(h1_vals[0])))),
                    @as(f32, @floatCast(@as(f16, @bitCast(h1_vals[1])))),
                    @as(f32, @floatCast(@as(f16, @bitCast(h1_vals[2])))),
                    @as(f32, @floatCast(@as(f16, @bitCast(h1_vals[3])))),
                };

                std.debug.print("[REPEAT_F16_OUT #{}] dst dims=[{},{},{},{}] stride2={}\n", .{
                    check_f16_out.n, dst.dims[0], dst.dims[1], dst.dims[2], dst.dims[3], stride2,
                });
                std.debug.print("[REPEAT_F16_OUT #{}] h0=[{d:.4},{d:.4},{d:.4},{d:.4}] h1=[{d:.4},{d:.4},{d:.4},{d:.4}] h6=[{d:.4},{d:.4},{d:.4},{d:.4}]\n", .{
                    check_f16_out.n, h0f[0], h0f[1], h0f[2], h0f[3], h1f[0], h1f[1], h1f[2], h1f[3], h6f[0], h6f[1], h6f[2], h6f[3],
                });
            }
        }
    }

    // Since we forced a full sync, clear dependency tracking so subsequent nodes
    // don't perform redundant overlap bookkeeping across this hard boundary.
    graph.clearTrackedHazardState(ctx);
}

/// Dispatch repeat_back operation
pub fn dispatchRepeatBack(
    ctx: *graph.GraphComputeContext,
    src0: ?*graph.GgmlTensor,
    dst: *graph.GgmlTensor,
) OpError!void {
    const s0 = src0 orelse return OpError.InvalidTensor;

    const ne: u32 = @intCast(tensorNElements(dst));

    var pc = initUnaryPushConstants(s0, dst);
    pc.ne = ne;

    // CRITICAL FIX: Vendor uses CEIL_DIV logic to spread work across X/Y/Z (line 9122-9128)
    // Same logic applies to REPEAT_BACK as REPEAT
    const elements: [3]u32 = calcStandardElements(ne);

    const pip = getPipelineForOp(ctx, .repeat_back, toVkType(s0.type_), toVkType(dst.type_)) orelse {
        return OpError.NoPipeline;
    };

    // REPEAT_BACK uses generic_unary_head.glsl and relies on misalign_offsets.
    try opDispatchUnaryPc(ctx, pip, s0, dst, &pc, elements);
}

fn checkedAccParamElements(raw: i32) OpError!u32 {
    if (raw < 0 or (raw & 3) != 0) return OpError.InvalidTensor;
    return @intCast(@divExact(raw, 4));
}

fn checkedConcatDim(raw: i32) OpError!u32 {
    if (raw < 0 or raw >= 4) return OpError.InvalidTensor;
    return @intCast(raw);
}

/// Dispatch acc operation
pub fn dispatchAcc(
    ctx: *graph.GraphComputeContext,
    src0: ?*graph.GgmlTensor,
    src1: ?*graph.GgmlTensor,
    dst: *graph.GgmlTensor,
) OpError!void {
    const s0 = src0 orelse return OpError.InvalidTensor;
    const s1 = src1 orelse return OpError.InvalidTensor;

    const src0_type_size = getTypeSize(toVkType(s0.type_));
    const src1_type_size = getTypeSize(toVkType(s1.type_));
    const dst_type_size = getTypeSize(toVkType(dst.type_));

    // Extract acc parameters from op_params
    const nb1: u32 = try checkedAccParamElements(dst.op_params[0]); // 4 bytes of float32
    const nb2: u32 = try checkedAccParamElements(dst.op_params[1]);
    // nb3 unused
    const offset: u32 = try checkedAccParamElements(dst.op_params[3]);

    var pc = push_constants.OpBinaryPushConstants{
        .ne = @intCast(tensorNElements(s0)),
        .ne00 = @intCast(s0.dims[0]),
        .ne01 = @intCast(s0.dims[1]),
        .ne02 = @intCast(s0.dims[2]),
        .ne03 = @intCast(s0.dims[3]),
        .nb00 = strideInElements(s0.strides[0], src0_type_size),
        .nb01 = nb1, // From op_params
        .nb02 = nb2, // From op_params
        .nb03 = strideInElements(s0.strides[3], src0_type_size),
        .ne10 = @intCast(s1.dims[0]),
        .ne11 = @intCast(s1.dims[1]),
        .ne12 = @intCast(s1.dims[2]),
        .ne13 = @intCast(s1.dims[3]),
        .nb10 = strideInElements(s1.strides[0], src1_type_size),
        .nb11 = strideInElements(s1.strides[1], src1_type_size),
        .nb12 = strideInElements(s1.strides[2], src1_type_size),
        .nb13 = strideInElements(s1.strides[3], src1_type_size),
        .ne20 = @intCast(dst.dims[0]),
        .ne21 = @intCast(dst.dims[1]),
        .ne22 = @intCast(dst.dims[2]),
        .ne23 = @intCast(dst.dims[3]),
        .nb20 = strideInElements(dst.strides[0], dst_type_size),
        .nb21 = nb1,
        .nb22 = nb2,
        .nb23 = strideInElements(dst.strides[3], dst_type_size),
        // .d_offset = 0,  // TODO: Field not in vendor struct
        .param1 = 0.0,
        .param2 = 0.0,
        .param3 = @intCast(offset),
    };

    const elements: [3]u32 = .{ @intCast(tensorNElements(s0)), 1, 1 };

    const pip = getPipelineForOp(ctx, .acc, toVkType(s0.type_), toVkType(dst.type_)) orelse {
        return OpError.NoPipeline;
    };

    const pc_bytes = std.mem.asBytes(&pc);
    try opDispatchF32(ctx, pip, s0, s1, dst, pc_bytes, elements);
}

/// Dispatch concat operation
pub fn dispatchConcat(
    ctx: *graph.GraphComputeContext,
    src0: ?*graph.GgmlTensor,
    src1: ?*graph.GgmlTensor,
    dst: *graph.GgmlTensor,
) OpError!void {
    const s0 = src0 orelse return OpError.InvalidTensor;
    const s1 = src1 orelse return OpError.InvalidTensor;

    const src0_type_size = getTypeSize(toVkType(s0.type_));
    const src1_type_size = getTypeSize(toVkType(s1.type_));
    const dst_type_size = getTypeSize(toVkType(dst.type_));

    // Concat dimension from op_params
    const dim: u32 = try checkedConcatDim(dst.op_params[0]);

    var pc = push_constants.OpBinaryPushConstants{
        .ne = @intCast(tensorNElements(dst)),
        .ne00 = @intCast(s0.dims[0]),
        .ne01 = @intCast(s0.dims[1]),
        .ne02 = @intCast(s0.dims[2]),
        .ne03 = @intCast(s0.dims[3]),
        .nb00 = strideInElements(s0.strides[0], src0_type_size),
        .nb01 = strideInElements(s0.strides[1], src0_type_size),
        .nb02 = strideInElements(s0.strides[2], src0_type_size),
        .nb03 = strideInElements(s0.strides[3], src0_type_size),
        .ne10 = @intCast(s1.dims[0]),
        .ne11 = @intCast(s1.dims[1]),
        .ne12 = @intCast(s1.dims[2]),
        .ne13 = @intCast(s1.dims[3]),
        .nb10 = strideInElements(s1.strides[0], src1_type_size),
        .nb11 = strideInElements(s1.strides[1], src1_type_size),
        .nb12 = strideInElements(s1.strides[2], src1_type_size),
        .nb13 = strideInElements(s1.strides[3], src1_type_size),
        .ne20 = @intCast(dst.dims[0]),
        .ne21 = @intCast(dst.dims[1]),
        .ne22 = @intCast(dst.dims[2]),
        .ne23 = @intCast(dst.dims[3]),
        .nb20 = strideInElements(dst.strides[0], dst_type_size),
        .nb21 = strideInElements(dst.strides[1], dst_type_size),
        .nb22 = strideInElements(dst.strides[2], dst_type_size),
        .nb23 = strideInElements(dst.strides[3], dst_type_size),
        // .d_offset = 0,  // TODO: Field not in vendor struct
        .param1 = 0.0,
        .param2 = 0.0,
        .param3 = @intCast(dim),
    };

    // CRITICAL FIX: CONCAT uses CEIL_DIV logic (vendor line 9100 - same case as REPEAT)
    const ne: u64 = tensorNElements(dst);
    const elements: [3]u32 = calcStandardElements(ne);

    const pip = getPipelineForOp(ctx, .concat, toVkType(s0.type_), toVkType(dst.type_)) orelse {
        return OpError.NoPipeline;
    };

    const pc_bytes = std.mem.asBytes(&pc);
    try opDispatchF32(ctx, pip, s0, s1, dst, pc_bytes, elements);
}

/// Dispatch upscale operation
pub fn dispatchUpscale(
    ctx: *graph.GraphComputeContext,
    src0: ?*graph.GgmlTensor,
    dst: *graph.GgmlTensor,
) OpError!void {
    _ = ctx;
    _ = src0;
    _ = dst;
    return OpError.NoPipeline;
}

/// Dispatch pad operation
pub fn dispatchPad(
    ctx: *graph.GraphComputeContext,
    src0: ?*graph.GgmlTensor,
    dst: *graph.GgmlTensor,
) OpError!void {
    _ = ctx;
    _ = src0;
    _ = dst;
    return OpError.NoPipeline;
}

/// Dispatch roll operation
pub fn dispatchRoll(
    ctx: *graph.GraphComputeContext,
    src0: ?*graph.GgmlTensor,
    dst: *graph.GgmlTensor,
) OpError!void {
    _ = ctx;
    _ = src0;
    _ = dst;
    return OpError.NoPipeline;
}

/// Dispatch cpy/cont/dup operations
pub fn dispatchCpy(
    ctx: *graph.GraphComputeContext,
    src0: ?*graph.GgmlTensor,
    dst: *graph.GgmlTensor,
) OpError!void {
    const s0 = src0 orelse return OpError.InvalidTensor;

    // Calculate number of elements, adjusting for quantized types
    var ne: u32 = @intCast(tensorNElements(s0));

    // For quantized-to-quantized copy, adjust element count
    if (toVkType(s0.type_).isQuantized() and toVkType(dst.type_).isQuantized()) {
        const blck_size = toVkType(s0.type_).blockSize();
        const type_size = getTypeSize(toVkType(s0.type_));
        ne /= blck_size;
        if ((type_size % 4) == 0) {
            ne *= type_size / 4;
        } else {
            ne *= type_size / 2;
        }
    }

    // Use unary push constants
    var pc = initUnaryPushConstants(s0, dst);
    pc.ne = ne;

    // Calculate dispatch elements (spread across x/y/z to avoid exceeding per-dimension limits)
    const elements: [3]u32 = calcStandardElements(ne);

    // Prefer flat 1D contig_cpy when both tensors are contiguous and non-quantized;
    // otherwise use the 32x32 tiled cpy_transpose shader when dim1 is innermost
    // in src and both tensors share the same 2- or 4-byte non-quantized type.
    const src_vk_type = toVkType(s0.type_);
    const dst_vk_type = toVkType(dst.type_);
    const type_size = getTypeSize(dst_vk_type);
    const is_contig = !src_vk_type.isQuantized() and !dst_vk_type.isQuantized() and
        @constCast(s0).is_contiguous() and @constCast(dst).is_contiguous();
    const is_transpose = !is_contig and
        !src_vk_type.isQuantized() and
        src_vk_type == dst_vk_type and
        (type_size == 4 or type_size == 2) and
        s0.strides[1] == type_size and
        std.mem.eql(i64, s0.dims[0..], dst.dims[0..]) and
        dst.dims[0] > 0 and dst.dims[1] > 0 and dst.dims[2] > 0 and dst.dims[3] > 0;

    if (is_contig) {
        if (getPipelineForCopyContig(ctx, src_vk_type, dst_vk_type)) |pip| {
            try opDispatchUnaryPc(ctx, pip, s0, dst, &pc, elements);
            return;
        }
    } else if (is_transpose) {
        if (getPipelineForCopyTranspose(ctx, type_size)) |pip| {
            const dev = ctx.device orelse return OpError.NoDevice;
            const limits = dev.properties.limits.max_compute_work_group_count;
            const wg_x_raw: u64 = std.math.divCeil(u64, @intCast(dst.dims[0]), 32) catch 1;
            const wg_x: u32 = @min(
                @as(u32, @intCast(@min(wg_x_raw, std.math.maxInt(u32)))),
                limits[0],
            );
            const wg_y_raw: u64 = std.math.divCeil(u64, @intCast(dst.dims[1]), 32) catch 1;
            const wg_y: u32 = @min(
                @as(u32, @intCast(@min(wg_y_raw, std.math.maxInt(u32)))),
                limits[1],
            );
            const wg_z_raw: u64 = @as(u64, @intCast(dst.dims[2])) * @as(u64, @intCast(dst.dims[3]));
            const wg_z: u32 = @min(
                @as(u32, @intCast(@min(wg_z_raw, std.math.maxInt(u32)))),
                limits[2],
            );
            try opDispatchUnaryPc(ctx, pip, s0, dst, &pc, .{ wg_x, wg_y, wg_z });
            return;
        }
    }

    const pip = getPipelineForCopy(ctx, src_vk_type, dst_vk_type) orelse {
        return OpError.NoPipeline;
    };

    // CPY shaders use the generic unary header and rely on `misalign_offsets` to
    // compensate for view offsets that are not aligned to
    // `minStorageBufferOffsetAlignment`.
    // Ported behavior from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp:
    // `ggml_vk_op_f32` / `get_tensor_offset` + `generic_unary_head.glsl` packing.
    try opDispatchUnaryPc(ctx, pip, s0, dst, &pc, elements);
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

test "tensor ops: validate required source tensors" {
    var ctx = graph.GraphComputeContext.init(std.testing.allocator);
    defer ctx.deinit();

    var src0 = makeTestTensor(.F32, .{ 8, 2, 1, 1 });
    var src1 = makeTestTensor(.F32, .{ 8, 2, 1, 1 });
    var dst = makeTestTensor(.F32, .{ 8, 2, 1, 1 });

    try std.testing.expectError(OpError.InvalidTensor, dispatchRepeat(&ctx, null, &dst));
    try std.testing.expectError(OpError.InvalidTensor, dispatchRepeatBack(&ctx, null, &dst));
    try std.testing.expectError(OpError.InvalidTensor, dispatchAcc(&ctx, null, &src1, &dst));
    try std.testing.expectError(OpError.InvalidTensor, dispatchAcc(&ctx, &src0, null, &dst));
    try std.testing.expectError(OpError.InvalidTensor, dispatchConcat(&ctx, null, &src1, &dst));
    try std.testing.expectError(OpError.InvalidTensor, dispatchConcat(&ctx, &src0, null, &dst));
    try std.testing.expectError(OpError.InvalidTensor, dispatchCpy(&ctx, null, &dst));
}

test "tensor ops: missing registry falls back to NoPipeline" {
    var ctx = graph.GraphComputeContext.init(std.testing.allocator);
    defer ctx.deinit();

    var src0 = makeTestTensor(.F32, .{ 8, 2, 1, 1 });
    var src1 = makeTestTensor(.F32, .{ 8, 2, 1, 1 });
    var dst = makeTestTensor(.F32, .{ 8, 2, 1, 1 });

    try std.testing.expectError(OpError.NoPipeline, dispatchRepeat(&ctx, &src0, &dst));
    try std.testing.expectError(OpError.NoPipeline, dispatchRepeatBack(&ctx, &src0, &dst));
    try std.testing.expectError(OpError.NoPipeline, dispatchAcc(&ctx, &src0, &src1, &dst));
    try std.testing.expectError(OpError.NoPipeline, dispatchConcat(&ctx, &src0, &src1, &dst));
    try std.testing.expectError(OpError.NoPipeline, dispatchCpy(&ctx, &src0, &dst));
    try std.testing.expectError(OpError.NoPipeline, dispatchUpscale(&ctx, &src0, &dst));
    try std.testing.expectError(OpError.NoPipeline, dispatchPad(&ctx, &src0, &dst));
    try std.testing.expectError(OpError.NoPipeline, dispatchRoll(&ctx, &src0, &dst));
}

test "repeat scratch stats capture f16 fallback usage" {
    resetRepeatScratchStats();

    recordRepeatScratchFallback(64, 128);

    const stats = snapshotRepeatScratchStats();
    try std.testing.expectEqual(@as(u64, 1), stats.f16_fallback_calls);
    try std.testing.expectEqual(@as(u64, 64), stats.src_scratch_bytes);
    try std.testing.expectEqual(@as(u64, 128), stats.dst_scratch_bytes);

    resetRepeatScratchStats();
    const cleared = snapshotRepeatScratchStats();
    try std.testing.expectEqual(@as(u64, 0), cleared.f16_fallback_calls);
    try std.testing.expectEqual(@as(u64, 0), cleared.src_scratch_bytes);
    try std.testing.expectEqual(@as(u64, 0), cleared.dst_scratch_bytes);
}

test "checkedAccParamElements and checkedConcatDim reject invalid op_params" {
    try std.testing.expectEqual(@as(u32, 0), try checkedAccParamElements(0));
    try std.testing.expectEqual(@as(u32, 3), try checkedAccParamElements(12));
    try std.testing.expectError(OpError.InvalidTensor, checkedAccParamElements(-4));
    try std.testing.expectError(OpError.InvalidTensor, checkedAccParamElements(6));

    try std.testing.expectEqual(@as(u32, 0), try checkedConcatDim(0));
    try std.testing.expectEqual(@as(u32, 3), try checkedConcatDim(3));
    try std.testing.expectError(OpError.InvalidTensor, checkedConcatDim(-1));
    try std.testing.expectError(OpError.InvalidTensor, checkedConcatDim(4));
}
