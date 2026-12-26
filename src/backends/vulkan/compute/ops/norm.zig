// Normalization Operation Implementations
//
// Layer norm, RMS norm, L2 norm, Group norm

const std = @import("std");
const h = @import("helpers.zig");

const env = h.env;
const vk = h.vk;
const graph = h.graph;
const buffer = h.buffer;
const buffer_context = h.buffer_context;
const context_mod = h.context_mod;
const pipeline = h.pipeline;
const push_constants = h.push_constants;
const OpError = h.OpError;

fn groupNormShapeIsValid(channels: i64, groups: u32) bool {
    if (channels <= 0 or groups == 0) return false;
    const groups_i64: i64 = @intCast(groups);
    return groups_i64 <= channels and @mod(channels, groups_i64) == 0;
}

// ============================================================================
// Normalization Operation Implementations
// ============================================================================

/// Dispatch RMS norm operation
pub fn dispatchRmsNorm(
    ctx: *graph.GraphComputeContext,
    src0: ?*graph.GgmlTensor,
    dst: *graph.GgmlTensor,
) OpError!void {
    const s0 = src0 orelse return OpError.InvalidTensor;

    // Trace RMS_NORM for Q/K norm cases
    const trace_rms = struct {
        var count: u32 = 0;
    };
    if (trace_rms.count < 10 and ctx.trace.trace_rms_norm) {
        trace_rms.count += 1;
        const name_ptr = &dst.name;
        const name_slice = std.mem.sliceTo(name_ptr, 0);
        std.debug.print("[RMS_NORM] #{d} dst='{s}' dims=[{d},{d},{d},{d}] strides=[{d},{d},{d},{d}]\n", .{
            trace_rms.count, name_slice,
            dst.dims[0],     dst.dims[1],
            dst.dims[2],     dst.dims[3],
            dst.strides[0],  dst.strides[1],
            dst.strides[2],  dst.strides[3],
        });
    }

    // Epsilon is stored in op_params as float
    const eps: f32 = @bitCast(dst.op_params[0]);

    // Shader uses generic_binary_head.glsl (vk_op_binary_push_constants).
    const src0_type_size = h.getTypeSize(h.toVkType(s0.type_));
    const dst_type_size = h.getTypeSize(h.toVkType(dst.type_));

    var pc = push_constants.OpBinaryPushConstants{
        .ne = @intCast(h.tensorNElements(s0)), // CRITICAL FIX: vendor uses src0, not dst!
        .ne00 = @intCast(s0.dims[0]),
        .ne01 = @intCast(s0.dims[1]),
        .ne02 = @intCast(s0.dims[2]),
        .ne03 = @intCast(s0.dims[3]),
        .nb00 = h.strideInElements(s0.strides[0], src0_type_size),
        .nb01 = h.strideInElements(s0.strides[1], src0_type_size),
        .nb02 = h.strideInElements(s0.strides[2], src0_type_size),
        .nb03 = h.strideInElements(s0.strides[3], src0_type_size),

        // No src1 tensor for plain RMS_NORM; keep modulo safe.
        .ne10 = 1,
        .ne11 = 1,
        .ne12 = 1,
        .ne13 = 1,
        .nb10 = 0,
        .nb11 = 0,
        .nb12 = 0,
        .nb13 = 0,

        .ne20 = @intCast(dst.dims[0]),
        .ne21 = @intCast(dst.dims[1]),
        .ne22 = @intCast(dst.dims[2]),
        .ne23 = @intCast(dst.dims[3]),
        .nb20 = h.strideInElements(dst.strides[0], dst_type_size),
        .nb21 = h.strideInElements(dst.strides[1], dst_type_size),
        .nb22 = h.strideInElements(dst.strides[2], dst_type_size),
        .nb23 = h.strideInElements(dst.strides[3], dst_type_size),

        .misalign_offsets = 0,
        .param1 = eps,
        .param2 = 0.0,
        .param3 = 0,
    };

    // RMS norm operates on rows
    const nr = h.tensorNRows(s0);
    const elements: [3]u32 = .{ @intCast(s0.dims[1]), @intCast(s0.dims[2]), @intCast(s0.dims[3]) };

    // DEBUG: Trace RMS_NORM dispatch dimensions and check INPUT columns
    if (ctx.vk_config.trace_rms_dispatch and s0.dims[1] == 5) {
        std.debug.print("[RMS_DISPATCH] s0.dims=[{},{},{},{}] elements=[{},{},{}] nr={}\n", .{
            s0.dims[0],  s0.dims[1],  s0.dims[2],  s0.dims[3],
            elements[0], elements[1], elements[2], nr,
        });
        std.debug.print("[RMS_DISPATCH] s0.op={}\n", .{s0.op});
        std.debug.print("[RMS_DISPATCH] s0.strides(BYTES)=[{},{},{},{}]\n", .{
            s0.strides[0], s0.strides[1], s0.strides[2], s0.strides[3],
        });
        std.debug.print("[RMS_DISPATCH] dst.strides(BYTES)=[{},{},{},{}]\n", .{
            dst.strides[0], dst.strides[1], dst.strides[2], dst.strides[3],
        });
        std.debug.print("[RMS_DISPATCH] push_constants: ne00={} ne01={} ne02={} ne03={}\n", .{
            pc.ne00, pc.ne01, pc.ne02, pc.ne03,
        });
        std.debug.print("[RMS_DISPATCH] push_constants: nb00={} nb01={} nb02={} nb03={}\n", .{
            pc.nb00, pc.nb01, pc.nb02, pc.nb03,
        });
        std.debug.print("[RMS_DISPATCH] push_constants: ne20={} ne21={} nb20={} nb21={}\n", .{
            pc.ne20, pc.ne21, pc.nb20, pc.nb21,
        });

        // Check if RMS_NORM input already has duplicate columns
        if (ctx.trace.check_rms_input) {
            const trace_dev = ctx.device orelse return OpError.NoDevice;
            const vkd = trace_dev.vkd orelse return OpError.NoDevice;
            const compute_ctx = ctx.compute_ctx orelse return;

            // Flush and sync before reading
            context_mod.ctx_end(compute_ctx, vkd) catch |err| return h.logAndMapSyncError("norm.in.ctx_end", err);
            context_mod.execute_staging_inputs(compute_ctx);
            context_mod.submit(compute_ctx, .null_handle, vkd, trace_dev.compute_queue.queue) catch |err| return h.logAndMapSyncError("norm.in.submit", err);
            context_mod.deviceWaitIdleSerializedWithMutex(&trace_dev.queue_api_mutex, vkd, trace_dev.device) catch |err| return h.logAndMapSyncError("norm.in.deviceWaitIdle", err);

            if (buffer_context.getGlobalContext()) |buf_ctx| {
                if (buf_ctx.getTensorBuffer(s0)) |in_buf| {
                    const in_offset = buf_ctx.getTensorOffset(s0);
                    var col1_data: [8]f32 = undefined;
                    var col3_data: [8]f32 = undefined;

                    const n_embd: u64 = @intCast(s0.dims[0]);
                    const col1_offset: u64 = in_offset + 1 * n_embd * 4;
                    const col3_offset: u64 = in_offset + 3 * n_embd * 4;

                    buffer.bufferRead(in_buf, col1_offset, std.mem.asBytes(&col1_data).ptr, 8 * 4) catch |err| {
                        std.log.err("[RMS_INPUT] Failed to read column 1: {s}", .{@errorName(err)});
                        context_mod.ctx_begin(compute_ctx, trace_dev.device, vkd) catch |begin_err| {
                            std.log.err("[RMS_INPUT] ctx_begin failed after read error: {s}", .{@errorName(begin_err)});
                        };
                        return OpError.SyncFailed;
                    };
                    buffer.bufferRead(in_buf, col3_offset, std.mem.asBytes(&col3_data).ptr, 8 * 4) catch |err| {
                        std.log.err("[RMS_INPUT] Failed to read column 3: {s}", .{@errorName(err)});
                        context_mod.ctx_begin(compute_ctx, trace_dev.device, vkd) catch |begin_err| {
                            std.log.err("[RMS_INPUT] ctx_begin failed after read error: {s}", .{@errorName(begin_err)});
                        };
                        return OpError.SyncFailed;
                    };

                    std.debug.print("[RMS_INPUT] Column 1 first 8: ", .{});
                    for (col1_data) |v| std.debug.print("{d:.4} ", .{v});
                    std.debug.print("\n", .{});

                    std.debug.print("[RMS_INPUT] Column 3 first 8: ", .{});
                    for (col3_data) |v| std.debug.print("{d:.4} ", .{v});
                    std.debug.print("\n", .{});

                    if (std.mem.eql(u8, std.mem.asBytes(&col1_data), std.mem.asBytes(&col3_data))) {
                        std.debug.print("[RMS_INPUT] *** INPUT Columns 1 and 3 are IDENTICAL! Bug before RMS_NORM ***\n", .{});
                    } else {
                        std.debug.print("[RMS_INPUT] INPUT Columns 1 and 3 are DIFFERENT - bug is IN RMS_NORM shader\n", .{});
                    }

                    // Restart context
                    context_mod.ctx_begin(compute_ctx, trace_dev.device, vkd) catch |err| return h.logAndMapSyncError("norm.trace.ctx_begin", err);
                }
            }
        }
    }

    const pip = h.getPipelineForRmsNorm(ctx, h.toVkType(s0.type_), h.toVkType(dst.type_), @intCast(s0.dims[0])) orelse {
        std.log.err("No compatible RMS pipeline loaded for n_cols={d}", .{s0.dims[0]});
        return OpError.NoPipeline;
    };
    if (ctx.vk_config.trace_rms_dispatch) {
        const dev_dbg = ctx.device;
        std.debug.print("vk rms norm dispatch: pipeline={s} src_type={s} dst_type={s} src_dims={any} src_strides={any} dst_dims={any} dst_strides={any} grid={any}\n", .{
            pip.name,
            @tagName(s0.type_),
            @tagName(dst.type_),
            s0.dims,
            s0.strides,
            dst.dims,
            dst.strides,
            elements,
        });
        if (dev_dbg) |d| {
            std.debug.print("vk rms norm device: vendor=0x{x} subgroup_arithmetic={} subgroup_full={}\n", .{
                d.vendor_id,
                d.subgroup_arithmetic,
                d.subgroup_require_full_support,
            });
        }
    }
    // Vendor binds 4 buffers for `rms_norm_f32` even when do_multiply=false.
    // The 4th binding is unused in the non-fused shader, but binding it avoids stale
    // descriptor state (and matches vendor's `parameter_count=4`).
    //
    // generic_binary_head.glsl declares a binding 1 even when do_multiply=false, so
    // bind src0 as a harmless placeholder for src1.
    {
        const dev = ctx.device orelse return OpError.NoDevice;
        const compute_ctx = ctx.compute_ctx orelse return OpError.NoDevice;

        const a_type_size: u32 = h.getTypeSize(h.toVkType(s0.type_));
        const d_type_size: u32 = h.getTypeSize(h.toVkType(dst.type_));

        const a = try h.computeMisalignInfo(s0, dev, a_type_size);
        const b = a;
        const d = try h.computeMisalignInfo(dst, dev, d_type_size);
        pc.misalign_offsets = try h.packBinaryMisalign(a.elem_offset, b.elem_offset, d.elem_offset);

        // Vendor binding order for rms_norm_*: { src0, src1, dst, a_buf }, where `a_buf`
        // is `src0` unless RMS partials are enabled.
        const desc_infos = [_]vk.DescriptorBufferInfo{ a.info, b.info, d.info, a.info };
        if (ctx.vk_config.trace_rms_dispatch) {
            if (buffer_context.getGlobalContext()) |buf_ctx| {
                const need = d.info.offset + @as(u64, dst.nbytes());
                if (buf_ctx.getTensorBuffer(dst)) |db| {
                    std.debug.print("vk rms norm bounds: dst_off={} dst_nbytes={} need={} buf_size={}\n", .{
                        d.info.offset, dst.nbytes(), need, db.size,
                    });
                } else {
                    std.debug.print("vk rms norm bounds: dst has NO buffer (need={})\n", .{need});
                }
                const src_need = a.info.offset + @as(u64, s0.nbytes());
                if (buf_ctx.getTensorBuffer(s0)) |sb| {
                    std.debug.print("vk rms norm bounds: src_off={} src_nbytes={} src_need={} src_buf_size={}\n", .{
                        a.info.offset, s0.nbytes(), src_need, sb.size,
                    });
                } else {
                    std.debug.print("vk rms norm bounds: src has NO buffer (src_need={})\n", .{src_need});
                }
            }
        }
        const desc_set = try h.allocDescriptorSet(dev, pip.name);

        pipeline.dispatch_pipeline(
            compute_ctx,
            pip,
            &desc_infos,
            std.mem.asBytes(&pc),
            elements,
            desc_set,
            dev.vkd orelse return OpError.NoDevice,
            dev.device,
        ) catch |err| {
            std.log.err("Vulkan RMS dispatch failed: pipeline={s} error={s} grid={any} descriptors={any}", .{
                pip.name,
                @errorName(err),
                elements,
                desc_infos,
            });
            return OpError.DispatchFailed;
        };
    }

    // DEBUG: Check if RMS_NORM output has duplicate columns
    if (ctx.trace.check_rmsnorm_columns) {
        if ((dst.dims[0] == 4096 and dst.dims[1] == 5 and dst.dims[2] == 1 and dst.dims[3] == 1)) {
            const trace_dev = ctx.device orelse return OpError.NoDevice;
            const vkd = trace_dev.vkd orelse return OpError.NoDevice;
            const compute_ctx = ctx.compute_ctx orelse return;

            // Submit and wait
            context_mod.ctx_end(compute_ctx, vkd) catch |err| return h.logAndMapSyncError("norm.out.ctx_end", err);
            context_mod.execute_staging_inputs(compute_ctx);
            context_mod.submit(compute_ctx, .null_handle, vkd, trace_dev.compute_queue.queue) catch |err| return h.logAndMapSyncError("norm.out.submit", err);
            context_mod.deviceWaitIdleSerializedWithMutex(&trace_dev.queue_api_mutex, vkd, trace_dev.device) catch |err| return h.logAndMapSyncError("norm.out.deviceWaitIdle", err);

            // Read back output columns 1 and 3
            if (buffer_context.getGlobalContext()) |buf_ctx| {
                if (buf_ctx.getTensorBuffer(dst)) |out_buf| {
                    const out_offset = buf_ctx.getTensorOffset(dst);
                    var col1_data: [8]f32 = undefined;
                    var col3_data: [8]f32 = undefined;

                    const n_embd: u64 = @intCast(dst.dims[0]);
                    const col1_offset: u64 = out_offset + 1 * n_embd * 4;
                    const col3_offset: u64 = out_offset + 3 * n_embd * 4;

                    buffer.bufferRead(out_buf, col1_offset, std.mem.asBytes(&col1_data).ptr, 8 * 4) catch |err| {
                        std.log.err("[RMS_OUT] Failed to read column 1: {s}", .{@errorName(err)});
                        context_mod.ctx_begin(compute_ctx, trace_dev.device, vkd) catch |begin_err| {
                            std.log.err("[RMS_OUT] ctx_begin failed after read error: {s}", .{@errorName(begin_err)});
                        };
                        return OpError.SyncFailed;
                    };
                    buffer.bufferRead(out_buf, col3_offset, std.mem.asBytes(&col3_data).ptr, 8 * 4) catch |err| {
                        std.log.err("[RMS_OUT] Failed to read column 3: {s}", .{@errorName(err)});
                        context_mod.ctx_begin(compute_ctx, trace_dev.device, vkd) catch |begin_err| {
                            std.log.err("[RMS_OUT] ctx_begin failed after read error: {s}", .{@errorName(begin_err)});
                        };
                        return OpError.SyncFailed;
                    };

                    std.debug.print("[RMS_OUT] dims=[{},{},{},{}] Column 1 first 8: ", .{
                        dst.dims[0], dst.dims[1], dst.dims[2], dst.dims[3],
                    });
                    for (col1_data) |v| std.debug.print("{d:.4} ", .{v});
                    std.debug.print("\n", .{});

                    std.debug.print("[RMS_OUT] Column 3 first 8: ", .{});
                    for (col3_data) |v| std.debug.print("{d:.4} ", .{v});
                    std.debug.print("\n", .{});

                    if (std.mem.eql(u8, std.mem.asBytes(&col1_data), std.mem.asBytes(&col3_data))) {
                        std.debug.print("[RMS_OUT] *** Columns 1 and 3 are IDENTICAL! Bug is in RMS_NORM ***\n", .{});
                    } else {
                        std.debug.print("[RMS_OUT] Columns 1 and 3 are DIFFERENT - bug is in MUL shader\n", .{});
                    }

                    // Restart context
                    context_mod.ctx_begin(compute_ctx, trace_dev.device, vkd) catch |err| return h.logAndMapSyncError("norm.trace.ctx_begin", err);
                }
            }
        }
    }

    // Debug-only invariant check: compare one RMS_NORM row against a CPU reference.
    // This is intentionally conservative: it flushes the current submission and reads buffers.
    const rmsnorm_check_once = struct {
        var count: u32 = 0;
    };
    if (rmsnorm_check_once.count < 1 and ctx.trace.check_rmsnorm) {
        rmsnorm_check_once.count += 1;

        const trace_dev = ctx.device orelse return;
        const vkd = trace_dev.vkd orelse return;
        const compute_ctx = ctx.compute_ctx orelse return;

        context_mod.ctx_end(compute_ctx, vkd) catch |err| return h.logAndMapSyncError("norm.check.ctx_end", err);
        context_mod.execute_staging_inputs(compute_ctx);
        context_mod.submit(compute_ctx, .null_handle, vkd, trace_dev.compute_queue.queue) catch |err| return h.logAndMapSyncError("norm.check.submit", err);
        context_mod.deviceWaitIdleSerializedWithMutex(&trace_dev.queue_api_mutex, vkd, trace_dev.device) catch |err| return h.logAndMapSyncError("norm.check.deviceWaitIdle", err);
        context_mod.ctx_begin(compute_ctx, trace_dev.device, vkd) catch |err| return h.logAndMapSyncError("norm.check.ctx_begin", err);
        context_mod.sync_buffers(null, compute_ctx, false, vkd) catch |err| return h.logAndMapSyncError("norm.check.sync_buffers", err);

        const src_type = h.toVkType(s0.type_);
        const dst_type = h.toVkType(dst.type_);
        if (!((src_type == .f32 or src_type == .f16) and (dst_type == .f32 or dst_type == .f16))) return;

        if (buffer_context.getGlobalContext()) |buf_ctx| {
            const buf_s = buf_ctx.getTensorBuffer(s0) orelse return;
            const buf_d = buf_ctx.getTensorBuffer(dst) orelse return;

            const base_s: u64 = h.getBufferInfo(s0, trace_dev).offset;
            const base_d: u64 = h.getBufferInfo(dst, trace_dev).offset;

            const K: usize = @intCast(s0.dims[0]);
            if (K == 0) return;

            var host_x = ctx.allocator.alloc(f32, K) catch |err| {
                std.log.debug("norm.check: alloc host_x skipped: {s}", .{@errorName(err)});
                return;
            };
            defer ctx.allocator.free(host_x);
            var host_y = ctx.allocator.alloc(f32, K) catch |err| {
                std.log.debug("norm.check: alloc host_y skipped: {s}", .{@errorName(err)});
                return;
            };
            defer ctx.allocator.free(host_y);
            var host_ref = ctx.allocator.alloc(f32, K) catch |err| {
                std.log.debug("norm.check: alloc host_ref skipped: {s}", .{@errorName(err)});
                return;
            };
            defer ctx.allocator.free(host_ref);

            const src_elem: u64 = if (src_type == .f16) 2 else 4;
            const dst_elem: u64 = if (dst_type == .f16) 2 else 4;

            // Read row 0 (i1=i2=i3=0). Fast path when contiguous.
            if (@as(u64, @intCast(s0.strides[0])) == src_elem) {
                if (src_type == .f32) {
                    buffer.bufferRead(buf_s, base_s, @ptrCast(host_x.ptr), @as(u64, @intCast(K * @sizeOf(f32)))) catch |err| return h.logAndMapSyncError("norm.check.read_src_f32", err);
                } else {
                    const tmp = ctx.allocator.alloc(u16, K) catch |err| {
                        std.log.debug("norm.check: alloc src tmp skipped: {s}", .{@errorName(err)});
                        return;
                    };
                    defer ctx.allocator.free(tmp);
                    buffer.bufferRead(buf_s, base_s, @ptrCast(tmp.ptr), @as(u64, @intCast(K * @sizeOf(u16)))) catch |err| return h.logAndMapSyncError("norm.check.read_src_f16", err);
                    for (tmp, 0..) |hv, i| host_x[i] = @as(f32, @floatCast(@as(f16, @bitCast(hv))));
                }
            } else {
                var i: usize = 0;
                while (i < K) : (i += 1) {
                    const off = base_s + @as(u64, @intCast(i)) * @as(u64, @intCast(s0.strides[0]));
                    if (src_type == .f32) {
                        buffer.bufferRead(buf_s, off, @ptrCast(&host_x[i]), @sizeOf(f32)) catch |err| return h.logAndMapSyncError("norm.check.read_src_strided_f32", err);
                    } else {
                        var hv: u16 = 0;
                        buffer.bufferRead(buf_s, off, @ptrCast(&hv), @sizeOf(u16)) catch |err| return h.logAndMapSyncError("norm.check.read_src_strided_f16", err);
                        host_x[i] = @as(f32, @floatCast(@as(f16, @bitCast(hv))));
                    }
                }
            }

            if (@as(u64, @intCast(dst.strides[0])) == dst_elem) {
                if (dst_type == .f32) {
                    buffer.bufferRead(buf_d, base_d, @ptrCast(host_y.ptr), @as(u64, @intCast(K * @sizeOf(f32)))) catch |err| return h.logAndMapSyncError("norm.check.read_dst_f32", err);
                } else {
                    const tmp = ctx.allocator.alloc(u16, K) catch |err| {
                        std.log.debug("norm.check: alloc dst tmp skipped: {s}", .{@errorName(err)});
                        return;
                    };
                    defer ctx.allocator.free(tmp);
                    buffer.bufferRead(buf_d, base_d, @ptrCast(tmp.ptr), @as(u64, @intCast(K * @sizeOf(u16)))) catch |err| return h.logAndMapSyncError("norm.check.read_dst_f16", err);
                    for (tmp, 0..) |hv, i| host_y[i] = @as(f32, @floatCast(@as(f16, @bitCast(hv))));
                }
            } else {
                var i: usize = 0;
                while (i < K) : (i += 1) {
                    const off = base_d + @as(u64, @intCast(i)) * @as(u64, @intCast(dst.strides[0]));
                    if (dst_type == .f32) {
                        buffer.bufferRead(buf_d, off, @ptrCast(&host_y[i]), @sizeOf(f32)) catch |err| return h.logAndMapSyncError("norm.check.read_dst_strided_f32", err);
                    } else {
                        var hv: u16 = 0;
                        buffer.bufferRead(buf_d, off, @ptrCast(&hv), @sizeOf(u16)) catch |err| return h.logAndMapSyncError("norm.check.read_dst_strided_f16", err);
                        host_y[i] = @as(f32, @floatCast(@as(f16, @bitCast(hv))));
                    }
                }
            }

            var mean_sq: f32 = 0;
            for (host_x) |v| mean_sq += v * v;
            mean_sq /= @as(f32, @floatFromInt(K));
            const denom: f32 = @sqrt(mean_sq + eps);
            for (host_x, 0..) |v, i| host_ref[i] = v / denom;

            var max_abs: f32 = 0;
            var max_i: usize = 0;
            for (host_ref, 0..) |rv, i| {
                const d_abs = @abs(rv - host_y[i]);
                if (d_abs > max_abs) {
                    max_abs = d_abs;
                    max_i = i;
                }
            }

            std.debug.print(
                "rmsnorm-check: K={} eps={d:.6} denom={d:.6} max_abs={d:.6} at={} y0=[{d:.6},{d:.6},{d:.6},{d:.6}] ref0=[{d:.6},{d:.6},{d:.6},{d:.6}]\n",
                .{ K, eps, denom, max_abs, max_i, host_y[0], host_y[1], host_y[2], host_y[3], host_ref[0], host_ref[1], host_ref[2], host_ref[3] },
            );
        }
    }
}

/// Dispatch norm (layer norm) operation
pub fn dispatchNorm(
    ctx: *graph.GraphComputeContext,
    src0: ?*graph.GgmlTensor,
    dst: *graph.GgmlTensor,
) OpError!void {
    const s0 = src0 orelse return OpError.InvalidTensor;

    const eps: f32 = @bitCast(dst.op_params[0]);

    var pc = push_constants.OpPushConstants{
        .KX = @intCast(s0.dims[0]),
        .KY = @intCast(h.tensorNRows(s0)),
        .param1 = eps,
        .param2 = 0.0,
    };

    const nr = h.tensorNRows(s0);
    const elements = h.calcRowElements(nr);

    const pip = h.getPipelineForNormOp(ctx, .norm, h.toVkType(s0.type_), h.toVkType(dst.type_)) orelse {
        return OpError.NoPipeline;
    };

    const pc_bytes = std.mem.asBytes(&pc);
    try h.opDispatchF32(ctx, pip, s0, null, dst, pc_bytes, elements);
}

/// Dispatch L2 norm operation
pub fn dispatchL2Norm(
    ctx: *graph.GraphComputeContext,
    src0: ?*graph.GgmlTensor,
    dst: *graph.GgmlTensor,
) OpError!void {
    const s0 = src0 orelse return OpError.InvalidTensor;

    const eps: f32 = @bitCast(dst.op_params[0]);

    var pc = push_constants.OpPushConstants{
        .KX = @intCast(s0.dims[0]),
        .KY = @intCast(h.tensorNRows(s0)),
        .param1 = eps,
        .param2 = 0.0,
    };

    const nr = h.tensorNRows(s0);
    const elements = h.calcRowElements(nr);

    const pip = h.getPipelineForNormOp(ctx, .l2_norm, h.toVkType(s0.type_), h.toVkType(dst.type_)) orelse {
        return OpError.NoPipeline;
    };

    const pc_bytes = std.mem.asBytes(&pc);
    try h.opDispatchF32(ctx, pip, s0, null, dst, pc_bytes, elements);
}

/// Dispatch group norm operation
pub fn dispatchGroupNorm(
    ctx: *graph.GraphComputeContext,
    src0: ?*graph.GgmlTensor,
    dst: *graph.GgmlTensor,
) OpError!void {
    const s0 = src0 orelse return OpError.InvalidTensor;

    if (dst.op_params[0] <= 0) return OpError.InvalidTensor;
    const num_groups: u32 = @intCast(dst.op_params[0]);
    const eps: f32 = @bitCast(dst.op_params[1]);
    if (!groupNormShapeIsValid(s0.dims[2], num_groups)) return OpError.InvalidTensor;

    const ne0: u64 = @intCast(s0.dims[0]);
    const ne1: u64 = @intCast(s0.dims[1]);
    const ne2: u64 = @intCast(s0.dims[2]);
    const ng: u64 = @intCast(num_groups);
    const ne2_per_group: u64 = ne2 / ng;
    const group_size: u32 = @intCast(ne0 * ne1 * ne2_per_group);
    var pc = push_constants.OpPushConstants{
        .KX = group_size,
        .KY = 0,
        .param1 = eps,
        .param2 = @floatFromInt(num_groups),
    };

    const elements: [3]u32 = .{ num_groups * @as(u32, @intCast(s0.dims[3])), 1, 1 };

    const pip = h.getPipelineForNormOp(ctx, .group_norm, h.toVkType(s0.type_), h.toVkType(dst.type_)) orelse {
        return OpError.NoPipeline;
    };

    const pc_bytes = std.mem.asBytes(&pc);
    try h.opDispatchF32(ctx, pip, s0, null, dst, pc_bytes, elements);
}

// ============================================================================
// Unit Tests
// ============================================================================

const testing = std.testing;
const ggml = @import("../../../../ggml.zig");
const backend_mod = @import("../../backend.zig");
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

test "dispatchRmsNorm: f32 single row" {
    const allocator = testing.allocator;
    var ctx = try TestContext.init(allocator);
    defer ctx.deinit();

    if (!backend_mod.deviceSupportsOp(0, .rms_norm)) return error.SkipZigTest;

    const a = ggml.ggml_new_tensor_1d(ctx.ggml_ctx, .F32, 8);
    const host_a = try allocator.alloc(f32, 8);
    defer allocator.free(host_a);

    host_a[0] = 1.0;
    host_a[1] = 2.0;
    host_a[2] = 3.0;
    host_a[3] = 4.0;
    host_a[4] = 5.0;
    host_a[5] = 6.0;
    host_a[6] = 7.0;
    host_a[7] = 8.0;
    a.data = @ptrCast(host_a.ptr);

    const eps: f32 = 1e-5;
    const out = ggml.ggml_rms_norm(ctx.ggml_ctx, a, eps);

    _ = try ctx.buf_ctx.allocateAndUpload(a);
    _ = try ctx.buf_ctx.allocateForTensor(out);

    try ctx.executeGraph(out);

    const result = try ctx.readF32(out);
    defer allocator.free(result);

    // CPU reference: rms_norm(x) = x / sqrt(mean(x²) + eps)
    var mean_sq: f32 = 0;
    for (host_a) |v| mean_sq += v * v;
    mean_sq /= 8.0;
    const denom = @sqrt(mean_sq + eps);

    for (host_a, 0..) |v, i| {
        const expected = v / denom;
        try testing.expectApproxEqAbs(expected, result[i], 0.001);
    }
}

test "dispatchRmsNorm: f32 multi-row" {
    const allocator = testing.allocator;
    var ctx = try TestContext.init(allocator);
    defer ctx.deinit();

    if (!backend_mod.deviceSupportsOp(0, .rms_norm)) return error.SkipZigTest;

    // [4 cols, 3 rows] - each row normalized independently
    const a = ggml.ggml_new_tensor_2d(ctx.ggml_ctx, .F32, 4, 3);
    const host_a = try allocator.alloc(f32, 12);
    defer allocator.free(host_a);

    // Row 0: [1,2,3,4]
    host_a[0] = 1.0;
    host_a[1] = 2.0;
    host_a[2] = 3.0;
    host_a[3] = 4.0;
    // Row 1: [5,6,7,8]
    host_a[4] = 5.0;
    host_a[5] = 6.0;
    host_a[6] = 7.0;
    host_a[7] = 8.0;
    // Row 2: [1,1,1,1]
    host_a[8] = 1.0;
    host_a[9] = 1.0;
    host_a[10] = 1.0;
    host_a[11] = 1.0;
    a.data = @ptrCast(host_a.ptr);

    const eps: f32 = 1e-5;
    const out = ggml.ggml_rms_norm(ctx.ggml_ctx, a, eps);

    _ = try ctx.buf_ctx.allocateAndUpload(a);
    _ = try ctx.buf_ctx.allocateForTensor(out);

    try ctx.executeGraph(out);

    const result = try ctx.readF32(out);
    defer allocator.free(result);

    // Each row normalized independently
    for (0..3) |row| {
        var mean_sq: f32 = 0;
        for (0..4) |col| {
            const v = host_a[row * 4 + col];
            mean_sq += v * v;
        }
        mean_sq /= 4.0;
        const denom = @sqrt(mean_sq + eps);
        for (0..4) |col| {
            const expected = host_a[row * 4 + col] / denom;
            try testing.expectApproxEqAbs(expected, result[row * 4 + col], 0.001);
        }
    }
}

test "dispatchRmsNorm: f32 larger tensor" {
    const allocator = testing.allocator;
    var ctx = try TestContext.init(allocator);
    defer ctx.deinit();

    if (!backend_mod.deviceSupportsOp(0, .rms_norm)) return error.SkipZigTest;

    // [128 cols, 4 rows] - typical embedding size
    const a = ggml.ggml_new_tensor_2d(ctx.ggml_ctx, .F32, 128, 4);
    const host_a = try allocator.alloc(f32, 512);
    defer allocator.free(host_a);

    for (0..512) |i| {
        host_a[i] = @as(f32, @floatFromInt(i % 128 + 1)) * 0.1;
    }
    a.data = @ptrCast(host_a.ptr);

    const eps: f32 = 1e-5;
    const out = ggml.ggml_rms_norm(ctx.ggml_ctx, a, eps);

    _ = try ctx.buf_ctx.allocateAndUpload(a);
    _ = try ctx.buf_ctx.allocateForTensor(out);

    try ctx.executeGraph(out);

    const result = try ctx.readF32(out);
    defer allocator.free(result);

    // Verify each row normalized independently
    for (0..4) |row| {
        var mean_sq: f32 = 0;
        for (0..128) |col| {
            const v = host_a[row * 128 + col];
            mean_sq += v * v;
        }
        mean_sq /= 128.0;
        const denom = @sqrt(mean_sq + eps);

        // Check first and last elements of each row
        const first_expected = host_a[row * 128] / denom;
        const last_expected = host_a[row * 128 + 127] / denom;
        try testing.expectApproxEqAbs(first_expected, result[row * 128], 0.01);
        try testing.expectApproxEqAbs(last_expected, result[row * 128 + 127], 0.01);
    }
}

test "dispatchNorm: f32 layer normalization" {
    const allocator = testing.allocator;
    var ctx = try TestContext.init(allocator);
    defer ctx.deinit();

    if (!backend_mod.deviceSupportsOp(0, .norm)) return error.SkipZigTest;

    const a = ggml.ggml_new_tensor_1d(ctx.ggml_ctx, .F32, 8);
    const host_a = try allocator.alloc(f32, 8);
    defer allocator.free(host_a);

    host_a[0] = 1.0;
    host_a[1] = 2.0;
    host_a[2] = 3.0;
    host_a[3] = 4.0;
    host_a[4] = 5.0;
    host_a[5] = 6.0;
    host_a[6] = 7.0;
    host_a[7] = 8.0;
    a.data = @ptrCast(host_a.ptr);

    const eps: f32 = 1e-5;
    const out = ggml.ggml_norm(ctx.ggml_ctx, a, eps);

    _ = try ctx.buf_ctx.allocateAndUpload(a);
    _ = try ctx.buf_ctx.allocateForTensor(out);

    try ctx.executeGraph(out);

    const result = try ctx.readF32(out);
    defer allocator.free(result);

    // Layer norm: (x - mean) / sqrt(var + eps)
    var mean: f32 = 0;
    for (host_a) |v| mean += v;
    mean /= 8.0;

    var variance: f32 = 0;
    for (host_a) |v| {
        const diff = v - mean;
        variance += diff * diff;
    }
    variance /= 8.0;
    const denom = @sqrt(variance + eps);

    for (host_a, 0..) |v, i| {
        const expected = (v - mean) / denom;
        try testing.expectApproxEqAbs(expected, result[i], 0.01);
    }
}

test "dispatchNorm: f32 multi-row layer norm" {
    const allocator = testing.allocator;
    var ctx = try TestContext.init(allocator);
    defer ctx.deinit();

    if (!backend_mod.deviceSupportsOp(0, .norm)) return error.SkipZigTest;

    // [4 cols, 2 rows]
    const a = ggml.ggml_new_tensor_2d(ctx.ggml_ctx, .F32, 4, 2);
    const host_a = try allocator.alloc(f32, 8);
    defer allocator.free(host_a);

    // Row 0: [1,2,3,4]
    host_a[0] = 1.0;
    host_a[1] = 2.0;
    host_a[2] = 3.0;
    host_a[3] = 4.0;
    // Row 1: [10,20,30,40]
    host_a[4] = 10.0;
    host_a[5] = 20.0;
    host_a[6] = 30.0;
    host_a[7] = 40.0;
    a.data = @ptrCast(host_a.ptr);

    const eps: f32 = 1e-5;
    const out = ggml.ggml_norm(ctx.ggml_ctx, a, eps);

    _ = try ctx.buf_ctx.allocateAndUpload(a);
    _ = try ctx.buf_ctx.allocateForTensor(out);

    try ctx.executeGraph(out);

    const result = try ctx.readF32(out);
    defer allocator.free(result);

    // Each row normalized independently
    for (0..2) |row| {
        var mean: f32 = 0;
        for (0..4) |col| mean += host_a[row * 4 + col];
        mean /= 4.0;

        var variance: f32 = 0;
        for (0..4) |col| {
            const diff = host_a[row * 4 + col] - mean;
            variance += diff * diff;
        }
        variance /= 4.0;
        const denom = @sqrt(variance + eps);

        for (0..4) |col| {
            const expected = (host_a[row * 4 + col] - mean) / denom;
            try testing.expectApproxEqAbs(expected, result[row * 4 + col], 0.01);
        }
    }
}

test "dispatchNorm: f16 returns NoPipeline" {
    const allocator = testing.allocator;
    var ctx = try TestContext.init(allocator);
    defer ctx.deinit();

    var compute_ctx = graph.GraphComputeContext.init(allocator);
    defer compute_ctx.deinit();
    compute_ctx.device = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;

    const input = ggml.ggml_new_tensor_1d(ctx.ggml_ctx, .F16, 8);
    const output = ggml.ggml_norm(ctx.ggml_ctx, input, 1e-5);

    try testing.expectError(OpError.NoPipeline, dispatchNorm(&compute_ctx, input, output));
}

test "dispatchRmsNorm: missing source returns InvalidTensor" {
    const allocator = testing.allocator;
    var ctx = try TestContext.init(allocator);
    defer ctx.deinit();

    var compute_ctx = graph.GraphComputeContext.init(allocator);
    defer compute_ctx.deinit();

    const output = ggml.ggml_new_tensor_1d(ctx.ggml_ctx, .F32, 8);
    output.op_params[0] = @bitCast(@as(f32, 1e-5));

    try testing.expectError(OpError.InvalidTensor, dispatchRmsNorm(&compute_ctx, null, output));
}

test "group norm rejects channel counts that produce a partial group" {
    try testing.expect(groupNormShapeIsValid(12, 3));
    try testing.expect(!groupNormShapeIsValid(5, 2));
    try testing.expect(!groupNormShapeIsValid(4, 5));
    try testing.expect(!groupNormShapeIsValid(0, 1));
    try testing.expect(!groupNormShapeIsValid(4, 0));
}

extern fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern fn unsetenv(name: [*:0]const u8) c_int;

test "rms_norm_mul_f32 fused matches reference with broadcast scale" {
    const allocator = testing.allocator;
    _ = setenv("GGML_VK_ENABLE_FUSION", "1", 1);
    defer _ = unsetenv("GGML_VK_ENABLE_FUSION");

    var ctx = try TestContext.init(allocator);
    defer ctx.deinit();

    const dev = ctx.vk_backend.device orelse return error.SkipZigTest;
    const pip = dev.pipeline_registry.pipelines.pipeline_rms_norm_mul orelse return error.MissingFusedPipeline;
    try testing.expect(pip.compiled.load(.acquire));
    try testing.expect(!dev.disable_fusion);

    // Exercise multi-block row width (> 512) with broadcast 1D scale.
    const ncols: usize = 768;
    const nrows: usize = 3;
    const n_elems = ncols * nrows;

    const x = ggml.ggml_new_tensor_2d(ctx.ggml_ctx, .F32, @intCast(ncols), @intCast(nrows));
    const scale = ggml.ggml_new_tensor_2d(ctx.ggml_ctx, .F32, @intCast(ncols), 1);

    const host_x = try allocator.alloc(f32, n_elems);
    defer allocator.free(host_x);
    const host_scale = try allocator.alloc(f32, ncols);
    defer allocator.free(host_scale);

    for (0..nrows) |r| {
        for (0..ncols) |c| {
            const idx = r * ncols + c;
            host_x[idx] = @as(f32, @floatFromInt(@as(i32, @intCast((idx * 17 + 5) % 97)) - 48)) * 0.1;
        }
    }
    for (0..ncols) |c| {
        host_scale[c] = 0.25 + @as(f32, @floatFromInt(c % 13)) * 0.1;
    }
    x.data = @ptrCast(host_x.ptr);
    scale.data = @ptrCast(host_scale.ptr);

    const eps: f32 = 1e-5;
    const rms = ggml.ggml_rms_norm(ctx.ggml_ctx, x, eps);
    const out = ggml.ggml_mul(ctx.ggml_ctx, rms, scale);

    _ = try ctx.buf_ctx.allocateAndUpload(x);
    _ = try ctx.buf_ctx.allocateAndUpload(scale);
    _ = try ctx.buf_ctx.allocateForTensor(rms);
    _ = try ctx.buf_ctx.allocateForTensor(out);

    try ctx.executeGraph(out);

    const result = try ctx.readF32(out);
    defer allocator.free(result);

    for (0..nrows) |r| {
        var sum_sq: f64 = 0;
        for (0..ncols) |c| {
            const v: f64 = host_x[r * ncols + c];
            sum_sq += v * v;
        }
        const inv_rms = 1.0 / @sqrt(sum_sq / @as(f64, @floatFromInt(ncols)) + eps);
        for (0..ncols) |c| {
            const idx = r * ncols + c;
            const expected: f32 = @floatCast(@as(f64, host_x[idx]) * inv_rms * @as(f64, host_scale[c]));
            try testing.expectApproxEqAbs(expected, result[idx], 1e-4);
        }
    }
}
