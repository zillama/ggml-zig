// Binary Operation Implementations
//
// Element-wise binary operations: add, sub, mul, div

const std = @import("std");
const h = @import("helpers.zig");

const graph = h.graph;
const env = h.env;
const buffer = h.buffer;
const buffer_context = h.buffer_context;
const context_mod = h.context_mod;
const OpError = h.OpError;

// ============================================================================
// Binary Operation Implementations
// ============================================================================

/// Dispatch add operation
pub fn dispatchAdd(
    ctx: *graph.GraphComputeContext,
    src0: ?*graph.GgmlTensor,
    src1: ?*graph.GgmlTensor,
    dst: *graph.GgmlTensor,
) OpError!void {
    const s0 = src0 orelse return OpError.InvalidTensor;
    const s1 = src1 orelse return OpError.InvalidTensor;

    // Initialize push constants
    var pc = h.initBinaryPushConstants(s0, s1, dst);
    pc.param3 = 0; // do_add_rms_partials = false

    // Calculate dispatch elements
    const ne = h.tensorNElements(s0);
    const elements = h.calcStandardElements(ne);

    // Get pipeline for add operation
    const pip = h.getPipelineForBinaryOp(ctx, .add, h.toVkType(s0.type_), h.toVkType(s1.type_), h.toVkType(dst.type_)) orelse {
        return OpError.NoPipeline;
    };

    try h.opDispatchBinaryPc(ctx, pip, s0, s1, dst, &pc, elements);

    // Debug-only invariant check: compare one ADD element against a CPU reference.
    const add_check_once = struct {
        var count: u32 = 0;
    };
    if (add_check_once.count < 10 and env.getString("GGML_CHECK_ADD") != null) {
        add_check_once.count += 1;

        const trace_dev = ctx.device orelse return;
        const vkd = trace_dev.vkd orelse return;
        const compute_ctx = ctx.compute_ctx orelse return;

        context_mod.ctx_end(compute_ctx, vkd) catch |err| return h.logAndMapSyncError("add.check.ctx_end", err);
        context_mod.execute_staging_inputs(compute_ctx);
        context_mod.submit(compute_ctx, .null_handle, vkd, trace_dev.compute_queue.queue) catch |err| return h.logAndMapSyncError("add.check.submit", err);
        context_mod.deviceWaitIdleSerialized(vkd, trace_dev.device) catch |err| return h.logAndMapSyncError("add.check.deviceWaitIdle", err);
        context_mod.ctx_begin(compute_ctx, trace_dev.device, vkd) catch |err| return h.logAndMapSyncError("add.check.ctx_begin", err);
        context_mod.sync_buffers(null, compute_ctx, false, vkd) catch |err| return h.logAndMapSyncError("add.check.sync_buffers", err);

        if (buffer_context.getGlobalContext()) |buf_ctx| {
            const buf_s0 = buf_ctx.getTensorBuffer(s0) orelse return;
            const buf_s1 = buf_ctx.getTensorBuffer(s1) orelse return;
            const buf_d = buf_ctx.getTensorBuffer(dst) orelse return;

            const base_s0: u64 = h.getBufferInfo(s0, trace_dev).offset;
            const base_s1: u64 = h.getBufferInfo(s1, trace_dev).offset;
            const base_d: u64 = h.getBufferInfo(dst, trace_dev).offset;

            // Read first 4 floats
            var host_x: [4]f32 = undefined;
            var host_y: [4]f32 = undefined;
            var host_d: [4]f32 = undefined;

            buffer.bufferRead(buf_s0, base_s0, @ptrCast(&host_x), 16) catch |err| return h.logAndMapSyncError("add.check.read_src0", err);
            buffer.bufferRead(buf_s1, base_s1, @ptrCast(&host_y), 16) catch |err| return h.logAndMapSyncError("add.check.read_src1", err);
            buffer.bufferRead(buf_d, base_d, @ptrCast(&host_d), 16) catch |err| return h.logAndMapSyncError("add.check.read_dst", err);

            // Simple element-wise add check for first 4 elements
            var max_diff: f32 = 0;
            for (0..4) |i| {
                const ref = host_x[i] + host_y[i];
                const diff = @abs(ref - host_d[i]);
                if (diff > max_diff) max_diff = diff;
            }

            std.debug.print(
                "add-check: max_diff={d:.6} x=[{d:.6},{d:.6}] y=[{d:.6},{d:.6}] out=[{d:.6},{d:.6}] ref=[{d:.6},{d:.6}]\n",
                .{ max_diff, host_x[0], host_x[1], host_y[0], host_y[1], host_d[0], host_d[1], host_x[0] + host_y[0], host_x[1] + host_y[1] },
            );
        }
    }
}

/// Dispatch sub operation
pub fn dispatchSub(
    ctx: *graph.GraphComputeContext,
    src0: ?*graph.GgmlTensor,
    src1: ?*graph.GgmlTensor,
    dst: *graph.GgmlTensor,
) OpError!void {
    const s0 = src0 orelse return OpError.InvalidTensor;
    const s1 = src1 orelse return OpError.InvalidTensor;

    var pc = h.initBinaryPushConstants(s0, s1, dst);

    const ne = h.tensorNElements(s0);
    const elements = h.calcStandardElements(ne);

    const pip = h.getPipelineForBinaryOp(ctx, .sub, h.toVkType(s0.type_), h.toVkType(s1.type_), h.toVkType(dst.type_)) orelse {
        return OpError.NoPipeline;
    };

    try h.opDispatchBinaryPc(ctx, pip, s0, s1, dst, &pc, elements);
}

/// Dispatch mul operation
pub fn dispatchMul(
    ctx: *graph.GraphComputeContext,
    src0: ?*graph.GgmlTensor,
    src1: ?*graph.GgmlTensor,
    dst: *graph.GgmlTensor,
) OpError!void {
    const s0 = src0 orelse return OpError.InvalidTensor;
    const s1 = src1 orelse return OpError.InvalidTensor;

    // Debug: trace ALL MUL operations
    const trace_mul_all = struct {
        var count: u32 = 0;
    };
    if (trace_mul_all.count < 100 and env.getString("GGML_TRACE_MUL_ALL") != null) {
        trace_mul_all.count += 1;
        const name_ptr = &dst.name;
        const name_slice = std.mem.sliceTo(name_ptr, 0);
        std.debug.print("[MUL] #{d} dst='{s}' types={s}/{s}->{s} s0.dims=[{d},{d},{d},{d}] s0.strides=[{d},{d},{d},{d}] s1.dims=[{d},{d},{d},{d}] s1.strides=[{d},{d},{d},{d}]\n", .{
            trace_mul_all.count, name_slice,
            @tagName(s0.type_),  @tagName(s1.type_),
            @tagName(dst.type_), s0.dims[0],
            s0.dims[1],          s0.dims[2],
            s0.dims[3],          s0.strides[0],
            s0.strides[1],       s0.strides[2],
            s0.strides[3],       s1.dims[0],
            s1.dims[1],          s1.dims[2],
            s1.dims[3],          s1.strides[0],
            s1.strides[1],       s1.strides[2],
            s1.strides[3],
        });
        // Extra detail for Q/K norm cases (broadcast on dim1)
        if (s0.dims[1] > 1 and s1.dims[1] == 1) {
            std.debug.print("  [MUL BCAST] s0.strides=[{d},{d},{d},{d}] s1.strides=[{d},{d},{d},{d}]\n", .{
                s0.strides[0], s0.strides[1], s0.strides[2], s0.strides[3],
                s1.strides[0], s1.strides[1], s1.strides[2], s1.strides[3],
            });
        }
    }

    // Debug: trace MUL for 3D tensors (Q/K norm uses 3D input x 1D weight)
    const trace_mul_3d = struct {
        var count: u32 = 0;
    };
    if (trace_mul_3d.count < 20 and env.getString("GGML_TRACE_MUL_3D") != null) {
        // Check if this is a 3D x 1D case (broadcast)
        const is_3d_1d = s0.dims[2] > 1 and s1.dims[1] == 1 and s1.dims[2] == 1;
        if (is_3d_1d) {
            trace_mul_3d.count += 1;
            const name_ptr = &dst.name;
            const name_slice = std.mem.sliceTo(name_ptr, 0);
            std.debug.print("[MUL_3D] #{d} dst='{s}'\n", .{ trace_mul_3d.count, name_slice });
            std.debug.print("  src0: dims=[{d},{d},{d},{d}] strides=[{d},{d},{d},{d}]\n", .{
                s0.dims[0],    s0.dims[1],    s0.dims[2],    s0.dims[3],
                s0.strides[0], s0.strides[1], s0.strides[2], s0.strides[3],
            });
            std.debug.print("  src1: dims=[{d},{d},{d},{d}] strides=[{d},{d},{d},{d}]\n", .{
                s1.dims[0],    s1.dims[1],    s1.dims[2],    s1.dims[3],
                s1.strides[0], s1.strides[1], s1.strides[2], s1.strides[3],
            });
            std.debug.print("  dst:  dims=[{d},{d},{d},{d}] strides=[{d},{d},{d},{d}]\n", .{
                dst.dims[0],    dst.dims[1],    dst.dims[2],    dst.dims[3],
                dst.strides[0], dst.strides[1], dst.strides[2], dst.strides[3],
            });
        }
    }

    // Debug: read back weight tensor BEFORE dispatch
    const trace_pre_mul = struct {
        var checked: bool = false;
    };
    if (!trace_pre_mul.checked and env.getString("GGML_TRACE_PRE_MUL") != null) {
        const name_ptr = &s1.name;
        const name_slice = std.mem.sliceTo(name_ptr, 0);
        if (std.mem.indexOf(u8, name_slice, "attn_norm.weight") != null) {
            trace_pre_mul.checked = true;
            // Read back src1 buffer data
            if (buffer_context.getGlobalContext()) |buf_ctx| {
                if (buf_ctx.getTensorBuffer(@constCast(s1))) |buf| {
                    const offset = buf_ctx.getTensorOffset(@constCast(s1));
                    var readback: [16]u8 align(4) = undefined;
                    buffer.bufferRead(buf, offset, &readback, 16) catch |err| {
                        std.debug.print("[PRE_MUL] Failed to read weight buffer: {s}\n", .{@errorName(err)});
                        return OpError.SyncFailed;
                    };
                    const floats: *const [4]f32 = @ptrCast(&readback);
                    std.debug.print("[PRE_MUL] '{s}' buffer contents BEFORE dispatch: [{d:.6}, {d:.6}, {d:.6}, {d:.6}]\n", .{
                        name_slice, floats[0], floats[1], floats[2], floats[3],
                    });
                }
            }
        }
    }

    var pc = h.initBinaryPushConstants(s0, s1, dst);

    // Trace push constants for broadcast MUL cases (Q/K norm)
    const trace_mul_pc = struct {
        var count: u32 = 0;
    };
    if (trace_mul_pc.count < 10 and s0.dims[1] > 1 and s1.dims[1] == 1 and env.getString("GGML_TRACE_MUL_PC") != null) {
        trace_mul_pc.count += 1;
        std.debug.print("[MUL_PC_BCAST] #{d} ne={d} src0=[{d},{d},{d},{d}] nb0=[{d},{d},{d},{d}]\n", .{
            trace_mul_pc.count, pc.ne, pc.ne00, pc.ne01, pc.ne02, pc.ne03, pc.nb00, pc.nb01, pc.nb02, pc.nb03,
        });
        std.debug.print("[MUL_PC_BCAST]      src1=[{d},{d},{d},{d}] nb1=[{d},{d},{d},{d}]\n", .{
            pc.ne10, pc.ne11, pc.ne12, pc.ne13, pc.nb10, pc.nb11, pc.nb12, pc.nb13,
        });
        std.debug.print("[MUL_PC_BCAST]      dst=[{d},{d},{d},{d}] nb2=[{d},{d},{d},{d}]\n", .{
            pc.ne20, pc.ne21, pc.ne22, pc.ne23, pc.nb20, pc.nb21, pc.nb22, pc.nb23,
        });
        // Also dump buffer info
        const dev = ctx.device orelse return OpError.NoDevice;
        const info0 = h.getBufferInfo(s0, dev);
        const info1 = h.getBufferInfo(s1, dev);
        const info_dst = h.getBufferInfo(dst, dev);
        std.debug.print("[MUL_BUF] src0: handle={x} offset={d} range={d}\n", .{
            @backingInt(info0.buffer), info0.offset, info0.range,
        });
        std.debug.print("[MUL_BUF] src1: handle={x} offset={d} range={d}\n", .{
            @backingInt(info1.buffer), info1.offset, info1.range,
        });
        std.debug.print("[MUL_BUF] dst:  handle={x} offset={d} range={d}\n", .{
            @backingInt(info_dst.buffer), info_dst.offset, info_dst.range,
        });
        // Also dump tensor pointers so we can verify they match allocations
        std.debug.print("[MUL_PTR] src0={x} src1={x} dst={x}\n", .{
            @intFromPtr(s0), @intFromPtr(s1), @intFromPtr(dst),
        });
    }

    const ne = h.tensorNElements(s0);
    const elements = h.calcStandardElements(ne);

    const pip = h.getPipelineForBinaryOp(ctx, .mul, h.toVkType(s0.type_), h.toVkType(s1.type_), h.toVkType(dst.type_)) orelse {
        return OpError.NoPipeline;
    };

    try h.opDispatchBinaryPc(ctx, pip, s0, s1, dst, &pc, elements);

    // DEBUG: Check output of MUL operations that match logits input dimensions
    if (env.getString("GGML_CHECK_MUL_OUTPUT") != null) {
        if ((dst.dims[0] == 4096 and dst.dims[1] == 5 and dst.dims[2] == 1 and dst.dims[3] == 1)) {
            // This MUL could be the one feeding into logits
            const trace_dev = ctx.device orelse return OpError.NoDevice;
            const vkd = trace_dev.vkd orelse return OpError.NoDevice;
            const compute_ctx = ctx.compute_ctx orelse return;

            // Submit and wait to ensure MUL completes
            context_mod.ctx_end(compute_ctx, vkd) catch |err| return h.logAndMapSyncError("mul.out.ctx_end", err);
            context_mod.execute_staging_inputs(compute_ctx);
            context_mod.submit(compute_ctx, .null_handle, vkd, trace_dev.compute_queue.queue) catch |err| return h.logAndMapSyncError("mul.out.submit", err);
            context_mod.deviceWaitIdleSerialized(vkd, trace_dev.device) catch |err| return h.logAndMapSyncError("mul.out.deviceWaitIdle", err);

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
                        std.debug.print("[MUL_OUT] Failed to read column 1: {s}\n", .{@errorName(err)});
                        context_mod.ctx_begin(compute_ctx, trace_dev.device, vkd) catch |begin_err| {
                            std.log.err("[MUL_OUT] ctx_begin failed after read error: {s}", .{@errorName(begin_err)});
                        };
                        return OpError.SyncFailed;
                    };
                    buffer.bufferRead(out_buf, col3_offset, std.mem.asBytes(&col3_data).ptr, 8 * 4) catch |err| {
                        std.debug.print("[MUL_OUT] Failed to read column 3: {s}\n", .{@errorName(err)});
                        context_mod.ctx_begin(compute_ctx, trace_dev.device, vkd) catch |begin_err| {
                            std.log.err("[MUL_OUT] ctx_begin failed after read error: {s}", .{@errorName(begin_err)});
                        };
                        return OpError.SyncFailed;
                    };

                    std.debug.print("[MUL_OUT] dims=[{},{},{},{}] Column 1 first 8: ", .{
                        dst.dims[0], dst.dims[1], dst.dims[2], dst.dims[3],
                    });
                    for (col1_data) |v| std.debug.print("{d:.4} ", .{v});
                    std.debug.print("\n", .{});

                    std.debug.print("[MUL_OUT] Column 3 first 8: ", .{});
                    for (col3_data) |v| std.debug.print("{d:.4} ", .{v});
                    std.debug.print("\n", .{});

                    if (std.mem.eql(u8, std.mem.asBytes(&col1_data), std.mem.asBytes(&col3_data))) {
                        std.debug.print("[MUL_OUT] *** Columns 1 and 3 are IDENTICAL! Bug is in MUL or earlier ***\n", .{});
                    } else {
                        std.debug.print("[MUL_OUT] Columns 1 and 3 are DIFFERENT\n", .{});
                    }

                    // Restart context
                    context_mod.ctx_begin(compute_ctx, trace_dev.device, vkd) catch |err| return h.logAndMapSyncError("mul.out.ctx_begin", err);
                }
            }
        }
    }

    // Debug-only invariant check: compare one MUL element against a CPU reference.
    const mul_check_once = struct {
        var count: u32 = 0;
    };
    if (mul_check_once.count < 10 and env.getString("GGML_CHECK_MUL") != null) {
        mul_check_once.count += 1;

        const trace_dev = ctx.device orelse return;
        const vkd = trace_dev.vkd orelse return;
        const compute_ctx = ctx.compute_ctx orelse return;

        context_mod.ctx_end(compute_ctx, vkd) catch |err| return h.logAndMapSyncError("mul.check.ctx_end", err);
        context_mod.execute_staging_inputs(compute_ctx);
        context_mod.submit(compute_ctx, .null_handle, vkd, trace_dev.compute_queue.queue) catch |err| return h.logAndMapSyncError("mul.check.submit", err);
        context_mod.deviceWaitIdleSerialized(vkd, trace_dev.device) catch |err| return h.logAndMapSyncError("mul.check.deviceWaitIdle", err);
        context_mod.ctx_begin(compute_ctx, trace_dev.device, vkd) catch |err| return h.logAndMapSyncError("mul.check.ctx_begin", err);
        context_mod.sync_buffers(null, compute_ctx, false, vkd) catch |err| return h.logAndMapSyncError("mul.check.sync_buffers", err);

        if (buffer_context.getGlobalContext()) |buf_ctx| {
            const buf_s0 = buf_ctx.getTensorBuffer(s0) orelse return;
            const buf_s1 = buf_ctx.getTensorBuffer(s1) orelse return;
            const buf_d = buf_ctx.getTensorBuffer(dst) orelse return;

            const base_s0: u64 = h.getBufferInfo(s0, trace_dev).offset;
            const base_s1: u64 = h.getBufferInfo(s1, trace_dev).offset;
            const base_d: u64 = h.getBufferInfo(dst, trace_dev).offset;

            // Read first 4 floats
            var host_x: [4]f32 = undefined;
            var host_y: [4]f32 = undefined;
            var host_d: [4]f32 = undefined;

            buffer.bufferRead(buf_s0, base_s0, @ptrCast(&host_x), 16) catch |err| return h.logAndMapSyncError("mul.check.read_src0", err);
            buffer.bufferRead(buf_s1, base_s1, @ptrCast(&host_y), 16) catch |err| return h.logAndMapSyncError("mul.check.read_src1", err);
            buffer.bufferRead(buf_d, base_d, @ptrCast(&host_d), 16) catch |err| return h.logAndMapSyncError("mul.check.read_dst", err);

            // Simple element-wise mul check for first 4 elements
            // Note: This assumes contiguous layout and no broadcasting for the first 4 elements,
            // which is usually true for FFN (Gate * Up).
            var max_diff: f32 = 0;
            for (0..4) |i| {
                const ref = host_x[i] * host_y[i];
                const diff = @abs(ref - host_d[i]);
                if (diff > max_diff) max_diff = diff;
            }

            std.debug.print(
                "mul-check: max_diff={d:.6} x=[{d:.6},{d:.6}] y=[{d:.6},{d:.6}] out=[{d:.6},{d:.6}] ref=[{d:.6},{d:.6}]\n",
                .{ max_diff, host_x[0], host_x[1], host_y[0], host_y[1], host_d[0], host_d[1], host_x[0] * host_y[0], host_x[1] * host_y[1] },
            );
        }
    }
}

/// Dispatch div operation
pub fn dispatchDiv(
    ctx: *graph.GraphComputeContext,
    src0: ?*graph.GgmlTensor,
    src1: ?*graph.GgmlTensor,
    dst: *graph.GgmlTensor,
) OpError!void {
    const s0 = src0 orelse return OpError.InvalidTensor;
    const s1 = src1 orelse return OpError.InvalidTensor;

    var pc = h.initBinaryPushConstants(s0, s1, dst);

    const ne = h.tensorNElements(s0);
    const elements = h.calcStandardElements(ne);

    const pip = h.getPipelineForBinaryOp(ctx, .div, h.toVkType(s0.type_), h.toVkType(s1.type_), h.toVkType(dst.type_)) orelse {
        return OpError.NoPipeline;
    };

    try h.opDispatchBinaryPc(ctx, pip, s0, s1, dst, &pc, elements);
}

// ============================================================================
// Unit Tests
// ============================================================================

const testing = std.testing;
const ggml = @import("../../../../ggml.zig");
const backend_mod = @import("../../backend.zig");
const instance = @import("../../device/instance.zig");
const device_init = @import("../../device/device_init.zig");

/// Test context for binary operation tests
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

    fn readF16AsF32(self: *TestContext, tensor: *ggml.ggml_tensor_struct) ![]f32 {
        const buf = self.buf_ctx.getTensorBuffer(tensor) orelse return error.BufferNotFound;
        const n = @as(usize, @intCast(tensor.dims[0] * tensor.dims[1] * tensor.dims[2] * tensor.dims[3]));
        const tmp = try self.allocator.alloc(f16, n);
        defer self.allocator.free(tmp);

        const result = try self.allocator.alloc(f32, n);
        errdefer self.allocator.free(result);

        const base: u64 = self.buf_ctx.getTensorOffset(tensor) + @as(u64, @intCast(tensor.view_offs));
        buffer.bufferRead(buf, base, @ptrCast(tmp.ptr), @intCast(n * @sizeOf(f16))) catch return error.ReadFailed;

        for (tmp, 0..) |v, i| {
            result[i] = @as(f32, v);
        }

        return result;
    }
};

test "dispatchAdd: basic f32 element-wise addition" {
    const allocator = testing.allocator;
    var ctx = try TestContext.init(allocator);
    defer ctx.deinit();

    if (!backend_mod.deviceSupportsOp(0, .add)) return error.SkipZigTest;

    // Create tensors
    const a = ggml.ggml_new_tensor_1d(ctx.ggml_ctx, .F32, 4);
    const b = ggml.ggml_new_tensor_1d(ctx.ggml_ctx, .F32, 4);

    const host_a = try allocator.alloc(f32, 4);
    defer allocator.free(host_a);
    const host_b = try allocator.alloc(f32, 4);
    defer allocator.free(host_b);

    host_a[0] = 1.0;
    host_a[1] = 2.0;
    host_a[2] = 3.0;
    host_a[3] = 4.0;
    host_b[0] = 10.0;
    host_b[1] = 20.0;
    host_b[2] = 30.0;
    host_b[3] = 40.0;

    a.data = @ptrCast(host_a.ptr);
    b.data = @ptrCast(host_b.ptr);

    const out = ggml.ggml_add(ctx.ggml_ctx, a, b);

    _ = try ctx.buf_ctx.allocateAndUpload(a);
    _ = try ctx.buf_ctx.allocateAndUpload(b);
    _ = try ctx.buf_ctx.allocateForTensor(out);

    try ctx.executeGraph(out);

    const result = try ctx.readF32(out);
    defer allocator.free(result);

    try testing.expectApproxEqAbs(@as(f32, 11.0), result[0], 0.001);
    try testing.expectApproxEqAbs(@as(f32, 22.0), result[1], 0.001);
    try testing.expectApproxEqAbs(@as(f32, 33.0), result[2], 0.001);
    try testing.expectApproxEqAbs(@as(f32, 44.0), result[3], 0.001);
}

test "dispatchAdd: f32 broadcast (matrix + vector)" {
    const allocator = testing.allocator;
    var ctx = try TestContext.init(allocator);
    defer ctx.deinit();

    if (!backend_mod.deviceSupportsOp(0, .add)) return error.SkipZigTest;

    // a = [4 cols, 3 rows], b = [4] (broadcast along rows)
    const a = ggml.ggml_new_tensor_2d(ctx.ggml_ctx, .F32, 4, 3);
    const b = ggml.ggml_new_tensor_1d(ctx.ggml_ctx, .F32, 4);

    const host_a = try allocator.alloc(f32, 12);
    defer allocator.free(host_a);
    const host_b = try allocator.alloc(f32, 4);
    defer allocator.free(host_b);

    for (0..3) |row| {
        for (0..4) |col| {
            host_a[row * 4 + col] = @as(f32, @floatFromInt(row * 10 + col));
        }
    }
    host_b[0] = 100.0;
    host_b[1] = 200.0;
    host_b[2] = 300.0;
    host_b[3] = 400.0;

    a.data = @ptrCast(host_a.ptr);
    b.data = @ptrCast(host_b.ptr);

    const out = ggml.ggml_add(ctx.ggml_ctx, a, b);

    _ = try ctx.buf_ctx.allocateAndUpload(a);
    _ = try ctx.buf_ctx.allocateAndUpload(b);
    _ = try ctx.buf_ctx.allocateForTensor(out);

    try ctx.executeGraph(out);

    const result = try ctx.readF32(out);
    defer allocator.free(result);

    for (0..3) |row| {
        for (0..4) |col| {
            const expected = @as(f32, @floatFromInt(row * 10 + col)) + host_b[col];
            try testing.expectApproxEqAbs(expected, result[row * 4 + col], 0.001);
        }
    }
}

test "dispatchAdd: large tensor (4096 elements)" {
    const allocator = testing.allocator;
    var ctx = try TestContext.init(allocator);
    defer ctx.deinit();

    if (!backend_mod.deviceSupportsOp(0, .add)) return error.SkipZigTest;

    const size: usize = 4096;
    const a = ggml.ggml_new_tensor_1d(ctx.ggml_ctx, .F32, @intCast(size));
    const b = ggml.ggml_new_tensor_1d(ctx.ggml_ctx, .F32, @intCast(size));

    const host_a = try allocator.alloc(f32, size);
    defer allocator.free(host_a);
    const host_b = try allocator.alloc(f32, size);
    defer allocator.free(host_b);

    for (0..size) |i| {
        host_a[i] = @as(f32, @floatFromInt(i));
        host_b[i] = @as(f32, @floatFromInt(i * 2));
    }

    a.data = @ptrCast(host_a.ptr);
    b.data = @ptrCast(host_b.ptr);

    const out = ggml.ggml_add(ctx.ggml_ctx, a, b);

    _ = try ctx.buf_ctx.allocateAndUpload(a);
    _ = try ctx.buf_ctx.allocateAndUpload(b);
    _ = try ctx.buf_ctx.allocateForTensor(out);

    try ctx.executeGraph(out);

    const result = try ctx.readF32(out);
    defer allocator.free(result);

    for (0..size) |i| {
        try testing.expectApproxEqAbs(host_a[i] + host_b[i], result[i], 0.001);
    }
}

test "dispatchAdd: basic f16 element-wise addition" {
    const allocator = testing.allocator;
    var ctx = try TestContext.init(allocator);
    defer ctx.deinit();

    if (!backend_mod.deviceSupportsOp(0, .add)) return error.SkipZigTest;

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
    if (!dev.fp16) return error.SkipZigTest;
    try testing.expect(dev.pipeline_registry.getPipelineForBinaryOp(.add, .f16, .f16, .f16) != null);

    const a = ggml.ggml_new_tensor_1d(ctx.ggml_ctx, .F16, 4);
    const b = ggml.ggml_new_tensor_1d(ctx.ggml_ctx, .F16, 4);

    const host_a = try allocator.alloc(f16, 4);
    defer allocator.free(host_a);
    const host_b = try allocator.alloc(f16, 4);
    defer allocator.free(host_b);

    host_a[0] = 1.0;
    host_a[1] = 2.0;
    host_a[2] = 3.0;
    host_a[3] = 4.0;
    host_b[0] = 10.0;
    host_b[1] = 20.0;
    host_b[2] = 30.0;
    host_b[3] = 40.0;

    a.data = @ptrCast(host_a.ptr);
    b.data = @ptrCast(host_b.ptr);

    const out = ggml.ggml_add(ctx.ggml_ctx, a, b);

    _ = try ctx.buf_ctx.allocateAndUpload(a);
    _ = try ctx.buf_ctx.allocateAndUpload(b);
    _ = try ctx.buf_ctx.allocateForTensor(out);

    try ctx.executeGraph(out);

    const result = try ctx.readF16AsF32(out);
    defer allocator.free(result);

    try testing.expectApproxEqAbs(@as(f32, 11.0), result[0], 0.02);
    try testing.expectApproxEqAbs(@as(f32, 22.0), result[1], 0.02);
    try testing.expectApproxEqAbs(@as(f32, 33.0), result[2], 0.02);
    try testing.expectApproxEqAbs(@as(f32, 44.0), result[3], 0.02);
}

test "dispatchAdd: mixed f16/f32 follows src0 output type" {
    const allocator = testing.allocator;
    var ctx = try TestContext.init(allocator);
    defer ctx.deinit();

    if (!backend_mod.deviceSupportsOp(0, .add)) return error.SkipZigTest;

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
    if (!dev.fp16) return error.SkipZigTest;
    try testing.expect(dev.pipeline_registry.getPipelineForBinaryOp(.add, .f16, .f32, .f16) != null);
    try testing.expect(dev.pipeline_registry.getPipelineForBinaryOp(.add, .f32, .f16, .f32) != null);

    const a = ggml.ggml_new_tensor_1d(ctx.ggml_ctx, .F16, 4);
    const b = ggml.ggml_new_tensor_1d(ctx.ggml_ctx, .F32, 4);

    const host_a = try allocator.alloc(f16, 4);
    defer allocator.free(host_a);
    const host_b = try allocator.alloc(f32, 4);
    defer allocator.free(host_b);

    host_a[0] = 1.0;
    host_a[1] = 2.0;
    host_a[2] = 3.0;
    host_a[3] = 4.0;
    host_b[0] = 0.5;
    host_b[1] = 1.5;
    host_b[2] = -2.0;
    host_b[3] = 4.0;

    a.data = @ptrCast(host_a.ptr);
    b.data = @ptrCast(host_b.ptr);

    const out = ggml.ggml_add(ctx.ggml_ctx, a, b);
    try testing.expect(out.type_ == .F16);

    _ = try ctx.buf_ctx.allocateAndUpload(a);
    _ = try ctx.buf_ctx.allocateAndUpload(b);
    _ = try ctx.buf_ctx.allocateForTensor(out);

    try ctx.executeGraph(out);

    const result = try ctx.readF16AsF32(out);
    defer allocator.free(result);

    try testing.expectApproxEqAbs(@as(f32, 1.5), result[0], 0.02);
    try testing.expectApproxEqAbs(@as(f32, 3.5), result[1], 0.02);
    try testing.expectApproxEqAbs(@as(f32, 1.0), result[2], 0.02);
    try testing.expectApproxEqAbs(@as(f32, 8.0), result[3], 0.02);
}

test "dispatchSub: basic f32 element-wise subtraction" {
    const allocator = testing.allocator;
    var ctx = try TestContext.init(allocator);
    defer ctx.deinit();

    if (!backend_mod.deviceSupportsOp(0, .sub)) return error.SkipZigTest;

    const a = ggml.ggml_new_tensor_1d(ctx.ggml_ctx, .F32, 4);
    const b = ggml.ggml_new_tensor_1d(ctx.ggml_ctx, .F32, 4);

    const host_a = try allocator.alloc(f32, 4);
    defer allocator.free(host_a);
    const host_b = try allocator.alloc(f32, 4);
    defer allocator.free(host_b);

    host_a[0] = 100.0;
    host_a[1] = 50.0;
    host_a[2] = 30.0;
    host_a[3] = 20.0;
    host_b[0] = 10.0;
    host_b[1] = 20.0;
    host_b[2] = 10.0;
    host_b[3] = 5.0;

    a.data = @ptrCast(host_a.ptr);
    b.data = @ptrCast(host_b.ptr);

    const out = ggml.ggml_sub(ctx.ggml_ctx, a, b);

    _ = try ctx.buf_ctx.allocateAndUpload(a);
    _ = try ctx.buf_ctx.allocateAndUpload(b);
    _ = try ctx.buf_ctx.allocateForTensor(out);

    try ctx.executeGraph(out);

    const result = try ctx.readF32(out);
    defer allocator.free(result);

    try testing.expectApproxEqAbs(@as(f32, 90.0), result[0], 0.001);
    try testing.expectApproxEqAbs(@as(f32, 30.0), result[1], 0.001);
    try testing.expectApproxEqAbs(@as(f32, 20.0), result[2], 0.001);
    try testing.expectApproxEqAbs(@as(f32, 15.0), result[3], 0.001);
}

test "dispatchSub: mixed f32/f16 follows src0 output type" {
    const allocator = testing.allocator;
    var ctx = try TestContext.init(allocator);
    defer ctx.deinit();

    if (!backend_mod.deviceSupportsOp(0, .sub)) return error.SkipZigTest;

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
    if (!dev.fp16) return error.SkipZigTest;
    try testing.expect(dev.pipeline_registry.getPipelineForBinaryOp(.sub, .f32, .f16, .f32) != null);
    try testing.expect(dev.pipeline_registry.getPipelineForBinaryOp(.sub, .f16, .f32, .f16) != null);

    const a = ggml.ggml_new_tensor_1d(ctx.ggml_ctx, .F32, 4);
    const b = ggml.ggml_new_tensor_1d(ctx.ggml_ctx, .F16, 4);

    const host_a = try allocator.alloc(f32, 4);
    defer allocator.free(host_a);
    const host_b = try allocator.alloc(f16, 4);
    defer allocator.free(host_b);

    host_a[0] = 10.0;
    host_a[1] = 20.0;
    host_a[2] = -5.0;
    host_a[3] = 8.0;
    host_b[0] = 1.5;
    host_b[1] = 2.0;
    host_b[2] = -1.0;
    host_b[3] = 4.0;

    a.data = @ptrCast(host_a.ptr);
    b.data = @ptrCast(host_b.ptr);

    const out = ggml.ggml_sub(ctx.ggml_ctx, a, b);
    try testing.expect(out.type_ == .F32);

    _ = try ctx.buf_ctx.allocateAndUpload(a);
    _ = try ctx.buf_ctx.allocateAndUpload(b);
    _ = try ctx.buf_ctx.allocateForTensor(out);

    try ctx.executeGraph(out);

    const result = try ctx.readF32(out);
    defer allocator.free(result);

    try testing.expectApproxEqAbs(@as(f32, 8.5), result[0], 0.001);
    try testing.expectApproxEqAbs(@as(f32, 18.0), result[1], 0.001);
    try testing.expectApproxEqAbs(@as(f32, -4.0), result[2], 0.001);
    try testing.expectApproxEqAbs(@as(f32, 4.0), result[3], 0.001);
}

test "dispatchMul: basic f32 element-wise multiplication" {
    const allocator = testing.allocator;
    var ctx = try TestContext.init(allocator);
    defer ctx.deinit();

    if (!backend_mod.deviceSupportsOp(0, .mul)) return error.SkipZigTest;

    const a = ggml.ggml_new_tensor_1d(ctx.ggml_ctx, .F32, 4);
    const b = ggml.ggml_new_tensor_1d(ctx.ggml_ctx, .F32, 4);

    const host_a = try allocator.alloc(f32, 4);
    defer allocator.free(host_a);
    const host_b = try allocator.alloc(f32, 4);
    defer allocator.free(host_b);

    host_a[0] = 2.0;
    host_a[1] = 3.0;
    host_a[2] = 4.0;
    host_a[3] = 5.0;
    host_b[0] = 10.0;
    host_b[1] = 10.0;
    host_b[2] = 10.0;
    host_b[3] = 10.0;

    a.data = @ptrCast(host_a.ptr);
    b.data = @ptrCast(host_b.ptr);

    const out = ggml.ggml_mul(ctx.ggml_ctx, a, b);

    _ = try ctx.buf_ctx.allocateAndUpload(a);
    _ = try ctx.buf_ctx.allocateAndUpload(b);
    _ = try ctx.buf_ctx.allocateForTensor(out);

    try ctx.executeGraph(out);

    const result = try ctx.readF32(out);
    defer allocator.free(result);

    try testing.expectApproxEqAbs(@as(f32, 20.0), result[0], 0.001);
    try testing.expectApproxEqAbs(@as(f32, 30.0), result[1], 0.001);
    try testing.expectApproxEqAbs(@as(f32, 40.0), result[2], 0.001);
    try testing.expectApproxEqAbs(@as(f32, 50.0), result[3], 0.001);
}

test "dispatchMul: basic f16 element-wise multiplication" {
    const allocator = testing.allocator;
    var ctx = try TestContext.init(allocator);
    defer ctx.deinit();

    if (!backend_mod.deviceSupportsOp(0, .mul)) return error.SkipZigTest;

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
    if (!dev.fp16) return error.SkipZigTest;
    try testing.expect(dev.pipeline_registry.getPipelineForBinaryOp(.mul, .f16, .f16, .f16) != null);

    const a = ggml.ggml_new_tensor_1d(ctx.ggml_ctx, .F16, 4);
    const b = ggml.ggml_new_tensor_1d(ctx.ggml_ctx, .F16, 4);

    const host_a = try allocator.alloc(f16, 4);
    defer allocator.free(host_a);
    const host_b = try allocator.alloc(f16, 4);
    defer allocator.free(host_b);

    host_a[0] = 2.0;
    host_a[1] = 3.0;
    host_a[2] = 4.0;
    host_a[3] = 5.0;
    host_b[0] = 10.0;
    host_b[1] = 10.0;
    host_b[2] = 10.0;
    host_b[3] = 10.0;

    a.data = @ptrCast(host_a.ptr);
    b.data = @ptrCast(host_b.ptr);

    const out = ggml.ggml_mul(ctx.ggml_ctx, a, b);

    _ = try ctx.buf_ctx.allocateAndUpload(a);
    _ = try ctx.buf_ctx.allocateAndUpload(b);
    _ = try ctx.buf_ctx.allocateForTensor(out);

    try ctx.executeGraph(out);

    const result = try ctx.readF16AsF32(out);
    defer allocator.free(result);

    try testing.expectApproxEqAbs(@as(f32, 20.0), result[0], 0.02);
    try testing.expectApproxEqAbs(@as(f32, 30.0), result[1], 0.02);
    try testing.expectApproxEqAbs(@as(f32, 40.0), result[2], 0.02);
    try testing.expectApproxEqAbs(@as(f32, 50.0), result[3], 0.02);
}

test "dispatchMul: mixed f16/f32 follows src0 output type" {
    const allocator = testing.allocator;
    var ctx = try TestContext.init(allocator);
    defer ctx.deinit();

    if (!backend_mod.deviceSupportsOp(0, .mul)) return error.SkipZigTest;

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
    if (!dev.fp16) return error.SkipZigTest;
    try testing.expect(dev.pipeline_registry.getPipelineForBinaryOp(.mul, .f16, .f32, .f16) != null);
    try testing.expect(dev.pipeline_registry.getPipelineForBinaryOp(.mul, .f32, .f16, .f32) != null);

    const a = ggml.ggml_new_tensor_1d(ctx.ggml_ctx, .F16, 4);
    const b = ggml.ggml_new_tensor_1d(ctx.ggml_ctx, .F32, 4);

    const host_a = try allocator.alloc(f16, 4);
    defer allocator.free(host_a);
    const host_b = try allocator.alloc(f32, 4);
    defer allocator.free(host_b);

    host_a[0] = 2.0;
    host_a[1] = -3.0;
    host_a[2] = 0.5;
    host_a[3] = 8.0;
    host_b[0] = 10.0;
    host_b[1] = 2.0;
    host_b[2] = -4.0;
    host_b[3] = 0.25;

    a.data = @ptrCast(host_a.ptr);
    b.data = @ptrCast(host_b.ptr);

    const out = ggml.ggml_mul(ctx.ggml_ctx, a, b);
    try testing.expect(out.type_ == .F16);

    _ = try ctx.buf_ctx.allocateAndUpload(a);
    _ = try ctx.buf_ctx.allocateAndUpload(b);
    _ = try ctx.buf_ctx.allocateForTensor(out);

    try ctx.executeGraph(out);

    const result = try ctx.readF16AsF32(out);
    defer allocator.free(result);

    try testing.expectApproxEqAbs(@as(f32, 20.0), result[0], 0.02);
    try testing.expectApproxEqAbs(@as(f32, -6.0), result[1], 0.02);
    try testing.expectApproxEqAbs(@as(f32, -2.0), result[2], 0.02);
    try testing.expectApproxEqAbs(@as(f32, 2.0), result[3], 0.02);
}

test "dispatchMul: f32 broadcast (3D tensor * 1D weight)" {
    const allocator = testing.allocator;
    var ctx = try TestContext.init(allocator);
    defer ctx.deinit();

    if (!backend_mod.deviceSupportsOp(0, .mul)) return error.SkipZigTest;

    // Mimics Q/K norm: [4, 2, 2] * [4]
    const a = ggml.ggml_new_tensor_3d(ctx.ggml_ctx, .F32, 4, 2, 2);
    const b = ggml.ggml_new_tensor_1d(ctx.ggml_ctx, .F32, 4);

    const host_a = try allocator.alloc(f32, 16);
    defer allocator.free(host_a);
    const host_b = try allocator.alloc(f32, 4);
    defer allocator.free(host_b);

    for (0..16) |i| host_a[i] = @as(f32, @floatFromInt(i + 1));
    host_b[0] = 1.0;
    host_b[1] = 2.0;
    host_b[2] = 3.0;
    host_b[3] = 4.0;

    a.data = @ptrCast(host_a.ptr);
    b.data = @ptrCast(host_b.ptr);

    const out = ggml.ggml_mul(ctx.ggml_ctx, a, b);

    _ = try ctx.buf_ctx.allocateAndUpload(a);
    _ = try ctx.buf_ctx.allocateAndUpload(b);
    _ = try ctx.buf_ctx.allocateForTensor(out);

    try ctx.executeGraph(out);

    const result = try ctx.readF32(out);
    defer allocator.free(result);

    // Each element at position i should be host_a[i] * host_b[i % 4]
    for (0..16) |i| {
        const expected = host_a[i] * host_b[i % 4];
        try testing.expectApproxEqAbs(expected, result[i], 0.001);
    }
}

test "dispatchDiv: basic f32 element-wise division" {
    const allocator = testing.allocator;
    var ctx = try TestContext.init(allocator);
    defer ctx.deinit();

    if (!backend_mod.deviceSupportsOp(0, .div)) return error.SkipZigTest;

    const a = ggml.ggml_new_tensor_1d(ctx.ggml_ctx, .F32, 4);
    const b = ggml.ggml_new_tensor_1d(ctx.ggml_ctx, .F32, 4);

    const host_a = try allocator.alloc(f32, 4);
    defer allocator.free(host_a);
    const host_b = try allocator.alloc(f32, 4);
    defer allocator.free(host_b);

    host_a[0] = 100.0;
    host_a[1] = 50.0;
    host_a[2] = 30.0;
    host_a[3] = 20.0;
    host_b[0] = 10.0;
    host_b[1] = 5.0;
    host_b[2] = 3.0;
    host_b[3] = 2.0;

    a.data = @ptrCast(host_a.ptr);
    b.data = @ptrCast(host_b.ptr);

    const out = ggml.ggml_div(ctx.ggml_ctx, a, b);

    _ = try ctx.buf_ctx.allocateAndUpload(a);
    _ = try ctx.buf_ctx.allocateAndUpload(b);
    _ = try ctx.buf_ctx.allocateForTensor(out);

    try ctx.executeGraph(out);

    const result = try ctx.readF32(out);
    defer allocator.free(result);

    try testing.expectApproxEqAbs(@as(f32, 10.0), result[0], 0.001);
    try testing.expectApproxEqAbs(@as(f32, 10.0), result[1], 0.001);
    try testing.expectApproxEqAbs(@as(f32, 10.0), result[2], 0.001);
    try testing.expectApproxEqAbs(@as(f32, 10.0), result[3], 0.001);
}

test "dispatchDiv: mixed f32/f16 follows src0 output type" {
    const allocator = testing.allocator;
    var ctx = try TestContext.init(allocator);
    defer ctx.deinit();

    if (!backend_mod.deviceSupportsOp(0, .div)) return error.SkipZigTest;

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
    if (!dev.fp16) return error.SkipZigTest;
    try testing.expect(dev.pipeline_registry.getPipelineForBinaryOp(.div, .f32, .f16, .f32) != null);
    try testing.expect(dev.pipeline_registry.getPipelineForBinaryOp(.div, .f16, .f32, .f16) != null);

    const a = ggml.ggml_new_tensor_1d(ctx.ggml_ctx, .F32, 4);
    const b = ggml.ggml_new_tensor_1d(ctx.ggml_ctx, .F16, 4);

    const host_a = try allocator.alloc(f32, 4);
    defer allocator.free(host_a);
    const host_b = try allocator.alloc(f16, 4);
    defer allocator.free(host_b);

    host_a[0] = 9.0;
    host_a[1] = -12.0;
    host_a[2] = 7.5;
    host_a[3] = 1.0;
    host_b[0] = 1.5;
    host_b[1] = 4.0;
    host_b[2] = 2.5;
    host_b[3] = 0.5;

    a.data = @ptrCast(host_a.ptr);
    b.data = @ptrCast(host_b.ptr);

    const out = ggml.ggml_div(ctx.ggml_ctx, a, b);
    try testing.expect(out.type_ == .F32);

    _ = try ctx.buf_ctx.allocateAndUpload(a);
    _ = try ctx.buf_ctx.allocateAndUpload(b);
    _ = try ctx.buf_ctx.allocateForTensor(out);

    try ctx.executeGraph(out);

    const result = try ctx.readF32(out);
    defer allocator.free(result);

    try testing.expectApproxEqAbs(@as(f32, 6.0), result[0], 0.001);
    try testing.expectApproxEqAbs(@as(f32, -3.0), result[1], 0.001);
    try testing.expectApproxEqAbs(@as(f32, 3.0), result[2], 0.001);
    try testing.expectApproxEqAbs(@as(f32, 2.0), result[3], 0.001);
}

test "dispatchDiv: f32 with non-integer results" {
    const allocator = testing.allocator;
    var ctx = try TestContext.init(allocator);
    defer ctx.deinit();

    if (!backend_mod.deviceSupportsOp(0, .div)) return error.SkipZigTest;

    const a = ggml.ggml_new_tensor_1d(ctx.ggml_ctx, .F32, 4);
    const b = ggml.ggml_new_tensor_1d(ctx.ggml_ctx, .F32, 4);

    const host_a = try allocator.alloc(f32, 4);
    defer allocator.free(host_a);
    const host_b = try allocator.alloc(f32, 4);
    defer allocator.free(host_b);

    host_a[0] = 1.0;
    host_a[1] = 2.0;
    host_a[2] = 3.0;
    host_a[3] = 5.0;
    host_b[0] = 3.0;
    host_b[1] = 7.0;
    host_b[2] = 4.0;
    host_b[3] = 2.0;

    a.data = @ptrCast(host_a.ptr);
    b.data = @ptrCast(host_b.ptr);

    const out = ggml.ggml_div(ctx.ggml_ctx, a, b);

    _ = try ctx.buf_ctx.allocateAndUpload(a);
    _ = try ctx.buf_ctx.allocateAndUpload(b);
    _ = try ctx.buf_ctx.allocateForTensor(out);

    try ctx.executeGraph(out);

    const result = try ctx.readF32(out);
    defer allocator.free(result);

    for (0..4) |i| {
        try testing.expectApproxEqAbs(host_a[i] / host_b[i], result[i], 0.001);
    }
}
