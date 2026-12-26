// Unary Operation Implementations
//
// Element-wise unary operations: sqr, sqrt, sin, cos, log, scale, clamp, and general unary ops

const std = @import("std");
const h = @import("helpers.zig");

const graph = h.graph;
const env = h.env;
const ops = h.ops;
const buffer = h.buffer;
const buffer_context = h.buffer_context;
const context_mod = h.context_mod;
const push_constants = h.push_constants;
const OpError = h.OpError;

// ============================================================================
// Simple Unary Operation Implementations
// ============================================================================

/// Dispatch sqr operation
pub fn dispatchSqr(
    ctx: *graph.GraphComputeContext,
    src0: ?*graph.GgmlTensor,
    dst: *graph.GgmlTensor,
) OpError!void {
    const s0 = src0 orelse return OpError.InvalidTensor;

    var pc = h.initUnaryPushConstants(s0, dst);
    const ne = h.tensorNElements(s0);
    const elements = h.calcStandardElements(ne);

    const pip = h.getPipelineForUnaryOp(ctx, .sqr, h.toVkType(s0.type_), h.toVkType(dst.type_)) orelse {
        return OpError.NoPipeline;
    };

    try h.opDispatchUnaryPc(ctx, pip, s0, dst, &pc, elements);
}

/// Dispatch sqrt operation
pub fn dispatchSqrt(
    ctx: *graph.GraphComputeContext,
    src0: ?*graph.GgmlTensor,
    dst: *graph.GgmlTensor,
) OpError!void {
    const s0 = src0 orelse return OpError.InvalidTensor;

    var pc = h.initUnaryPushConstants(s0, dst);
    const ne = h.tensorNElements(s0);
    const elements = h.calcStandardElements(ne);

    const pip = h.getPipelineForUnaryOp(ctx, .sqrt, h.toVkType(s0.type_), h.toVkType(dst.type_)) orelse {
        return OpError.NoPipeline;
    };

    try h.opDispatchUnaryPc(ctx, pip, s0, dst, &pc, elements);
}

/// Dispatch sin operation
pub fn dispatchSin(
    ctx: *graph.GraphComputeContext,
    src0: ?*graph.GgmlTensor,
    dst: *graph.GgmlTensor,
) OpError!void {
    const s0 = src0 orelse return OpError.InvalidTensor;

    var pc = h.initUnaryPushConstants(s0, dst);
    const ne = h.tensorNElements(s0);
    const elements = h.calcStandardElements(ne);

    const pip = h.getPipelineForUnaryOp(ctx, .sin, h.toVkType(s0.type_), h.toVkType(dst.type_)) orelse {
        return OpError.NoPipeline;
    };

    try h.opDispatchUnaryPc(ctx, pip, s0, dst, &pc, elements);
}

/// Dispatch cos operation
pub fn dispatchCos(
    ctx: *graph.GraphComputeContext,
    src0: ?*graph.GgmlTensor,
    dst: *graph.GgmlTensor,
) OpError!void {
    const s0 = src0 orelse return OpError.InvalidTensor;

    var pc = h.initUnaryPushConstants(s0, dst);
    const ne = h.tensorNElements(s0);
    const elements = h.calcStandardElements(ne);

    const pip = h.getPipelineForUnaryOp(ctx, .cos, h.toVkType(s0.type_), h.toVkType(dst.type_)) orelse {
        return OpError.NoPipeline;
    };

    try h.opDispatchUnaryPc(ctx, pip, s0, dst, &pc, elements);
}

/// Dispatch log operation
pub fn dispatchLog(
    ctx: *graph.GraphComputeContext,
    src0: ?*graph.GgmlTensor,
    dst: *graph.GgmlTensor,
) OpError!void {
    const s0 = src0 orelse return OpError.InvalidTensor;

    var pc = h.initUnaryPushConstants(s0, dst);
    const ne = h.tensorNElements(s0);
    const elements = h.calcStandardElements(ne);

    const pip = h.getPipelineForUnaryOp(ctx, .log, h.toVkType(s0.type_), h.toVkType(dst.type_)) orelse {
        return OpError.NoPipeline;
    };

    try h.opDispatchUnaryPc(ctx, pip, s0, dst, &pc, elements);
}

/// Dispatch scale operation
pub fn dispatchScale(
    ctx: *graph.GraphComputeContext,
    src0: ?*graph.GgmlTensor,
    dst: *graph.GgmlTensor,
) OpError!void {
    const s0 = src0 orelse return OpError.InvalidTensor;

    // Scale factors are stored as f32 bit patterns in i32 op_params.
    const param1: f32 = @bitCast(dst.op_params[0]);
    const param2: f32 = @bitCast(dst.op_params[1]);

    var pc = h.initUnaryPushConstants(s0, dst);
    pc.param1 = param1;
    pc.param2 = param2; // CRITICAL FIX: vendor sets both param1 AND param2

    const ne = h.tensorNElements(s0);
    const elements = h.calcStandardElements(ne);

    const pip = h.getPipelineForUnaryOp(ctx, .scale, h.toVkType(s0.type_), h.toVkType(dst.type_)) orelse {
        return OpError.NoPipeline;
    };

    try h.opDispatchUnaryPc(ctx, pip, s0, dst, &pc, elements);
}

/// Dispatch clamp operation
pub fn dispatchClamp(
    ctx: *graph.GraphComputeContext,
    src0: ?*graph.GgmlTensor,
    dst: *graph.GgmlTensor,
) OpError!void {
    const s0 = src0 orelse return OpError.InvalidTensor;

    // Clamp min/max are stored as f32 bit patterns in i32 op_params.
    const min_val: f32 = @bitCast(dst.op_params[0]);
    const max_val: f32 = @bitCast(dst.op_params[1]);

    var pc = h.initUnaryPushConstants(s0, dst);
    pc.param1 = min_val;
    pc.param2 = max_val;

    const ne = h.tensorNElements(s0);
    const elements = h.calcStandardElements(ne);

    const pip = h.getPipelineForUnaryOp(ctx, .clamp, h.toVkType(s0.type_), h.toVkType(dst.type_)) orelse {
        return OpError.NoPipeline;
    };

    try h.opDispatchUnaryPc(ctx, pip, s0, dst, &pc, elements);
}

// ============================================================================
// General Unary Operation
// ============================================================================

/// Dispatch unary operation (abs, neg, relu, gelu, silu, etc.)
pub fn dispatchUnary(
    ctx: *graph.GraphComputeContext,
    src0: ?*graph.GgmlTensor,
    dst: *graph.GgmlTensor,
) OpError!void {
    const s0 = src0 orelse return OpError.InvalidTensor;

    // Get unary op type from dst.op_params[0]
    if (dst.op_params[0] < 0) return OpError.InvalidType;
    const unary_op: u32 = @intCast(dst.op_params[0]);

    // Map unary op to GGML op enum
    // Vendor enum order: ABS=0, SGN=1, NEG=2, STEP=3, TANH=4, ELU=5, RELU=6,
    // SIGMOID=7, GELU=8, GELU_QUICK=9, SILU=10, EXP=11, HARDSWISH=12, HARDSIGMOID=13, SOFTPLUS=14,
    // SQRT=15, LOG=16, SIN=17, COS=18, SQR=19
    const mapped_op: ops.GgmlUnaryOp = switch (unary_op) {
        0 => .abs,
        1 => .sgn,
        2 => .neg,
        3 => .step,
        4 => .tanh,
        5 => .elu,
        6 => .relu,
        7 => .sigmoid,
        8 => .gelu,
        9 => .gelu_quick,
        10 => .silu,
        11 => .exp,
        12 => .hardswish,
        13 => .hardsigmoid,
        14 => .softplus,
        15 => .sqrt,
        16 => .log,
        17 => .sin,
        18 => .cos,
        19 => .sqr,
        else => return OpError.InvalidType,
    };

    var pc = h.initUnaryPushConstants(s0, dst);

    const ne = h.tensorNElements(s0);
    const elements = h.calcStandardElements(ne);

    // Map GGML_OP_UNARY to a concrete elementwise shader (e.g. relu_f16, silu_f32).
    const pip = h.getPipelineForUnaryElementwise(ctx, mapped_op, h.toVkType(s0.type_), h.toVkType(dst.type_)) orelse {
        return OpError.NoPipeline;
    };

    const pc_bytes = std.mem.asBytes(&pc);
    try h.opDispatchF32(ctx, pip, s0, null, dst, pc_bytes, elements);

    // Debug-only correctness spot-check for SiLU.
    const unary_silu_check_once = struct {
        var count: u32 = 0;
    };
    if (unary_silu_check_once.count < 4 and
        mapped_op == .silu and
        ctx.trace.check_silu)
    {
        unary_silu_check_once.count += 1;

        const trace_dev = ctx.device orelse return;
        const vkd = trace_dev.vkd orelse return;
        const compute_ctx = ctx.compute_ctx orelse return;

        context_mod.ctx_end(compute_ctx, vkd) catch |err| return h.logAndMapSyncError("unary.check.ctx_end", err);
        context_mod.execute_staging_inputs(compute_ctx);
        context_mod.submit(compute_ctx, .null_handle, vkd, trace_dev.compute_queue.queue) catch |err| return h.logAndMapSyncError("unary.check.submit", err);
        context_mod.deviceWaitIdleSerializedWithMutex(&trace_dev.queue_api_mutex, vkd, trace_dev.device) catch |err| return h.logAndMapSyncError("unary.check.deviceWaitIdle", err);
        context_mod.ctx_begin(compute_ctx, trace_dev.device, vkd) catch |err| return h.logAndMapSyncError("unary.check.ctx_begin", err);
        context_mod.sync_buffers(null, compute_ctx, false, vkd) catch |err| return h.logAndMapSyncError("unary.check.sync_buffers", err);

        const src_type = h.toVkType(s0.type_);
        const dst_type = h.toVkType(dst.type_);
        if (!(src_type == .f32 and dst_type == .f32)) return;

        if (buffer_context.getGlobalContext()) |buf_ctx| {
            const buf_s = buf_ctx.getTensorBuffer(s0) orelse return;
            const buf_d = buf_ctx.getTensorBuffer(dst) orelse return;
            const base_s: u64 = h.getBufferInfo(s0, trace_dev).offset;
            const base_d: u64 = h.getBufferInfo(dst, trace_dev).offset;

            const ne_dst: usize = @intCast(h.tensorNElements(dst));
            const n_check: usize = @min(ne_dst, 1024);
            if (n_check == 0) return;

            const host_x = ctx.allocator.alloc(f32, n_check) catch |err| {
                std.log.debug("unary.check: alloc host_x skipped: {s}", .{@errorName(err)});
                return;
            };
            defer ctx.allocator.free(host_x);
            const host_y = ctx.allocator.alloc(f32, n_check) catch |err| {
                std.log.debug("unary.check: alloc host_y skipped: {s}", .{@errorName(err)});
                return;
            };
            defer ctx.allocator.free(host_y);

            // For elementwise ops we only validate the first logical chunk.
            // This assumes a contiguous flattened layout for the first `n_check` items.
            buffer.bufferRead(buf_s, base_s, @ptrCast(host_x.ptr), @as(u64, @intCast(n_check * @sizeOf(f32)))) catch |err| return h.logAndMapSyncError("unary.check.read_src", err);
            buffer.bufferRead(buf_d, base_d, @ptrCast(host_y.ptr), @as(u64, @intCast(n_check * @sizeOf(f32)))) catch |err| return h.logAndMapSyncError("unary.check.read_dst", err);

            var max_abs: f32 = 0;
            var max_i: usize = 0;
            var y0: [4]f32 = .{ 0, 0, 0, 0 };
            var ref0: [4]f32 = .{ 0, 0, 0, 0 };
            var i: usize = 0;
            while (i < n_check) : (i += 1) {
                const x = host_x[i];
                const ref = x / (1.0 + @exp(-x));
                const diff = @abs(host_y[i] - ref);
                if (diff > max_abs) {
                    max_abs = diff;
                    max_i = i;
                }
                if (i < 4) {
                    y0[i] = host_y[i];
                    ref0[i] = ref;
                }
            }

            std.debug.print(
                "silu-check#{d}: n_check={} max_abs={d:.6} at={} y0=[{d:.6},{d:.6},{d:.6},{d:.6}] ref0=[{d:.6},{d:.6},{d:.6},{d:.6}]\n",
                .{ unary_silu_check_once.count, n_check, max_abs, max_i, y0[0], y0[1], y0[2], y0[3], ref0[0], ref0[1], ref0[2], ref0[3] },
            );
        }
    }
}

// ============================================================================
// GLU Operation
// ============================================================================

/// Dispatch GLU operation (geglu, reglu, swiglu)
pub fn dispatchGlu(
    ctx: *graph.GraphComputeContext,
    src0: ?*graph.GgmlTensor,
    src1: ?*graph.GgmlTensor,
    dst: *graph.GgmlTensor,
) OpError!void {
    const s0 = src0 orelse return OpError.InvalidTensor;

    // Extract GLU parameters from op_params
    // op_params[1] = swapped (bool)
    // op_params[2] = alpha (float, for geglu)
    // op_params[3] = limit (float, for geglu)
    const swapped: bool = dst.op_params[1] != 0;
    const split: bool = src1 != null;
    const alpha: f32 = @bitCast(dst.op_params[2]);
    const limit: f32 = @bitCast(dst.op_params[3]);

    // mode: 0=normal, 1=swapped, 2=split
    const mode: u32 = if (split) 2 else if (swapped) 1 else 0;

    const ne = h.tensorNElements(dst);
    const elements = h.calcStandardElements(ne);

    var pc = push_constants.GluPushConstants{
        .N = @intCast(ne),
        .ne00 = @intCast(s0.dims[0]),
        .ne20 = @intCast(dst.dims[0]),
        .mode = mode,
        .alpha = alpha,
        .limit = limit,
    };

    const pip = h.getPipelineForOp(ctx, .glu, h.toVkType(s0.type_), h.toVkType(dst.type_)) orelse {
        return OpError.NoPipeline;
    };

    const pc_bytes = std.mem.asBytes(&pc);
    try h.opDispatchF32(ctx, pip, s0, src1, dst, pc_bytes, elements);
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

test "dispatchSqr: f32 square operation" {
    const allocator = testing.allocator;
    var ctx = try TestContext.init(allocator);
    defer ctx.deinit();

    if (!backend_mod.deviceSupportsOp(0, .sqr)) return error.SkipZigTest;

    const a = ggml.ggml_new_tensor_1d(ctx.ggml_ctx, .F32, 4);
    const host_a = try allocator.alloc(f32, 4);
    defer allocator.free(host_a);

    host_a[0] = 1.0;
    host_a[1] = 2.0;
    host_a[2] = 3.0;
    host_a[3] = -4.0;
    a.data = @ptrCast(host_a.ptr);

    const out = ggml.ggml_sqr(ctx.ggml_ctx, a);

    _ = try ctx.buf_ctx.allocateAndUpload(a);
    _ = try ctx.buf_ctx.allocateForTensor(out);

    try ctx.executeGraph(out);

    const result = try ctx.readF32(out);
    defer allocator.free(result);

    try testing.expectApproxEqAbs(@as(f32, 1.0), result[0], 0.001);
    try testing.expectApproxEqAbs(@as(f32, 4.0), result[1], 0.001);
    try testing.expectApproxEqAbs(@as(f32, 9.0), result[2], 0.001);
    try testing.expectApproxEqAbs(@as(f32, 16.0), result[3], 0.001);
}

test "dispatchSqrt: f32 square root" {
    const allocator = testing.allocator;
    var ctx = try TestContext.init(allocator);
    defer ctx.deinit();

    if (!backend_mod.deviceSupportsOp(0, .sqrt)) return error.SkipZigTest;

    const a = ggml.ggml_new_tensor_1d(ctx.ggml_ctx, .F32, 4);
    const host_a = try allocator.alloc(f32, 4);
    defer allocator.free(host_a);

    host_a[0] = 1.0;
    host_a[1] = 4.0;
    host_a[2] = 9.0;
    host_a[3] = 16.0;
    a.data = @ptrCast(host_a.ptr);

    const out = ggml.ggml_sqrt(ctx.ggml_ctx, a);

    _ = try ctx.buf_ctx.allocateAndUpload(a);
    _ = try ctx.buf_ctx.allocateForTensor(out);

    try ctx.executeGraph(out);

    const result = try ctx.readF32(out);
    defer allocator.free(result);

    try testing.expectApproxEqAbs(@as(f32, 1.0), result[0], 0.001);
    try testing.expectApproxEqAbs(@as(f32, 2.0), result[1], 0.001);
    try testing.expectApproxEqAbs(@as(f32, 3.0), result[2], 0.001);
    try testing.expectApproxEqAbs(@as(f32, 4.0), result[3], 0.001);
}

test "dispatchSin: f32 sine" {
    const allocator = testing.allocator;
    var ctx = try TestContext.init(allocator);
    defer ctx.deinit();

    if (!backend_mod.deviceSupportsOp(0, .sin)) return error.SkipZigTest;

    const a = ggml.ggml_new_tensor_1d(ctx.ggml_ctx, .F32, 4);
    const host_a = try allocator.alloc(f32, 4);
    defer allocator.free(host_a);

    const pi = std.math.pi;
    host_a[0] = 0.0;
    host_a[1] = pi / 6.0;
    host_a[2] = pi / 4.0;
    host_a[3] = pi / 2.0;
    a.data = @ptrCast(host_a.ptr);

    const out = ggml.ggml_sin(ctx.ggml_ctx, a);

    _ = try ctx.buf_ctx.allocateAndUpload(a);
    _ = try ctx.buf_ctx.allocateForTensor(out);

    try ctx.executeGraph(out);

    const result = try ctx.readF32(out);
    defer allocator.free(result);

    try testing.expectApproxEqAbs(@as(f32, 0.0), result[0], 0.001);
    try testing.expectApproxEqAbs(@as(f32, 0.5), result[1], 0.001);
    try testing.expectApproxEqAbs(@as(f32, 0.707106781), result[2], 0.001);
    try testing.expectApproxEqAbs(@as(f32, 1.0), result[3], 0.001);
}

test "dispatchCos: f32 cosine" {
    const allocator = testing.allocator;
    var ctx = try TestContext.init(allocator);
    defer ctx.deinit();

    if (!backend_mod.deviceSupportsOp(0, .cos)) return error.SkipZigTest;

    const a = ggml.ggml_new_tensor_1d(ctx.ggml_ctx, .F32, 4);
    const host_a = try allocator.alloc(f32, 4);
    defer allocator.free(host_a);

    const pi = std.math.pi;
    host_a[0] = 0.0;
    host_a[1] = pi / 3.0;
    host_a[2] = pi / 2.0;
    host_a[3] = pi;
    a.data = @ptrCast(host_a.ptr);

    const out = ggml.ggml_cos(ctx.ggml_ctx, a);

    _ = try ctx.buf_ctx.allocateAndUpload(a);
    _ = try ctx.buf_ctx.allocateForTensor(out);

    try ctx.executeGraph(out);

    const result = try ctx.readF32(out);
    defer allocator.free(result);

    try testing.expectApproxEqAbs(@as(f32, 1.0), result[0], 0.001);
    try testing.expectApproxEqAbs(@as(f32, 0.5), result[1], 0.001);
    try testing.expectApproxEqAbs(@as(f32, 0.0), result[2], 0.001);
    try testing.expectApproxEqAbs(@as(f32, -1.0), result[3], 0.001);
}

test "dispatchLog: f32 natural logarithm" {
    const allocator = testing.allocator;
    var ctx = try TestContext.init(allocator);
    defer ctx.deinit();

    if (!backend_mod.deviceSupportsOp(0, .log)) return error.SkipZigTest;

    const a = ggml.ggml_new_tensor_1d(ctx.ggml_ctx, .F32, 4);
    const host_a = try allocator.alloc(f32, 4);
    defer allocator.free(host_a);

    const e = std.math.e;
    host_a[0] = 1.0;
    host_a[1] = e;
    host_a[2] = e * e;
    host_a[3] = e * e * e;
    a.data = @ptrCast(host_a.ptr);

    const out = ggml.ggml_log(ctx.ggml_ctx, a);

    _ = try ctx.buf_ctx.allocateAndUpload(a);
    _ = try ctx.buf_ctx.allocateForTensor(out);

    try ctx.executeGraph(out);

    const result = try ctx.readF32(out);
    defer allocator.free(result);

    try testing.expectApproxEqAbs(@as(f32, 0.0), result[0], 0.001);
    try testing.expectApproxEqAbs(@as(f32, 1.0), result[1], 0.001);
    try testing.expectApproxEqAbs(@as(f32, 2.0), result[2], 0.001);
    try testing.expectApproxEqAbs(@as(f32, 3.0), result[3], 0.001);
}

test "dispatchScale: f32 scalar multiplication" {
    const allocator = testing.allocator;
    var ctx = try TestContext.init(allocator);
    defer ctx.deinit();

    if (!backend_mod.deviceSupportsOp(0, .scale)) return error.SkipZigTest;

    const a = ggml.ggml_new_tensor_1d(ctx.ggml_ctx, .F32, 4);
    const host_a = try allocator.alloc(f32, 4);
    defer allocator.free(host_a);

    host_a[0] = 1.0;
    host_a[1] = 2.0;
    host_a[2] = 3.0;
    host_a[3] = 4.0;
    a.data = @ptrCast(host_a.ptr);

    const out = ggml.ggml_scale(ctx.ggml_ctx, a, 2.5);

    _ = try ctx.buf_ctx.allocateAndUpload(a);
    _ = try ctx.buf_ctx.allocateForTensor(out);

    try ctx.executeGraph(out);

    const result = try ctx.readF32(out);
    defer allocator.free(result);

    try testing.expectApproxEqAbs(@as(f32, 2.5), result[0], 0.001);
    try testing.expectApproxEqAbs(@as(f32, 5.0), result[1], 0.001);
    try testing.expectApproxEqAbs(@as(f32, 7.5), result[2], 0.001);
    try testing.expectApproxEqAbs(@as(f32, 10.0), result[3], 0.001);
}

test "dispatchScale: f32 negative scale" {
    const allocator = testing.allocator;
    var ctx = try TestContext.init(allocator);
    defer ctx.deinit();

    if (!backend_mod.deviceSupportsOp(0, .scale)) return error.SkipZigTest;

    const a = ggml.ggml_new_tensor_1d(ctx.ggml_ctx, .F32, 4);
    const host_a = try allocator.alloc(f32, 4);
    defer allocator.free(host_a);

    host_a[0] = -2.0;
    host_a[1] = 0.0;
    host_a[2] = 1.0;
    host_a[3] = 4.0;
    a.data = @ptrCast(host_a.ptr);

    const out = ggml.ggml_scale(ctx.ggml_ctx, a, -1.5);

    _ = try ctx.buf_ctx.allocateAndUpload(a);
    _ = try ctx.buf_ctx.allocateForTensor(out);

    try ctx.executeGraph(out);

    const result = try ctx.readF32(out);
    defer allocator.free(result);

    try testing.expectApproxEqAbs(@as(f32, 3.0), result[0], 0.001);
    try testing.expectApproxEqAbs(@as(f32, 0.0), result[1], 0.001);
    try testing.expectApproxEqAbs(@as(f32, -1.5), result[2], 0.001);
    try testing.expectApproxEqAbs(@as(f32, -6.0), result[3], 0.001);
}

test "dispatchClamp: f32 value clamping" {
    const allocator = testing.allocator;
    var ctx = try TestContext.init(allocator);
    defer ctx.deinit();

    if (!backend_mod.deviceSupportsOp(0, .clamp)) return error.SkipZigTest;

    const a = ggml.ggml_new_tensor_1d(ctx.ggml_ctx, .F32, 6);
    const host_a = try allocator.alloc(f32, 6);
    defer allocator.free(host_a);

    host_a[0] = -5.0;
    host_a[1] = -1.0;
    host_a[2] = 0.5;
    host_a[3] = 2.0;
    host_a[4] = 5.0;
    host_a[5] = 10.0;
    a.data = @ptrCast(host_a.ptr);

    const out = ggml.ggml_clamp(ctx.ggml_ctx, a, 0.0, 3.0);

    _ = try ctx.buf_ctx.allocateAndUpload(a);
    _ = try ctx.buf_ctx.allocateForTensor(out);

    try ctx.executeGraph(out);

    const result = try ctx.readF32(out);
    defer allocator.free(result);

    try testing.expectApproxEqAbs(@as(f32, 0.0), result[0], 0.001);
    try testing.expectApproxEqAbs(@as(f32, 0.0), result[1], 0.001);
    try testing.expectApproxEqAbs(@as(f32, 0.5), result[2], 0.001);
    try testing.expectApproxEqAbs(@as(f32, 2.0), result[3], 0.001);
    try testing.expectApproxEqAbs(@as(f32, 3.0), result[4], 0.001);
    try testing.expectApproxEqAbs(@as(f32, 3.0), result[5], 0.001);
}

test "dispatchClamp: f32 negative bounds" {
    const allocator = testing.allocator;
    var ctx = try TestContext.init(allocator);
    defer ctx.deinit();

    if (!backend_mod.deviceSupportsOp(0, .clamp)) return error.SkipZigTest;

    const a = ggml.ggml_new_tensor_1d(ctx.ggml_ctx, .F32, 4);
    const host_a = try allocator.alloc(f32, 4);
    defer allocator.free(host_a);

    host_a[0] = -5.0;
    host_a[1] = -1.25;
    host_a[2] = -0.25;
    host_a[3] = 2.0;
    a.data = @ptrCast(host_a.ptr);

    const out = ggml.ggml_clamp(ctx.ggml_ctx, a, -2.0, -0.5);

    _ = try ctx.buf_ctx.allocateAndUpload(a);
    _ = try ctx.buf_ctx.allocateForTensor(out);

    try ctx.executeGraph(out);

    const result = try ctx.readF32(out);
    defer allocator.free(result);

    try testing.expectApproxEqAbs(@as(f32, -2.0), result[0], 0.001);
    try testing.expectApproxEqAbs(@as(f32, -1.25), result[1], 0.001);
    try testing.expectApproxEqAbs(@as(f32, -0.5), result[2], 0.001);
    try testing.expectApproxEqAbs(@as(f32, -0.5), result[3], 0.001);
}

test "dispatchUnary: f32 RELU" {
    const allocator = testing.allocator;
    var ctx = try TestContext.init(allocator);
    defer ctx.deinit();

    if (!backend_mod.deviceSupportsOp(0, .unary)) return error.SkipZigTest;

    const a = ggml.ggml_new_tensor_1d(ctx.ggml_ctx, .F32, 6);
    const host_a = try allocator.alloc(f32, 6);
    defer allocator.free(host_a);

    host_a[0] = -3.0;
    host_a[1] = -1.0;
    host_a[2] = 0.0;
    host_a[3] = 1.0;
    host_a[4] = 2.0;
    host_a[5] = 5.0;
    a.data = @ptrCast(host_a.ptr);

    const out = ggml.ggml_relu(ctx.ggml_ctx, a);

    _ = try ctx.buf_ctx.allocateAndUpload(a);
    _ = try ctx.buf_ctx.allocateForTensor(out);

    try ctx.executeGraph(out);

    const result = try ctx.readF32(out);
    defer allocator.free(result);

    try testing.expectApproxEqAbs(@as(f32, 0.0), result[0], 0.001);
    try testing.expectApproxEqAbs(@as(f32, 0.0), result[1], 0.001);
    try testing.expectApproxEqAbs(@as(f32, 0.0), result[2], 0.001);
    try testing.expectApproxEqAbs(@as(f32, 1.0), result[3], 0.001);
    try testing.expectApproxEqAbs(@as(f32, 2.0), result[4], 0.001);
    try testing.expectApproxEqAbs(@as(f32, 5.0), result[5], 0.001);
}

test "dispatchUnary: f32 SILU (swish)" {
    const allocator = testing.allocator;
    var ctx = try TestContext.init(allocator);
    defer ctx.deinit();

    if (!backend_mod.deviceSupportsOp(0, .unary)) return error.SkipZigTest;

    const a = ggml.ggml_new_tensor_1d(ctx.ggml_ctx, .F32, 4);
    const host_a = try allocator.alloc(f32, 4);
    defer allocator.free(host_a);

    host_a[0] = -2.0;
    host_a[1] = 0.0;
    host_a[2] = 1.0;
    host_a[3] = 2.0;
    a.data = @ptrCast(host_a.ptr);

    const out = ggml.ggml_silu(ctx.ggml_ctx, a);

    _ = try ctx.buf_ctx.allocateAndUpload(a);
    _ = try ctx.buf_ctx.allocateForTensor(out);

    try ctx.executeGraph(out);

    const result = try ctx.readF32(out);
    defer allocator.free(result);

    // SILU: x / (1 + exp(-x))
    for (host_a, 0..) |x, i| {
        const expected = x / (1.0 + @exp(-x));
        try testing.expectApproxEqAbs(expected, result[i], 0.01);
    }
}

test "dispatchUnary: f32 GELU" {
    const allocator = testing.allocator;
    var ctx = try TestContext.init(allocator);
    defer ctx.deinit();

    if (!backend_mod.deviceSupportsOp(0, .unary)) return error.SkipZigTest;

    const a = ggml.ggml_new_tensor_1d(ctx.ggml_ctx, .F32, 4);
    const host_a = try allocator.alloc(f32, 4);
    defer allocator.free(host_a);

    host_a[0] = -2.0;
    host_a[1] = 0.0;
    host_a[2] = 1.0;
    host_a[3] = 2.0;
    a.data = @ptrCast(host_a.ptr);

    const out = ggml.ggml_gelu(ctx.ggml_ctx, a);

    _ = try ctx.buf_ctx.allocateAndUpload(a);
    _ = try ctx.buf_ctx.allocateForTensor(out);

    try ctx.executeGraph(out);

    const result = try ctx.readF32(out);
    defer allocator.free(result);

    // GELU: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    const sqrt_2_pi: f32 = @sqrt(2.0 / std.math.pi);
    for (host_a, 0..) |x, i| {
        const inner = sqrt_2_pi * (x + 0.044715 * x * x * x);
        const expected = 0.5 * x * (1.0 + std.math.tanh(inner));
        try testing.expectApproxEqAbs(expected, result[i], 0.01);
    }
}

test "dispatchUnary: f32 SIGMOID" {
    const allocator = testing.allocator;
    var ctx = try TestContext.init(allocator);
    defer ctx.deinit();

    if (!backend_mod.deviceSupportsOp(0, .unary)) return error.SkipZigTest;

    const a = ggml.ggml_new_tensor_1d(ctx.ggml_ctx, .F32, 5);
    const host_a = try allocator.alloc(f32, 5);
    defer allocator.free(host_a);

    host_a[0] = -10.0;
    host_a[1] = -1.0;
    host_a[2] = 0.0;
    host_a[3] = 1.0;
    host_a[4] = 10.0;
    a.data = @ptrCast(host_a.ptr);

    const out = ggml.ggml_sigmoid(ctx.ggml_ctx, a);

    _ = try ctx.buf_ctx.allocateAndUpload(a);
    _ = try ctx.buf_ctx.allocateForTensor(out);

    try ctx.executeGraph(out);

    const result = try ctx.readF32(out);
    defer allocator.free(result);

    // Sigmoid: 1 / (1 + exp(-x))
    for (host_a, 0..) |x, i| {
        const expected = 1.0 / (1.0 + @exp(-x));
        try testing.expectApproxEqAbs(expected, result[i], 0.001);
    }
}

test "dispatchUnary: f32 TANH" {
    const allocator = testing.allocator;
    var ctx = try TestContext.init(allocator);
    defer ctx.deinit();

    if (!backend_mod.deviceSupportsOp(0, .unary)) return error.SkipZigTest;

    const a = ggml.ggml_new_tensor_1d(ctx.ggml_ctx, .F32, 5);
    const host_a = try allocator.alloc(f32, 5);
    defer allocator.free(host_a);

    host_a[0] = -2.0;
    host_a[1] = -1.0;
    host_a[2] = 0.0;
    host_a[3] = 1.0;
    host_a[4] = 2.0;
    a.data = @ptrCast(host_a.ptr);

    const out = ggml.ggml_tanh(ctx.ggml_ctx, a);

    _ = try ctx.buf_ctx.allocateAndUpload(a);
    _ = try ctx.buf_ctx.allocateForTensor(out);

    try ctx.executeGraph(out);

    const result = try ctx.readF32(out);
    defer allocator.free(result);

    for (host_a, 0..) |x, i| {
        const expected = std.math.tanh(x);
        try testing.expectApproxEqAbs(expected, result[i], 0.001);
    }
}

test "dispatchUnary: f32 NEG" {
    const allocator = testing.allocator;
    var ctx = try TestContext.init(allocator);
    defer ctx.deinit();

    if (!backend_mod.deviceSupportsOp(0, .unary)) return error.SkipZigTest;

    const a = ggml.ggml_new_tensor_1d(ctx.ggml_ctx, .F32, 4);
    const host_a = try allocator.alloc(f32, 4);
    defer allocator.free(host_a);

    host_a[0] = -3.0;
    host_a[1] = 0.0;
    host_a[2] = 1.5;
    host_a[3] = 10.0;
    a.data = @ptrCast(host_a.ptr);

    const out = ggml.ggml_neg(ctx.ggml_ctx, a);

    _ = try ctx.buf_ctx.allocateAndUpload(a);
    _ = try ctx.buf_ctx.allocateForTensor(out);

    try ctx.executeGraph(out);

    const result = try ctx.readF32(out);
    defer allocator.free(result);

    try testing.expectApproxEqAbs(@as(f32, 3.0), result[0], 0.001);
    try testing.expectApproxEqAbs(@as(f32, 0.0), result[1], 0.001);
    try testing.expectApproxEqAbs(@as(f32, -1.5), result[2], 0.001);
    try testing.expectApproxEqAbs(@as(f32, -10.0), result[3], 0.001);
}

test "dispatchUnary: f32 ABS" {
    const allocator = testing.allocator;
    var ctx = try TestContext.init(allocator);
    defer ctx.deinit();

    if (!backend_mod.deviceSupportsOp(0, .unary)) return error.SkipZigTest;

    const a = ggml.ggml_new_tensor_1d(ctx.ggml_ctx, .F32, 4);
    const host_a = try allocator.alloc(f32, 4);
    defer allocator.free(host_a);

    host_a[0] = -3.0;
    host_a[1] = 0.0;
    host_a[2] = 1.5;
    host_a[3] = -10.0;
    a.data = @ptrCast(host_a.ptr);

    const out = ggml.ggml_abs(ctx.ggml_ctx, a);

    _ = try ctx.buf_ctx.allocateAndUpload(a);
    _ = try ctx.buf_ctx.allocateForTensor(out);

    try ctx.executeGraph(out);

    const result = try ctx.readF32(out);
    defer allocator.free(result);

    try testing.expectApproxEqAbs(@as(f32, 3.0), result[0], 0.001);
    try testing.expectApproxEqAbs(@as(f32, 0.0), result[1], 0.001);
    try testing.expectApproxEqAbs(@as(f32, 1.5), result[2], 0.001);
    try testing.expectApproxEqAbs(@as(f32, 10.0), result[3], 0.001);
}

test "dispatchUnary: invalid subop returns InvalidType" {
    const allocator = testing.allocator;
    var ctx = try TestContext.init(allocator);
    defer ctx.deinit();

    var compute_ctx = graph.GraphComputeContext.init(allocator);
    defer compute_ctx.deinit();

    const src = ggml.ggml_new_tensor_1d(ctx.ggml_ctx, .F32, 4);
    const dst = ggml.ggml_new_tensor_1d(ctx.ggml_ctx, .F32, 4);
    dst.op_params[0] = 999;

    try testing.expectError(OpError.InvalidType, dispatchUnary(&compute_ctx, src, dst));
}

test "dispatchUnary: missing source returns InvalidTensor" {
    const allocator = testing.allocator;
    var ctx = try TestContext.init(allocator);
    defer ctx.deinit();

    var compute_ctx = graph.GraphComputeContext.init(allocator);
    defer compute_ctx.deinit();

    const dst = ggml.ggml_new_tensor_1d(ctx.ggml_ctx, .F32, 4);
    dst.op_params[0] = @intCast(@backingInt(ops.GgmlUnaryOp.relu));

    try testing.expectError(OpError.InvalidTensor, dispatchUnary(&compute_ctx, null, dst));
}

test "dispatchUnary: large tensor (4096 elements)" {
    const allocator = testing.allocator;
    var ctx = try TestContext.init(allocator);
    defer ctx.deinit();

    if (!backend_mod.deviceSupportsOp(0, .sqr)) return error.SkipZigTest;

    const size: usize = 4096;
    const a = ggml.ggml_new_tensor_1d(ctx.ggml_ctx, .F32, @intCast(size));
    const host_a = try allocator.alloc(f32, size);
    defer allocator.free(host_a);

    for (0..size) |i| {
        host_a[i] = @as(f32, @floatFromInt(i)) * 0.01;
    }
    a.data = @ptrCast(host_a.ptr);

    const out = ggml.ggml_sqr(ctx.ggml_ctx, a);

    _ = try ctx.buf_ctx.allocateAndUpload(a);
    _ = try ctx.buf_ctx.allocateForTensor(out);

    try ctx.executeGraph(out);

    const result = try ctx.readF32(out);
    defer allocator.free(result);

    for (0..size) |i| {
        try testing.expectApproxEqAbs(host_a[i] * host_a[i], result[i], 0.001);
    }
}
