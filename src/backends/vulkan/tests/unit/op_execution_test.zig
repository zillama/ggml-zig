// Operation Execution Tests - Verify shader execution with real tensor data
//
// These tests validate that Vulkan compute shaders execute correctly
// by running actual operations and checking results.

const std = @import("std");
const ggml = @import("../../../../ggml.zig");
const vk_mod = @import("../../core/vk.zig");
const vk = vk_mod.vk;

const instance = @import("../../device/instance.zig");
const device_mod = @import("../../device/device.zig");
const device_init = @import("../../device/device_init.zig");
const backend = @import("../../backend.zig");
const buffer_context = @import("../../memory/buffer_context.zig");
const buffer = @import("../../memory/buffer.zig");
const pipeline = @import("../../pipeline/pipeline.zig");
const pipeline_registry = @import("../../pipeline/pipeline_registry.zig");
const descriptor = @import("../../pipeline/descriptor.zig");
const ops = @import("../../compute/ops.zig");
const queue = @import("../../device/queue.zig");
const test_exec = @import("test_exec_helper.zig");

// Helper to create a test tensor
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

    const src_array = @as([ggml.GGML_MAX_SRC]?*ggml.ggml_tensor_struct, @splat(null));

    tensor.* = ggml.ggml_tensor_struct{
        .type_ = type_,
        .buffer = null,
        .dims = dims,
        .strides = .{ stride0, stride1, stride2, stride3 },
        .op = .NONE,
        .op_params = @as([(ggml.GGML_MAX_OP_PARAMS / @sizeOf(i32))]i32, @splat(0)),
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

// Helper to fill f32 tensor with values
fn fillTensorF32(tensor: *ggml.ggml_tensor_struct, allocator: std.mem.Allocator, values: []const f32) !void {
    const num_elements = @as(usize, @intCast(tensor.dims[0] * tensor.dims[1] * tensor.dims[2] * tensor.dims[3]));
    const data = try allocator.alloc(f32, num_elements);

    for (data, 0..) |*elem, i| {
        elem.* = if (i < values.len) values[i] else 0.0;
    }

    tensor.data = @ptrCast(data.ptr);
}

// Helper to fill f32 tensor with constant value
fn fillTensorF32Const(tensor: *ggml.ggml_tensor_struct, allocator: std.mem.Allocator, value: f32) !void {
    const num_elements = @as(usize, @intCast(tensor.dims[0] * tensor.dims[1] * tensor.dims[2] * tensor.dims[3]));
    const data = try allocator.alloc(f32, num_elements);

    for (data) |*elem| {
        elem.* = value;
    }

    tensor.data = @ptrCast(data.ptr);
}

fn f32ToBf16(value: f32) u16 {
    const bits: u32 = @bitCast(value);
    const round_to_even = @as(u32, 0x7fff) + ((bits >> 16) & 1);
    return @truncate((bits + round_to_even) >> 16);
}

fn fillTensorBf16(tensor: *ggml.ggml_tensor_struct, allocator: std.mem.Allocator, values: []const f32) !void {
    const num_elements = @as(usize, @intCast(tensor.dims[0] * tensor.dims[1] * tensor.dims[2] * tensor.dims[3]));
    const data = try allocator.alloc(u16, num_elements);

    for (data, 0..) |*elem, i| {
        elem.* = f32ToBf16(if (i < values.len) values[i] else 0.0);
    }

    tensor.data = @ptrCast(data.ptr);
}

fn freeTensorF32Data(allocator: std.mem.Allocator, tensor: *ggml.ggml_tensor_struct, len: usize) void {
    allocator.free(@as([*]f32, @ptrCast(@alignCast(tensor.data.?)))[0..len]);
}

fn freeTensorBf16Data(allocator: std.mem.Allocator, tensor: *ggml.ggml_tensor_struct, len: usize) void {
    allocator.free(@as([*]u16, @ptrCast(@alignCast(tensor.data.?)))[0..len]);
}

fn setTensorParamF32(tensor: *ggml.ggml_tensor_struct, index: usize, value: f32) void {
    tensor.op_params[index] = @bitCast(value);
}

fn ensureTestBufferContext(
    allocator: std.mem.Allocator,
    dev: *device_mod.VkDevice,
) !*buffer_context.BufferContext {
    if (buffer_context.getGlobalContext() == null) {
        buffer_context.initGlobalContext(allocator, dev) catch return error.SkipZigTest;
    }
    _ = buffer_context.setActiveDevice(dev.idx);
    return buffer_context.getGlobalContext() orelse return error.SkipZigTest;
}

// Helper to read back f32 tensor data - uses staging buffer for device-local memory
fn readTensorF32(tensor: *ggml.ggml_tensor_struct, ctx: *buffer_context.BufferContext) ![]f32 {
    const buf = ctx.getTensorBuffer(tensor) orelse return error.BufferNotFound;

    const num_elements = @as(usize, @intCast(tensor.dims[0] * tensor.dims[1] * tensor.dims[2] * tensor.dims[3]));
    const data_size = num_elements * @sizeOf(f32);

    const result = try std.testing.allocator.alloc(f32, num_elements);
    errdefer std.testing.allocator.free(result);

    const base_off: u64 = ctx.getTensorOffset(tensor);
    const dst_bytes = std.mem.sliceAsBytes(result);

    // Use bufferRead which handles staging automatically for device-local memory
    buffer.bufferRead(buf, base_off, dst_bytes.ptr, @intCast(data_size)) catch |err| {
        std.debug.print("bufferRead failed: {}\n", .{err});
        return error.ReadFailed;
    };

    return result;
}

fn readTensorI32(tensor: *ggml.ggml_tensor_struct, ctx: *buffer_context.BufferContext) ![]i32 {
    const buf = ctx.getTensorBuffer(tensor) orelse return error.BufferNotFound;

    const num_elements = @as(usize, @intCast(tensor.dims[0] * tensor.dims[1] * tensor.dims[2] * tensor.dims[3]));
    const data_size = num_elements * @sizeOf(i32);

    const result = try std.testing.allocator.alloc(i32, num_elements);
    errdefer std.testing.allocator.free(result);

    const base_off: u64 = ctx.getTensorOffset(tensor);
    const dst_bytes = std.mem.sliceAsBytes(result);
    buffer.bufferRead(buf, base_off, dst_bytes.ptr, @intCast(data_size)) catch {
        return error.ReadFailed;
    };

    return result;
}

fn sortI32(values: []i32) void {
    var i: usize = 0;
    while (i < values.len) : (i += 1) {
        var j = i + 1;
        while (j < values.len) : (j += 1) {
            if (values[j] < values[i]) {
                std.mem.swap(i32, &values[i], &values[j]);
            }
        }
    }
}

test "op_execution: ADD operation with real data" {
    const allocator = std.testing.allocator;

    // Initialize backend
    try instance.instanceInit(allocator);
    defer instance.instanceDeinit();

    _ = try backend.getRegistry(allocator);
    defer backend.deinitRegistry();

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
    const ctx = try ensureTestBufferContext(allocator, dev);

    // Create input tensors: a = [1, 2, 3, 4], b = [10, 20, 30, 40]
    const tensor_a = try createTensor(allocator, .F32, .{ 4, 1, 1, 1 });
    defer allocator.destroy(tensor_a);
    try fillTensorF32(tensor_a, allocator, &[_]f32{ 1.0, 2.0, 3.0, 4.0 });
    defer freeTensorF32Data(allocator, tensor_a, 4);

    const tensor_b = try createTensor(allocator, .F32, .{ 4, 1, 1, 1 });
    defer allocator.destroy(tensor_b);
    try fillTensorF32(tensor_b, allocator, &[_]f32{ 10.0, 20.0, 30.0, 40.0 });
    defer freeTensorF32Data(allocator, tensor_b, 4);

    const tensor_c = try createTensor(allocator, .F32, .{ 4, 1, 1, 1 });
    defer allocator.destroy(tensor_c);

    // Allocate and upload buffers
    _ = try ctx.allocateAndUpload(tensor_a);
    _ = try ctx.allocateAndUpload(tensor_b);
    _ = try ctx.allocateForTensor(tensor_c);

    // Execute ADD operation using test helper
    var exec_ctx = try test_exec.TestExecutionContext.init(allocator);
    defer exec_ctx.deinit();

    try exec_ctx.executeBinaryOp(.add, tensor_a, tensor_b, tensor_c);

    // Read back result and verify: c[i] = a[i] + b[i]
    const result = try readTensorF32(tensor_c, ctx);
    defer allocator.free(result);

    // Expected: [11, 22, 33, 44]
    try std.testing.expectApproxEqAbs(@as(f32, 11.0), result[0], 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 22.0), result[1], 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 33.0), result[2], 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 44.0), result[3], 0.001);
}

test "op_execution: MUL operation with real data" {
    const allocator = std.testing.allocator;

    try instance.instanceInit(allocator);
    defer instance.instanceDeinit();

    _ = try backend.getRegistry(allocator);
    defer backend.deinitRegistry();

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
    const ctx = try ensureTestBufferContext(allocator, dev);

    // Create input tensors: a = [2, 3, 4, 5], b = [10, 10, 10, 10]
    const tensor_a = try createTensor(allocator, .F32, .{ 4, 1, 1, 1 });
    defer allocator.destroy(tensor_a);
    try fillTensorF32(tensor_a, allocator, &[_]f32{ 2.0, 3.0, 4.0, 5.0 });
    defer freeTensorF32Data(allocator, tensor_a, 4);

    const tensor_b = try createTensor(allocator, .F32, .{ 4, 1, 1, 1 });
    defer allocator.destroy(tensor_b);
    try fillTensorF32Const(tensor_b, allocator, 10.0);
    defer freeTensorF32Data(allocator, tensor_b, 4);

    const tensor_c = try createTensor(allocator, .F32, .{ 4, 1, 1, 1 });
    defer allocator.destroy(tensor_c);

    // Allocate and upload
    _ = try ctx.allocateAndUpload(tensor_a);
    _ = try ctx.allocateAndUpload(tensor_b);
    _ = try ctx.allocateForTensor(tensor_c);

    // Execute MUL operation
    var exec_ctx = try test_exec.TestExecutionContext.init(allocator);
    defer exec_ctx.deinit();

    try exec_ctx.executeBinaryOp(.mul, tensor_a, tensor_b, tensor_c);

    // Read back and verify: c[i] = a[i] * b[i]
    const result = try readTensorF32(tensor_c, ctx);
    defer allocator.free(result);

    // Expected: [20, 30, 40, 50]
    try std.testing.expectApproxEqAbs(@as(f32, 20.0), result[0], 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 30.0), result[1], 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 40.0), result[2], 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 50.0), result[3], 0.001);
}

test "op_execution: Qwen4 F32 MUL BF16 broadcast weights" {
    const allocator = std.testing.allocator;

    try instance.instanceInit(allocator);
    defer instance.instanceDeinit();

    _ = try backend.getRegistry(allocator);
    defer backend.deinitRegistry();

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
    const ctx = try ensureTestBufferContext(allocator, dev);

    const tensor_a = try createTensor(allocator, .F32, .{ 4, 3, 1, 1 });
    defer allocator.destroy(tensor_a);
    try fillTensorF32(tensor_a, allocator, &.{ 2, 3, 4, 5, 1, 2, 3, 4, 5, 4, 3, 2 });
    defer freeTensorF32Data(allocator, tensor_a, 12);

    const tensor_b = try createTensor(allocator, .BF16, .{ 4, 1, 1, 1 });
    defer allocator.destroy(tensor_b);
    try fillTensorBf16(tensor_b, allocator, &.{ 10, 20, 30, 40 });
    defer freeTensorBf16Data(allocator, tensor_b, 4);

    const tensor_c = try createTensor(allocator, .F32, .{ 4, 3, 1, 1 });
    defer allocator.destroy(tensor_c);

    _ = try ctx.allocateAndUpload(tensor_a);
    _ = try ctx.allocateAndUpload(tensor_b);
    _ = try ctx.allocateForTensor(tensor_c);

    var exec_ctx = try test_exec.TestExecutionContext.init(allocator);
    defer exec_ctx.deinit();

    try exec_ctx.executeBinaryOp(.mul, tensor_a, tensor_b, tensor_c);

    const result = try readTensorF32(tensor_c, ctx);
    defer allocator.free(result);

    const expected: [12]f32 = .{ 20, 60, 120, 200, 10, 40, 90, 160, 50, 80, 90, 80 };
    for (expected, result) |want, got| {
        try std.testing.expectApproxEqAbs(want, got, 0.001);
    }
}

test "op_execution: SUB operation with real data" {
    const allocator = std.testing.allocator;

    try instance.instanceInit(allocator);
    defer instance.instanceDeinit();

    _ = try backend.getRegistry(allocator);
    defer backend.deinitRegistry();

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
    const ctx = try ensureTestBufferContext(allocator, dev);

    // Create input tensors: a = [100, 50, 30, 20], b = [10, 20, 10, 5]
    const tensor_a = try createTensor(allocator, .F32, .{ 4, 1, 1, 1 });
    defer allocator.destroy(tensor_a);
    try fillTensorF32(tensor_a, allocator, &[_]f32{ 100.0, 50.0, 30.0, 20.0 });
    defer freeTensorF32Data(allocator, tensor_a, 4);

    const tensor_b = try createTensor(allocator, .F32, .{ 4, 1, 1, 1 });
    defer allocator.destroy(tensor_b);
    try fillTensorF32(tensor_b, allocator, &[_]f32{ 10.0, 20.0, 10.0, 5.0 });
    defer freeTensorF32Data(allocator, tensor_b, 4);

    const tensor_c = try createTensor(allocator, .F32, .{ 4, 1, 1, 1 });
    defer allocator.destroy(tensor_c);

    // Allocate and upload
    _ = try ctx.allocateAndUpload(tensor_a);
    _ = try ctx.allocateAndUpload(tensor_b);
    _ = try ctx.allocateForTensor(tensor_c);

    // Execute SUB operation
    var exec_ctx = try test_exec.TestExecutionContext.init(allocator);
    defer exec_ctx.deinit();

    try exec_ctx.executeBinaryOp(.sub, tensor_a, tensor_b, tensor_c);

    // Read back and verify: c[i] = a[i] - b[i]
    const result = try readTensorF32(tensor_c, ctx);
    defer allocator.free(result);

    // Expected: [90, 30, 20, 15]
    try std.testing.expectApproxEqAbs(@as(f32, 90.0), result[0], 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 30.0), result[1], 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 20.0), result[2], 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 15.0), result[3], 0.001);
}

test "op_execution: DIV operation with real data" {
    const allocator = std.testing.allocator;

    try instance.instanceInit(allocator);
    defer instance.instanceDeinit();

    _ = try backend.getRegistry(allocator);
    defer backend.deinitRegistry();

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
    const ctx = try ensureTestBufferContext(allocator, dev);

    // Create input tensors: a = [100, 50, 30, 20], b = [10, 5, 3, 2]
    const tensor_a = try createTensor(allocator, .F32, .{ 4, 1, 1, 1 });
    defer allocator.destroy(tensor_a);
    try fillTensorF32(tensor_a, allocator, &[_]f32{ 100.0, 50.0, 30.0, 20.0 });
    defer freeTensorF32Data(allocator, tensor_a, 4);

    const tensor_b = try createTensor(allocator, .F32, .{ 4, 1, 1, 1 });
    defer allocator.destroy(tensor_b);
    try fillTensorF32(tensor_b, allocator, &[_]f32{ 10.0, 5.0, 3.0, 2.0 });
    defer freeTensorF32Data(allocator, tensor_b, 4);

    const tensor_c = try createTensor(allocator, .F32, .{ 4, 1, 1, 1 });
    defer allocator.destroy(tensor_c);

    // Allocate and upload
    _ = try ctx.allocateAndUpload(tensor_a);
    _ = try ctx.allocateAndUpload(tensor_b);
    _ = try ctx.allocateForTensor(tensor_c);

    // Execute DIV operation
    var exec_ctx = try test_exec.TestExecutionContext.init(allocator);
    defer exec_ctx.deinit();

    try exec_ctx.executeBinaryOp(.div, tensor_a, tensor_b, tensor_c);

    // Read back and verify: c[i] = a[i] / b[i]
    const result = try readTensorF32(tensor_c, ctx);
    defer allocator.free(result);

    // Expected: [10, 10, 10, 10]
    try std.testing.expectApproxEqAbs(@as(f32, 10.0), result[0], 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 10.0), result[1], 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 10.0), result[2], 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 10.0), result[3], 0.001);
}

test "op_execution: SQR unary operation with real data" {
    const allocator = std.testing.allocator;

    try instance.instanceInit(allocator);
    defer instance.instanceDeinit();

    _ = try backend.getRegistry(allocator);
    defer backend.deinitRegistry();

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
    const ctx = try ensureTestBufferContext(allocator, dev);

    // Create input tensor: a = [1, 2, 3, 4]
    const tensor_a = try createTensor(allocator, .F32, .{ 4, 1, 1, 1 });
    defer allocator.destroy(tensor_a);
    try fillTensorF32(tensor_a, allocator, &[_]f32{ 1.0, 2.0, 3.0, 4.0 });
    defer freeTensorF32Data(allocator, tensor_a, 4);

    const tensor_b = try createTensor(allocator, .F32, .{ 4, 1, 1, 1 });
    defer allocator.destroy(tensor_b);

    // Allocate and upload
    _ = try ctx.allocateAndUpload(tensor_a);
    _ = try ctx.allocateForTensor(tensor_b);

    // Execute SQR operation
    var exec_ctx = try test_exec.TestExecutionContext.init(allocator);
    defer exec_ctx.deinit();

    try exec_ctx.executeUnaryOp(.sqr, tensor_a, tensor_b);

    // Read back and verify: b[i] = a[i] * a[i]
    const result = try readTensorF32(tensor_b, ctx);
    defer allocator.free(result);

    // Expected: [1, 4, 9, 16]
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), result[0], 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 4.0), result[1], 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 9.0), result[2], 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 16.0), result[3], 0.001);
}

test "op_execution: SQRT unary operation with real data" {
    const allocator = std.testing.allocator;

    try instance.instanceInit(allocator);
    defer instance.instanceDeinit();

    _ = try backend.getRegistry(allocator);
    defer backend.deinitRegistry();

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
    const ctx = try ensureTestBufferContext(allocator, dev);

    // Create input tensor: a = [1, 4, 9, 16]
    const tensor_a = try createTensor(allocator, .F32, .{ 4, 1, 1, 1 });
    defer allocator.destroy(tensor_a);
    try fillTensorF32(tensor_a, allocator, &[_]f32{ 1.0, 4.0, 9.0, 16.0 });
    defer freeTensorF32Data(allocator, tensor_a, 4);

    const tensor_b = try createTensor(allocator, .F32, .{ 4, 1, 1, 1 });
    defer allocator.destroy(tensor_b);

    // Allocate and upload
    _ = try ctx.allocateAndUpload(tensor_a);
    _ = try ctx.allocateForTensor(tensor_b);

    // Execute SQRT operation
    var exec_ctx = try test_exec.TestExecutionContext.init(allocator);
    defer exec_ctx.deinit();

    try exec_ctx.executeUnaryOp(.sqrt, tensor_a, tensor_b);

    // Read back and verify: b[i] = sqrt(a[i])
    const result = try readTensorF32(tensor_b, ctx);
    defer allocator.free(result);

    // Expected: [1, 2, 3, 4]
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), result[0], 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), result[1], 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 3.0), result[2], 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 4.0), result[3], 0.001);
}

test "op_execution: SIN unary operation with real data" {
    const allocator = std.testing.allocator;

    try instance.instanceInit(allocator);
    defer instance.instanceDeinit();

    _ = try backend.getRegistry(allocator);
    defer backend.deinitRegistry();

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
    const ctx = try ensureTestBufferContext(allocator, dev);

    // Create input tensor: a = [0, π/6, π/4, π/2]
    const tensor_a = try createTensor(allocator, .F32, .{ 4, 1, 1, 1 });
    defer allocator.destroy(tensor_a);
    const pi = std.math.pi;
    try fillTensorF32(tensor_a, allocator, &[_]f32{ 0.0, pi / 6.0, pi / 4.0, pi / 2.0 });
    defer freeTensorF32Data(allocator, tensor_a, 4);

    const tensor_b = try createTensor(allocator, .F32, .{ 4, 1, 1, 1 });
    defer allocator.destroy(tensor_b);

    // Allocate and upload
    _ = try ctx.allocateAndUpload(tensor_a);
    _ = try ctx.allocateForTensor(tensor_b);

    // Execute SIN operation
    var exec_ctx = try test_exec.TestExecutionContext.init(allocator);
    defer exec_ctx.deinit();

    try exec_ctx.executeUnaryOp(.sin, tensor_a, tensor_b);

    // Read back and verify: b[i] = sin(a[i])
    const result = try readTensorF32(tensor_b, ctx);
    defer allocator.free(result);

    // Expected: [0, 0.5, √2/2 ≈ 0.707, 1]
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), result[0], 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), result[1], 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 0.707106781), result[2], 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), result[3], 0.001);
}

test "op_execution: COS unary operation with real data" {
    const allocator = std.testing.allocator;

    try instance.instanceInit(allocator);
    defer instance.instanceDeinit();

    _ = try backend.getRegistry(allocator);
    defer backend.deinitRegistry();

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
    const ctx = try ensureTestBufferContext(allocator, dev);

    // Create input tensor: a = [0, π/3, π/2, π]
    const tensor_a = try createTensor(allocator, .F32, .{ 4, 1, 1, 1 });
    defer allocator.destroy(tensor_a);
    const pi = std.math.pi;
    try fillTensorF32(tensor_a, allocator, &[_]f32{ 0.0, pi / 3.0, pi / 2.0, pi });
    defer freeTensorF32Data(allocator, tensor_a, 4);

    const tensor_b = try createTensor(allocator, .F32, .{ 4, 1, 1, 1 });
    defer allocator.destroy(tensor_b);

    // Allocate and upload
    _ = try ctx.allocateAndUpload(tensor_a);
    _ = try ctx.allocateForTensor(tensor_b);

    // Execute COS operation
    var exec_ctx = try test_exec.TestExecutionContext.init(allocator);
    defer exec_ctx.deinit();

    try exec_ctx.executeUnaryOp(.cos, tensor_a, tensor_b);

    // Read back and verify: b[i] = cos(a[i])
    const result = try readTensorF32(tensor_b, ctx);
    defer allocator.free(result);

    // Expected: [1, 0.5, 0, -1]
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), result[0], 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), result[1], 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), result[2], 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, -1.0), result[3], 0.001);
}

test "op_execution: LOG unary operation with real data" {
    const allocator = std.testing.allocator;

    try instance.instanceInit(allocator);
    defer instance.instanceDeinit();

    _ = try backend.getRegistry(allocator);
    defer backend.deinitRegistry();

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
    const ctx = try ensureTestBufferContext(allocator, dev);

    // Create input tensor: a = [1, e, e², e³]
    const tensor_a = try createTensor(allocator, .F32, .{ 4, 1, 1, 1 });
    defer allocator.destroy(tensor_a);
    const e = std.math.e;
    try fillTensorF32(tensor_a, allocator, &[_]f32{ 1.0, e, e * e, e * e * e });
    defer freeTensorF32Data(allocator, tensor_a, 4);

    const tensor_b = try createTensor(allocator, .F32, .{ 4, 1, 1, 1 });
    defer allocator.destroy(tensor_b);

    // Allocate and upload
    _ = try ctx.allocateAndUpload(tensor_a);
    _ = try ctx.allocateForTensor(tensor_b);

    // Execute LOG operation
    var exec_ctx = try test_exec.TestExecutionContext.init(allocator);
    defer exec_ctx.deinit();

    try exec_ctx.executeUnaryOp(.log, tensor_a, tensor_b);

    // Read back and verify: b[i] = ln(a[i])
    const result = try readTensorF32(tensor_b, ctx);
    defer allocator.free(result);

    // Expected: [0, 1, 2, 3]
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), result[0], 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), result[1], 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), result[2], 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 3.0), result[3], 0.001);
}

test "op_execution: SCALE unary operation with parameter" {
    const allocator = std.testing.allocator;

    try instance.instanceInit(allocator);
    defer instance.instanceDeinit();

    _ = try backend.getRegistry(allocator);
    defer backend.deinitRegistry();

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
    const ctx = try ensureTestBufferContext(allocator, dev);

    // Create input tensor: a = [1, 2, 3, 4]
    const tensor_a = try createTensor(allocator, .F32, .{ 4, 1, 1, 1 });
    defer allocator.destroy(tensor_a);
    try fillTensorF32(tensor_a, allocator, &[_]f32{ 1.0, 2.0, 3.0, 4.0 });
    defer freeTensorF32Data(allocator, tensor_a, 4);

    const tensor_b = try createTensor(allocator, .F32, .{ 4, 1, 1, 1 });
    defer allocator.destroy(tensor_b);

    // Allocate and upload
    _ = try ctx.allocateAndUpload(tensor_a);
    _ = try ctx.allocateForTensor(tensor_b);

    // Execute SCALE operation with scale factor = 10.0
    var exec_ctx = try test_exec.TestExecutionContext.init(allocator);
    defer exec_ctx.deinit();

    try exec_ctx.executeUnaryOpWithParams(.scale, tensor_a, tensor_b, 10.0, 0.0);

    // Read back and verify: b[i] = a[i] * 10.0
    const result = try readTensorF32(tensor_b, ctx);
    defer allocator.free(result);

    // Expected: [10, 20, 30, 40]
    try std.testing.expectApproxEqAbs(@as(f32, 10.0), result[0], 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 20.0), result[1], 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 30.0), result[2], 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 40.0), result[3], 0.001);
}

test "op_execution: CLAMP unary operation with min/max" {
    const allocator = std.testing.allocator;

    try instance.instanceInit(allocator);
    defer instance.instanceDeinit();

    _ = try backend.getRegistry(allocator);
    defer backend.deinitRegistry();

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
    const ctx = try ensureTestBufferContext(allocator, dev);

    // Create input tensor: a = [-5, 0, 5, 15]
    const tensor_a = try createTensor(allocator, .F32, .{ 4, 1, 1, 1 });
    defer allocator.destroy(tensor_a);
    try fillTensorF32(tensor_a, allocator, &[_]f32{ -5.0, 0.0, 5.0, 15.0 });
    defer freeTensorF32Data(allocator, tensor_a, 4);

    const tensor_b = try createTensor(allocator, .F32, .{ 4, 1, 1, 1 });
    defer allocator.destroy(tensor_b);

    // Allocate and upload
    _ = try ctx.allocateAndUpload(tensor_a);
    _ = try ctx.allocateForTensor(tensor_b);

    // Execute CLAMP operation with min=0.0, max=10.0
    var exec_ctx = try test_exec.TestExecutionContext.init(allocator);
    defer exec_ctx.deinit();

    try exec_ctx.executeUnaryOpWithParams(.clamp, tensor_a, tensor_b, 0.0, 10.0);

    // Read back and verify: b[i] = clamp(a[i], 0.0, 10.0)
    const result = try readTensorF32(tensor_b, ctx);
    defer allocator.free(result);

    // Expected: [0, 0, 5, 10] (clamped to [0, 10])
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), result[0], 0.001); // -5 clamped to 0
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), result[1], 0.001); // 0 stays 0
    try std.testing.expectApproxEqAbs(@as(f32, 5.0), result[2], 0.001); // 5 stays 5
    try std.testing.expectApproxEqAbs(@as(f32, 10.0), result[3], 0.001); // 15 clamped to 10
}

test "op_execution: ADD with large tensor (1024 elements)" {
    const allocator = std.testing.allocator;

    try instance.instanceInit(allocator);
    defer instance.instanceDeinit();

    _ = try backend.getRegistry(allocator);
    defer backend.deinitRegistry();

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
    const ctx = try ensureTestBufferContext(allocator, dev);

    // Create large 1D tensors (1024 elements)
    const tensor_a = try createTensor(allocator, .F32, .{ 1024, 1, 1, 1 });
    defer allocator.destroy(tensor_a);

    // Fill with sequential values
    const data_a = try allocator.alloc(f32, 1024);
    for (data_a, 0..) |*elem, i| {
        elem.* = @floatFromInt(i);
    }
    tensor_a.data = @ptrCast(data_a.ptr);
    defer allocator.free(data_a);

    const tensor_b = try createTensor(allocator, .F32, .{ 1024, 1, 1, 1 });
    defer allocator.destroy(tensor_b);

    // Fill with constant 100
    const data_b = try allocator.alloc(f32, 1024);
    for (data_b) |*elem| {
        elem.* = 100.0;
    }
    tensor_b.data = @ptrCast(data_b.ptr);
    defer allocator.free(data_b);

    const tensor_c = try createTensor(allocator, .F32, .{ 1024, 1, 1, 1 });
    defer allocator.destroy(tensor_c);

    // Allocate and upload
    _ = try ctx.allocateAndUpload(tensor_a);
    _ = try ctx.allocateAndUpload(tensor_b);
    _ = try ctx.allocateForTensor(tensor_c);

    // Execute ADD operation
    var exec_ctx = try test_exec.TestExecutionContext.init(allocator);
    defer exec_ctx.deinit();

    try exec_ctx.executeBinaryOp(.add, tensor_a, tensor_b, tensor_c);

    // Read back and verify sample values
    const result = try readTensorF32(tensor_c, ctx);
    defer allocator.free(result);

    // Verify: result[i] = i + 100
    try std.testing.expectApproxEqAbs(@as(f32, 100.0), result[0], 0.001); // 0 + 100
    try std.testing.expectApproxEqAbs(@as(f32, 199.0), result[99], 0.001); // 99 + 100
    try std.testing.expectApproxEqAbs(@as(f32, 612.0), result[512], 0.001); // 512 + 100
    try std.testing.expectApproxEqAbs(@as(f32, 1123.0), result[1023], 0.001); // 1023 + 100
}

test "op_execution: buffer data upload verification" {
    const allocator = std.testing.allocator;

    try instance.instanceInit(allocator);
    defer instance.instanceDeinit();

    _ = try backend.getRegistry(allocator);
    defer backend.deinitRegistry();

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
    const ctx = try ensureTestBufferContext(allocator, dev);

    // Create and fill tensor
    const tensor = try createTensor(allocator, .F32, .{ 4, 1, 1, 1 });
    defer allocator.destroy(tensor);
    try fillTensorF32(tensor, allocator, &[_]f32{ 1.5, 2.5, 3.5, 4.5 });
    defer freeTensorF32Data(allocator, tensor, 4);

    // Upload to GPU
    const buf = try ctx.allocateAndUpload(tensor);
    try std.testing.expect(buf.size >= 16); // At least 4 floats

    // If host-visible, read back and verify
    if (buf.isHostVisible()) {
        const readback = try readTensorF32(tensor, ctx);
        defer allocator.free(readback);

        try std.testing.expectApproxEqAbs(@as(f32, 1.5), readback[0], 0.001);
        try std.testing.expectApproxEqAbs(@as(f32, 2.5), readback[1], 0.001);
        try std.testing.expectApproxEqAbs(@as(f32, 3.5), readback[2], 0.001);
        try std.testing.expectApproxEqAbs(@as(f32, 4.5), readback[3], 0.001);
    }
}

test "op_execution: multiple buffers in single context" {
    const allocator = std.testing.allocator;

    try instance.instanceInit(allocator);
    defer instance.instanceDeinit();

    _ = try backend.getRegistry(allocator);
    defer backend.deinitRegistry();

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
    const ctx = try ensureTestBufferContext(allocator, dev);

    // Create multiple tensors with different sizes
    const t1 = try createTensor(allocator, .F32, .{ 8, 1, 1, 1 });
    defer allocator.destroy(t1);
    try fillTensorF32Const(t1, allocator, 1.0);
    defer freeTensorF32Data(allocator, t1, 8);

    const t2 = try createTensor(allocator, .F32, .{ 16, 1, 1, 1 });
    defer allocator.destroy(t2);
    try fillTensorF32Const(t2, allocator, 2.0);
    defer freeTensorF32Data(allocator, t2, 16);

    const t3 = try createTensor(allocator, .F32, .{ 32, 1, 1, 1 });
    defer allocator.destroy(t3);
    try fillTensorF32Const(t3, allocator, 3.0);
    defer freeTensorF32Data(allocator, t3, 32);

    // Allocate all
    _ = try ctx.allocateAndUpload(t1);
    _ = try ctx.allocateAndUpload(t2);
    _ = try ctx.allocateAndUpload(t3);

    // Verify all are tracked
    const stats = ctx.getStats();
    try std.testing.expect(stats.buffer_count >= 3);
    try std.testing.expect(stats.total_allocated >= (8 + 16 + 32) * 4); // At least the data size
}

test "op_execution: tensor with 2D shape" {
    const allocator = std.testing.allocator;

    try instance.instanceInit(allocator);
    defer instance.instanceDeinit();

    _ = try backend.getRegistry(allocator);
    defer backend.deinitRegistry();

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
    const ctx = try ensureTestBufferContext(allocator, dev);

    // Create 4x4 matrix
    const tensor = try createTensor(allocator, .F32, .{ 4, 4, 1, 1 });
    defer allocator.destroy(tensor);

    // Fill with sequential values: 0, 1, 2, ..., 15
    const data = try allocator.alloc(f32, 16);
    for (data, 0..) |*elem, i| {
        elem.* = @floatFromInt(i);
    }
    tensor.data = @ptrCast(data.ptr);
    defer allocator.free(data);

    // Upload
    const buf = try ctx.allocateAndUpload(tensor);
    try std.testing.expect(buf.size >= 64); // At least 16 floats

    // Verify allocation
    try std.testing.expect(ctx.hasTensorBuffer(tensor));
}

test "op_execution: test helper initialization" {
    const allocator = std.testing.allocator;

    try instance.instanceInit(allocator);
    defer instance.instanceDeinit();

    _ = try backend.getRegistry(allocator);
    defer backend.deinitRegistry();

    // Initialize test execution helper
    var exec_ctx = try test_exec.TestExecutionContext.init(allocator);
    defer exec_ctx.deinit();

    try std.testing.expect(exec_ctx.descriptor_pool != null);
    try std.testing.expect(exec_ctx.descriptor_set_layout != null);
    try std.testing.expect(buffer_context.getGlobalContext() == exec_ctx.buffer_ctx);
}

test "op_execution: ADD with 2D matrix (4x4)" {
    const allocator = std.testing.allocator;

    try instance.instanceInit(allocator);
    defer instance.instanceDeinit();

    _ = try backend.getRegistry(allocator);
    defer backend.deinitRegistry();

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
    const ctx = try ensureTestBufferContext(allocator, dev);

    // Create 4x4 matrices
    const tensor_a = try createTensor(allocator, .F32, .{ 4, 4, 1, 1 });
    defer allocator.destroy(tensor_a);

    // Fill matrix A with sequential values: 0, 1, 2, ..., 15
    const data_a = try allocator.alloc(f32, 16);
    for (data_a, 0..) |*elem, i| {
        elem.* = @floatFromInt(i);
    }
    tensor_a.data = @ptrCast(data_a.ptr);
    defer allocator.free(data_a);

    const tensor_b = try createTensor(allocator, .F32, .{ 4, 4, 1, 1 });
    defer allocator.destroy(tensor_b);

    // Fill matrix B with constant 10
    const data_b = try allocator.alloc(f32, 16);
    for (data_b) |*elem| {
        elem.* = 10.0;
    }
    tensor_b.data = @ptrCast(data_b.ptr);
    defer allocator.free(data_b);

    const tensor_c = try createTensor(allocator, .F32, .{ 4, 4, 1, 1 });
    defer allocator.destroy(tensor_c);

    // Allocate and upload
    _ = try ctx.allocateAndUpload(tensor_a);
    _ = try ctx.allocateAndUpload(tensor_b);
    _ = try ctx.allocateForTensor(tensor_c);

    // Execute ADD operation
    var exec_ctx = try test_exec.TestExecutionContext.init(allocator);
    defer exec_ctx.deinit();

    try exec_ctx.executeBinaryOp(.add, tensor_a, tensor_b, tensor_c);

    // Read back and verify: c[i] = a[i] + 10
    const result = try readTensorF32(tensor_c, ctx);
    defer allocator.free(result);

    // Expected: [10, 11, 12, 13, 14, 15, ..., 25]
    for (result, 0..) |val, i| {
        const expected: f32 = @as(f32, @floatFromInt(i)) + 10.0;
        try std.testing.expectApproxEqAbs(expected, val, 0.001);
    }
}

test "op_execution: GELU activation function" {
    const allocator = std.testing.allocator;
    var gpa = std.heap.DebugAllocator(.{}){};
    defer _ = gpa.deinit();

    // Initialize backend
    try instance.instanceInit(allocator);
    defer instance.instanceDeinit();

    _ = try backend.getRegistry(allocator);
    defer backend.deinitRegistry();

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
    const ctx = try ensureTestBufferContext(allocator, dev);

    // Create tensors: GELU(x) = x * Φ(x) where Φ is the CDF of standard normal distribution
    // Approximate: GELU(x) ≈ 0.5 * x * (1 + tanh(sqrt(2/π) * (x + 0.044715 * x^3)))
    const tensor_a = try createTensor(allocator, .F32, .{ 4, 1, 1, 1 });
    defer allocator.destroy(tensor_a);

    // Test inputs: [-2.0, -1.0, 0.0, 1.0]
    const data_a = try allocator.alloc(f32, 4);
    data_a[0] = -2.0; // GELU(-2) ≈ -0.0454
    data_a[1] = -1.0; // GELU(-1) ≈ -0.1588
    data_a[2] = 0.0; // GELU(0) = 0
    data_a[3] = 1.0; // GELU(1) ≈ 0.8413
    tensor_a.data = @ptrCast(data_a.ptr);
    defer allocator.free(data_a);

    const tensor_b = try createTensor(allocator, .F32, .{ 4, 1, 1, 1 });
    defer allocator.destroy(tensor_b);

    // Allocate and upload
    _ = try ctx.allocateAndUpload(tensor_a);
    _ = try ctx.allocateForTensor(tensor_b);

    // Execute GELU operation
    var exec_ctx = try test_exec.TestExecutionContext.init(allocator);
    defer exec_ctx.deinit();

    try exec_ctx.executeUnaryElementwiseOp(.gelu, tensor_a, tensor_b);

    // Read back and verify
    const result = try readTensorF32(tensor_b, ctx);
    defer allocator.free(result);

    // Expected GELU values (using standard GELU approximation)
    const expected = [_]f32{
        -0.0454, // GELU(-2.0)
        -0.1588, // GELU(-1.0)
        0.0, // GELU(0.0)
        0.8413, // GELU(1.0)
    };

    for (result, expected) |val, exp| {
        try std.testing.expectApproxEqAbs(exp, val, 0.01); // Higher tolerance for approximation
    }
}

test "op_execution: SILU (Swish) activation function" {
    const allocator = std.testing.allocator;
    var gpa = std.heap.DebugAllocator(.{}){};
    defer _ = gpa.deinit();

    // Initialize backend
    try instance.instanceInit(allocator);
    defer instance.instanceDeinit();

    _ = try backend.getRegistry(allocator);
    defer backend.deinitRegistry();

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
    const ctx = try ensureTestBufferContext(allocator, dev);

    // Create tensors: SILU(x) = x * sigmoid(x) = x / (1 + e^(-x))
    const tensor_a = try createTensor(allocator, .F32, .{ 4, 1, 1, 1 });
    defer allocator.destroy(tensor_a);

    // Test inputs: [-2.0, -1.0, 0.0, 2.0]
    const data_a = try allocator.alloc(f32, 4);
    data_a[0] = -2.0; // SILU(-2) ≈ -0.2384
    data_a[1] = -1.0; // SILU(-1) ≈ -0.2689
    data_a[2] = 0.0; // SILU(0) = 0
    data_a[3] = 2.0; // SILU(2) ≈ 1.7616
    tensor_a.data = @ptrCast(data_a.ptr);
    defer allocator.free(data_a);

    const tensor_b = try createTensor(allocator, .F32, .{ 4, 1, 1, 1 });
    defer allocator.destroy(tensor_b);

    // Allocate and upload
    _ = try ctx.allocateAndUpload(tensor_a);
    _ = try ctx.allocateForTensor(tensor_b);

    // Execute SILU operation
    var exec_ctx = try test_exec.TestExecutionContext.init(allocator);
    defer exec_ctx.deinit();

    try exec_ctx.executeUnaryElementwiseOp(.silu, tensor_a, tensor_b);

    // Read back and verify
    const result = try readTensorF32(tensor_b, ctx);
    defer allocator.free(result);

    // Expected SILU values
    const expected = [_]f32{
        -0.2384, // SILU(-2.0)
        -0.2689, // SILU(-1.0)
        0.0, // SILU(0.0)
        1.7616, // SILU(2.0)
    };

    for (result, expected) |val, exp| {
        try std.testing.expectApproxEqAbs(exp, val, 0.01);
    }
}

test "op_execution: RELU activation function" {
    const allocator = std.testing.allocator;
    var gpa = std.heap.DebugAllocator(.{}){};
    defer _ = gpa.deinit();

    // Initialize backend
    try instance.instanceInit(allocator);
    defer instance.instanceDeinit();

    _ = try backend.getRegistry(allocator);
    defer backend.deinitRegistry();

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
    const ctx = try ensureTestBufferContext(allocator, dev);

    // Create tensors: RELU(x) = max(0, x)
    const tensor_a = try createTensor(allocator, .F32, .{ 6, 1, 1, 1 });
    defer allocator.destroy(tensor_a);

    // Test inputs: [-5.0, -2.0, -0.5, 0.0, 1.5, 3.0]
    const data_a = try allocator.alloc(f32, 6);
    data_a[0] = -5.0;
    data_a[1] = -2.0;
    data_a[2] = -0.5;
    data_a[3] = 0.0;
    data_a[4] = 1.5;
    data_a[5] = 3.0;
    tensor_a.data = @ptrCast(data_a.ptr);
    defer allocator.free(data_a);

    const tensor_b = try createTensor(allocator, .F32, .{ 6, 1, 1, 1 });
    defer allocator.destroy(tensor_b);

    // Allocate and upload
    _ = try ctx.allocateAndUpload(tensor_a);
    _ = try ctx.allocateForTensor(tensor_b);

    // Execute RELU operation
    var exec_ctx = try test_exec.TestExecutionContext.init(allocator);
    defer exec_ctx.deinit();

    try exec_ctx.executeUnaryElementwiseOp(.relu, tensor_a, tensor_b);

    // Read back and verify
    const result = try readTensorF32(tensor_b, ctx);
    defer allocator.free(result);

    // Expected RELU values (max(0, x))
    const expected = [_]f32{
        0.0, // RELU(-5.0) = 0
        0.0, // RELU(-2.0) = 0
        0.0, // RELU(-0.5) = 0
        0.0, // RELU(0.0) = 0
        1.5, // RELU(1.5) = 1.5
        3.0, // RELU(3.0) = 3.0
    };

    for (result, expected) |val, exp| {
        try std.testing.expectApproxEqAbs(exp, val, 0.001);
    }
}

test "op_execution: TANH activation function" {
    const allocator = std.testing.allocator;
    var gpa = std.heap.DebugAllocator(.{}){};
    defer _ = gpa.deinit();

    // Initialize backend
    try instance.instanceInit(allocator);
    defer instance.instanceDeinit();

    _ = try backend.getRegistry(allocator);
    defer backend.deinitRegistry();

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
    const ctx = try ensureTestBufferContext(allocator, dev);

    // Create tensors: TANH(x) = (e^x - e^(-x)) / (e^x + e^(-x))
    const tensor_a = try createTensor(allocator, .F32, .{ 5, 1, 1, 1 });
    defer allocator.destroy(tensor_a);

    // Test inputs: [-2.0, -1.0, 0.0, 1.0, 2.0]
    const data_a = try allocator.alloc(f32, 5);
    data_a[0] = -2.0; // tanh(-2) ≈ -0.9640
    data_a[1] = -1.0; // tanh(-1) ≈ -0.7616
    data_a[2] = 0.0; // tanh(0) = 0
    data_a[3] = 1.0; // tanh(1) ≈ 0.7616
    data_a[4] = 2.0; // tanh(2) ≈ 0.9640
    tensor_a.data = @ptrCast(data_a.ptr);
    defer allocator.free(data_a);

    const tensor_b = try createTensor(allocator, .F32, .{ 5, 1, 1, 1 });
    defer allocator.destroy(tensor_b);

    // Allocate and upload
    _ = try ctx.allocateAndUpload(tensor_a);
    _ = try ctx.allocateForTensor(tensor_b);

    // Execute TANH operation
    var exec_ctx = try test_exec.TestExecutionContext.init(allocator);
    defer exec_ctx.deinit();

    try exec_ctx.executeUnaryElementwiseOp(.tanh, tensor_a, tensor_b);

    // Read back and verify
    const result = try readTensorF32(tensor_b, ctx);
    defer allocator.free(result);

    // Expected TANH values
    const expected = [_]f32{
        -0.9640, // tanh(-2.0)
        -0.7616, // tanh(-1.0)
        0.0, // tanh(0.0)
        0.7616, // tanh(1.0)
        0.9640, // tanh(2.0)
    };

    for (result, expected) |val, exp| {
        try std.testing.expectApproxEqAbs(exp, val, 0.01);
    }
}

test "op_execution: ABS (absolute value) unary operation" {
    const allocator = std.testing.allocator;
    var gpa = std.heap.DebugAllocator(.{}){};
    defer _ = gpa.deinit();

    // Initialize backend
    try instance.instanceInit(allocator);
    defer instance.instanceDeinit();

    _ = try backend.getRegistry(allocator);
    defer backend.deinitRegistry();

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
    const ctx = try ensureTestBufferContext(allocator, dev);

    // Create tensors: ABS(x) = |x|
    const tensor_a = try createTensor(allocator, .F32, .{ 6, 1, 1, 1 });
    defer allocator.destroy(tensor_a);

    // Test inputs: [-5.5, -2.0, -0.1, 0.0, 1.5, 3.7]
    const data_a = try allocator.alloc(f32, 6);
    data_a[0] = -5.5;
    data_a[1] = -2.0;
    data_a[2] = -0.1;
    data_a[3] = 0.0;
    data_a[4] = 1.5;
    data_a[5] = 3.7;
    tensor_a.data = @ptrCast(data_a.ptr);
    defer allocator.free(data_a);

    const tensor_b = try createTensor(allocator, .F32, .{ 6, 1, 1, 1 });
    defer allocator.destroy(tensor_b);

    // Allocate and upload
    _ = try ctx.allocateAndUpload(tensor_a);
    _ = try ctx.allocateForTensor(tensor_b);

    // Execute ABS operation
    var exec_ctx = try test_exec.TestExecutionContext.init(allocator);
    defer exec_ctx.deinit();

    try exec_ctx.executeUnaryElementwiseOp(.abs, tensor_a, tensor_b);

    // Read back and verify
    const result = try readTensorF32(tensor_b, ctx);
    defer allocator.free(result);

    // Expected ABS values
    const expected_abs = [_]f32{
        5.5, // |−5.5| = 5.5
        2.0, // |−2.0| = 2.0
        0.1, // |−0.1| = 0.1
        0.0, // |0.0| = 0.0
        1.5, // |1.5| = 1.5
        3.7, // |3.7| = 3.7
    };

    for (result, expected_abs) |val, exp| {
        try std.testing.expectApproxEqAbs(exp, val, 0.001);
    }
}

test "op_execution: NEG (negation) unary operation" {
    const allocator = std.testing.allocator;
    var gpa = std.heap.DebugAllocator(.{}){};
    defer _ = gpa.deinit();

    // Initialize backend
    try instance.instanceInit(allocator);
    defer instance.instanceDeinit();

    _ = try backend.getRegistry(allocator);
    defer backend.deinitRegistry();

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
    const ctx = try ensureTestBufferContext(allocator, dev);

    // Create tensors: NEG(x) = -x
    const tensor_a = try createTensor(allocator, .F32, .{ 5, 1, 1, 1 });
    defer allocator.destroy(tensor_a);

    // Test inputs: [-5.0, -1.0, 0.0, 2.5, 10.0]
    const data_a = try allocator.alloc(f32, 5);
    data_a[0] = -5.0;
    data_a[1] = -1.0;
    data_a[2] = 0.0;
    data_a[3] = 2.5;
    data_a[4] = 10.0;
    tensor_a.data = @ptrCast(data_a.ptr);
    defer allocator.free(data_a);

    const tensor_b = try createTensor(allocator, .F32, .{ 5, 1, 1, 1 });
    defer allocator.destroy(tensor_b);

    // Allocate and upload
    _ = try ctx.allocateAndUpload(tensor_a);
    _ = try ctx.allocateForTensor(tensor_b);

    // Execute NEG operation
    var exec_ctx = try test_exec.TestExecutionContext.init(allocator);
    defer exec_ctx.deinit();

    try exec_ctx.executeUnaryElementwiseOp(.neg, tensor_a, tensor_b);

    // Read back and verify
    const result = try readTensorF32(tensor_b, ctx);
    defer allocator.free(result);

    // Expected NEG values
    const expected_neg = [_]f32{
        5.0, // -(-5.0) = 5.0
        1.0, // -(-1.0) = 1.0
        0.0, // -(0.0) = 0.0
        -2.5, // -(2.5) = -2.5
        -10.0, // -(10.0) = -10.0
    };

    for (result, expected_neg) |val, exp| {
        try std.testing.expectApproxEqAbs(exp, val, 0.001);
    }
}

test "op_execution: EXP (exponential) unary operation" {
    const allocator = std.testing.allocator;
    var gpa = std.heap.DebugAllocator(.{}){};
    defer _ = gpa.deinit();

    // Initialize backend
    try instance.instanceInit(allocator);
    defer instance.instanceDeinit();

    _ = try backend.getRegistry(allocator);
    defer backend.deinitRegistry();

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
    const ctx = try ensureTestBufferContext(allocator, dev);

    // Create tensors: EXP(x) = e^x
    const tensor_a = try createTensor(allocator, .F32, .{ 5, 1, 1, 1 });
    defer allocator.destroy(tensor_a);

    // Test inputs: [-2.0, -1.0, 0.0, 1.0, 2.0]
    const data_a = try allocator.alloc(f32, 5);
    data_a[0] = -2.0; // e^(-2) ≈ 0.1353
    data_a[1] = -1.0; // e^(-1) ≈ 0.3679
    data_a[2] = 0.0; // e^0 = 1.0
    data_a[3] = 1.0; // e^1 ≈ 2.7183
    data_a[4] = 2.0; // e^2 ≈ 7.3891
    tensor_a.data = @ptrCast(data_a.ptr);
    defer allocator.free(data_a);

    const tensor_b = try createTensor(allocator, .F32, .{ 5, 1, 1, 1 });
    defer allocator.destroy(tensor_b);

    // Allocate and upload
    _ = try ctx.allocateAndUpload(tensor_a);
    _ = try ctx.allocateForTensor(tensor_b);

    // Execute EXP operation
    var exec_ctx = try test_exec.TestExecutionContext.init(allocator);
    defer exec_ctx.deinit();

    try exec_ctx.executeUnaryElementwiseOp(.exp, tensor_a, tensor_b);

    // Read back and verify
    const result = try readTensorF32(tensor_b, ctx);
    defer allocator.free(result);

    // Expected EXP values
    const expected_exp = [_]f32{
        0.1353, // e^(-2)
        0.3679, // e^(-1)
        1.0, // e^0
        2.7183, // e^1
        7.3891, // e^2
    };

    for (result, expected_exp) |val, exp| {
        try std.testing.expectApproxEqAbs(exp, val, 0.01);
    }
}

test "op_execution: CEIL (ceiling) unary operation" {
    const allocator = std.testing.allocator;
    var gpa = std.heap.DebugAllocator(.{}){};
    defer _ = gpa.deinit();

    // Initialize backend
    try instance.instanceInit(allocator);
    defer instance.instanceDeinit();

    _ = try backend.getRegistry(allocator);
    defer backend.deinitRegistry();

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
    const ctx = try ensureTestBufferContext(allocator, dev);

    // Create tensors: CEIL(x) = ⌈x⌉ (round up)
    const tensor_a = try createTensor(allocator, .F32, .{ 6, 1, 1, 1 });
    defer allocator.destroy(tensor_a);

    // Test inputs: [-2.7, -1.1, -0.1, 0.0, 1.3, 3.9]
    const data_a = try allocator.alloc(f32, 6);
    data_a[0] = -2.7;
    data_a[1] = -1.1;
    data_a[2] = -0.1;
    data_a[3] = 0.0;
    data_a[4] = 1.3;
    data_a[5] = 3.9;
    tensor_a.data = @ptrCast(data_a.ptr);
    defer allocator.free(data_a);

    const tensor_b = try createTensor(allocator, .F32, .{ 6, 1, 1, 1 });
    defer allocator.destroy(tensor_b);

    // Allocate and upload
    _ = try ctx.allocateAndUpload(tensor_a);
    _ = try ctx.allocateForTensor(tensor_b);

    // Execute CEIL operation
    var exec_ctx = try test_exec.TestExecutionContext.init(allocator);
    defer exec_ctx.deinit();

    try exec_ctx.executeUnaryElementwiseOp(.ceil, tensor_a, tensor_b);

    // Read back and verify
    const result = try readTensorF32(tensor_b, ctx);
    defer allocator.free(result);

    // Expected CEIL values
    const expected_ceil = [_]f32{
        -2.0, // ceil(-2.7) = -2
        -1.0, // ceil(-1.1) = -1
        0.0, // ceil(-0.1) = 0
        0.0, // ceil(0.0) = 0
        2.0, // ceil(1.3) = 2
        4.0, // ceil(3.9) = 4
    };

    for (result, expected_ceil) |val, exp| {
        try std.testing.expectApproxEqAbs(exp, val, 0.001);
    }
}

test "op_execution: FLOOR (floor) unary operation" {
    const allocator = std.testing.allocator;
    var gpa = std.heap.DebugAllocator(.{}){};
    defer _ = gpa.deinit();

    // Initialize backend
    try instance.instanceInit(allocator);
    defer instance.instanceDeinit();

    _ = try backend.getRegistry(allocator);
    defer backend.deinitRegistry();

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
    const ctx = try ensureTestBufferContext(allocator, dev);

    // Create tensors: FLOOR(x) = ⌊x⌋ (round down)
    const tensor_a = try createTensor(allocator, .F32, .{ 6, 1, 1, 1 });
    defer allocator.destroy(tensor_a);

    // Test inputs: [-2.7, -1.1, -0.1, 0.0, 1.3, 3.9]
    const data_a = try allocator.alloc(f32, 6);
    data_a[0] = -2.7;
    data_a[1] = -1.1;
    data_a[2] = -0.1;
    data_a[3] = 0.0;
    data_a[4] = 1.3;
    data_a[5] = 3.9;
    tensor_a.data = @ptrCast(data_a.ptr);
    defer allocator.free(data_a);

    const tensor_b = try createTensor(allocator, .F32, .{ 6, 1, 1, 1 });
    defer allocator.destroy(tensor_b);

    // Allocate and upload
    _ = try ctx.allocateAndUpload(tensor_a);
    _ = try ctx.allocateForTensor(tensor_b);

    // Execute FLOOR operation
    var exec_ctx = try test_exec.TestExecutionContext.init(allocator);
    defer exec_ctx.deinit();

    try exec_ctx.executeUnaryElementwiseOp(.floor, tensor_a, tensor_b);

    // Read back and verify
    const result = try readTensorF32(tensor_b, ctx);
    defer allocator.free(result);

    // Expected FLOOR values
    const expected_floor = [_]f32{
        -3.0, // floor(-2.7) = -3
        -2.0, // floor(-1.1) = -2
        -1.0, // floor(-0.1) = -1
        0.0, // floor(0.0) = 0
        1.0, // floor(1.3) = 1
        3.0, // floor(3.9) = 3
    };

    for (result, expected_floor) |val, exp| {
        try std.testing.expectApproxEqAbs(exp, val, 0.001);
    }
}

test "op_execution: SIGMOID activation function" {
    const allocator = std.testing.allocator;
    var gpa = std.heap.DebugAllocator(.{}){};
    defer _ = gpa.deinit();

    // Initialize backend
    try instance.instanceInit(allocator);
    defer instance.instanceDeinit();

    _ = try backend.getRegistry(allocator);
    defer backend.deinitRegistry();

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
    const ctx = try ensureTestBufferContext(allocator, dev);

    // Create tensors: SIGMOID(x) = 1 / (1 + e^(-x))
    const tensor_a = try createTensor(allocator, .F32, .{ 5, 1, 1, 1 });
    defer allocator.destroy(tensor_a);

    // Test inputs: [-4.0, -2.0, 0.0, 2.0, 4.0]
    const data_a = try allocator.alloc(f32, 5);
    data_a[0] = -4.0; // sigmoid(-4) ≈ 0.0180
    data_a[1] = -2.0; // sigmoid(-2) ≈ 0.1192
    data_a[2] = 0.0; // sigmoid(0) = 0.5
    data_a[3] = 2.0; // sigmoid(2) ≈ 0.8808
    data_a[4] = 4.0; // sigmoid(4) ≈ 0.9820
    tensor_a.data = @ptrCast(data_a.ptr);
    defer allocator.free(data_a);

    const tensor_b = try createTensor(allocator, .F32, .{ 5, 1, 1, 1 });
    defer allocator.destroy(tensor_b);

    // Allocate and upload
    _ = try ctx.allocateAndUpload(tensor_a);
    _ = try ctx.allocateForTensor(tensor_b);

    // Execute SIGMOID operation
    var exec_ctx = try test_exec.TestExecutionContext.init(allocator);
    defer exec_ctx.deinit();

    try exec_ctx.executeUnaryElementwiseOp(.sigmoid, tensor_a, tensor_b);

    // Read back and verify
    const result = try readTensorF32(tensor_b, ctx);
    defer allocator.free(result);

    // Expected SIGMOID values
    const expected_sigmoid = [_]f32{
        0.0180, // sigmoid(-4)
        0.1192, // sigmoid(-2)
        0.5, // sigmoid(0)
        0.8808, // sigmoid(2)
        0.9820, // sigmoid(4)
    };

    for (result, expected_sigmoid) |val, exp| {
        try std.testing.expectApproxEqAbs(exp, val, 0.01);
    }
}

test "op_execution: SGN (sign) unary operation" {
    const allocator = std.testing.allocator;
    var gpa = std.heap.DebugAllocator(.{}){};
    defer _ = gpa.deinit();

    // Initialize backend
    try instance.instanceInit(allocator);
    defer instance.instanceDeinit();

    _ = try backend.getRegistry(allocator);
    defer backend.deinitRegistry();

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
    const ctx = try ensureTestBufferContext(allocator, dev);

    // Create tensors: SGN(x) = -1 if x < 0, 0 if x == 0, 1 if x > 0
    const tensor_a = try createTensor(allocator, .F32, .{ 7, 1, 1, 1 });
    defer allocator.destroy(tensor_a);

    // Test inputs: [-5.5, -1.0, -0.001, 0.0, 0.001, 1.0, 10.0]
    const data_a = try allocator.alloc(f32, 7);
    data_a[0] = -5.5;
    data_a[1] = -1.0;
    data_a[2] = -0.001;
    data_a[3] = 0.0;
    data_a[4] = 0.001;
    data_a[5] = 1.0;
    data_a[6] = 10.0;
    tensor_a.data = @ptrCast(data_a.ptr);
    defer allocator.free(data_a);

    const tensor_b = try createTensor(allocator, .F32, .{ 7, 1, 1, 1 });
    defer allocator.destroy(tensor_b);

    // Allocate and upload
    _ = try ctx.allocateAndUpload(tensor_a);
    _ = try ctx.allocateForTensor(tensor_b);

    // Execute SGN operation
    var exec_ctx = try test_exec.TestExecutionContext.init(allocator);
    defer exec_ctx.deinit();

    try exec_ctx.executeUnaryElementwiseOp(.sgn, tensor_a, tensor_b);

    // Read back and verify
    const result = try readTensorF32(tensor_b, ctx);
    defer allocator.free(result);

    // Expected SGN values
    const expected_sgn = [_]f32{
        -1.0, // sgn(-5.5) = -1
        -1.0, // sgn(-1.0) = -1
        -1.0, // sgn(-0.001) = -1
        0.0, // sgn(0.0) = 0
        1.0, // sgn(0.001) = 1
        1.0, // sgn(1.0) = 1
        1.0, // sgn(10.0) = 1
    };

    for (result, expected_sgn) |val, exp| {
        try std.testing.expectApproxEqAbs(exp, val, 0.001);
    }
}

test "op_execution: STEP (step) unary operation" {
    const allocator = std.testing.allocator;
    var gpa = std.heap.DebugAllocator(.{}){};
    defer _ = gpa.deinit();

    // Initialize backend
    try instance.instanceInit(allocator);
    defer instance.instanceDeinit();

    _ = try backend.getRegistry(allocator);
    defer backend.deinitRegistry();

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
    const ctx = try ensureTestBufferContext(allocator, dev);

    // Create tensors: STEP(x) = 0 if x < 0, 1 if x >= 0 (Heaviside step)
    const tensor_a = try createTensor(allocator, .F32, .{ 6, 1, 1, 1 });
    defer allocator.destroy(tensor_a);

    // Test inputs: [-5.0, -0.5, -0.001, 0.0, 0.001, 3.0]
    const data_a = try allocator.alloc(f32, 6);
    data_a[0] = -5.0;
    data_a[1] = -0.5;
    data_a[2] = -0.001;
    data_a[3] = 0.0;
    data_a[4] = 0.001;
    data_a[5] = 3.0;
    tensor_a.data = @ptrCast(data_a.ptr);
    defer allocator.free(data_a);

    const tensor_b = try createTensor(allocator, .F32, .{ 6, 1, 1, 1 });
    defer allocator.destroy(tensor_b);

    // Allocate and upload
    _ = try ctx.allocateAndUpload(tensor_a);
    _ = try ctx.allocateForTensor(tensor_b);

    // Execute STEP operation
    var exec_ctx = try test_exec.TestExecutionContext.init(allocator);
    defer exec_ctx.deinit();

    try exec_ctx.executeUnaryElementwiseOp(.step, tensor_a, tensor_b);

    // Read back and verify
    const result = try readTensorF32(tensor_b, ctx);
    defer allocator.free(result);

    // Expected STEP values
    const expected_step = [_]f32{
        0.0, // step(-5.0) = 0
        0.0, // step(-0.5) = 0
        0.0, // step(-0.001) = 0
        1.0, // step(0.0) = 1
        1.0, // step(0.001) = 1
        1.0, // step(3.0) = 1
    };

    for (result, expected_step) |val, exp| {
        try std.testing.expectApproxEqAbs(exp, val, 0.001);
    }
}

test "op_execution: ROUND (rounding) unary operation" {
    const allocator = std.testing.allocator;
    var gpa = std.heap.DebugAllocator(.{}){};
    defer _ = gpa.deinit();

    // Initialize backend
    try instance.instanceInit(allocator);
    defer instance.instanceDeinit();

    _ = try backend.getRegistry(allocator);
    defer backend.deinitRegistry();

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
    const ctx = try ensureTestBufferContext(allocator, dev);

    // Create tensors: ROUND(x) = round to nearest integer
    const tensor_a = try createTensor(allocator, .F32, .{ 8, 1, 1, 1 });
    defer allocator.destroy(tensor_a);

    // Test inputs: [-2.7, -2.5, -1.1, -0.5, 0.5, 1.1, 2.5, 3.7]
    const data_a = try allocator.alloc(f32, 8);
    data_a[0] = -2.7;
    data_a[1] = -2.5;
    data_a[2] = -1.1;
    data_a[3] = -0.5;
    data_a[4] = 0.5;
    data_a[5] = 1.1;
    data_a[6] = 2.5;
    data_a[7] = 3.7;
    tensor_a.data = @ptrCast(data_a.ptr);
    defer allocator.free(data_a);

    const tensor_b = try createTensor(allocator, .F32, .{ 8, 1, 1, 1 });
    defer allocator.destroy(tensor_b);

    // Allocate and upload
    _ = try ctx.allocateAndUpload(tensor_a);
    _ = try ctx.allocateForTensor(tensor_b);

    // Execute ROUND operation
    var exec_ctx = try test_exec.TestExecutionContext.init(allocator);
    defer exec_ctx.deinit();

    try exec_ctx.executeUnaryElementwiseOp(.round, tensor_a, tensor_b);

    // Read back and verify
    const result = try readTensorF32(tensor_b, ctx);
    defer allocator.free(result);

    // Vendor round uses standard half-away-from-zero semantics.
    const expected_round = [_]f32{
        -3.0, // round(-2.7) = -3
        -3.0, // round(-2.5) = -3
        -1.0, // round(-1.1) = -1
        -1.0, // round(-0.5) = -1
        1.0, // round(0.5) = 1
        1.0, // round(1.1) = 1
        3.0, // round(2.5) = 3
        4.0, // round(3.7) = 4
    };

    for (result, expected_round) |val, exp| {
        try std.testing.expectApproxEqAbs(exp, val, 0.001);
    }
}

test "op_execution: ELU (Exponential Linear Unit) activation" {
    const allocator = std.testing.allocator;
    var gpa = std.heap.DebugAllocator(.{}){};
    defer _ = gpa.deinit();

    // Initialize backend
    try instance.instanceInit(allocator);
    defer instance.instanceDeinit();

    _ = try backend.getRegistry(allocator);
    defer backend.deinitRegistry();

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
    const ctx = try ensureTestBufferContext(allocator, dev);

    // Create tensors: ELU(x) = x if x > 0, alpha*(e^x - 1) if x <= 0 (alpha=1)
    const tensor_a = try createTensor(allocator, .F32, .{ 5, 1, 1, 1 });
    defer allocator.destroy(tensor_a);

    // Test inputs: [-2.0, -1.0, 0.0, 1.0, 2.0]
    const data_a = try allocator.alloc(f32, 5);
    data_a[0] = -2.0; // ELU(-2) ≈ -0.8647
    data_a[1] = -1.0; // ELU(-1) ≈ -0.6321
    data_a[2] = 0.0; // ELU(0) = 0
    data_a[3] = 1.0; // ELU(1) = 1
    data_a[4] = 2.0; // ELU(2) = 2
    tensor_a.data = @ptrCast(data_a.ptr);
    defer allocator.free(data_a);

    const tensor_b = try createTensor(allocator, .F32, .{ 5, 1, 1, 1 });
    defer allocator.destroy(tensor_b);

    // Allocate and upload
    _ = try ctx.allocateAndUpload(tensor_a);
    _ = try ctx.allocateForTensor(tensor_b);

    // Execute ELU operation
    var exec_ctx = try test_exec.TestExecutionContext.init(allocator);
    defer exec_ctx.deinit();

    try exec_ctx.executeUnaryElementwiseOp(.elu, tensor_a, tensor_b);

    // Read back and verify
    const result = try readTensorF32(tensor_b, ctx);
    defer allocator.free(result);

    // Expected ELU values
    const expected_elu = [_]f32{
        -0.8647, // ELU(-2)
        -0.6321, // ELU(-1)
        0.0, // ELU(0)
        1.0, // ELU(1)
        2.0, // ELU(2)
    };

    for (result, expected_elu) |val, exp| {
        try std.testing.expectApproxEqAbs(exp, val, 0.01);
    }
}

test "op_execution: SOFTPLUS activation function" {
    const allocator = std.testing.allocator;
    var gpa = std.heap.DebugAllocator(.{}){};
    defer _ = gpa.deinit();

    // Initialize backend
    try instance.instanceInit(allocator);
    defer instance.instanceDeinit();

    _ = try backend.getRegistry(allocator);
    defer backend.deinitRegistry();

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
    const ctx = try ensureTestBufferContext(allocator, dev);

    // Create tensors: SOFTPLUS(x) = ln(1 + e^x)
    const tensor_a = try createTensor(allocator, .F32, .{ 5, 1, 1, 1 });
    defer allocator.destroy(tensor_a);

    // Test inputs: [-2.0, -1.0, 0.0, 1.0, 2.0]
    const data_a = try allocator.alloc(f32, 5);
    data_a[0] = -2.0; // softplus(-2) ≈ 0.1269
    data_a[1] = -1.0; // softplus(-1) ≈ 0.3133
    data_a[2] = 0.0; // softplus(0) ≈ 0.6931
    data_a[3] = 1.0; // softplus(1) ≈ 1.3133
    data_a[4] = 2.0; // softplus(2) ≈ 2.1269
    tensor_a.data = @ptrCast(data_a.ptr);
    defer allocator.free(data_a);

    const tensor_b = try createTensor(allocator, .F32, .{ 5, 1, 1, 1 });
    defer allocator.destroy(tensor_b);

    // Allocate and upload
    _ = try ctx.allocateAndUpload(tensor_a);
    _ = try ctx.allocateForTensor(tensor_b);

    // Execute SOFTPLUS operation
    var exec_ctx = try test_exec.TestExecutionContext.init(allocator);
    defer exec_ctx.deinit();

    try exec_ctx.executeUnaryElementwiseOp(.softplus, tensor_a, tensor_b);

    // Read back and verify
    const result = try readTensorF32(tensor_b, ctx);
    defer allocator.free(result);

    // Expected SOFTPLUS values
    const expected_softplus = [_]f32{
        0.1269, // softplus(-2)
        0.3133, // softplus(-1)
        0.6931, // softplus(0)
        1.3133, // softplus(1)
        2.1269, // softplus(2)
    };

    for (result, expected_softplus) |val, exp| {
        try std.testing.expectApproxEqAbs(exp, val, 0.01);
    }
}

test "op_execution: HARDSWISH activation function" {
    const allocator = std.testing.allocator;
    var gpa = std.heap.DebugAllocator(.{}){};
    defer _ = gpa.deinit();

    // Initialize backend
    try instance.instanceInit(allocator);
    defer instance.instanceDeinit();

    _ = try backend.getRegistry(allocator);
    defer backend.deinitRegistry();

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
    const ctx = try ensureTestBufferContext(allocator, dev);

    // Create tensors: HARDSWISH(x) = x * max(0, min(1, (x+3)/6))
    const tensor_a = try createTensor(allocator, .F32, .{ 7, 1, 1, 1 });
    defer allocator.destroy(tensor_a);

    // Test inputs: [-4.0, -3.0, -1.5, 0.0, 1.5, 3.0, 4.0]
    const data_a = try allocator.alloc(f32, 7);
    data_a[0] = -4.0; // hardswish(-4) = 0 (clipped)
    data_a[1] = -3.0; // hardswish(-3) = 0
    data_a[2] = -1.5; // hardswish(-1.5) ≈ -0.375
    data_a[3] = 0.0; // hardswish(0) = 0
    data_a[4] = 1.5; // hardswish(1.5) ≈ 1.125
    data_a[5] = 3.0; // hardswish(3) = 3
    data_a[6] = 4.0; // hardswish(4) = 4 (clipped)
    tensor_a.data = @ptrCast(data_a.ptr);
    defer allocator.free(data_a);

    const tensor_b = try createTensor(allocator, .F32, .{ 7, 1, 1, 1 });
    defer allocator.destroy(tensor_b);

    // Allocate and upload
    _ = try ctx.allocateAndUpload(tensor_a);
    _ = try ctx.allocateForTensor(tensor_b);

    // Execute HARDSWISH operation
    var exec_ctx = try test_exec.TestExecutionContext.init(allocator);
    defer exec_ctx.deinit();

    try exec_ctx.executeUnaryElementwiseOp(.hardswish, tensor_a, tensor_b);

    // Read back and verify
    const result = try readTensorF32(tensor_b, ctx);
    defer allocator.free(result);

    // Expected HARDSWISH values
    const expected_hardswish = [_]f32{
        0.0, // hardswish(-4)
        0.0, // hardswish(-3)
        -0.375, // hardswish(-1.5)
        0.0, // hardswish(0)
        1.125, // hardswish(1.5)
        3.0, // hardswish(3)
        4.0, // hardswish(4)
    };

    for (result, expected_hardswish) |val, exp| {
        try std.testing.expectApproxEqAbs(exp, val, 0.01);
    }
}

test "op_execution: TRUNC (truncate) unary operation" {
    const allocator = std.testing.allocator;
    var gpa = std.heap.DebugAllocator(.{}){};
    defer _ = gpa.deinit();

    // Initialize backend
    try instance.instanceInit(allocator);
    defer instance.instanceDeinit();

    _ = try backend.getRegistry(allocator);
    defer backend.deinitRegistry();

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
    const ctx = try ensureTestBufferContext(allocator, dev);

    // Create tensors: TRUNC(x) = truncate to integer (round toward zero)
    const tensor_a = try createTensor(allocator, .F32, .{ 6, 1, 1, 1 });
    defer allocator.destroy(tensor_a);

    // Test inputs: [-2.7, -1.1, -0.9, 0.9, 1.1, 3.7]
    const data_a = try allocator.alloc(f32, 6);
    data_a[0] = -2.7;
    data_a[1] = -1.1;
    data_a[2] = -0.9;
    data_a[3] = 0.9;
    data_a[4] = 1.1;
    data_a[5] = 3.7;
    tensor_a.data = @ptrCast(data_a.ptr);
    defer allocator.free(data_a);

    const tensor_b = try createTensor(allocator, .F32, .{ 6, 1, 1, 1 });
    defer allocator.destroy(tensor_b);

    // Allocate and upload
    _ = try ctx.allocateAndUpload(tensor_a);
    _ = try ctx.allocateForTensor(tensor_b);

    // Execute TRUNC operation
    var exec_ctx = try test_exec.TestExecutionContext.init(allocator);
    defer exec_ctx.deinit();

    try exec_ctx.executeUnaryElementwiseOp(.trunc, tensor_a, tensor_b);

    // Read back and verify
    const result = try readTensorF32(tensor_b, ctx);
    defer allocator.free(result);

    // Expected TRUNC values (round toward zero)
    const expected_trunc = [_]f32{
        -2.0, // trunc(-2.7) = -2
        -1.0, // trunc(-1.1) = -1
        -0.0, // trunc(-0.9) = 0
        0.0, // trunc(0.9) = 0
        1.0, // trunc(1.1) = 1
        3.0, // trunc(3.7) = 3
    };

    for (result, expected_trunc) |val, exp| {
        try std.testing.expectApproxEqAbs(exp, val, 0.001);
    }
}

test "op_execution: GELU_QUICK (fast GELU approximation)" {
    const allocator = std.testing.allocator;
    var gpa = std.heap.DebugAllocator(.{}){};
    defer _ = gpa.deinit();

    // Initialize backend
    try instance.instanceInit(allocator);
    defer instance.instanceDeinit();

    _ = try backend.getRegistry(allocator);
    defer backend.deinitRegistry();

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
    const ctx = try ensureTestBufferContext(allocator, dev);

    // Create tensors: GELU_QUICK(x) = x * sigmoid(1.702 * x)
    const tensor_a = try createTensor(allocator, .F32, .{ 4, 1, 1, 1 });
    defer allocator.destroy(tensor_a);

    // Test inputs: [-2.0, -1.0, 0.0, 1.0]
    const data_a = try allocator.alloc(f32, 4);
    data_a[0] = -2.0;
    data_a[1] = -1.0;
    data_a[2] = 0.0;
    data_a[3] = 1.0;
    tensor_a.data = @ptrCast(data_a.ptr);
    defer allocator.free(data_a);

    const tensor_b = try createTensor(allocator, .F32, .{ 4, 1, 1, 1 });
    defer allocator.destroy(tensor_b);

    // Allocate and upload
    _ = try ctx.allocateAndUpload(tensor_a);
    _ = try ctx.allocateForTensor(tensor_b);

    // Execute GELU_QUICK operation
    var exec_ctx = try test_exec.TestExecutionContext.init(allocator);
    defer exec_ctx.deinit();

    try exec_ctx.executeUnaryElementwiseOp(.gelu_quick, tensor_a, tensor_b);

    // Read back and verify
    const result = try readTensorF32(tensor_b, ctx);
    defer allocator.free(result);

    // Expected GELU_QUICK values (approximate, close to standard GELU)
    const expected_gelu_quick = [_]f32{
        -0.045, // GELU_QUICK(-2.0)
        -0.159, // GELU_QUICK(-1.0)
        0.0, // GELU_QUICK(0.0)
        0.841, // GELU_QUICK(1.0)
    };

    for (result, expected_gelu_quick) |val, exp| {
        try std.testing.expectApproxEqAbs(exp, val, 0.02); // Relaxed tolerance for approximation
    }
}

test "op_execution: HARDSIGMOID activation function" {
    const allocator = std.testing.allocator;
    var gpa = std.heap.DebugAllocator(.{}){};
    defer _ = gpa.deinit();

    // Initialize backend
    try instance.instanceInit(allocator);
    defer instance.instanceDeinit();

    _ = try backend.getRegistry(allocator);
    defer backend.deinitRegistry();

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
    const ctx = try ensureTestBufferContext(allocator, dev);

    // Create tensors: HARDSIGMOID(x) = max(0, min(1, (x+3)/6))
    const tensor_a = try createTensor(allocator, .F32, .{ 7, 1, 1, 1 });
    defer allocator.destroy(tensor_a);

    // Test inputs: [-4.0, -3.0, -1.5, 0.0, 1.5, 3.0, 4.0]
    const data_a = try allocator.alloc(f32, 7);
    data_a[0] = -4.0;
    data_a[1] = -3.0;
    data_a[2] = -1.5;
    data_a[3] = 0.0;
    data_a[4] = 1.5;
    data_a[5] = 3.0;
    data_a[6] = 4.0;
    tensor_a.data = @ptrCast(data_a.ptr);
    defer allocator.free(data_a);

    const tensor_b = try createTensor(allocator, .F32, .{ 7, 1, 1, 1 });
    defer allocator.destroy(tensor_b);

    // Allocate and upload
    _ = try ctx.allocateAndUpload(tensor_a);
    _ = try ctx.allocateForTensor(tensor_b);

    // Execute HARDSIGMOID operation
    var exec_ctx = try test_exec.TestExecutionContext.init(allocator);
    defer exec_ctx.deinit();

    try exec_ctx.executeUnaryElementwiseOp(.hardsigmoid, tensor_a, tensor_b);

    // Read back and verify
    const result = try readTensorF32(tensor_b, ctx);
    defer allocator.free(result);

    // Expected HARDSIGMOID values: max(0, min(1, (x+3)/6))
    const expected_hardsigmoid = [_]f32{
        0.0, // hardsigmoid(-4) = max(0, -1/6) = 0
        0.0, // hardsigmoid(-3) = max(0, 0) = 0
        0.25, // hardsigmoid(-1.5) = max(0, 1.5/6) = 0.25
        0.5, // hardsigmoid(0) = max(0, 3/6) = 0.5
        0.75, // hardsigmoid(1.5) = max(0, 4.5/6) = 0.75
        1.0, // hardsigmoid(3) = min(1, 6/6) = 1.0
        1.0, // hardsigmoid(4) = min(1, 7/6) = 1.0
    };

    for (result, expected_hardsigmoid) |val, exp| {
        try std.testing.expectApproxEqAbs(exp, val, 0.01);
    }
}

test "op_execution: GELU_ERF (precise GELU using error function)" {
    const allocator = std.testing.allocator;
    var gpa = std.heap.DebugAllocator(.{}){};
    defer _ = gpa.deinit();

    // Initialize backend
    try instance.instanceInit(allocator);
    defer instance.instanceDeinit();

    _ = try backend.getRegistry(allocator);
    defer backend.deinitRegistry();

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
    const ctx = try ensureTestBufferContext(allocator, dev);

    // Create tensors: GELU_ERF(x) = 0.5 * x * (1 + erf(x / sqrt(2)))
    const tensor_a = try createTensor(allocator, .F32, .{ 4, 1, 1, 1 });
    defer allocator.destroy(tensor_a);
    const tensor_b = try createTensor(allocator, .F32, .{ 4, 1, 1, 1 });
    defer allocator.destroy(tensor_b);

    // Input values to test GELU_ERF
    const input_values = [_]f32{ -2.0, -1.0, 0.0, 1.0 };
    try fillTensorF32(tensor_a, allocator, &input_values);
    defer freeTensorF32Data(allocator, tensor_a, 4);

    _ = try ctx.allocateAndUpload(tensor_a);
    _ = try ctx.allocateForTensor(tensor_b);

    // Execute GELU_ERF operation
    var exec_ctx = try test_exec.TestExecutionContext.init(allocator);
    defer exec_ctx.deinit();

    try exec_ctx.executeUnaryElementwiseOp(.gelu_erf, tensor_a, tensor_b);

    // Read back and verify
    const result = try readTensorF32(tensor_b, ctx);
    defer allocator.free(result);

    // Expected GELU_ERF values computed from the exact formulation:
    // 0.5 * x * (1 + erf(x / sqrt(2)))
    const expected_gelu_erf = [_]f32{
        -0.0455003,
        -0.1586553,
        0.0,
        0.8413447,
    };

    for (result, expected_gelu_erf) |val, exp| {
        try std.testing.expectApproxEqAbs(exp, val, 0.02);
    }
}

test "op_execution: LEAKY_RELU (leaky rectified linear unit)" {
    const allocator = std.testing.allocator;
    var gpa = std.heap.DebugAllocator(.{}){};
    defer _ = gpa.deinit();

    // Initialize backend
    try instance.instanceInit(allocator);
    defer instance.instanceDeinit();

    _ = try backend.getRegistry(allocator);
    defer backend.deinitRegistry();

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
    const ctx = try ensureTestBufferContext(allocator, dev);

    // Create tensors: LEAKY_RELU(x) = x if x > 0 else alpha * x (typically alpha = 0.01)
    const tensor_a = try createTensor(allocator, .F32, .{ 6, 1, 1, 1 });
    defer allocator.destroy(tensor_a);
    const tensor_b = try createTensor(allocator, .F32, .{ 6, 1, 1, 1 });
    defer allocator.destroy(tensor_b);

    // Input values to test LEAKY_RELU
    const input_values = [_]f32{ -2.0, -1.0, -0.5, 0.0, 1.0, 2.0 };
    try fillTensorF32(tensor_a, allocator, &input_values);
    defer freeTensorF32Data(allocator, tensor_a, 6);
    const alpha: f32 = 0.01;
    setTensorParamF32(tensor_b, 0, alpha);

    _ = try ctx.allocateAndUpload(tensor_a);
    _ = try ctx.allocateForTensor(tensor_b);

    // Execute LEAKY_RELU operation
    var exec_ctx = try test_exec.TestExecutionContext.init(allocator);
    defer exec_ctx.deinit();

    try exec_ctx.executeUnaryOp(.leaky_relu, tensor_a, tensor_b);

    // Read back and verify
    const result = try readTensorF32(tensor_b, ctx);
    defer allocator.free(result);

    // Expected LEAKY_RELU values (assuming alpha = 0.01)
    const expected_leaky_relu = [_]f32{
        -2.0 * alpha, // leaky_relu(-2.0) = -0.02
        -1.0 * alpha, // leaky_relu(-1.0) = -0.01
        -0.5 * alpha, // leaky_relu(-0.5) = -0.005
        0.0, // leaky_relu(0) = 0
        1.0, // leaky_relu(1.0) = 1.0
        2.0, // leaky_relu(2.0) = 2.0
    };

    for (result, expected_leaky_relu) |val, exp| {
        try std.testing.expectApproxEqAbs(exp, val, 0.001);
    }
}

test "op_execution: NORM (layer normalization)" {
    const allocator = std.testing.allocator;
    var gpa = std.heap.DebugAllocator(.{}){};
    defer _ = gpa.deinit();
    const eps: f32 = 1e-6;

    // Initialize backend
    try instance.instanceInit(allocator);
    defer instance.instanceDeinit();

    _ = try backend.getRegistry(allocator);
    defer backend.deinitRegistry();

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
    const ctx = try ensureTestBufferContext(allocator, dev);

    // Create tensors: NORM(x) normalizes to zero mean and unit variance
    const tensor_a = try createTensor(allocator, .F32, .{ 4, 1, 1, 1 });
    defer allocator.destroy(tensor_a);
    const tensor_b = try createTensor(allocator, .F32, .{ 4, 1, 1, 1 });
    defer allocator.destroy(tensor_b);

    // Input values: [1, 2, 3, 4] mean=2.5, std≈1.118
    const input_values = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    try fillTensorF32(tensor_a, allocator, &input_values);
    defer freeTensorF32Data(allocator, tensor_a, 4);
    setTensorParamF32(tensor_b, 0, eps);

    _ = try ctx.allocateAndUpload(tensor_a);
    _ = try ctx.allocateForTensor(tensor_b);

    // Execute NORM operation
    var exec_ctx = try test_exec.TestExecutionContext.init(allocator);
    defer exec_ctx.deinit();

    try exec_ctx.executeUnaryOp(.norm, tensor_a, tensor_b);

    // Read back and verify
    const result = try readTensorF32(tensor_b, ctx);
    defer allocator.free(result);

    // Compute expected values: (x - mean) / std
    const mean: f32 = 2.5;
    const variance: f32 = 1.25; // ((1-2.5)² + (2-2.5)² + (3-2.5)² + (4-2.5)²) / 4
    const std_dev: f32 = @sqrt(variance + eps);

    const expected_norm = [_]f32{
        (1.0 - mean) / std_dev, // ≈ -1.34
        (2.0 - mean) / std_dev, // ≈ -0.447
        (3.0 - mean) / std_dev, // ≈ 0.447
        (4.0 - mean) / std_dev, // ≈ 1.34
    };

    for (result, expected_norm) |val, exp| {
        try std.testing.expectApproxEqAbs(exp, val, 0.02);
    }
}

test "op_execution: RMS_NORM (root mean square normalization)" {
    const allocator = std.testing.allocator;
    var gpa = std.heap.DebugAllocator(.{}){};
    defer _ = gpa.deinit();
    const eps: f32 = 1e-6;

    // Initialize backend
    try instance.instanceInit(allocator);
    defer instance.instanceDeinit();

    _ = try backend.getRegistry(allocator);
    defer backend.deinitRegistry();

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
    const ctx = try ensureTestBufferContext(allocator, dev);

    // Create tensors: RMS_NORM(x) = x / sqrt(mean(x²) + eps)
    const tensor_a = try createTensor(allocator, .F32, .{ 4, 1, 1, 1 });
    defer allocator.destroy(tensor_a);
    const tensor_b = try createTensor(allocator, .F32, .{ 4, 1, 1, 1 });
    defer allocator.destroy(tensor_b);

    // Input values: [1, 2, 3, 4]
    const input_values = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    try fillTensorF32(tensor_a, allocator, &input_values);
    defer freeTensorF32Data(allocator, tensor_a, 4);
    setTensorParamF32(tensor_b, 0, eps);

    _ = try ctx.allocateAndUpload(tensor_a);
    _ = try ctx.allocateForTensor(tensor_b);

    // Execute RMS_NORM operation
    var exec_ctx = try test_exec.TestExecutionContext.init(allocator);
    defer exec_ctx.deinit();

    try exec_ctx.executeUnaryOp(.rms_norm, tensor_a, tensor_b);

    // Read back and verify
    const result = try readTensorF32(tensor_b, ctx);
    defer allocator.free(result);

    // Compute expected values: x / sqrt(mean(x²) + eps)
    // RMS = sqrt((1² + 2² + 3² + 4²) / 4) = sqrt(7.5) ≈ 2.739
    const mean_sq: f32 = (1.0 * 1.0 + 2.0 * 2.0 + 3.0 * 3.0 + 4.0 * 4.0) / 4.0;
    const rms: f32 = @sqrt(mean_sq + eps);

    const expected_rms_norm = [_]f32{
        1.0 / rms, // ≈ 0.365
        2.0 / rms, // ≈ 0.730
        3.0 / rms, // ≈ 1.095
        4.0 / rms, // ≈ 1.460
    };

    for (result, expected_rms_norm) |val, exp| {
        try std.testing.expectApproxEqAbs(exp, val, 0.02);
    }
}

test "op_execution: L2_NORM (row-wise vector normalization)" {
    const allocator = std.testing.allocator;
    var gpa = std.heap.DebugAllocator(.{}){};
    defer _ = gpa.deinit();
    const eps: f32 = 1e-6;

    try instance.instanceInit(allocator);
    defer instance.instanceDeinit();

    _ = try backend.getRegistry(allocator);
    defer backend.deinitRegistry();

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
    const ctx = try ensureTestBufferContext(allocator, dev);

    const tensor_a = try createTensor(allocator, .F32, .{ 4, 2, 1, 1 });
    defer allocator.destroy(tensor_a);
    const tensor_b = try createTensor(allocator, .F32, .{ 4, 2, 1, 1 });
    defer allocator.destroy(tensor_b);

    const input_values = [_]f32{
        3.0, 4.0, 0.0, 0.0,
        1.0, 2.0, 2.0, 1.0,
    };
    try fillTensorF32(tensor_a, allocator, &input_values);
    defer freeTensorF32Data(allocator, tensor_a, 8);
    setTensorParamF32(tensor_b, 0, eps);

    _ = try ctx.allocateAndUpload(tensor_a);
    _ = try ctx.allocateForTensor(tensor_b);

    var exec_ctx = try test_exec.TestExecutionContext.init(allocator);
    defer exec_ctx.deinit();

    try exec_ctx.executeUnaryOp(.l2_norm, tensor_a, tensor_b);

    const result = try readTensorF32(tensor_b, ctx);
    defer allocator.free(result);

    const row0_norm: f32 = @sqrt(25.0 + eps);
    const row1_norm: f32 = @sqrt(10.0 + eps);
    const expected = [_]f32{
        3.0 / row0_norm,
        4.0 / row0_norm,
        0.0,
        0.0,
        1.0 / row1_norm,
        2.0 / row1_norm,
        2.0 / row1_norm,
        1.0 / row1_norm,
    };

    for (result, expected) |val, exp| {
        try std.testing.expectApproxEqAbs(exp, val, 0.02);
    }
}

test "op_execution: GROUP_NORM (per-group normalization)" {
    const allocator = std.testing.allocator;
    var gpa = std.heap.DebugAllocator(.{}){};
    defer _ = gpa.deinit();
    const eps: f32 = 1e-6;
    const groups: i32 = 2;

    try instance.instanceInit(allocator);
    defer instance.instanceDeinit();

    _ = try backend.getRegistry(allocator);
    defer backend.deinitRegistry();

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
    const ctx = try ensureTestBufferContext(allocator, dev);

    const tensor_a = try createTensor(allocator, .F32, .{ 2, 2, 2, 1 });
    defer allocator.destroy(tensor_a);
    const tensor_b = try createTensor(allocator, .F32, .{ 2, 2, 2, 1 });
    defer allocator.destroy(tensor_b);

    const input_values = [_]f32{
        1.0,  2.0,  3.0,  4.0,
        10.0, 20.0, 30.0, 40.0,
    };
    try fillTensorF32(tensor_a, allocator, &input_values);
    defer freeTensorF32Data(allocator, tensor_a, 8);
    tensor_b.op_params[0] = groups;
    setTensorParamF32(tensor_b, 1, eps);

    _ = try ctx.allocateAndUpload(tensor_a);
    _ = try ctx.allocateForTensor(tensor_b);

    var exec_ctx = try test_exec.TestExecutionContext.init(allocator);
    defer exec_ctx.deinit();

    try exec_ctx.executeUnaryOp(.group_norm, tensor_a, tensor_b);

    const result = try readTensorF32(tensor_b, ctx);
    defer allocator.free(result);

    const group0_mean: f32 = 2.5;
    const group1_mean: f32 = 25.0;
    const group0_std: f32 = @sqrt(1.25 + eps);
    const group1_std: f32 = @sqrt(125.0 + eps);
    const expected = [_]f32{
        (1.0 - group0_mean) / group0_std,
        (2.0 - group0_mean) / group0_std,
        (3.0 - group0_mean) / group0_std,
        (4.0 - group0_mean) / group0_std,
        (10.0 - group1_mean) / group1_std,
        (20.0 - group1_mean) / group1_std,
        (30.0 - group1_mean) / group1_std,
        (40.0 - group1_mean) / group1_std,
    };

    for (result, expected) |val, exp| {
        try std.testing.expectApproxEqAbs(exp, val, 0.03);
    }
}

test "op_execution: SOFT_MAX (softmax activation)" {
    const allocator = std.testing.allocator;
    var gpa = std.heap.DebugAllocator(.{}){};
    defer _ = gpa.deinit();

    // Initialize backend
    try instance.instanceInit(allocator);
    defer instance.instanceDeinit();

    _ = try backend.getRegistry(allocator);
    defer backend.deinitRegistry();

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
    const ctx = try ensureTestBufferContext(allocator, dev);

    // Create tensors: SOFT_MAX(x) = exp(x) / sum(exp(x))
    const tensor_a = try createTensor(allocator, .F32, .{ 4, 1, 1, 1 });
    defer allocator.destroy(tensor_a);
    const tensor_b = try createTensor(allocator, .F32, .{ 4, 1, 1, 1 });
    defer allocator.destroy(tensor_b);

    // Input values: [1, 2, 3, 4]
    const input_values = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    try fillTensorF32(tensor_a, allocator, &input_values);
    defer freeTensorF32Data(allocator, tensor_a, 4);
    setTensorParamF32(tensor_b, 0, 1.0);

    _ = try ctx.allocateAndUpload(tensor_a);
    _ = try ctx.allocateForTensor(tensor_b);

    // Execute SOFT_MAX operation
    var exec_ctx = try test_exec.TestExecutionContext.init(allocator);
    defer exec_ctx.deinit();

    try exec_ctx.executeUnaryOp(.soft_max, tensor_a, tensor_b);

    // Read back and verify
    const result = try readTensorF32(tensor_b, ctx);
    defer allocator.free(result);

    // Compute expected softmax: exp(x_i) / sum(exp(x))
    const e = std.math.e;
    const exp_vals = [_]f32{
        std.math.pow(f32, e, 1.0),
        std.math.pow(f32, e, 2.0),
        std.math.pow(f32, e, 3.0),
        std.math.pow(f32, e, 4.0),
    };
    const sum_exp = exp_vals[0] + exp_vals[1] + exp_vals[2] + exp_vals[3];

    const expected_softmax = [_]f32{
        exp_vals[0] / sum_exp, // ≈ 0.0321
        exp_vals[1] / sum_exp, // ≈ 0.0871
        exp_vals[2] / sum_exp, // ≈ 0.2369
        exp_vals[3] / sum_exp, // ≈ 0.6439
    };

    // Verify softmax values sum to 1 and match expected
    var sum: f32 = 0.0;
    for (result) |val| {
        sum += val;
    }
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), sum, 0.001);

    for (result, expected_softmax) |val, exp| {
        try std.testing.expectApproxEqAbs(exp, val, 0.01);
    }
}

test "op_execution: DIAG_MASK_INF (diagonal infinity masking for causal attention)" {
    const allocator = std.testing.allocator;
    var gpa = std.heap.DebugAllocator(.{}){};
    defer _ = gpa.deinit();

    // Initialize backend
    try instance.instanceInit(allocator);
    defer instance.instanceDeinit();

    _ = try backend.getRegistry(allocator);
    defer backend.deinitRegistry();

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
    const ctx = try ensureTestBufferContext(allocator, dev);

    // Create tensors: DIAG_MASK_INF sets upper triangle to -inf for causal masking
    // Using a 3x3 matrix
    const tensor_a = try createTensor(allocator, .F32, .{ 3, 3, 1, 1 });
    defer allocator.destroy(tensor_a);
    const tensor_b = try createTensor(allocator, .F32, .{ 3, 3, 1, 1 });
    defer allocator.destroy(tensor_b);

    // Input: 3x3 matrix of ones
    const input_values = [_]f32{ 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 };
    try fillTensorF32(tensor_a, allocator, &input_values);
    defer freeTensorF32Data(allocator, tensor_a, 9);
    tensor_b.op_params[0] = 0;

    _ = try ctx.allocateAndUpload(tensor_a);
    _ = try ctx.allocateForTensor(tensor_b);

    // Execute DIAG_MASK_INF operation
    var exec_ctx = try test_exec.TestExecutionContext.init(allocator);
    defer exec_ctx.deinit();

    try exec_ctx.executeUnaryOp(.diag_mask_inf, tensor_a, tensor_b);

    // Read back and verify
    const result = try readTensorF32(tensor_b, ctx);
    defer allocator.free(result);

    // Expected: Lower triangle (and diagonal) preserved, upper triangle = -inf
    // Layout:
    // [1.0,  -inf, -inf]
    // [1.0,  1.0,  -inf]
    // [1.0,  1.0,  1.0 ]
    const neg_inf = -std.math.inf(f32);
    const expected_mask = [_]f32{
        1.0, neg_inf, neg_inf,
        1.0, 1.0,     neg_inf,
        1.0, 1.0,     1.0,
    };

    for (result, expected_mask) |val, exp| {
        if (std.math.isInf(exp)) {
            try std.testing.expect(std.math.isInf(val));
            try std.testing.expect(val < 0);
        } else {
            try std.testing.expectApproxEqAbs(exp, val, 0.001);
        }
    }
}

test "op_execution: ROPE (rotary position embedding)" {
    const allocator = std.testing.allocator;
    var gpa = std.heap.DebugAllocator(.{}){};
    defer _ = gpa.deinit();

    // Initialize backend
    try instance.instanceInit(allocator);
    defer instance.instanceDeinit();

    _ = try backend.getRegistry(allocator);
    defer backend.deinitRegistry();

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
    const ctx = try ensureTestBufferContext(allocator, dev);

    // Create tensors: ROPE applies rotary position embeddings
    // Simple test with 4D embeddings (2 pairs of dimensions)
    const tensor_a = try createTensor(allocator, .F32, .{ 4, 1, 1, 1 });
    defer allocator.destroy(tensor_a);
    const tensor_pos = try createTensor(allocator, .I32, .{ 1, 1, 1, 1 });
    defer allocator.destroy(tensor_pos);
    const pos_data = try allocator.alloc(i32, 1);
    pos_data[0] = 0;
    tensor_pos.data = @ptrCast(pos_data.ptr);
    defer allocator.free(pos_data);

    const tensor_b = try createTensor(allocator, .F32, .{ 4, 1, 1, 1 });
    defer allocator.destroy(tensor_b);

    // Input: simple vector [1, 0, 0, 1]
    const input_values = [_]f32{ 1.0, 0.0, 0.0, 1.0 };
    try fillTensorF32(tensor_a, allocator, &input_values);
    defer freeTensorF32Data(allocator, tensor_a, 4);
    tensor_b.src[1] = tensor_pos;
    tensor_b.op_params[1] = 4;
    tensor_b.op_params[2] = 0;
    tensor_b.op_params[4] = 1;
    setTensorParamF32(tensor_b, 5, 10000.0);
    setTensorParamF32(tensor_b, 6, 1.0);
    setTensorParamF32(tensor_b, 7, 0.0);
    setTensorParamF32(tensor_b, 8, 1.0);
    setTensorParamF32(tensor_b, 9, 32.0);
    setTensorParamF32(tensor_b, 10, 1.0);

    _ = try ctx.allocateAndUpload(tensor_a);
    _ = try ctx.allocateAndUpload(tensor_pos);
    _ = try ctx.allocateForTensor(tensor_b);

    // Execute ROPE operation
    var exec_ctx = try test_exec.TestExecutionContext.init(allocator);
    defer exec_ctx.deinit();

    try exec_ctx.executeUnaryOp(.rope, tensor_a, tensor_b);

    // Read back and verify
    const result = try readTensorF32(tensor_b, ctx);
    defer allocator.free(result);

    // ROPE rotates pairs of dimensions by position-dependent angles
    // For position 0, rotation is minimal, so output should be similar to input
    // Main verification: ensure operation completes and produces valid output
    for (result) |val| {
        try std.testing.expect(!std.math.isNan(val));
        try std.testing.expect(!std.math.isInf(val));
    }

    // Verify magnitude is preserved (within tolerance)
    const input_mag = @sqrt(input_values[0] * input_values[0] + input_values[1] * input_values[1] +
        input_values[2] * input_values[2] + input_values[3] * input_values[3]);
    const output_mag = @sqrt(result[0] * result[0] + result[1] * result[1] +
        result[2] * result[2] + result[3] * result[3]);
    try std.testing.expectApproxEqAbs(input_mag, output_mag, 0.1);
}

test "op_execution: CONCAT (tensor concatenation)" {
    const allocator = std.testing.allocator;
    var gpa = std.heap.DebugAllocator(.{}){};
    defer _ = gpa.deinit();

    // Initialize backend
    try instance.instanceInit(allocator);
    defer instance.instanceDeinit();

    _ = try backend.getRegistry(allocator);
    defer backend.deinitRegistry();

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
    const ctx = try ensureTestBufferContext(allocator, dev);

    // Create tensors: CONCAT joins tensors along a dimension
    // First tensor: [1, 2]
    const tensor_a = try createTensor(allocator, .F32, .{ 2, 1, 1, 1 });
    defer allocator.destroy(tensor_a);
    const input_a = [_]f32{ 1.0, 2.0 };
    try fillTensorF32(tensor_a, allocator, &input_a);
    defer freeTensorF32Data(allocator, tensor_a, 2);

    // Second tensor: [3, 4]
    const tensor_b = try createTensor(allocator, .F32, .{ 2, 1, 1, 1 });
    defer allocator.destroy(tensor_b);
    const input_b = [_]f32{ 3.0, 4.0 };
    try fillTensorF32(tensor_b, allocator, &input_b);
    defer freeTensorF32Data(allocator, tensor_b, 2);

    // Output tensor: [1, 2, 3, 4]
    const tensor_out = try createTensor(allocator, .F32, .{ 4, 1, 1, 1 });
    defer allocator.destroy(tensor_out);
    tensor_out.op_params[0] = 0;

    _ = try ctx.allocateAndUpload(tensor_a);
    _ = try ctx.allocateAndUpload(tensor_b);
    _ = try ctx.allocateForTensor(tensor_out);

    // Execute CONCAT operation (this is a binary operation)
    var exec_ctx = try test_exec.TestExecutionContext.init(allocator);
    defer exec_ctx.deinit();

    try exec_ctx.executeBinaryOp(.concat, tensor_a, tensor_b, tensor_out);

    // Read back and verify
    const result = try readTensorF32(tensor_out, ctx);
    defer allocator.free(result);

    // Expected: [1, 2, 3, 4]
    const expected = [_]f32{ 1.0, 2.0, 3.0, 4.0 };

    for (result, expected) |val, exp| {
        try std.testing.expectApproxEqAbs(exp, val, 0.001);
    }
}

test "op_execution: SUM_ROWS (sum reduction along rows)" {
    const allocator = std.testing.allocator;
    var gpa = std.heap.DebugAllocator(.{}){};
    defer _ = gpa.deinit();

    // Initialize backend
    try instance.instanceInit(allocator);
    defer instance.instanceDeinit();

    _ = try backend.getRegistry(allocator);
    defer backend.deinitRegistry();

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
    const ctx = try ensureTestBufferContext(allocator, dev);

    // Create tensors: SUM_ROWS sums each row
    // Input: 2x3 matrix [[1,2,3], [4,5,6]]
    const tensor_a = try createTensor(allocator, .F32, .{ 3, 2, 1, 1 });
    defer allocator.destroy(tensor_a);
    const tensor_b = try createTensor(allocator, .F32, .{ 1, 2, 1, 1 });
    defer allocator.destroy(tensor_b);

    // Input values: row-major layout
    const input_values = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0 };
    try fillTensorF32(tensor_a, allocator, &input_values);
    defer freeTensorF32Data(allocator, tensor_a, 6);

    _ = try ctx.allocateAndUpload(tensor_a);
    _ = try ctx.allocateForTensor(tensor_b);

    // Execute SUM_ROWS operation
    var exec_ctx = try test_exec.TestExecutionContext.init(allocator);
    defer exec_ctx.deinit();

    try exec_ctx.executeUnaryOp(.sum_rows, tensor_a, tensor_b);

    // Read back and verify
    const result = try readTensorF32(tensor_b, ctx);
    defer allocator.free(result);

    // Expected: [1+2+3, 4+5+6] = [6, 15]
    const expected_sum = [_]f32{ 6.0, 15.0 };

    for (result, expected_sum) |val, exp| {
        try std.testing.expectApproxEqAbs(exp, val, 0.001);
    }
}

test "op_execution: CUMSUM accumulates independently across rows" {
    const allocator = std.testing.allocator;
    try instance.instanceInit(allocator);
    defer instance.instanceDeinit();

    _ = try backend.getRegistry(allocator);
    defer backend.deinitRegistry();

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
    const ctx = try ensureTestBufferContext(allocator, dev);

    const input = try createTensor(allocator, .F32, .{ 4, 2, 1, 1 });
    defer allocator.destroy(input);
    try fillTensorF32(input, allocator, &.{ 1, 2, 3, 4, 10, 20, 30, 40 });
    defer freeTensorF32Data(allocator, input, 8);

    const output = try createTensor(allocator, .F32, .{ 4, 2, 1, 1 });
    defer allocator.destroy(output);
    _ = try ctx.allocateAndUpload(input);
    _ = try ctx.allocateForTensor(output);

    var exec_ctx = try test_exec.TestExecutionContext.init(allocator);
    defer exec_ctx.deinit();
    try exec_ctx.executeUnaryOp(.cumsum, input, output);

    const result = try readTensorF32(output, ctx);
    defer allocator.free(result);
    const expected = [_]f32{ 1, 3, 6, 10, 10, 30, 60, 100 };
    for (result, expected) |actual, want| {
        try std.testing.expectApproxEqAbs(want, actual, 0.001);
    }
}

test "op_execution: SOLVE_TRI solves multiple right-hand sides" {
    const allocator = std.testing.allocator;
    try instance.instanceInit(allocator);
    defer instance.instanceDeinit();

    _ = try backend.getRegistry(allocator);
    defer backend.deinitRegistry();

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
    const ctx = try ensureTestBufferContext(allocator, dev);

    const matrix = try createTensor(allocator, .F32, .{ 3, 3, 1, 1 });
    defer allocator.destroy(matrix);
    try fillTensorF32(matrix, allocator, &.{ 2, 0, 0, 3, 1, 0, 1, -1, 4 });
    defer freeTensorF32Data(allocator, matrix, 9);

    const rhs = try createTensor(allocator, .F32, .{ 2, 3, 1, 1 });
    defer allocator.destroy(rhs);
    try fillTensorF32(rhs, allocator, &.{ 2, 4, 5, 7, 10, 0 });
    defer freeTensorF32Data(allocator, rhs, 6);

    const output = try createTensor(allocator, .F32, .{ 2, 3, 1, 1 });
    defer allocator.destroy(output);
    _ = try ctx.allocateAndUpload(matrix);
    _ = try ctx.allocateAndUpload(rhs);
    _ = try ctx.allocateForTensor(output);

    var exec_ctx = try test_exec.TestExecutionContext.init(allocator);
    defer exec_ctx.deinit();
    try exec_ctx.executeBinaryOp(.solve_tri, matrix, rhs, output);

    const result = try readTensorF32(output, ctx);
    defer allocator.free(result);
    const expected = [_]f32{ 1, 2, 2, 1, 2.75, -0.25 };
    for (result, expected) |actual, want| {
        try std.testing.expectApproxEqAbs(want, actual, 0.001);
    }
}

test "op_execution: FILL writes constant value" {
    const allocator = std.testing.allocator;
    var gpa = std.heap.DebugAllocator(.{}){};
    defer _ = gpa.deinit();

    try instance.instanceInit(allocator);
    defer instance.instanceDeinit();

    _ = try backend.getRegistry(allocator);
    defer backend.deinitRegistry();

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
    const ctx = try ensureTestBufferContext(allocator, dev);

    const tensor_out = try createTensor(allocator, .F32, .{ 6, 1, 1, 1 });
    defer allocator.destroy(tensor_out);
    setTensorParamF32(tensor_out, 0, -1.25);

    _ = try ctx.allocateForTensor(tensor_out);

    var exec_ctx = try test_exec.TestExecutionContext.init(allocator);
    defer exec_ctx.deinit();

    try exec_ctx.executeDestinationOnlyOp(.fill, tensor_out);

    const result = try readTensorF32(tensor_out, ctx);
    defer allocator.free(result);

    for (result) |val| {
        try std.testing.expectApproxEqAbs(@as(f32, -1.25), val, 0.001);
    }
}

test "op_execution: ARANGE writes linear sequence" {
    const allocator = std.testing.allocator;
    var gpa = std.heap.DebugAllocator(.{}){};
    defer _ = gpa.deinit();

    try instance.instanceInit(allocator);
    defer instance.instanceDeinit();

    _ = try backend.getRegistry(allocator);
    defer backend.deinitRegistry();

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
    const ctx = try ensureTestBufferContext(allocator, dev);

    const tensor_out = try createTensor(allocator, .F32, .{ 6, 1, 1, 1 });
    defer allocator.destroy(tensor_out);
    setTensorParamF32(tensor_out, 0, 2.0);
    setTensorParamF32(tensor_out, 2, 0.5);

    _ = try ctx.allocateForTensor(tensor_out);

    var exec_ctx = try test_exec.TestExecutionContext.init(allocator);
    defer exec_ctx.deinit();

    try exec_ctx.executeDestinationOnlyOp(.arange, tensor_out);

    const result = try readTensorF32(tensor_out, ctx);
    defer allocator.free(result);

    const expected = [_]f32{ 2.0, 2.5, 3.0, 3.5, 4.0, 4.5 };
    for (result, expected) |val, exp| {
        try std.testing.expectApproxEqAbs(exp, val, 0.001);
    }
}

test "op_execution: ARGSORT (sort indices by value)" {
    const allocator = std.testing.allocator;
    var gpa = std.heap.DebugAllocator(.{}){};
    defer _ = gpa.deinit();

    // Initialize backend
    try instance.instanceInit(allocator);
    defer instance.instanceDeinit();

    _ = try backend.getRegistry(allocator);
    defer backend.deinitRegistry();

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
    const ctx = try ensureTestBufferContext(allocator, dev);

    // Create tensors: ARGSORT returns indices that would sort the array
    const tensor_a = try createTensor(allocator, .F32, .{ 5, 1, 1, 1 });
    defer allocator.destroy(tensor_a);
    const tensor_b = try createTensor(allocator, .I32, .{ 5, 1, 1, 1 });
    defer allocator.destroy(tensor_b);

    // Input values: [3.0, 1.0, 4.0, 1.5, 2.0]
    const input_values = [_]f32{ 3.0, 1.0, 4.0, 1.5, 2.0 };
    try fillTensorF32(tensor_a, allocator, &input_values);
    defer freeTensorF32Data(allocator, tensor_a, 5);
    tensor_b.op_params[0] = @backingInt(ggml.ggml_sort_order.ASC);

    _ = try ctx.allocateAndUpload(tensor_a);
    _ = try ctx.allocateForTensor(tensor_b);

    // Execute ARGSORT operation
    var exec_ctx = try test_exec.TestExecutionContext.init(allocator);
    defer exec_ctx.deinit();

    try exec_ctx.executeUnaryOp(.argsort, tensor_a, tensor_b);

    // Read back and verify
    const result = try readTensorI32(tensor_b, ctx);
    defer allocator.free(result);

    // Expected indices (sorted order): [1, 3, 4, 0, 2]
    // Values at those indices: [1.0, 1.5, 2.0, 3.0, 4.0]
    const expected_indices = [_]i32{ 1, 3, 4, 0, 2 };

    for (result, expected_indices) |val, exp| {
        try std.testing.expectEqual(exp, val);
    }
}

test "op_execution: TOPK k=1 returns the maximum-value index" {
    const allocator = std.testing.allocator;
    var gpa = std.heap.DebugAllocator(.{}){};
    defer _ = gpa.deinit();

    try instance.instanceInit(allocator);
    defer instance.instanceDeinit();

    _ = try backend.getRegistry(allocator);
    defer backend.deinitRegistry();

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
    const ctx = try ensureTestBufferContext(allocator, dev);

    const tensor_a = try createTensor(allocator, .F32, .{ 5, 1, 1, 1 });
    defer allocator.destroy(tensor_a);
    try fillTensorF32(tensor_a, allocator, &[_]f32{ 3.0, 1.0, 4.0, 1.5, 2.0 });
    defer freeTensorF32Data(allocator, tensor_a, 5);

    const tensor_b = try createTensor(allocator, .I32, .{ 1, 1, 1, 1 });
    defer allocator.destroy(tensor_b);

    _ = try ctx.allocateAndUpload(tensor_a);
    _ = try ctx.allocateForTensor(tensor_b);

    var exec_ctx = try test_exec.TestExecutionContext.init(allocator);
    defer exec_ctx.deinit();

    try exec_ctx.executeUnaryOp(.top_k, tensor_a, tensor_b);

    const result = try readTensorI32(tensor_b, ctx);
    defer allocator.free(result);

    try std.testing.expectEqual(@as(i32, 2), result[0]);
}

test "op_execution: TOPK performs multi-pass reduction for wide rows" {
    const allocator = std.testing.allocator;
    var gpa = std.heap.DebugAllocator(.{}){};
    defer _ = gpa.deinit();

    try instance.instanceInit(allocator);
    defer instance.instanceDeinit();

    _ = try backend.getRegistry(allocator);
    defer backend.deinitRegistry();

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
    const ctx = try ensureTestBufferContext(allocator, dev);

    const ncols = 1500;
    const nrows = 2;
    const tensor_a = try createTensor(allocator, .F32, .{ ncols, nrows, 1, 1 });
    defer allocator.destroy(tensor_a);
    const input = try allocator.alloc(f32, ncols * nrows);
    defer allocator.free(input);

    for (0..ncols) |i| {
        input[i] = @floatFromInt(i);
        input[ncols + i] = @floatFromInt(4000 - i);
    }
    tensor_a.data = @ptrCast(input.ptr);

    const tensor_b = try createTensor(allocator, .I32, .{ 3, nrows, 1, 1 });
    defer allocator.destroy(tensor_b);

    _ = try ctx.allocateAndUpload(tensor_a);
    _ = try ctx.allocateForTensor(tensor_b);

    var exec_ctx = try test_exec.TestExecutionContext.init(allocator);
    defer exec_ctx.deinit();

    try exec_ctx.executeUnaryOp(.top_k, tensor_a, tensor_b);

    const result = try readTensorI32(tensor_b, ctx);
    defer allocator.free(result);

    var row0 = [_]i32{ result[0], result[1], result[2] };
    var row1 = [_]i32{ result[3], result[4], result[5] };
    var expected0 = [_]i32{ 1497, 1498, 1499 };
    var expected1 = [_]i32{ 0, 1, 2 };

    sortI32(row0[0..]);
    sortI32(row1[0..]);
    sortI32(expected0[0..]);
    sortI32(expected1[0..]);

    for (row0, expected0) |val, exp| {
        try std.testing.expectEqual(exp, val);
    }
    for (row1, expected1) |val, exp| {
        try std.testing.expectEqual(exp, val);
    }
}

test "op_execution: TIMESTEP_EMBEDDING uses vendor push-constant ABI" {
    const allocator = std.testing.allocator;
    var gpa = std.heap.DebugAllocator(.{}){};
    defer _ = gpa.deinit();

    try instance.instanceInit(allocator);
    defer instance.instanceDeinit();

    _ = try backend.getRegistry(allocator);
    defer backend.deinitRegistry();

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
    const ctx = try ensureTestBufferContext(allocator, dev);

    const timesteps = try createTensor(allocator, .F32, .{ 3, 1, 1, 1 });
    defer allocator.destroy(timesteps);
    try fillTensorF32(timesteps, allocator, &[_]f32{ 0.0, 1.0, 2.0 });
    defer freeTensorF32Data(allocator, timesteps, 3);

    const embedding = try createTensor(allocator, .F32, .{ 4, 3, 1, 1 });
    defer allocator.destroy(embedding);
    embedding.op_params[0] = 4;
    embedding.op_params[1] = 10000;

    _ = try ctx.allocateAndUpload(timesteps);
    _ = try ctx.allocateForTensor(embedding);

    var exec_ctx = try test_exec.TestExecutionContext.init(allocator);
    defer exec_ctx.deinit();

    try exec_ctx.executeTimestepEmbedding(timesteps, embedding);

    const result = try readTensorF32(embedding, ctx);
    defer allocator.free(result);

    const expected = [_]f32{
        1.0,
        1.0,
        0.0,
        0.0,
        @cos(@as(f32, 1.0)),
        @cos(@as(f32, 0.01)),
        @sin(@as(f32, 1.0)),
        @sin(@as(f32, 0.01)),
        @cos(@as(f32, 2.0)),
        @cos(@as(f32, 0.02)),
        @sin(@as(f32, 2.0)),
        @sin(@as(f32, 0.02)),
    };

    for (result, expected) |val, exp| {
        try std.testing.expectApproxEqAbs(exp, val, 0.001);
    }
}

test "op_execution: POOL_2D average pooling follows vendor op_params order" {
    const allocator = std.testing.allocator;
    var gpa = std.heap.DebugAllocator(.{}){};
    defer _ = gpa.deinit();

    try instance.instanceInit(allocator);
    defer instance.instanceDeinit();

    _ = try backend.getRegistry(allocator);
    defer backend.deinitRegistry();

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
    const ctx = try ensureTestBufferContext(allocator, dev);

    const input = try createTensor(allocator, .F32, .{ 4, 3, 1, 1 });
    defer allocator.destroy(input);
    try fillTensorF32(input, allocator, &[_]f32{
        1.0, 2.0,  3.0,  4.0,
        5.0, 6.0,  7.0,  8.0,
        9.0, 10.0, 11.0, 12.0,
    });
    defer freeTensorF32Data(allocator, input, 12);

    const pooled = try createTensor(allocator, .F32, .{ 2, 2, 1, 1 });
    defer allocator.destroy(pooled);
    pooled.op_params[0] = 1;
    pooled.op_params[1] = 2;
    pooled.op_params[2] = 2;
    pooled.op_params[3] = 2;
    pooled.op_params[4] = 1;
    pooled.op_params[5] = 0;
    pooled.op_params[6] = 0;

    _ = try ctx.allocateAndUpload(input);
    _ = try ctx.allocateForTensor(pooled);

    var exec_ctx = try test_exec.TestExecutionContext.init(allocator);
    defer exec_ctx.deinit();

    try exec_ctx.executePool2d(input, pooled);

    const result = try readTensorF32(pooled, ctx);
    defer allocator.free(result);

    const expected = [_]f32{ 3.5, 5.5, 7.5, 9.5 };
    for (result, expected) |val, exp| {
        try std.testing.expectApproxEqAbs(exp, val, 0.001);
    }
}

test "op_execution: IM2COL uses src1 input layout and explicit im2col push constants" {
    const allocator = std.testing.allocator;
    var gpa = std.heap.DebugAllocator(.{}){};
    defer _ = gpa.deinit();

    try instance.instanceInit(allocator);
    defer instance.instanceDeinit();

    _ = try backend.getRegistry(allocator);
    defer backend.deinitRegistry();

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
    const ctx = try ensureTestBufferContext(allocator, dev);

    const kernel = try createTensor(allocator, .F32, .{ 2, 2, 1, 1 });
    defer allocator.destroy(kernel);

    const input = try createTensor(allocator, .F32, .{ 4, 3, 1, 1 });
    defer allocator.destroy(input);
    try fillTensorF32(input, allocator, &[_]f32{
        1.0, 2.0,  3.0,  4.0,
        5.0, 6.0,  7.0,  8.0,
        9.0, 10.0, 11.0, 12.0,
    });
    defer freeTensorF32Data(allocator, input, 12);

    const unfolded = try createTensor(allocator, .F32, .{ 4, 2, 2, 1 });
    defer allocator.destroy(unfolded);
    unfolded.op_params[0] = 2;
    unfolded.op_params[1] = 1;
    unfolded.op_params[2] = 0;
    unfolded.op_params[3] = 0;
    unfolded.op_params[4] = 1;
    unfolded.op_params[5] = 1;
    unfolded.op_params[6] = 1;

    _ = try ctx.allocateAndUpload(input);
    _ = try ctx.allocateForTensor(unfolded);

    var exec_ctx = try test_exec.TestExecutionContext.init(allocator);
    defer exec_ctx.deinit();

    try exec_ctx.executeIm2Col(kernel, input, unfolded);

    const result = try readTensorF32(unfolded, ctx);
    defer allocator.free(result);

    const expected = [_]f32{
        1.0, 2.0, 5.0,  6.0,
        3.0, 4.0, 7.0,  8.0,
        5.0, 6.0, 9.0,  10.0,
        7.0, 8.0, 11.0, 12.0,
    };
    for (result, expected) |val, exp| {
        try std.testing.expectApproxEqAbs(exp, val, 0.001);
    }
}
