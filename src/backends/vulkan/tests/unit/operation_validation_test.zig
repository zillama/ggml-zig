// Operation metadata tests.
// These tests validate support tables, offload heuristics, and local tensor
// shape/math examples. Real shader execution coverage lives in
// op_execution_test.zig and the Vulkan E2E suite.

const std = @import("std");
const backend = @import("../../backend.zig");

// Simplified tensor stub for testing
const TensorStub = struct {
    type_: backend.GgmlOp,
    dims: [4]i64,
    data: []const f32,

    fn nelements(self: *const TensorStub) i64 {
        return self.dims[0] * self.dims[1] * self.dims[2] * self.dims[3];
    }
};

// ============================================================================
// Operation Support Tests
// ============================================================================

test "operation: support queries comprehensive" {
    // Verify operation support matches implementation
    const supported_ops = [_]backend.GgmlOp{
        .add,      .mul,     .div,      .sub,
        .rms_norm, .mul_mat, .rope,     .soft_max,
        .cpy,      .dup,     .get_rows, .concat,
    };

    for (supported_ops) |op| {
        try std.testing.expect(backend.deviceSupportsOp(0, op));
    }

    const unsupported_ops = [_]backend.GgmlOp{
        .out_prod,
        .flash_attn_back,
        .get_rows_back,
    };

    for (unsupported_ops) |op| {
        try std.testing.expect(!backend.deviceSupportsOp(0, op));
    }

    std.debug.print("✓ Operation support queries validated\n", .{});
}

test "operation: offload decision logic" {
    // Small batch - should not offload
    try std.testing.expect(!backend.shouldOffloadOp(.add, 16, 1));

    // Large batch - should offload
    try std.testing.expect(backend.shouldOffloadOp(.add, 64, 1));
    try std.testing.expect(backend.shouldOffloadOp(.mul_mat, 128, 1));

    // GET_ROWS never offloaded (high overhead)
    try std.testing.expect(!backend.shouldOffloadOp(.get_rows, 1000, 1));

    // MUL_MAT_ID requires large batch in dim2
    try std.testing.expect(!backend.shouldOffloadOp(.mul_mat_id, 64, 8));
    try std.testing.expect(backend.shouldOffloadOp(.mul_mat_id, 64, 64));

    std.debug.print("✓ Offload decision logic validated\n", .{});
}

// ============================================================================
// Tensor Metadata Tests
// ============================================================================

test "operation metadata: ADD tensor structure" {
    // Input vectors: [1, 2, 3, 4] + [5, 6, 7, 8] = [6, 8, 10, 12]
    const a_data = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    const b_data = [_]f32{ 5.0, 6.0, 7.0, 8.0 };
    const expected = [_]f32{ 6.0, 8.0, 10.0, 12.0 };

    const tensor_a = TensorStub{
        .type_ = .add,
        .dims = [4]i64{ 4, 1, 1, 1 },
        .data = &a_data,
    };

    const tensor_b = TensorStub{
        .type_ = .add,
        .dims = [4]i64{ 4, 1, 1, 1 },
        .data = &b_data,
    };

    try std.testing.expectEqual(@as(i64, 4), tensor_a.nelements());
    try std.testing.expectEqual(@as(i64, 4), tensor_b.nelements());

    var out: [4]f32 = undefined;
    for (a_data, b_data, 0..) |a, b, i| out[i] = a + b;
    try std.testing.expectEqualSlices(f32, &expected, &out);

    // Verify ADD is supported
    try std.testing.expect(backend.deviceSupportsOp(0, .add));

    std.debug.print("✓ ADD tensor structure validated\n", .{});
}

test "operation metadata: MUL tensor structure" {
    // Element-wise multiply: [2, 3, 4, 5] * [1, 2, 3, 4] = [2, 6, 12, 20]
    const a_data = [_]f32{ 2.0, 3.0, 4.0, 5.0 };
    const b_data = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    const expected = [_]f32{ 2.0, 6.0, 12.0, 20.0 };

    const tensor_a = TensorStub{
        .type_ = .mul,
        .dims = [4]i64{ 4, 1, 1, 1 },
        .data = &a_data,
    };

    const tensor_b = TensorStub{
        .type_ = .mul,
        .dims = [4]i64{ 4, 1, 1, 1 },
        .data = &b_data,
    };

    try std.testing.expectEqual(@as(i64, 4), tensor_a.nelements());
    try std.testing.expectEqual(@as(i64, 4), tensor_b.nelements());

    var out: [4]f32 = undefined;
    for (a_data, b_data, 0..) |a, b, i| out[i] = a * b;
    try std.testing.expectEqualSlices(f32, &expected, &out);

    // Verify MUL is supported
    try std.testing.expect(backend.deviceSupportsOp(0, .mul));

    std.debug.print("✓ MUL tensor structure validated\n", .{});
}

test "operation metadata: MUL_MAT tensor structure" {
    // 2x2 matrix multiplication
    const a_data = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    const b_data = [_]f32{ 5.0, 6.0, 7.0, 8.0 };
    const expected = [_]f32{ 19.0, 22.0, 43.0, 50.0 };

    const tensor_a = TensorStub{
        .type_ = .mul_mat,
        .dims = [4]i64{ 2, 2, 1, 1 },
        .data = &a_data,
    };

    const tensor_b = TensorStub{
        .type_ = .mul_mat,
        .dims = [4]i64{ 2, 2, 1, 1 },
        .data = &b_data,
    };

    try std.testing.expectEqual(@as(i64, 4), tensor_a.nelements());
    try std.testing.expectEqual(@as(i64, 4), tensor_b.nelements());

    // Row-major 2x2 matmul: C = A * B
    var out: [4]f32 = undefined;
    out[0] = a_data[0] * b_data[0] + a_data[1] * b_data[2];
    out[1] = a_data[0] * b_data[1] + a_data[1] * b_data[3];
    out[2] = a_data[2] * b_data[0] + a_data[3] * b_data[2];
    out[3] = a_data[2] * b_data[1] + a_data[3] * b_data[3];
    try std.testing.expectEqualSlices(f32, &expected, &out);

    // Verify MUL_MAT is supported
    try std.testing.expect(backend.deviceSupportsOp(0, .mul_mat));

    std.debug.print("✓ MUL_MAT tensor structure validated\n", .{});
}

test "operation metadata: RMS_NORM tensor structure" {
    // RMS normalization input
    const data = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0 };

    const tensor = TensorStub{
        .type_ = .rms_norm,
        .dims = [4]i64{ 8, 1, 1, 1 },
        .data = &data,
    };

    try std.testing.expectEqual(@as(i64, 8), tensor.nelements());

    // Basic RMS norm invariant: mean(square(x / rms(x))) == 1 (within tolerance)
    var sum_sq: f32 = 0;
    for (data) |x| sum_sq += x * x;
    const mean_sq = sum_sq / @as(f32, @floatFromInt(data.len));
    const rms = std.math.sqrt(mean_sq);
    try std.testing.expect(rms > 0);

    const eps: f32 = 1e-6;
    var norm_sum_sq: f32 = 0;
    for (data) |x| {
        const y = x / (rms + eps);
        try std.testing.expect(std.math.isFinite(y));
        norm_sum_sq += y * y;
    }
    const norm_mean_sq = norm_sum_sq / @as(f32, @floatFromInt(data.len));
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), norm_mean_sq, 1e-4);

    // Verify RMS_NORM is supported
    try std.testing.expect(backend.deviceSupportsOp(0, .rms_norm));

    std.debug.print("✓ RMS_NORM tensor structure validated\n", .{});
}

// ============================================================================
// Metadata Integration Tests
// ============================================================================

test "operation metadata: backend reports critical op support" {
    // Verify key operations are supported
    const critical_ops = [_]backend.GgmlOp{
        .add, .mul, .mul_mat, .rms_norm, .rope, .soft_max,
    };

    for (critical_ops) |op| {
        try std.testing.expect(backend.deviceSupportsOp(0, op));
    }

    std.debug.print("✓ Backend graph compute pipeline ready for operation validation\n", .{});
}
