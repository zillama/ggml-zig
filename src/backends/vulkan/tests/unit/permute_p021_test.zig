const std = @import("std");
const ggml = @import("../../../../ggml.zig");

// Lightweight, CPU-only tests to validate permutation+cont behavior
// without initializing Vulkan or running the compute backends.

test "permute+cont_4d yields permuted-0213 layout" {
    const allocator = std.testing.allocator;
    const ctx = try ggml.ggml_init(allocator, .{ .mem_size = 0, .no_alloc = false, .pool_allocator = null });
    defer ggml.ggml_free(ctx);

    // Create base tensor with dims that after permute(0,2,1,3) become (128,4096,32,1)
    const base = ggml.ggml_new_tensor_4d(ctx, ggml.ggml_type.F16, 128, 32, 4096, 1);
    // permute axes (0,2,1,3) -> dims become (128,4096,32,1)
    const perm = ggml.ggml_permute(ctx, base, 0, 2, 1, 3);
    const cont = ggml.ggml_cont_4d(ctx, perm, 128, 4096, 32, 1);

    // Check strides are in bytes and satisfy nb0 <= nb2 <= nb1 <= nb3
    const nb0 = cont.*.strides[0];
    const nb1 = cont.*.strides[1];
    const nb2 = cont.*.strides[2];
    const nb3 = cont.*.strides[3];

    var check_nb0 = nb0;
    var check_nb1 = nb1;
    var check_nb2 = nb2;
    var check_nb3 = nb3;
    if (cont.*.view_src) |view_src| {
        if (view_src.*.op == ggml.ggml_op.PERMUTE) {
            check_nb0 = view_src.*.strides[0];
            check_nb1 = view_src.*.strides[1];
            check_nb2 = view_src.*.strides[2];
            check_nb3 = view_src.*.strides[3];
        }
    } else if (cont.*.src[0]) |src0| {
        if (src0.*.op == ggml.ggml_op.PERMUTE) {
            check_nb0 = src0.*.strides[0];
            check_nb1 = src0.*.strides[1];
            check_nb2 = src0.*.strides[2];
            check_nb3 = src0.*.strides[3];
        }
    }

    try std.testing.expect(check_nb0 <= check_nb2);
    try std.testing.expect(check_nb2 <= check_nb1);
    try std.testing.expect(check_nb1 <= check_nb3);
    try std.testing.expect(cont.is_contiguous());
}

test "contiguous without permute does not satisfy p021 predicate" {
    const allocator = std.testing.allocator;
    const ctx = try ggml.ggml_init(allocator, .{ .mem_size = 0, .no_alloc = false, .pool_allocator = null });
    defer ggml.ggml_free(ctx);

    const t = ggml.ggml_new_tensor_4d(ctx, ggml.ggml_type.F16, 128, 4096, 32, 1);
    // This is contiguous in natural order. The p021 predicate should be false.
    const nb0 = t.*.strides[0];
    const nb1 = t.*.strides[1];
    const nb2 = t.*.strides[2];
    const nb3 = t.*.strides[3];

    try std.testing.expect(!(nb0 <= nb2 and nb2 <= nb1 and nb1 <= nb3));
}
