const std = @import("std");
const ggml = @import("../../../../ggml.zig");
const p021 = @import("../../compute/p021_check.zig");

// Validate dispatcher-level p021 decision (without initializing Vulkan).

test "p021 dispatch candidate when both tensors are permuted and types match" {
    const allocator = std.testing.allocator;
    const ctx = try ggml.ggml_init(allocator, .{ .mem_size = 0, .no_alloc = false, .pool_allocator = null });
    defer ggml.ggml_free(ctx);

    // s0: base dims -> permute(0,2,1,3) dims (128,4096,32,1)
    const base0 = ggml.ggml_new_tensor_4d(ctx, ggml.ggml_type.F16, 128, 32, 4096, 1);
    const s0 = ggml.ggml_permute(ctx, base0, 0, 2, 1, 3);

    // s1: base dims -> permute dims with ne11 == 1 and ne12 divisible by ne02
    const base1 = ggml.ggml_new_tensor_4d(ctx, ggml.ggml_type.F32, 8, 32, 1, 1);
    const s1 = ggml.ggml_permute(ctx, base1, 0, 2, 1, 3); // dims -> (8,1,32,1)

    try std.testing.expect(p021.isPermuted0213(s0.*));
    try std.testing.expect(p021.isPermuted0213(s1.*));
    try std.testing.expect(p021.shouldUseP021(s0.*, s1.*));
}

test "p021 dispatch not chosen when second tensor is not permuted" {
    const allocator = std.testing.allocator;
    const ctx = try ggml.ggml_init(allocator, .{ .mem_size = 0, .no_alloc = false, .pool_allocator = null });
    defer ggml.ggml_free(ctx);

    const base0 = ggml.ggml_new_tensor_4d(ctx, ggml.ggml_type.F16, 128, 32, 4096, 1);
    const perm0 = ggml.ggml_permute(ctx, base0, 0, 2, 1, 3);
    const s0 = perm0;

    // s1 is contiguous without permute
    const s1 = ggml.ggml_new_tensor_4d(ctx, ggml.ggml_type.F32, 8, 1, 32, 1);

    try std.testing.expect(p021.isPermuted0213(s0.*));
    // Degenerate contiguous shapes can still satisfy the bare 0213 stride
    // ordering. The dispatcher must additionally require the tensor to be
    // actually permuted via `isPermuted()`.
    try std.testing.expect(p021.isPermuted0213(s1.*));
    try std.testing.expect(!p021.isPermuted(s1.*));
    try std.testing.expect(!p021.shouldUseP021(s0.*, s1.*));
}

test "p021 regression: do not peek through view_src permute chain" {
    // Regression for the inference correctness bug where p021 selection would
    // incorrectly treat a VIEW tensor as 0213-permuted by looking through its
    // view_src/permute chain.
    //
    // Correct behavior (matches vendor selection): only the tensor's own strides
    // determine whether it is 0213-permuted.
    const allocator = std.testing.allocator;
    const ctx = try ggml.ggml_init(allocator, .{ .mem_size = 0, .no_alloc = false, .pool_allocator = null });
    defer ggml.ggml_free(ctx);

    // Start with a non-permuted contiguous tensor.
    const base0 = ggml.ggml_new_tensor_4d(ctx, ggml.ggml_type.F16, 128, 4096, 2, 1);
    try std.testing.expect(!p021.isPermuted0213(base0.*));

    // Create an actual permuted tensor whose strides satisfy the p021 pattern.
    const perm0 = ggml.ggml_permute(ctx, base0, 0, 2, 1, 3);
    try std.testing.expect(p021.isPermuted0213(perm0.*));

    // Create a VIEW of the permuted tensor, but with *non-permuted* contiguous strides.
    // If `isPermuted0213()` incorrectly peeks through view_src, it would return true here.
    const view0 = ggml.ggml_view_4d(
        ctx,
        perm0,
        128,
        4096,
        2,
        1,
        base0.*.strides[1],
        base0.*.strides[2],
        base0.*.strides[3],
        0,
    );
    try std.testing.expect(!p021.isPermuted0213(view0.*));

    // Ensure `shouldUseP021` also rejects the VIEW even if the second tensor is valid.
    const base1 = ggml.ggml_new_tensor_4d(ctx, ggml.ggml_type.F32, 8, 32, 1, 1);
    const perm1 = ggml.ggml_permute(ctx, base1, 0, 2, 1, 3);
    try std.testing.expect(p021.isPermuted0213(perm1.*));
    try std.testing.expect(!p021.shouldUseP021(view0.*, perm1.*));
}
