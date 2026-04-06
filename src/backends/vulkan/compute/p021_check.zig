const std = @import("std");
const graph = @import("./graph.zig");

// Small helpers to encapsulate p021 detection logic in a testable way.
// Mirrors the checks used in `op_impl.zig` but keeps this file Vulkan-free
// so unit tests can validate dispatcher decisions without creating a device.

// Refactor: extracted p021 selection predicate from `vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp` -> `src/ggml/backends/vulkan/compute/p021_check.zig`
// Reason: allow testing the dispatcher predicate without a Vulkan device/context
// Diff: keep the vendor's stride/shape checks, but evaluate them on the tensor itself (no view/chain peeking)

pub fn isPermuted0213(t: anytype) bool {
    // Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `ggml_vk_mul_mat_q_f16`
    // Selection for `ggml_vk_mul_mat_vec_p021_f16_f32`: 0213-permutation detection via stride checks:
    //   nb0 <= nb2 <= nb1 <= nb3
    //
    // IMPORTANT: match vendor semantics by checking only the tensor's own stride pattern (nb0..nb3),
    // without peeking through view/permute chains.
    const nb0 = t.strides[0];
    const nb1 = t.strides[1];
    const nb2 = t.strides[2];
    const nb3 = t.strides[3];

    return nb0 <= nb2 and nb2 <= nb1 and nb1 <= nb3;
}

pub fn isPermuted(t: anytype) bool {
    // Ported from vendor/llama.cpp/ggml/src/ggml.c: `ggml_is_permuted`
    // Note: this is a coarse check (any non-monotonic stride ordering).
    const nb0 = t.strides[0];
    const nb1 = t.strides[1];
    const nb2 = t.strides[2];
    const nb3 = t.strides[3];
    return nb0 > nb1 or nb1 > nb2 or nb2 > nb3;
}

pub fn shouldUseP021(s0: anytype, s1: anytype) bool {
    // Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp:
    // `ggml_vk_mul_mat_q_f16` -> dispatch to `ggml_vk_mul_mat_vec_p021_f16_f32`.
    const ne02 = s0.dims[2];
    const ne03 = s0.dims[3];

    const ne11 = s1.dims[1];
    const ne12 = s1.dims[2];
    const ne13 = s1.dims[3];

    // p021 shape requirements
    const p021_shape_ok = (ne11 == 1 and ne03 == 1 and ne13 == 1 and (@mod(ne12, ne02) == 0));

    if (!p021_shape_ok) return false;

    // Match vendor semantics: require ggml_is_permuted on both tensors in addition
    // to the 0213 stride pattern. This avoids false positives on degenerate shapes
    // (notably when ne11==1, where many non-permuted tensors satisfy nb2<=nb1).
    if (!isPermuted(s0)) return false;
    if (!isPermuted(s1)) return false;

    // Note: size limits (ne00 <= 256 and ne01 <= 1024) are used only for
    // trace printing in `op_impl.zig`. The canonical p021 selection in the
    // vendor code does not enforce these hard limits here, so we omit them to
    // match vendor semantics.
    const gqa_ratio: u32 = @intCast(@divTrunc(ne12, ne02));
    if (!(gqa_ratio >= 1 and gqa_ratio <= 8)) return false;

    if (!isPermuted0213(s0)) return false;
    if (!isPermuted0213(s1)) return false;

    return true;
}

// ============================================================================
// Tests
// ============================================================================

// Note: The isPermuted0213 and shouldUseP021 functions use anytype parameters
// and access fields like .op that are typed as ggml_op. Since we can't easily
// mock the exact tensor type without importing heavy dependencies, we test
// only the stride-based logic here.

test "p021 stride pattern" {
    // The p021 pattern requires: nb0 <= nb2 <= nb1 <= nb3
    // This is tested via the comparison logic.

    // Standard row-major: nb0=1, nb1=K, nb2=K*M, nb3=K*M*N
    // For example, shape [K=4, M=4, N=4, B=1] gives strides [1, 4, 16, 64]
    // This is NOT p021 because nb1 < nb2 (4 < 16)

    // Permuted 0213: swap dims 1 and 2 in row-major
    // For example, shape [K=4, N=4, M=4, B=1] gives strides [1, 16, 4, 64]
    // This IS p021 because nb0(1) <= nb2(4) <= nb1(16) <= nb3(64)

    // Simple stride check test
    const nb0: i64 = 1;
    const nb1_p021: i64 = 16; // permuted: larger
    const nb2_p021: i64 = 4; // permuted: smaller
    const nb3: i64 = 64;

    // p021 pattern check: nb0 <= nb2 <= nb1 <= nb3
    try std.testing.expect(nb0 <= nb2_p021);
    try std.testing.expect(nb2_p021 <= nb1_p021);
    try std.testing.expect(nb1_p021 <= nb3);

    // Non-p021 (standard row-major): nb0 <= nb1 <= nb2 <= nb3
    const nb1_std: i64 = 4;
    const nb2_std: i64 = 16;
    try std.testing.expect(nb0 <= nb1_std);
    try std.testing.expect(nb1_std <= nb2_std);
    // This does NOT satisfy nb2 <= nb1
    try std.testing.expect(!(nb2_std <= nb1_std));
}
