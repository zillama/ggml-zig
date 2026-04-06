// Vulkan push constant structures for compute shaders
// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp (lines 864-1344)
//
// Push constants provide a small, fast way to pass per-dispatch data to shaders.
// Vulkan guarantees at least 128 bytes; ggml relies on this limit.

const std = @import("std");
const descriptor = @import("descriptor.zig");
const vk_mod = @import("../core/vk.zig");
const vk = vk_mod.vk;

// =============================================================================
// Constants
// =============================================================================

/// Maximum size of push constants in bytes (Vulkan guaranteed minimum)
pub const MAX_PUSH_CONSTANT_SIZE: u32 = 128;

fn expectLayoutSize(comptime T: type, comptime expected_size: usize, comptime label: []const u8) void {
    if (@sizeOf(T) != expected_size) {
        @compileError(std.fmt.comptimePrint(
            "{s} size mismatch: expected {}, found {}",
            .{ label, expected_size, @sizeOf(T) },
        ));
    }
}

fn expectFieldOffset(comptime T: type, comptime field_name: []const u8, comptime expected_offset: usize, comptime label: []const u8) void {
    if (@offsetOf(T, field_name) != expected_offset) {
        @compileError(std.fmt.comptimePrint(
            "{s} offset mismatch: expected {}, found {}",
            .{ label, expected_offset, @offsetOf(T, field_name) },
        ));
    }
}

// =============================================================================
// Mat-Vec Fusion Flags
// =============================================================================

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp (lines 873-876)
// Flags for fused mat-vec operations with bias and scale
pub const MatVecFusionFlags = packed struct(u32) {
    bias0: bool = false, // 0x1
    bias1: bool = false, // 0x2
    scale0: bool = false, // 0x4
    scale1: bool = false, // 0x8
    _reserved: u28 = 0,

    pub const None = MatVecFusionFlags{};
    pub const Bias0 = MatVecFusionFlags{ .bias0 = true };
    pub const Bias1 = MatVecFusionFlags{ .bias1 = true };
    pub const Scale0 = MatVecFusionFlags{ .scale0 = true };
    pub const Scale1 = MatVecFusionFlags{ .scale1 = true };

    pub fn toInt(self: MatVecFusionFlags) u32 {
        return @bitCast(self);
    }
};

// =============================================================================
// Matrix Multiplication Push Constants
// =============================================================================

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp (lines 864-876)
// struct vk_mat_mat_push_constants
pub const MatMatPushConstants = extern struct {
    M: u32 = 0,
    N: u32 = 0,
    K: u32 = 0,
    stride_a: u32 = 0,
    stride_b: u32 = 0,
    stride_d: u32 = 0,
    batch_stride_a: u32 = 0,
    batch_stride_b: u32 = 0,
    batch_stride_d: u32 = 0,
    k_split: u32 = 0,
    ne02: u32 = 0,
    ne12: u32 = 0,
    broadcast2: u32 = 0,
    broadcast3: u32 = 0,
    padded_N: u32 = 0,
};

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp (lines 878-891)
// struct vk_mat_vec_push_constants
pub const MatVecPushConstants = extern struct {
    ncols: u32 = 0,
    stride_a: u32 = 0,
    stride_b: u32 = 0,
    stride_d: u32 = 0,
    batch_stride_a: u32 = 0,
    batch_stride_b: u32 = 0,
    batch_stride_d: u32 = 0,
    fusion_flags: u32 = 0, // MatVecFusionFlags
    ne02: u32 = 0,
    ne12: u32 = 0,
    broadcast2: u32 = 0,
    broadcast3: u32 = 0,
};

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp (lines 893-901)
// struct vk_mat_vec_p021_push_constants
pub const MatVecP021PushConstants = extern struct {
    ncols_x: u32 = 0,
    nrows_x: u32 = 0,
    nchannels_x: u32 = 0,
    nchannels_y: u32 = 0,
    b_offset: u32 = 0,
    d_offset: u32 = 0,
    fusion_flags: u32 = 0,
};

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp (lines 903-917)
// struct vk_mat_vec_nc_push_constants
pub const MatVecNcPushConstants = extern struct {
    ncols_x: u32 = 0,
    nrows_x: u32 = 0,
    row_stride_x: u32 = 0,
    channel_stride_x: u32 = 0,
    channel_stride_y: u32 = 0,
    channel_x_divisor: u32 = 0,
    ne12: u32 = 0,
    b_offset: u32 = 0,
    d_offset: u32 = 0,
    nb03: u32 = 0,
    nb13: u32 = 0,
    nb23: u32 = 0,
    fusion_flags: u32 = 0,
};

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp (lines 919-924)
// struct vk_mat_mat_id_push_constants
pub const MatMatIdPushConstants = extern struct {
    M: u32 = 0,
    N: u32 = 0,
    K: u32 = 0,
    stride_a: u32 = 0,
    stride_b: u32 = 0,
    stride_d: u32 = 0,
    batch_stride_a: u32 = 0,
    batch_stride_b: u32 = 0,
    batch_stride_d: u32 = 0,
    nei0: u32 = 0,
    nei1: u32 = 0,
    nbi1: u32 = 0,
    ne11: u32 = 0,
    padded_N: u32 = 0,
};

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp (lines 926-937)
// struct vk_mat_vec_id_push_constants
pub const MatVecIdPushConstants = extern struct {
    ncols: u32 = 0,
    stride_a: u32 = 0,
    stride_b: u32 = 0,
    stride_d: u32 = 0,
    batch_stride_a: u32 = 0,
    batch_stride_b: u32 = 0,
    batch_stride_d: u32 = 0,
    fusion_flags: u32 = 0,
    nei0: u32 = 0,
    ne11: u32 = 0,
};

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp:
// `ggml_vk_quantize_q8_1` push constant payload.
pub const QuantizeQ8_1PushConstants = extern struct {
    ne: u32 = 0,
};

// =============================================================================
// Flash Attention Push Constants
// =============================================================================

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp (lines 939-978)
// struct vk_flash_attn_push_constants
// Must fit in 128 bytes (static_assert in vendor code)
pub const FlashAttnPushConstants = extern struct {
    N: u32 = 0,
    KV: u32 = 0,

    ne1: u32 = 0,
    ne2: u32 = 0,
    ne3: u32 = 0,

    neq2: u32 = 0,
    neq3: u32 = 0,
    nek2: u32 = 0,
    nek3: u32 = 0,
    nev2: u32 = 0,
    nev3: u32 = 0,
    nem1: u32 = 0,
    nem2: u32 = 0,
    nem3: u32 = 0,

    nb01: u32 = 0,
    nb02: u32 = 0,
    nb03: u32 = 0,
    nb11: u32 = 0,
    nb12: u32 = 0,
    nb13: u32 = 0,
    nb21: u32 = 0,
    nb22: u32 = 0,
    nb23: u32 = 0,

    scale: f32 = 0.0,
    max_bias: f32 = 0.0,
    logit_softcap: f32 = 0.0,

    mask_n_head_log2: u32 = 0,
    m0: f32 = 0.0,
    m1: f32 = 0.0,

    gqa_ratio: u32 = 0,
    split_kv: u32 = 0,
    k_num: u32 = 0,

    comptime {
        // Verify size fits in push constant limit
        std.debug.assert(@sizeOf(FlashAttnPushConstants) <= MAX_PUSH_CONSTANT_SIZE);
    }
};

// =============================================================================
// Generic Operation Push Constants
// =============================================================================

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `struct vk_op_push_constants`
// Basic elementwise ops (generic_head.glsl)
pub const OpPushConstants = extern struct {
    KX: u32 = 0,
    KY: u32 = 0,
    param1: f32 = 0.0,
    param2: f32 = 0.0,
};

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp (lines 988-995)
// struct vk_op_glu_push_constants
pub const OpGluPushConstants = extern struct {
    N: u32 = 0,
    ne: u32 = 0,
    ne0: u32 = 0,
    ne00: u32 = 0,
    ne20: u32 = 0,
    mode: u32 = 0, // 0: default, 1: swapped, 2: split
    alpha: f32 = 0.0, // for swiglu_oai
    limit: f32 = 0.0,
};

// Alias for compatibility
pub const GluPushConstants = OpGluPushConstants;

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `struct vk_op_diag_mask_push_constants`
// Note: this must match `vendor/llama.cpp/ggml/src/ggml-vulkan/vulkan-shaders/diag_mask_inf.comp`.
pub const DiagMaskPushConstants = OpDiagMaskPushConstants;

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp (lines 1199-1217)
// struct vk_op_soft_max_push_constants
pub const SoftMaxPushConstants = extern struct {
    ncols: u32 = 0, // KX in vendor
    nrows_y: u32 = 0, // KY in vendor (was at end, moved to match vendor order)
    ne00: u32 = 0,
    ne01: u32 = 0,
    ne02: u32 = 0,
    ne12: u32 = 0,
    ne13: u32 = 0,
    nb11: u32 = 0,
    nb12: u32 = 0,
    nb13: u32 = 0,
    scale: f32 = 0.0,
    max_bias: f32 = 0.0,
    m0: f32 = 0.0, // f32 to match vendor
    m1: f32 = 0.0, // f32 to match vendor
    n_head_log2: u32 = 0,
    nrows_x: u32 = 0, // Added: matches vendor (nrows_x in vendor, was nrows_y in earlier code)
    has_sinks: u32 = 0, // Added: matches vendor
};

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp (lines 997-1009)
// struct vk_op_unary_push_constants
// Must fit in 128 bytes (static_assert in vendor code)
pub const OpUnaryPushConstants = extern struct {
    ne: u32 = 0,
    ne00: u32 = 0,
    ne01: u32 = 0,
    ne02: u32 = 0,
    ne03: u32 = 0,
    nb00: u32 = 0,
    nb01: u32 = 0,
    nb02: u32 = 0,
    nb03: u32 = 0,
    ne10: u32 = 0,
    ne11: u32 = 0,
    ne12: u32 = 0,
    ne13: u32 = 0,
    nb10: u32 = 0,
    nb11: u32 = 0,
    nb12: u32 = 0,
    nb13: u32 = 0,
    misalign_offsets: u32 = 0,
    param1: f32 = 0.0,
    param2: f32 = 0.0,
    // Fast division constants for source tensor
    ne0_012mp: u32 = 0,
    ne0_012L: u32 = 0,
    ne0_01mp: u32 = 0,
    ne0_01L: u32 = 0,
    ne0_0mp: u32 = 0,
    ne0_0L: u32 = 0,
    // Fast division constants for dest tensor
    ne1_012mp: u32 = 0,
    ne1_012L: u32 = 0,
    ne1_01mp: u32 = 0,
    ne1_01L: u32 = 0,
    ne1_0mp: u32 = 0,
    ne1_0L: u32 = 0,

    comptime {
        // Verify size fits in push constant limit (exactly 128 bytes)
        std.debug.assert(@sizeOf(OpUnaryPushConstants) <= MAX_PUSH_CONSTANT_SIZE);
    }
};

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp (lines 1043-1054)
// struct vk_op_pad_push_constants
pub const OpPadPushConstants = extern struct {
    ne: u32 = 0,
    ne00: u32 = 0,
    ne01: u32 = 0,
    ne02: u32 = 0,
    ne03: u32 = 0,
    nb00: u32 = 0,
    nb01: u32 = 0,
    nb02: u32 = 0,
    nb03: u32 = 0,
    ne10: u32 = 0,
    ne11: u32 = 0,
    ne12: u32 = 0,
    ne13: u32 = 0,
    nb10: u32 = 0,
    nb11: u32 = 0,
    nb12: u32 = 0,
    nb13: u32 = 0,
    misalign_offsets: u32 = 0,
    circular: u32 = 0,
    lp0: u32 = 0,
    rp0: u32 = 0,
    lp1: u32 = 0,
    rp1: u32 = 0,
    lp2: u32 = 0,
    rp2: u32 = 0,
    lp3: u32 = 0,
    rp3: u32 = 0,
};

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `struct vk_op_binary_push_constants`
pub const OpBinaryPushConstants = extern struct {
    ne: u32 = 0,
    ne00: u32 = 0,
    ne01: u32 = 0,
    ne02: u32 = 0,
    ne03: u32 = 0,
    nb00: u32 = 0,
    nb01: u32 = 0,
    nb02: u32 = 0,
    nb03: u32 = 0,
    ne10: u32 = 0,
    ne11: u32 = 0,
    ne12: u32 = 0,
    ne13: u32 = 0,
    nb10: u32 = 0,
    nb11: u32 = 0,
    nb12: u32 = 0,
    nb13: u32 = 0,
    ne20: u32 = 0,
    ne21: u32 = 0,
    ne22: u32 = 0,
    ne23: u32 = 0,
    nb20: u32 = 0,
    nb21: u32 = 0,
    nb22: u32 = 0,
    nb23: u32 = 0,
    misalign_offsets: u32 = 0,
    param1: f32 = 0.0,
    param2: f32 = 0.0,
    param3: i32 = 0,
};

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp (lines 1137-1148)
// struct vk_op_multi_add_push_constants
pub const OpMultiAddPushConstants = extern struct {
    // shape for dst
    ne20: u32 = 0,
    ne21: u32 = 0,
    ne22: u32 = 0,
    ne23: u32 = 0,

    // strides for srcs+dst (MAX_PARAMETER_COUNT x 4)
    nb: [descriptor.MAX_PARAMETER_COUNT][4]u32 = undefined,

    rms_partials: u32 = 0,

    pub fn init() OpMultiAddPushConstants {
        return OpMultiAddPushConstants{
            .nb = std.mem.zeroes([descriptor.MAX_PARAMETER_COUNT][4]u32),
        };
    }

    comptime {
        // Vendor: static_assert(sizeof(vk_op_multi_add_push_constants) <= 256)
        std.debug.assert(@sizeOf(OpMultiAddPushConstants) <= 256);
    }
};

// =============================================================================
// Specialized Operation Push Constants
// =============================================================================

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp (lines 1150-1155)
// struct vk_op_topk_moe_push_constants
pub const OpTopkMoePushConstants = extern struct {
    n_rows: u32 = 0,
    n_expert_used: u32 = 0,
    clamp_min: f32 = 0.0,
    clamp_max: f32 = 0.0,
};

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp (lines 1157-1164)
// struct vk_op_add_id_push_constants
pub const OpAddIdPushConstants = extern struct {
    ne0: u32 = 0,
    ne1: u32 = 0,
    s01: u32 = 0,
    s02: u32 = 0,
    s11: u32 = 0,
    s21: u32 = 0,
};

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp (lines 1166-1170)
// struct vk_op_diag_mask_push_constants
pub const OpDiagMaskPushConstants = extern struct {
    ncols: u32 = 0,
    rows_per_channel: u32 = 0,
    n_past: i32 = 0,
};

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp (lines 1172-1192)
// struct vk_op_rope_push_constants
pub const OpRopePushConstants = extern struct {
    rope_mode: u32 = 0,
    ncols: u32 = 0,
    n_dims: u32 = 0,
    freq_scale: f32 = 0.0,
    p_delta_rows: u32 = 0,
    freq_base: f32 = 0.0,
    ext_factor: f32 = 0.0,
    attn_factor: f32 = 0.0,
    corr_dims: [2]f32 = .{ 0.0, 0.0 },
    theta_scale: f32 = 0.0,
    has_ff: u32 = 0,
    ne02: u32 = 0,
    s1: u32 = 0,
    s2: u32 = 0,
    sections: [4]i32 = .{ 0, 0, 0, 0 },
    is_imrope: u32 = 0,
    is_back: u32 = 0,
    set_rows_stride: u32 = 0,
};

comptime {
    expectLayoutSize(MatMatPushConstants, 60, "vk_mat_mat_push_constants");
    expectFieldOffset(MatMatPushConstants, "k_split", 36, "vk_mat_mat_push_constants.k_split");
    expectFieldOffset(MatMatPushConstants, "padded_N", 56, "vk_mat_mat_push_constants.padded_N");

    expectLayoutSize(MatVecPushConstants, 48, "vk_mat_vec_push_constants");
    expectFieldOffset(MatVecPushConstants, "fusion_flags", 28, "vk_mat_vec_push_constants.fusion_flags");
    expectFieldOffset(MatVecPushConstants, "broadcast3", 44, "vk_mat_vec_push_constants.broadcast3");

    expectLayoutSize(MatVecP021PushConstants, 28, "vk_mat_vec_p021_push_constants");
    expectFieldOffset(MatVecP021PushConstants, "fusion_flags", 24, "vk_mat_vec_p021_push_constants.fusion_flags");

    expectLayoutSize(MatVecNcPushConstants, 52, "vk_mat_vec_nc_push_constants");
    expectFieldOffset(MatVecNcPushConstants, "fusion_flags", 48, "vk_mat_vec_nc_push_constants.fusion_flags");

    expectLayoutSize(MatMatIdPushConstants, 56, "vk_mat_mat_id_push_constants");
    expectFieldOffset(MatMatIdPushConstants, "padded_N", 52, "vk_mat_mat_id_push_constants.padded_N");

    expectLayoutSize(MatVecIdPushConstants, 40, "vk_mat_vec_id_push_constants");
    expectFieldOffset(MatVecIdPushConstants, "fusion_flags", 28, "vk_mat_vec_id_push_constants.fusion_flags");

    expectLayoutSize(QuantizeQ8_1PushConstants, 4, "vk_quantize_q8_1_push_constants");
    expectFieldOffset(QuantizeQ8_1PushConstants, "ne", 0, "vk_quantize_q8_1_push_constants.ne");

    expectLayoutSize(FlashAttnPushConstants, MAX_PUSH_CONSTANT_SIZE, "vk_flash_attn_push_constants");
    expectFieldOffset(FlashAttnPushConstants, "scale", 92, "vk_flash_attn_push_constants.scale");
    expectFieldOffset(FlashAttnPushConstants, "mask_n_head_log2", 104, "vk_flash_attn_push_constants.mask_n_head_log2");
    expectFieldOffset(FlashAttnPushConstants, "gqa_ratio", 116, "vk_flash_attn_push_constants.gqa_ratio");

    expectLayoutSize(OpPushConstants, 16, "vk_op_push_constants");
    expectFieldOffset(OpPushConstants, "param2", 12, "vk_op_push_constants.param2");

    expectLayoutSize(OpUnaryPushConstants, MAX_PUSH_CONSTANT_SIZE, "vk_op_unary_push_constants");
    expectFieldOffset(OpUnaryPushConstants, "param1", 72, "vk_op_unary_push_constants.param1");
    expectFieldOffset(OpUnaryPushConstants, "ne0_012mp", 80, "vk_op_unary_push_constants.ne0_012mp");
    expectFieldOffset(OpUnaryPushConstants, "ne1_0L", 124, "vk_op_unary_push_constants.ne1_0L");

    expectLayoutSize(OpBinaryPushConstants, 116, "vk_op_binary_push_constants");
    expectFieldOffset(OpBinaryPushConstants, "param1", 104, "vk_op_binary_push_constants.param1");
    expectFieldOffset(OpBinaryPushConstants, "param3", 112, "vk_op_binary_push_constants.param3");

    expectLayoutSize(OpDiagMaskPushConstants, 12, "vk_op_diag_mask_push_constants");
    expectLayoutSize(OpSoftMaxPushConstants, 68, "vk_op_soft_max_push_constants");
    expectFieldOffset(OpSoftMaxPushConstants, "n_head_log2", 56, "vk_op_soft_max_push_constants.n_head_log2");
    expectFieldOffset(OpSoftMaxPushConstants, "has_sinks", 64, "vk_op_soft_max_push_constants.has_sinks");

    expectLayoutSize(OpMultiAddPushConstants, 212, "vk_op_multi_add_push_constants");
    expectFieldOffset(OpMultiAddPushConstants, "rms_partials", 208, "vk_op_multi_add_push_constants.rms_partials");

    expectLayoutSize(OpRopePushConstants, 88, "vk_op_rope_push_constants");
    expectFieldOffset(OpRopePushConstants, "sections", 60, "vk_op_rope_push_constants.sections");
    expectFieldOffset(OpRopePushConstants, "set_rows_stride", 84, "vk_op_rope_push_constants.set_rows_stride");
}

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp (lines 1194-1197)
// struct vk_op_rms_norm_mul_rope_push_constants - fused operation
pub const OpRmsNormMulRopePushConstants = extern struct {
    bin: OpBinaryPushConstants = .{},
    rope: OpRopePushConstants = .{},
};

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp (lines 1199-1217)
// struct vk_op_soft_max_push_constants
pub const OpSoftMaxPushConstants = extern struct {
    KX: u32 = 0,
    KY: u32 = 0,
    ne00: u32 = 0,
    ne01: u32 = 0,
    ne02: u32 = 0,
    ne12: u32 = 0,
    ne13: u32 = 0,
    nb11: u32 = 0,
    nb12: u32 = 0,
    nb13: u32 = 0,
    scale: f32 = 0.0,
    max_bias: f32 = 0.0,
    m0: f32 = 0.0,
    m1: f32 = 0.0,
    n_head_log2: u32 = 0,
    nrows_x: u32 = 0,
    has_sinks: u32 = 0,
};

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp (lines 1219-1229)
// struct vk_op_argsort_push_constants
pub const OpArgsortPushConstants = extern struct {
    ncols: u32 = 0,
    ncols_padded: u32 = 0,
    ncols_padded_log2: u32 = 0,
    nrows: u32 = 0,
    order: u32 = 0,
    outer_start: u32 = 0,
    outer_end: u32 = 0,
    inner_start: u32 = 0,
    inner_end: u32 = 0,
};

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `struct vk_op_sum_rows_push_constants`
pub const OpSumRowsPushConstants = extern struct {
    n_cols: u32 = 0,
    ne01: u32 = 0,
    ne02: u32 = 0,
    nb01: u32 = 0,
    nb02: u32 = 0,
    nb03: u32 = 0,
    nb11: u32 = 0,
    nb12: u32 = 0,
    nb13: u32 = 0,
    weight: f32 = 0.0,
    misalign_offsets: u32 = 0,
    ne0_12mp: u32 = 0,
    ne0_12L: u32 = 0,
    ne0_1mp: u32 = 0,
    ne0_1L: u32 = 0,
};

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp (lines 1231-1239)
// struct vk_op_topk_push_constants
pub const OpTopkPushConstants = extern struct {
    orig_ncols: u32 = 0,
    ncols_input: u32 = 0,
    ncols_output: u32 = 0,
    k: u32 = 0,
    nrows: u32 = 0,
    first_pass: u32 = 0,
    last_pass: u32 = 0,
};

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp (lines 1241-1253)
// struct vk_op_im2col_push_constants
pub const OpIm2ColPushConstants = extern struct {
    dst_addr: u64 = 0,
    batch_offset: u32 = 0,
    offset_delta: u32 = 0,
    IC: u32 = 0,
    IW: u32 = 0,
    IH: u32 = 0,
    OW: u32 = 0,
    OH: u32 = 0,
    KW: u32 = 0,
    KH: u32 = 0,
    pelements: u32 = 0,
    CHW: u32 = 0,
    s0: i32 = 0,
    s1: i32 = 0,
    p0: i32 = 0,
    p1: i32 = 0,
    d0: i32 = 0,
    d1: i32 = 0,
};

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp (lines 1255-1285)
// struct vk_op_im2col_3d_push_constants
pub const OpIm2Col3dPushConstants = extern struct {
    dst_addr: u64 = 0,
    nb10: u32 = 0,
    nb11: u32 = 0,
    nb12: u32 = 0,
    nb13: u32 = 0,
    s0: u32 = 0,
    s1: u32 = 0,
    s2: u32 = 0,
    p0: u32 = 0,
    p1: u32 = 0,
    p2: u32 = 0,
    d0: u32 = 0,
    d1: u32 = 0,
    d2: u32 = 0,
    IW: u32 = 0,
    IH: u32 = 0,
    ID: u32 = 0,
    IC: u32 = 0,
    KW: u32 = 0,
    OH: u32 = 0,
    KD_KH_KW: u32 = 0,
    KH_KW: u32 = 0,
    IC_KD_KH_KW: u32 = 0,
    N_OD_OH: u32 = 0,
    OD_OH: u32 = 0,
    OD_OH_OW_IC_KD_KH_KW: u32 = 0,
    OH_OW_IC_KD_KH_KW: u32 = 0,
    OW_IC_KD_KH_KW: u32 = 0,
    misalign_offsets: u32 = 0,
};

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp (lines 1287-1291)
// struct vk_op_timestep_embedding_push_constants
pub const OpTimestepEmbeddingPushConstants = extern struct {
    nb1: u32 = 0,
    dim: u32 = 0,
    max_period: u32 = 0,
};

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp (lines 1293-1306)
// struct vk_op_conv_transpose_1d_push_constants
pub const OpConvTranspose1dPushConstants = extern struct {
    Cout: u32 = 0,
    Cin: u32 = 0,
    K: u32 = 0,
    L: u32 = 0,
    KL: u32 = 0,
    nb01: u32 = 0,
    nb02: u32 = 0,
    nb11: u32 = 0,
    nb1: u32 = 0,
    s0: i32 = 0,
};

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp (lines 1308-1317)
// struct vk_op_pool2d_push_constants
pub const OpPool2dPushConstants = extern struct {
    IW: u32 = 0,
    IH: u32 = 0,
    OW: u32 = 0,
    OH: u32 = 0,
    OC: u32 = 0,
    pelements: u32 = 0,
    op: u32 = 0,
    k0: i32 = 0,
    k1: i32 = 0,
    s0: i32 = 0,
    s1: i32 = 0,
    p0: i32 = 0,
    p1: i32 = 0,
};

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp (lines 1319-1324)
// struct vk_op_rwkv_wkv6_push_constants
pub const OpRwkvWkv6PushConstants = extern struct {
    B: u32 = 0,
    T: u32 = 0,
    C: u32 = 0,
    H: u32 = 0,
};

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp (lines 1326-1331)
// struct vk_op_rwkv_wkv7_push_constants
pub const OpRwkvWkv7PushConstants = extern struct {
    B: u32 = 0,
    T: u32 = 0,
    C: u32 = 0,
    H: u32 = 0,
};

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp (lines 1332-1338)
// struct vk_op_ssm_scan_push_constants
pub const OpSsmScanPushConstants = extern struct {
    nb02: u32 = 0,
    nb03: u32 = 0,
    nb12: u32 = 0,
    nb13: u32 = 0,
    nb21: u32 = 0,
    nb22: u32 = 0,
    nb31: u32 = 0,
    nb42: u32 = 0,
    nb43: u32 = 0,
    nb52: u32 = 0,
    nb53: u32 = 0,
    s_off: u32 = 0,
    n_head: u32 = 0,
    d_head: u32 = 0,
    n_group: u32 = 0,
    n_tok: u32 = 0,
};

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp (lines 1339-1344)
// struct vk_op_ssm_conv_push_constants
pub const OpSsmConvPushConstants = extern struct {
    nb01: u32 = 0,
    nb02: u32 = 0,
    nb11: u32 = 0,
    dst_nb0: u32 = 0,
    dst_nb1: u32 = 0,
    dst_nb2: u32 = 0,
    nc: u32 = 0,
    ncs: u32 = 0,
    nr: u32 = 0,
    n_t: u32 = 0,
    n_s: u32 = 0,
};

// =============================================================================
// Fast Division Helper
// =============================================================================

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp (lines 1096-1108)
// Computes magic multiplier and shift for fast division in shaders.
// See https://gmplib.org/~tege/divcnst-pldi94.pdf figure 4.1.
// Division n/d = (mulhi(n, mp) + n) >> L
pub fn initFastdivValues(d: u32) struct { mp: u32, L: u32 } {
    if (d == 0) return .{ .mp = 0, .L = 0 };

    // Compute L = ceil(log2(d))
    var L: u32 = 0;
    while (L < 32 and (@as(u32, 1) << @intCast(L)) < d) {
        L += 1;
    }

    // mp = (2^32 * (2^L - d)) / d + 1
    const two_power_L: u64 = @as(u64, 1) << @intCast(L);
    const mp: u32 = @intCast((@as(u64, 1) << 32) * (two_power_L - d) / d + 1);

    return .{ .mp = mp, .L = L };
}

// Initialize fastdiv values for OpUnaryPushConstants
pub fn initUnaryFastdiv(p: *OpUnaryPushConstants) void {
    // Compute magic values to divide by these six numbers
    const fd0_012 = initFastdivValues(p.ne02 * p.ne01 * p.ne00);
    p.ne0_012mp = fd0_012.mp;
    p.ne0_012L = fd0_012.L;

    const fd0_01 = initFastdivValues(p.ne01 * p.ne00);
    p.ne0_01mp = fd0_01.mp;
    p.ne0_01L = fd0_01.L;

    const fd0_0 = initFastdivValues(p.ne00);
    p.ne0_0mp = fd0_0.mp;
    p.ne0_0L = fd0_0.L;

    const fd1_012 = initFastdivValues(p.ne12 * p.ne11 * p.ne10);
    p.ne1_012mp = fd1_012.mp;
    p.ne1_012L = fd1_012.L;

    const fd1_01 = initFastdivValues(p.ne11 * p.ne10);
    p.ne1_01mp = fd1_01.mp;
    p.ne1_01L = fd1_01.L;

    const fd1_0 = initFastdivValues(p.ne10);
    p.ne1_0mp = fd1_0.mp;
    p.ne1_0L = fd1_0.L;
}

// =============================================================================
// Push Constant Size/Data Helpers
// =============================================================================

// Get size of push constant data for any push constant type
pub fn pushConstantSize(comptime T: type) u32 {
    return @sizeOf(T);
}

// Get pointer to push constant data as bytes
pub fn pushConstantData(pc: anytype) [*]const u8 {
    const T = @TypeOf(pc);
    const ptr: *const T = &pc;
    return @ptrCast(ptr);
}

// =============================================================================
// Command Buffer Helper
// =============================================================================

// Record push constants to command buffer
// Ported from vendor line 5860:
// subctx->s->buffer.pushConstants(pipeline->layout, vk::ShaderStageFlagBits::eCompute, 0, ...)
/// Record vkCmdPushConstants command to command buffer
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: push constant usage in dispatch_pipeline
pub fn cmdPushConstants(
    command_buffer: vk.CommandBuffer,
    pipeline_layout: vk.PipelineLayout,
    stage_flags: vk.ShaderStageFlags,
    offset: u32,
    size: u32,
    data: [*]const u8,
    vkd: vk.DeviceWrapper,
) void {
    vkd.cmdPushConstants(
        command_buffer,
        pipeline_layout,
        stage_flags,
        offset,
        size,
        data,
    );
}

/// Helper to push typed constants using DeviceWrapper
pub fn cmdPushTypedConstants(
    command_buffer: vk.CommandBuffer,
    pipeline_layout: vk.PipelineLayout,
    constants: anytype,
    vkd: vk.DeviceWrapper,
) void {
    const T = @TypeOf(constants);
    const size: u32 = @sizeOf(T);
    const ptr: *const T = &constants;
    cmdPushConstants(
        command_buffer,
        pipeline_layout,
        .{ .compute_bit = true },
        0,
        size,
        @ptrCast(ptr),
        vkd,
    );
}

// =============================================================================
// Tests
// =============================================================================

test "MatMatPushConstants size and layout" {
    const pc = MatMatPushConstants{};
    try std.testing.expectEqual(@as(usize, 60), @sizeOf(MatMatPushConstants));
    try std.testing.expectEqual(@as(u32, 0), pc.M);
}

test "MatVecPushConstants size" {
    try std.testing.expectEqual(@as(usize, 48), @sizeOf(MatVecPushConstants));
}

test "FlashAttnPushConstants fits in 128 bytes" {
    const size = @sizeOf(FlashAttnPushConstants);
    try std.testing.expectEqual(@as(usize, MAX_PUSH_CONSTANT_SIZE), size);
}

test "OpUnaryPushConstants fits in 128 bytes" {
    const size = @sizeOf(OpUnaryPushConstants);
    try std.testing.expectEqual(@as(usize, MAX_PUSH_CONSTANT_SIZE), size);
}

test "OpPushConstants basic" {
    const pc = OpPushConstants{ .KX = 1024, .KY = 512, .param1 = 1.0, .param2 = 0.5 };
    try std.testing.expectEqual(@as(u32, 1024), pc.KX);
    try std.testing.expectEqual(@as(u32, 512), pc.KY);
    try std.testing.expectEqual(@as(f32, 1.0), pc.param1);
}

test "initFastdivValues" {
    // Test with known values
    const fd = initFastdivValues(7);
    try std.testing.expect(fd.mp > 0);
    try std.testing.expect(fd.L >= 3); // log2(7) rounds up to 3

    // Test edge case
    const fd0 = initFastdivValues(0);
    try std.testing.expectEqual(@as(u32, 0), fd0.mp);
    try std.testing.expectEqual(@as(u32, 0), fd0.L);

    // Test power of 2
    const fd8 = initFastdivValues(8);
    try std.testing.expectEqual(@as(u32, 3), fd8.L);
}

test "initUnaryFastdiv" {
    var pc = OpUnaryPushConstants{
        .ne00 = 64,
        .ne01 = 32,
        .ne02 = 8,
        .ne10 = 64,
        .ne11 = 32,
        .ne12 = 8,
    };

    initUnaryFastdiv(&pc);

    // Verify fastdiv values were computed
    try std.testing.expect(pc.ne0_0mp > 0);
    try std.testing.expect(pc.ne0_01mp > 0);
    try std.testing.expect(pc.ne0_012mp > 0);
    try std.testing.expect(pc.ne1_0mp > 0);
    try std.testing.expect(pc.ne1_01mp > 0);
    try std.testing.expect(pc.ne1_012mp > 0);
}

test "MatVecFusionFlags" {
    const flags = MatVecFusionFlags{ .bias0 = true, .scale1 = true };
    const value = flags.toInt();
    try std.testing.expectEqual(@as(u32, 0x9), value); // bias0(0x1) + scale1(0x8)

    const none = MatVecFusionFlags.None;
    try std.testing.expectEqual(@as(u32, 0), none.toInt());
}

test "OpMultiAddPushConstants init" {
    const pc = OpMultiAddPushConstants.init();
    try std.testing.expectEqual(@as(u32, 0), pc.ne20);

    // Check strides are zeroed
    for (pc.nb) |row| {
        for (row) |val| {
            try std.testing.expectEqual(@as(u32, 0), val);
        }
    }
}

test "OpRopePushConstants layout" {
    const pc = OpRopePushConstants{
        .ncols = 128,
        .n_dims = 64,
        .freq_base = 10000.0,
        .sections = .{ 32, 32, 0, 0 },
    };
    try std.testing.expectEqual(@as(u32, 128), pc.ncols);
    try std.testing.expectEqual(@as(u32, 64), pc.n_dims);
    try std.testing.expectEqual(@as(f32, 10000.0), pc.freq_base);
}

test "push_constants: fused rms rope payload packs binary then rope state" {
    const pc = OpRmsNormMulRopePushConstants{
        .bin = .{ .ne = 256, .param1 = 0.25, .param3 = 7 },
        .rope = .{ .ncols = 128, .n_dims = 64, .set_rows_stride = 4 },
    };

    try std.testing.expectEqual(@sizeOf(OpBinaryPushConstants) + @sizeOf(OpRopePushConstants), @sizeOf(OpRmsNormMulRopePushConstants));
    try std.testing.expectEqual(@sizeOf(OpBinaryPushConstants), @offsetOf(OpRmsNormMulRopePushConstants, "rope"));
    try std.testing.expectEqual(@as(u32, 256), pc.bin.ne);
    try std.testing.expectEqual(@as(u32, 128), pc.rope.ncols);
    try std.testing.expectEqual(@as(u32, 4), pc.rope.set_rows_stride);
}

test "push_constants: sum rows layout keeps weight and fastdiv tail packed" {
    const pc = OpSumRowsPushConstants{
        .n_cols = 64,
        .ne01 = 8,
        .weight = 0.5,
        .misalign_offsets = 3,
        .ne0_12mp = 17,
        .ne0_1L = 4,
    };

    try std.testing.expectEqual(@as(usize, 60), @sizeOf(OpSumRowsPushConstants));
    try std.testing.expectEqual(@as(usize, 36), @offsetOf(OpSumRowsPushConstants, "weight"));
    try std.testing.expectEqual(@as(usize, 44), @offsetOf(OpSumRowsPushConstants, "ne0_12mp"));
    try std.testing.expectEqual(@as(f32, 0.5), pc.weight);
    try std.testing.expectEqual(@as(u32, 17), pc.ne0_12mp);
    try std.testing.expectEqual(@as(u32, 4), pc.ne0_1L);
}

test "pushConstantSize" {
    try std.testing.expectEqual(@as(u32, @sizeOf(OpPushConstants)), pushConstantSize(OpPushConstants));
    try std.testing.expectEqual(@as(u32, @sizeOf(MatMatPushConstants)), pushConstantSize(MatMatPushConstants));
}
