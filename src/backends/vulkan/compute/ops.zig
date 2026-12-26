// Operations & Pipeline Selection Module
//
//
// This module provides GGML operation enumeration and pipeline selection
// for mapping tensor operations to appropriate Vulkan compute pipelines.

const std = @import("std");
const ggml_types = @import("../../../types.zig");
const pipeline = @import("../pipeline/pipeline.zig");
const push_constants = @import("../pipeline/push_constants.zig");

// ============================================================================
// GGML Operation Enum
// ============================================================================

/// GGML operation types supported by the Vulkan backend
pub const GgmlOp = enum(u32) {
    none = 0,
    abs = 50,
    sgn = 51,
    neg = 52,
    step = 53,
    tanh = 54,
    elu = 55,

    dup,
    add,
    add1,
    acc,
    sub,
    mul,
    div,
    sqr,
    sqrt,
    log,
    sin,
    cos,
    sum,
    sum_rows,
    mean,
    argmax,
    count_equal,
    repeat,
    repeat_back,
    concat,
    silu_back,
    norm,
    rms_norm,
    rms_norm_back,
    l2_norm,
    group_norm,
    mul_mat,
    mul_mat_id,
    out_prod,
    scale,
    set,
    cpy,
    cont,
    reshape,
    view,
    permute,
    transpose,
    get_rows,
    get_rows_back,
    set_rows,
    diag,
    diag_mask_inf,
    diag_mask_zero,
    soft_max,
    soft_max_back,
    rope,
    rope_back,
    clamp,
    conv_transpose_1d,
    im2col,
    im2col_back,
    conv_transpose_2d,
    pool_1d,
    pool_2d,
    pool_2d_back,
    upscale,
    pad,
    arange,
    timestep_embedding,
    argsort,
    leaky_relu,
    flash_attn_ext,
    flash_attn_back,
    ssm_conv,
    ssm_scan,
    win_part,
    win_unpart,
    get_rel_pos,
    add_rel_pos,
    rwkv_wkv6,
    rwkv_wkv7,
    gated_linear_attn,
    unary,
    map_unary,
    map_binary,
    map_custom1_f32,
    map_custom2_f32,
    map_custom3_f32,
    map_custom1,
    map_custom2,
    map_custom3,
    cross_entropy_loss,
    cross_entropy_loss_back,
    opt_step_adamw,
    opt_step_sgd, // Added: GGML_OP_OPT_STEP_SGD
    cumsum,
    tri,
    roll,
    glu,
    solve_tri,
    add_id,
    im2col_3d,
    conv_2d, // Added: GGML_OP_CONV_2D
    conv_3d, // Added: GGML_OP_CONV_3D
    conv_2d_dw, // Added: GGML_OP_CONV_2D_DW
    pad_reflect_1d, // Added: GGML_OP_PAD_REFLECT_1D
    top_k, // Added: GGML_OP_TOP_K
    fill, // Added: GGML_OP_FILL

    // Fusion operations
    multi_add_2,
    multi_add_3,
    multi_add_4,
    multi_add_5,
    multi_add_6,
    multi_add_7,
    multi_add_8,
    rms_norm_mul,
    rms_norm_mul_rope_norm,
    rms_norm_mul_rope_neox,
    rope_set_rows,
    custom, // Added: GGML_OP_CUSTOM

    // Marker for count
    count,

    /// Get operation name
    pub fn name(self: GgmlOp) []const u8 {
        return @tagName(self);
    }
};

/// Unary operation types
pub const GgmlUnaryOp = enum(u32) {
    abs,
    sgn,
    neg,
    step,
    tanh,
    elu,
    relu,
    sigmoid,
    gelu,
    gelu_quick,
    silu,
    hardswish,
    hardsigmoid,
    exp,
    expm1, // Added
    softplus,
    gelu_erf,
    xielu, // Added
    floor,
    ceil,
    round,
    trunc,
    sqrt,
    log,
    sin,
    cos,
    sqr,

    count,

    /// Get unary operation name
    pub fn name(self: GgmlUnaryOp) []const u8 {
        return @tagName(self);
    }
};

/// GLU operation types
pub const GgmlGluOp = enum(u32) {
    geglu,
    reglu,
    swiglu,
    swiglu_oai,
    geglu_erf,
    geglu_quick,

    count,

    /// Get GLU operation name
    pub fn name(self: GgmlGluOp) []const u8 {
        return @tagName(self);
    }
};

/// Scale mode for upscale operations
pub const GgmlScaleMode = enum(u32) {
    nearest = 0,
    bilinear = 1,
    bicubic = 2,
};

/// ROPE mode flags (mirrors `types.ggml_rope_type`).
pub const RopeType = struct {
    pub const NORMAL: u32 = @intCast(@backingInt(ggml_types.ggml_rope_type.NORMAL));
    pub const NEOX: u32 = @intCast(@backingInt(ggml_types.ggml_rope_type.NEOX));
    pub const MROPE: u32 = @intCast(@backingInt(ggml_types.ggml_rope_type.MROPE));
    pub const VISION: u32 = @intCast(@backingInt(ggml_types.ggml_rope_type.VISION));
    pub const IMROPE: u32 = @intCast(@backingInt(ggml_types.ggml_rope_type.IMROPE));

    /// Check if mode is NeoX style
    pub fn isNeox(mode: u32) bool {
        return (mode & NEOX) != 0;
    }

    /// Check if mode is multi-rope
    pub fn isMrope(mode: u32) bool {
        return (mode & MROPE) != 0;
    }

    /// Check if mode is vision rope
    pub fn isVision(mode: u32) bool {
        return (mode & VISION) == VISION;
    }
};

// ============================================================================
// GGML Type Enum
// ============================================================================

/// GGML tensor data types
pub const GgmlType = enum(u32) {
    /// Map from `types.ggml_type` to the Vulkan backend enum.
    pub fn fromGgmlType(t: ggml_types.ggml_type) GgmlType {
        const raw = @backingInt(t);
        std.debug.assert(raw >= 0);
        return @fromBackingInt(@intCast(raw));
    }

    /// Map to `types.ggml_type`, returning null for removed repacked variants and `count`.
    pub fn toGgmlType(self: GgmlType) ?ggml_types.ggml_type {
        return switch (self) {
            .q4_0_4_4, .q4_0_4_8, .q4_0_8_8, .count => null,
            else => @fromBackingInt(@intCast(@backingInt(self))),
        };
    }

    // Delegates to `types.ggml_type.blck_size` so Vulkan and core stay in sync;
    // returns 0 for removed repacked variants and `count`, matching vendor `type_traits`.
    pub fn blockSize(self: GgmlType) u32 {
        const t = self.toGgmlType() orelse return 0;
        return @intCast(t.blck_size());
    }
    f32 = 0,
    f16 = 1,
    q4_0 = 2,
    q4_1 = 3,
    // legacy, removed: q4_2 = 4
    // legacy, removed: q4_3 = 5
    q5_0 = 6,
    q5_1 = 7,
    q8_0 = 8,
    q8_1 = 9,
    q2_k = 10,
    q3_k = 11,
    q4_k = 12,
    q5_k = 13,
    q6_k = 14,
    q8_k = 15,
    iq2_xxs = 16,
    iq2_xs = 17,
    iq3_xxs = 18,
    iq1_s = 19,
    iq4_nl = 20,
    iq3_s = 21,
    iq2_s = 22,
    iq4_xs = 23,
    i8 = 24,
    i16 = 25,
    i32 = 26,
    i64 = 27,
    f64 = 28,
    iq1_m = 29,
    bf16 = 30,
    q4_0_4_4 = 31,
    q4_0_4_8 = 32,
    q4_0_8_8 = 33,
    tq1_0 = 34,
    tq2_0 = 35,
    mxfp4 = 39,
    nvfp4 = 40,
    q1_0 = 41,
    q2_0 = 42,
    f8_e4m3 = 43,
    ptq1_0 = 143,

    count = 144,

    /// Check if type is floating point
    pub fn isFloat(self: GgmlType) bool {
        return switch (self) {
            .f32, .f16, .f64, .bf16 => true,
            else => false,
        };
    }

    /// Check if type is quantized
    // Delegates to `types.ggml_type.is_quantized`; removed repacked variants return false.
    pub fn isQuantized(self: GgmlType) bool {
        const t = self.toGgmlType() orelse return false;
        return t.is_quantized();
    }

    /// Check if type is integer
    pub fn isInteger(self: GgmlType) bool {
        return switch (self) {
            .i8, .i16, .i32, .i64 => true,
            else => false,
        };
    }

    /// Get type size in bytes (for non-quantized types)
    pub fn size(self: GgmlType) ?usize {
        return switch (self) {
            .f32 => 4,
            .f16 => 2,
            .bf16 => 2,
            .f8_e4m3 => 1,
            .f64 => 8,
            .i8 => 1,
            .i16 => 2,
            .i32 => 4,
            .i64 => 8,
            else => null, // Quantized types have block sizes
        };
    }
};

// ============================================================================
// Pipeline Selection Context
// ============================================================================

/// Context for pipeline selection decisions
/// Used to cache state during operation dispatch
pub const PipelineSelectionContext = struct {
    /// Number of additional fused operations
    num_additional_fused_ops: u32 = 0,

    /// Whether to do add RMS partials
    do_add_rms_partials: bool = false,

    /// Maximum columns for mat-vec operations
    mul_mat_vec_max_cols: u32 = 8,

    /// Maximum GQA ratio for p021 operations
    p021_max_gqa_ratio: u32 = 8,

    /// Create default context
    pub fn init() PipelineSelectionContext {
        return .{};
    }

    /// Check if operation should use fused pipeline
    pub fn shouldUseFused(self: *const PipelineSelectionContext) bool {
        return self.num_additional_fused_ops > 0;
    }
};

// ============================================================================
// Operation Support Flags
// ============================================================================

/// Flags indicating which operations are supported by the device
pub const OpSupportFlags = packed struct(u128) {
    // Basic arithmetic (4)
    add: bool = false,
    sub: bool = false,
    mul: bool = false,
    div: bool = false,

    // Elementwise (6)
    sqr: bool = false,
    sqrt: bool = false,
    sin: bool = false,
    cos: bool = false,
    log: bool = false,
    exp: bool = false,

    // Reduction (4)
    sum: bool = false,
    sum_rows: bool = false,
    mean: bool = false,
    argmax: bool = false,

    // Matrix (2)
    mul_mat: bool = false,
    mul_mat_id: bool = false,

    // Normalization (4)
    norm: bool = false,
    rms_norm: bool = false,
    l2_norm: bool = false,
    group_norm: bool = false,

    // Attention (3)
    rope: bool = false,
    flash_attn: bool = false,
    soft_max: bool = false,

    // Unary activations (5)
    silu: bool = false,
    gelu: bool = false,
    relu: bool = false,
    tanh: bool = false,
    sigmoid: bool = false,

    // GLU variants (3)
    geglu: bool = false,
    swiglu: bool = false,
    reglu: bool = false,

    // Memory ops (5)
    cpy: bool = false,
    cont: bool = false,
    dup: bool = false,
    get_rows: bool = false,
    set_rows: bool = false,

    // Shape ops (7)
    reshape: bool = false,
    permute: bool = false,
    transpose: bool = false,
    concat: bool = false,
    pad: bool = false,
    repeat: bool = false,
    upscale: bool = false,

    // Conv/Pool (3)
    im2col: bool = false,
    conv_transpose_1d: bool = false,
    pool_2d: bool = false,

    // Special (5)
    rwkv_wkv6: bool = false,
    rwkv_wkv7: bool = false,
    ssm_scan: bool = false,
    ssm_conv: bool = false,
    timestep_embedding: bool = false,

    // Misc (4)
    scale: bool = false,
    clamp: bool = false,
    diag_mask_inf: bool = false,
    argsort: bool = false,

    _reserved: u73 = 0,

    /// Create with all ops disabled
    pub fn none() OpSupportFlags {
        return .{};
    }

    /// Create with all common ops enabled
    pub fn common() OpSupportFlags {
        return .{
            .add = true,
            .sub = true,
            .mul = true,
            .div = true,
            .sqr = true,
            .sqrt = true,
            .sin = true,
            .cos = true,
            .log = true,
            .exp = true,
            .sum = true,
            .sum_rows = true,
            .mean = true,
            .argmax = true,
            .mul_mat = true,
            .norm = true,
            .rms_norm = true,
            .rope = true,
            .soft_max = true,
            .silu = true,
            .gelu = true,
            .relu = true,
            .cpy = true,
            .cont = true,
            .dup = true,
            .get_rows = true,
            .reshape = true,
            .permute = true,
            .transpose = true,
            .concat = true,
            .scale = true,
            .clamp = true,
        };
    }
};

// ============================================================================
// Pipeline Selection Result
// ============================================================================

/// Result of pipeline selection
pub const PipelineSelection = struct {
    /// Selected pipeline (null if operation not supported)
    pipeline_ptr: ?pipeline.VkPipeline = null,

    /// Push constant type to use
    push_constant_type: PushConstantType = .none,

    /// Workgroup denominator overrides (if non-zero)
    wg_denoms: [3]u32 = .{ 0, 0, 0 },

    /// Whether operation uses shared memory
    uses_shared_memory: bool = false,

    /// Check if selection is valid
    pub fn isValid(self: *const PipelineSelection) bool {
        return self.pipeline_ptr != null;
    }
};

/// Push constant type identifiers
pub const PushConstantType = enum {
    none,
    op,
    op_unary,
    op_binary,
    op_glu,
    op_pad,
    op_rope,
    op_softmax,
    op_argsort,
    op_topk,
    op_im2col,
    op_im2col_3d,
    op_timestep_embedding,
    op_conv_transpose_1d,
    op_pool2d,
    op_diag_mask,
    op_add_id,
    op_multi_add,
    op_topk_moe,
    op_rwkv_wkv6,
    op_rwkv_wkv7,
    op_ssm_scan,
    op_ssm_conv,
    op_rms_norm_mul_rope,
    mat_mat,
    mat_vec,
    mat_vec_p021,
    mat_vec_nc,
    mat_mat_id,
    mat_vec_id,
    flash_attn,
};

// ============================================================================
// Operation Category
// ============================================================================

/// Categories of operations for dispatch optimization
pub const OpCategory = enum {
    /// Elementwise operations (add, mul, activations)
    elementwise,

    /// Reduction operations (sum, mean, argmax)
    reduction,

    /// Matrix multiplication operations
    matmul,

    /// Normalization operations (norm, rms_norm)
    normalization,

    /// Attention-related operations (rope, softmax, flash_attn)
    attention,

    /// Memory/copy operations (cpy, cont, get_rows)
    memory,

    /// Shape manipulation (reshape, permute, transpose)
    shape,

    /// Convolution/pooling operations
    convolution,

    /// Special operations (ssm, rwkv, etc)
    special,

    /// No category (unsupported or none)
    none,

    /// Get category for an operation
    pub fn fromOp(op: GgmlOp) OpCategory {
        return switch (op) {
            .add, .sub, .mul, .div, .sqr, .sqrt, .sin, .cos, .log, .unary, .glu, .scale, .clamp, .pad, .roll, .tri => .elementwise,
            .sum, .sum_rows, .mean, .argmax, .count_equal, .argsort => .reduction,
            .mul_mat, .mul_mat_id, .out_prod => .matmul,
            .norm, .rms_norm, .rms_norm_back, .l2_norm, .group_norm => .normalization,
            .rope, .rope_back, .soft_max, .soft_max_back, .flash_attn_ext, .flash_attn_back, .diag_mask_inf, .diag_mask_zero => .attention,
            .cpy, .cont, .dup, .get_rows, .get_rows_back, .set_rows, .acc, .set => .memory,
            .reshape, .view, .permute, .transpose, .concat, .repeat, .repeat_back, .upscale => .shape,
            .im2col, .im2col_back, .im2col_3d, .conv_transpose_1d, .conv_transpose_2d, .pool_1d, .pool_2d, .pool_2d_back => .convolution,
            .ssm_scan, .ssm_conv, .rwkv_wkv6, .rwkv_wkv7, .gated_linear_attn, .timestep_embedding, .arange, .opt_step_adamw, .cumsum, .solve_tri, .add_id, .silu_back, .cross_entropy_loss, .cross_entropy_loss_back, .add_rel_pos, .get_rel_pos, .win_part, .win_unpart, .leaky_relu => .special,
            .none, .diag, .map_unary, .map_binary, .map_custom1_f32, .map_custom2_f32, .map_custom3_f32, .map_custom1, .map_custom2, .map_custom3, .count, .add1 => .none,
            else => .none,
        };
    }
};

// ============================================================================
// Type Checking Helpers
// ============================================================================

/// Check if types are compatible for binary operations
pub fn checkBinaryOpTypes(src0_type: GgmlType, src1_type: GgmlType, dst_type: GgmlType) bool {
    // Most binary ops support F32/F16 combinations
    const valid_src0 = src0_type == .f32 or src0_type == .f16;
    const valid_src1 = src1_type == .f32 or src1_type == .f16;
    const valid_dst = dst_type == .f32 or dst_type == .f16;
    return valid_src0 and valid_src1 and valid_dst;
}

/// Check if types match for unary operations
pub fn checkUnaryOpTypes(src_type: GgmlType, dst_type: GgmlType) bool {
    return (src_type == .f32 or src_type == .f16) and
        (dst_type == .f32 or dst_type == .f16) and
        src_type == dst_type;
}

/// Check if all types are F32
pub fn allTypesF32(types: []const GgmlType) bool {
    for (types) |t| {
        if (t != .f32) return false;
    }
    return true;
}

/// Check if all types are F16
pub fn allTypesF16(types: []const GgmlType) bool {
    for (types) |t| {
        if (t != .f16) return false;
    }
    return true;
}

// ============================================================================
// Pipeline Index Helpers
// ============================================================================

/// Calculate pipeline array index for type combinations
/// Returns index for [src0_f16][src1_f16][dst_f16] 3D array
pub fn typeCombinationIndex(src0_type: GgmlType, src1_type: GgmlType, dst_type: GgmlType) u8 {
    const src0_idx: u8 = if (src0_type == .f16) 1 else 0;
    const src1_idx: u8 = if (src1_type == .f16) 1 else 0;
    const dst_idx: u8 = if (dst_type == .f16) 1 else 0;
    return (src0_idx << 2) | (src1_idx << 1) | dst_idx;
}

/// Calculate pipeline index for single type (F16 vs F32)
pub fn typeIndex(t: GgmlType) u1 {
    return if (t == .f16) 1 else 0;
}

// ============================================================================
// Operation Validation
// ============================================================================

/// Errors that can occur during operation validation
pub const OpValidationError = error{
    UnsupportedOperation,
    UnsupportedType,
    InvalidTensorShape,
    NoPipeline,
    InvalidParameters,
};

/// Validate operation parameters
pub fn validateOp(op: GgmlOp, src0_type: GgmlType, src1_type: ?GgmlType, dst_type: GgmlType) OpValidationError!void {
    const category = OpCategory.fromOp(op);

    if (category == .none) {
        return OpValidationError.UnsupportedOperation;
    }

    switch (category) {
        .elementwise => {
            // Most elementwise ops need F32 or F16
            if (!src0_type.isFloat()) return OpValidationError.UnsupportedType;
            if (!dst_type.isFloat()) return OpValidationError.UnsupportedType;
        },
        .matmul => {
            // Matmul supports quantized input
            if (!dst_type.isFloat()) return OpValidationError.UnsupportedType;
        },
        .reduction => {
            // Reductions typically need F32 input
            if (src0_type != .f32) return OpValidationError.UnsupportedType;
        },
        else => {},
    }

    _ = src1_type;
}

// ============================================================================
// Constants from vendor
// ============================================================================

/// Maximum columns for matrix-vector operations
pub const MUL_MAT_VEC_MAX_COLS: u32 = 8;

/// Maximum GQA ratio for P021 operations
pub const P021_MAX_GQA_RATIO: u32 = 8;

/// Number of topk-moe pipeline variants
pub const NUM_TOPK_MOE_PIPELINES: u32 = 10;

// ============================================================================
// TopK MoE Mode
// ============================================================================

/// TopK MoE pipeline modes
pub const TopkMoeMode = enum(u32) {
    early_softmax_norm = 0,
    early_softmax = 1,
    late_softmax = 2,

    count,
};

/// Convert number of fused ops to topk moe mode
pub fn numAdditionalOpsToTopkMoeMode(num_ops: u32) ?TopkMoeMode {
    return switch (num_ops) {
        9 => .early_softmax_norm,
        4 => .early_softmax,
        5 => .late_softmax,
        else => null,
    };
}

// ============================================================================
// Operation Descriptor
// ============================================================================

/// Describes an operation for dispatch
pub const OpDescriptor = struct {
    /// The GGML operation
    op: GgmlOp,

    /// Source tensor types
    src0_type: GgmlType,
    src1_type: ?GgmlType = null,
    src2_type: ?GgmlType = null,

    /// Destination tensor type
    dst_type: GgmlType,

    /// Tensor dimensions (ne0, ne1, ne2, ne3)
    src0_ne: [4]i64 = .{ 0, 0, 0, 0 },
    src1_ne: [4]i64 = .{ 0, 0, 0, 0 },
    dst_ne: [4]i64 = .{ 0, 0, 0, 0 },

    /// Operation parameters (op_params)
    params: [16]i32 = @splat(0),

    /// Create from basic types
    pub fn init(op: GgmlOp, src0_type: GgmlType, dst_type: GgmlType) OpDescriptor {
        return .{
            .op = op,
            .src0_type = src0_type,
            .dst_type = dst_type,
        };
    }

    /// Create with binary inputs
    pub fn binary(op: GgmlOp, src0_type: GgmlType, src1_type: GgmlType, dst_type: GgmlType) OpDescriptor {
        return .{
            .op = op,
            .src0_type = src0_type,
            .src1_type = src1_type,
            .dst_type = dst_type,
        };
    }

    /// Get operation category
    pub fn category(self: *const OpDescriptor) OpCategory {
        return OpCategory.fromOp(self.op);
    }

    /// Check if operation uses src1
    pub fn hasSrc1(self: *const OpDescriptor) bool {
        return self.src1_type != null;
    }

    /// Check if operation uses src2
    pub fn hasSrc2(self: *const OpDescriptor) bool {
        return self.src2_type != null;
    }

    /// Get unary op (for GGML_OP_UNARY)
    pub fn getUnaryOp(self: *const OpDescriptor) ?GgmlUnaryOp {
        if (self.op != .unary) return null;
        const value = self.params[0];
        if (value >= 0 and value < @backingInt(GgmlUnaryOp.count)) {
            return @fromBackingInt(@intCast(@as(u32, @intCast(value))));
        }
        return null;
    }

    /// Get GLU op (for GGML_OP_GLU)
    pub fn getGluOp(self: *const OpDescriptor) ?GgmlGluOp {
        if (self.op != .glu) return null;
        const value = self.params[0];
        if (value >= 0 and value < @backingInt(GgmlGluOp.count)) {
            return @fromBackingInt(@intCast(@as(u32, @intCast(value))));
        }
        return null;
    }

    /// Get scale mode (for GGML_OP_UPSCALE)
    pub fn getScaleMode(self: *const OpDescriptor) GgmlScaleMode {
        if (self.op != .upscale) return .nearest;
        const value = self.params[0] & 0xFF;
        return switch (value) {
            0 => .nearest,
            1 => .bilinear,
            2 => .bicubic,
            else => .nearest,
        };
    }

    /// Get ROPE mode (for GGML_OP_ROPE)
    pub fn getRopeMode(self: *const OpDescriptor) u32 {
        if (self.op != .rope and self.op != .rope_back) return 0;
        return @intCast(self.params[2]);
    }
};

/// Shared source-type gate for Q8_1-backed quantized mat-vec kernels.
pub fn supportsQ8_1MatVecSrcType(src0_type: GgmlType) bool {
    return switch (src0_type) {
        .q4_0,
        .q4_1,
        .q5_0,
        .q5_1,
        .q8_0,
        .q2_k,
        .q3_k,
        .q4_k,
        .q5_k,
        .q6_k,
        .mxfp4,
        => true,
        else => false,
    };
}

// ============================================================================
// Tests
// ============================================================================

test "GgmlOp name" {
    try std.testing.expectEqualStrings("add", GgmlOp.add.name());
    try std.testing.expectEqualStrings("mul_mat", GgmlOp.mul_mat.name());
    try std.testing.expectEqualStrings("soft_max", GgmlOp.soft_max.name());
}

test "GgmlType properties" {
    try std.testing.expect(GgmlType.f32.isFloat());
    try std.testing.expect(GgmlType.f16.isFloat());
    try std.testing.expect(!GgmlType.q4_0.isFloat());
    try std.testing.expect(GgmlType.q4_0.isQuantized());
    try std.testing.expect(GgmlType.i32.isInteger());
    try std.testing.expectEqual(@as(?usize, 4), GgmlType.f32.size());
    try std.testing.expectEqual(@as(?usize, 2), GgmlType.f16.size());
    try std.testing.expectEqual(@as(?usize, null), GgmlType.q4_0.size());
    try std.testing.expectEqual(@as(u32, ggml_types.GGML_TYPE_COUNT), @backingInt(GgmlType.count));

    const ExpectedTypeInfo = struct { t: GgmlType, blck: u32, quantized: bool };
    const cases = [_]ExpectedTypeInfo{
        .{ .t = .f32, .blck = 1, .quantized = false },
        .{ .t = .f16, .blck = 1, .quantized = false },
        .{ .t = .bf16, .blck = 1, .quantized = false },
        .{ .t = .f64, .blck = 1, .quantized = false },
        .{ .t = .i8, .blck = 1, .quantized = false },
        .{ .t = .i16, .blck = 1, .quantized = false },
        .{ .t = .i32, .blck = 1, .quantized = false },
        .{ .t = .i64, .blck = 1, .quantized = false },
        .{ .t = .q4_0, .blck = 32, .quantized = true },
        .{ .t = .q4_1, .blck = 32, .quantized = true },
        .{ .t = .q5_0, .blck = 32, .quantized = true },
        .{ .t = .q5_1, .blck = 32, .quantized = true },
        .{ .t = .q8_0, .blck = 32, .quantized = true },
        .{ .t = .q8_1, .blck = 32, .quantized = true },
        .{ .t = .q2_k, .blck = 256, .quantized = true },
        .{ .t = .q3_k, .blck = 256, .quantized = true },
        .{ .t = .q4_k, .blck = 256, .quantized = true },
        .{ .t = .q5_k, .blck = 256, .quantized = true },
        .{ .t = .q6_k, .blck = 256, .quantized = true },
        .{ .t = .q8_k, .blck = 256, .quantized = true },
        .{ .t = .iq2_xxs, .blck = 256, .quantized = true },
        .{ .t = .iq2_xs, .blck = 256, .quantized = true },
        .{ .t = .iq3_xxs, .blck = 256, .quantized = true },
        .{ .t = .iq1_s, .blck = 256, .quantized = true },
        .{ .t = .iq4_nl, .blck = 32, .quantized = true },
        .{ .t = .iq3_s, .blck = 256, .quantized = true },
        .{ .t = .iq2_s, .blck = 256, .quantized = true },
        .{ .t = .iq4_xs, .blck = 256, .quantized = true },
        .{ .t = .iq1_m, .blck = 256, .quantized = true },
        .{ .t = .tq1_0, .blck = 256, .quantized = true },
        .{ .t = .tq2_0, .blck = 256, .quantized = true },
        .{ .t = .mxfp4, .blck = 32, .quantized = true },
        .{ .t = .nvfp4, .blck = 64, .quantized = true },
        .{ .t = .q1_0, .blck = 128, .quantized = true },
        .{ .t = .q2_0, .blck = 64, .quantized = true },
        .{ .t = .f8_e4m3, .blck = 1, .quantized = false },
        .{ .t = .ptq1_0, .blck = 128, .quantized = true },
        .{ .t = .q4_0_4_4, .blck = 0, .quantized = false },
        .{ .t = .q4_0_4_8, .blck = 0, .quantized = false },
        .{ .t = .q4_0_8_8, .blck = 0, .quantized = false },
        .{ .t = .count, .blck = 0, .quantized = false },
    };
    try std.testing.expectEqual(@typeInfo(GgmlType).@"enum".field_names.len, cases.len);
    inline for (cases) |c| {
        try std.testing.expectEqual(c.blck, c.t.blockSize());
        try std.testing.expectEqual(c.quantized, c.t.isQuantized());
    }
}

test "RopeType flags" {
    try std.testing.expect(RopeType.isNeox(RopeType.NEOX));
    try std.testing.expect(RopeType.isMrope(RopeType.MROPE));
    try std.testing.expect(RopeType.isVision(RopeType.VISION));
    try std.testing.expect(!RopeType.isNeox(0));
}

test "OpCategory fromOp" {
    try std.testing.expectEqual(OpCategory.elementwise, OpCategory.fromOp(.add));
    try std.testing.expectEqual(OpCategory.elementwise, OpCategory.fromOp(.mul));
    try std.testing.expectEqual(OpCategory.matmul, OpCategory.fromOp(.mul_mat));
    try std.testing.expectEqual(OpCategory.attention, OpCategory.fromOp(.soft_max));
    try std.testing.expectEqual(OpCategory.normalization, OpCategory.fromOp(.rms_norm));
    try std.testing.expectEqual(OpCategory.memory, OpCategory.fromOp(.cpy));
    try std.testing.expectEqual(OpCategory.shape, OpCategory.fromOp(.reshape));
    try std.testing.expectEqual(OpCategory.convolution, OpCategory.fromOp(.im2col));
    try std.testing.expectEqual(OpCategory.special, OpCategory.fromOp(.ssm_scan));
}

test "checkBinaryOpTypes" {
    try std.testing.expect(checkBinaryOpTypes(.f32, .f32, .f32));
    try std.testing.expect(checkBinaryOpTypes(.f16, .f16, .f16));
    try std.testing.expect(checkBinaryOpTypes(.f32, .f16, .f32));
    try std.testing.expect(!checkBinaryOpTypes(.i32, .f32, .f32));
    try std.testing.expect(!checkBinaryOpTypes(.f32, .f32, .i32));
}

test "checkUnaryOpTypes" {
    try std.testing.expect(checkUnaryOpTypes(.f32, .f32));
    try std.testing.expect(checkUnaryOpTypes(.f16, .f16));
    try std.testing.expect(!checkUnaryOpTypes(.f32, .f16)); // Must match
    try std.testing.expect(!checkUnaryOpTypes(.i32, .i32));
}

test "typeCombinationIndex" {
    try std.testing.expectEqual(@as(u8, 0b000), typeCombinationIndex(.f32, .f32, .f32));
    try std.testing.expectEqual(@as(u8, 0b001), typeCombinationIndex(.f32, .f32, .f16));
    try std.testing.expectEqual(@as(u8, 0b010), typeCombinationIndex(.f32, .f16, .f32));
    try std.testing.expectEqual(@as(u8, 0b100), typeCombinationIndex(.f16, .f32, .f32));
    try std.testing.expectEqual(@as(u8, 0b111), typeCombinationIndex(.f16, .f16, .f16));
}

test "OpSupportFlags" {
    const none_flags = OpSupportFlags.none();
    try std.testing.expect(!none_flags.add);
    try std.testing.expect(!none_flags.mul_mat);

    const common_flags = OpSupportFlags.common();
    try std.testing.expect(common_flags.add);
    try std.testing.expect(common_flags.mul);
    try std.testing.expect(common_flags.mul_mat);
    try std.testing.expect(!common_flags.flash_attn);
}

test "PipelineSelectionContext" {
    const ctx = PipelineSelectionContext.init();
    try std.testing.expect(!ctx.shouldUseFused());

    var ctx2 = PipelineSelectionContext.init();
    ctx2.num_additional_fused_ops = 5;
    try std.testing.expect(ctx2.shouldUseFused());
}

test "OpDescriptor basic" {
    const desc = OpDescriptor.init(.add, .f32, .f32);
    try std.testing.expectEqual(GgmlOp.add, desc.op);
    try std.testing.expectEqual(GgmlType.f32, desc.src0_type);
    try std.testing.expectEqual(GgmlType.f32, desc.dst_type);
    try std.testing.expect(!desc.hasSrc1());
    try std.testing.expectEqual(OpCategory.elementwise, desc.category());
}

test "OpDescriptor binary" {
    const desc = OpDescriptor.binary(.mul, .f32, .f16, .f32);
    try std.testing.expect(desc.hasSrc1());
    try std.testing.expectEqual(GgmlType.f16, desc.src1_type.?);
}

test "OpDescriptor unary op extraction" {
    var desc = OpDescriptor.init(.unary, .f32, .f32);
    desc.params[0] = @backingInt(GgmlUnaryOp.silu);

    const unary_op = desc.getUnaryOp();
    try std.testing.expect(unary_op != null);
    try std.testing.expectEqual(GgmlUnaryOp.silu, unary_op.?);
}

test "OpDescriptor scale mode" {
    var desc = OpDescriptor.init(.upscale, .f32, .f32);
    desc.params[0] = 1; // bilinear

    try std.testing.expectEqual(GgmlScaleMode.bilinear, desc.getScaleMode());
}

test "numAdditionalOpsToTopkMoeMode" {
    try std.testing.expectEqual(TopkMoeMode.early_softmax_norm, numAdditionalOpsToTopkMoeMode(9).?);
    try std.testing.expectEqual(TopkMoeMode.early_softmax, numAdditionalOpsToTopkMoeMode(4).?);
    try std.testing.expectEqual(TopkMoeMode.late_softmax, numAdditionalOpsToTopkMoeMode(5).?);
    try std.testing.expect(numAdditionalOpsToTopkMoeMode(3) == null);
}

test "validateOp basic" {
    try validateOp(.add, .f32, .f32, .f32);
    try validateOp(.mul, .f16, .f16, .f16);

    try std.testing.expectError(OpValidationError.UnsupportedType, validateOp(.add, .i32, .i32, .i32));
    try std.testing.expectError(OpValidationError.UnsupportedOperation, validateOp(.none, .f32, null, .f32));
}

test "constants" {
    try std.testing.expectEqual(@as(u32, 8), MUL_MAT_VEC_MAX_COLS);
    try std.testing.expectEqual(@as(u32, 8), P021_MAX_GQA_RATIO);
    try std.testing.expectEqual(@as(u32, 10), NUM_TOPK_MOE_PIPELINES);
}
