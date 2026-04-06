//! Shader variant configuration and compile-time generation
//! This replaces vendor's vulkan-shaders-gen.cpp with Zig compile-time features

const std = @import("std");

/// Shader variant types
pub const VariantType = enum {
    simple, // No parameterization needed
    quant, // Quantization type variants (Q2_K, Q3_K, etc.)
    warptile, // Warptile size variants (L/M/S)
    coopmat, // Cooperative matrix variants (CM1/CM2)
    combined, // Multiple parameters combined
};

/// Quantization type definitions
pub const QuantType = enum {
    f32,
    f16,
    q2_k,
    q3_k,
    q4_0,
    q4_1,
    q4_k,
    q5_0,
    q5_1,
    q5_k,
    q6_k,
    q8_0,
    iq1_m,
    iq1_s,
    iq2_s,
    iq2_xs,
    iq2_xxs,
    iq3_s,
    iq3_xxs,
    iq4_nl,
    iq4_xs,
    mxfp4,

    pub fn glslDefine(self: QuantType) []const u8 {
        return switch (self) {
            .f32 => "DATA_A_F32",
            .f16 => "DATA_A_F16",
            .q2_k => "DATA_A_Q2_K",
            .q3_k => "DATA_A_Q3_K",
            .q4_0 => "DATA_A_Q4_0",
            .q4_1 => "DATA_A_Q4_1",
            .q4_k => "DATA_A_Q4_K",
            .q5_0 => "DATA_A_Q5_0",
            .q5_1 => "DATA_A_Q5_1",
            .q5_k => "DATA_A_Q5_K",
            .q6_k => "DATA_A_Q6_K",
            .q8_0 => "DATA_A_Q8_0",
            .iq1_m => "DATA_A_IQ1_M",
            .iq1_s => "DATA_A_IQ1_S",
            .iq2_s => "DATA_A_IQ2_S",
            .iq2_xs => "DATA_A_IQ2_XS",
            .iq2_xxs => "DATA_A_IQ2_XXS",
            .iq3_s => "DATA_A_IQ3_S",
            .iq3_xxs => "DATA_A_IQ3_XXS",
            .iq4_nl => "DATA_A_IQ4_NL",
            .iq4_xs => "DATA_A_IQ4_XS",
            .mxfp4 => "DATA_A_MXFP4",
        };
    }

    pub inline fn suffix(comptime self: QuantType) []const u8 {
        return switch (self) {
            .f32 => "f32",
            .f16 => "f16",
            .q2_k => "q2_k",
            .q3_k => "q3_k",
            .q4_0 => "q4_0",
            .q4_1 => "q4_1",
            .q4_k => "q4_k",
            .q5_0 => "q5_0",
            .q5_1 => "q5_1",
            .q5_k => "q5_k",
            .q6_k => "q6_k",
            .q8_0 => "q8_0",
            .iq1_m => "iq1_m",
            .iq1_s => "iq1_s",
            .iq2_s => "iq2_s",
            .iq2_xs => "iq2_xs",
            .iq2_xxs => "iq2_xxs",
            .iq3_s => "iq3_s",
            .iq3_xxs => "iq3_xxs",
            .iq4_nl => "iq4_nl",
            .iq4_xs => "iq4_xs",
            .mxfp4 => "mxfp4",
        };
    }
};

/// Warptile size configurations
pub const WarptileSize = enum {
    large,
    medium,
    small,

    pub inline fn suffix(comptime self: WarptileSize) []const u8 {
        return switch (self) {
            .large => "l",
            .medium => "m",
            .small => "s",
        };
    }
};

/// Shader configuration descriptor
pub const ShaderConfig = struct {
    name: []const u8,
    variant: VariantType,

    // Optional variant-specific config
    quant_types: ?[]const QuantType = null,
    warptile_sizes: ?[]const WarptileSize = null,
    load_vec_sizes: ?[]const u32 = null,

    // Shader-specific defines
    custom_defines: ?[]const struct { key: []const u8, value: []const u8 } = null,

    // Cooperative matrix support
    requires_coopmat: bool = false,
    requires_coopmat2: bool = false,
};

/// Compile-time shader catalog
/// This generates the full list of shader variants at compile time
pub const shader_catalog = blk: {
    @setEvalBranchQuota(50000); // Increased for full catalog

    var catalog: []const ShaderConfig = &.{};

    // ========================================================================
    // SIMPLE SHADERS (no parameterization)
    // ========================================================================
    const simple_shaders = [_][]const u8{
        // Standalone shaders we created
        "add_f32",            "scale_f32",

        // Basic arithmetic operations
        "abs",                "ceil",
        "floor",              "round",
        "trunc",              "sqrt",
        "square",             "neg",
        "exp",                "log",
        "sin",                "cos",
        "tanh",

        // Other simple ops
                      "fill",
        "scale",              "hardsigmoid",
        "timestep_embedding", "argmax",
        "quantize_q8_1",      "solve_tri",
        "conv2d_dw",          "copy_from_quant",
        "copy_to_quant",      "dequant_f32",
    };
    for (simple_shaders) |name| {
        catalog = catalog ++ &[_]ShaderConfig{.{
            .name = name,
            .variant = .simple,
        }};
    }

    catalog = catalog ++ &[_]ShaderConfig{.{
        .name = "quantize_q8_1_x4",
        .variant = .simple,
        .custom_defines = &.{.{ .key = "QBLOCK_X4", .value = "1" }},
    }};

    // ========================================================================
    // DEQUANTIZATION SHADERS (per quant type)
    // ========================================================================
    // Individual dequant shaders (vendor has dequant_<type>.comp)
    const dequant_shaders = [_][]const u8{
        "dequant_iq1_m",   "dequant_iq1_s", "dequant_iq2_s",   "dequant_iq2_xs",
        "dequant_iq2_xxs", "dequant_iq3_s", "dequant_iq3_xxs", "dequant_iq4_nl",
        "dequant_iq4_xs",  "dequant_mxfp4", "dequant_q2_k",    "dequant_q3_k",
        "dequant_q4_0",    "dequant_q4_1",  "dequant_q4_k",    "dequant_q5_0",
        "dequant_q5_1",    "dequant_q5_k",  "dequant_q6_k",    "dequant_q8_0",
    };
    for (dequant_shaders) |name| {
        catalog = catalog ++ &[_]ShaderConfig{.{
            .name = name,
            .variant = .simple, // Vendor has separate .comp for each
        }};
    }

    // ========================================================================
    // MATRIX-VECTOR MULTIPLICATION (quantized variants)
    // ========================================================================
    const mul_mat_vec_shaders = [_][]const u8{
        "mul_mat_vec",         "mul_mat_vec_nc",    "mul_mat_vec_p021",    "mul_mat_vecq",
        "mul_mat_vec_iq1_m",   "mul_mat_vec_iq1_s", "mul_mat_vec_iq2_s",   "mul_mat_vec_iq2_xs",
        "mul_mat_vec_iq2_xxs", "mul_mat_vec_iq3_s", "mul_mat_vec_iq3_xxs", "mul_mat_vec_q2_k",
        "mul_mat_vec_q3_k",    "mul_mat_vec_q4_k",  "mul_mat_vec_q5_k",    "mul_mat_vec_q6_k",
    };
    for (mul_mat_vec_shaders) |name| {
        catalog = catalog ++ &[_]ShaderConfig{.{
            .name = name,
            .variant = .simple, // Vendor has separate .comp for each quant
        }};
    }

    // ========================================================================
    // MATRIX MULTIPLICATION (coopmat variants)
    // ========================================================================
    const mul_mm_shaders = [_][]const u8{
        "mul_mm", "mul_mm_cm2", "mul_mmq", "mul_mat_split_k_reduce",
    };
    for (mul_mm_shaders) |name| {
        catalog = catalog ++ &[_]ShaderConfig{.{
            .name = name,
            .variant = .simple,
        }};
    }

    // ========================================================================
    // FLASH ATTENTION (cooperative matrix variants)
    // ========================================================================
    const flash_attn_shaders = [_][]const u8{
        "flash_attn",                "flash_attn_cm1", "flash_attn_cm2",
        "flash_attn_split_k_reduce",
    };
    for (flash_attn_shaders) |name| {
        catalog = catalog ++ &[_]ShaderConfig{.{
            .name = name,
            .variant = .simple,
        }};
    }

    // ========================================================================
    // ROPE (Rotary Position Embedding)
    // ========================================================================
    const rope_shaders = [_][]const u8{
        "rope_multi", "rope_neox", "rope_norm", "rope_vision",
    };
    for (rope_shaders) |name| {
        catalog = catalog ++ &[_]ShaderConfig{.{
            .name = name,
            .variant = .simple,
        }};
    }

    // ========================================================================
    // NORMALIZATION
    // ========================================================================
    const norm_shaders = [_][]const u8{
        "norm",    "rms_norm",   "rms_norm_back", "rms_norm_partials",
        "l2_norm", "group_norm",
    };
    for (norm_shaders) |name| {
        catalog = catalog ++ &[_]ShaderConfig{.{
            .name = name,
            .variant = .simple,
        }};
    }

    // ========================================================================
    // ACTIVATION FUNCTIONS
    // ========================================================================
    const activation_shaders = [_][]const u8{
        "gelu",      "gelu_erf",    "gelu_quick",
        "silu",      "silu_back",   "relu",
        "sgn",       "elu",         "leaky_relu",
        "sigmoid",   "softplus",    "geglu",
        "geglu_erf", "geglu_quick", "reglu",
        "swiglu",    "swiglu_oai",  "hardswish",
        "step",
    };
    for (activation_shaders) |name| {
        catalog = catalog ++ &[_]ShaderConfig{.{
            .name = name,
            .variant = .simple,
        }};
    }

    // ========================================================================
    // BINARY/UNARY OPS WITH BROADCAST
    // ========================================================================
    const broadcast_shaders = [_][]const u8{
        "add",   "add1", "add_id",    "sub", "mul", "div",
        "clamp", "acc",  "multi_add",
    };
    for (broadcast_shaders) |name| {
        catalog = catalog ++ &[_]ShaderConfig{.{
            .name = name,
            .variant = .simple,
        }};
    }

    // ========================================================================
    // TENSOR MANIPULATION
    // ========================================================================
    const manipulation_shaders = [_][]const u8{
        "copy",          "copy_transpose", "contig_copy", "concat",
        "repeat",        "repeat_back",    "roll",        "upscale",
        "get_rows",      "get_rows_quant", "arange",      "pad",
        "diag_mask_inf", "tri",
    };
    for (manipulation_shaders) |name| {
        catalog = catalog ++ &[_]ShaderConfig{.{
            .name = name,
            .variant = .simple,
        }};
    }

    // ========================================================================
    // CONVOLUTION
    // ========================================================================
    const conv_shaders = [_][]const u8{
        "conv2d_mm", "conv_transpose_1d", "im2col", "im2col_3d", "pool2d",
    };
    for (conv_shaders) |name| {
        catalog = catalog ++ &[_]ShaderConfig{.{
            .name = name,
            .variant = .simple,
        }};
    }

    // ========================================================================
    // SORTING/REDUCTION
    // ========================================================================
    const reduce_shaders = [_][]const u8{
        "argsort",  "argsort_large", "topk_argsort", "topk_nary_search",
        "topk_moe", "sum_rows",      "count_equal",  "cumsum",
    };
    for (reduce_shaders) |name| {
        catalog = catalog ++ &[_]ShaderConfig{.{
            .name = name,
            .variant = .simple,
        }};
    }

    // ========================================================================
    // SOFTMAX
    // ========================================================================
    const softmax_shaders = [_][]const u8{
        "soft_max", "soft_max_back",
    };
    for (softmax_shaders) |name| {
        catalog = catalog ++ &[_]ShaderConfig{.{
            .name = name,
            .variant = .simple,
        }};
    }

    // ========================================================================
    // STATE SPACE MODELS
    // ========================================================================
    const ssm_shaders = [_][]const u8{
        "ssm_conv", "ssm_scan", "wkv6", "wkv7",
    };
    for (ssm_shaders) |name| {
        catalog = catalog ++ &[_]ShaderConfig{.{
            .name = name,
            .variant = .simple,
        }};
    }

    // ========================================================================
    // OPTIMIZER STEPS
    // ========================================================================
    const optimizer_shaders = [_][]const u8{
        "opt_step_adamw", "opt_step_sgd",
    };
    for (optimizer_shaders) |name| {
        catalog = catalog ++ &[_]ShaderConfig{.{
            .name = name,
            .variant = .simple,
        }};
    }

    break :blk catalog;
};

/// Generate glslc command arguments for a shader variant
pub fn generateCompileArgs(
    comptime config: ShaderConfig,
    comptime quant: ?QuantType,
    comptime _: ?WarptileSize,
    b: *std.Build,
    shader_dir: []const u8,
) []const []const u8 {
    var args = std.ArrayList([]const u8).empty;
    defer args.deinit(b.allocator);

    args.append(b.allocator, "glslc") catch return &[_][]const u8{};
    args.append(b.allocator, "-fshader-stage=compute") catch return &[_][]const u8{};
    args.append(b.allocator, "--target-env=vulkan1.2") catch return &[_][]const u8{};

    // Include directory
    const include_arg = b.fmt("-I{s}/src", .{shader_dir});
    args.append(b.allocator, include_arg) catch return &[_][]const u8{};

    // Add defines based on variant
    if (quant) |q| {
        const define = b.fmt("-D{s}", .{q.glslDefine()});
        args.append(b.allocator, define) catch return &[_][]const u8{};
    }

    if (config.custom_defines) |defines| {
        for (defines) |def| {
            const arg = b.fmt("-D{s}={s}", .{ def.key, def.value });
            args.append(b.allocator, arg) catch return &[_][]const u8{};
        }
    }

    return args.toOwnedSlice(b.allocator) catch return &[_][]const u8{};
}

/// Generate variant name (e.g., "dequant_q4_k", "mul_mat_vec_q2_k_l")
pub fn variantName(
    comptime base: []const u8,
    comptime quant: ?QuantType,
    comptime warptile: ?WarptileSize,
) []const u8 {
    if (quant) |q| {
        if (warptile) |w| {
            return base ++ "_" ++ q.suffix() ++ "_" ++ w.suffix();
        } else {
            return base ++ "_" ++ q.suffix();
        }
    } else if (warptile) |w| {
        return base ++ "_" ++ w.suffix();
    } else {
        return base;
    }
}

test "variant name generation" {
    const name1 = variantName("dequant", .q4_k, null);
    try std.testing.expectEqualStrings("dequant_q4_k", name1);

    const name2 = variantName("mul_mat_vec", .q2_k, .large);
    try std.testing.expectEqualStrings("mul_mat_vec_q2_k_l", name2);
}
