//! MINIMAL Shader configuration - only standalone compilable shaders
//!
//! This version includes ONLY shaders that compile without defines.
//! Most vendor shaders need -D flags and should use pre-compiled SPIR-V instead.
//!
//! See SHADER_PORTING_STATUS.md for full solution.

const std = @import("std");

/// Shader variant types
pub const VariantType = enum {
    simple, // No parameterization needed
    quant, // Quantization type variants (Q2_K, Q3_K, etc.)
    warptile, // Warptile size variants (L/M/S)
    coopmat, // Cooperative matrix variants (CM1/CM2)
    combined, // Multiple parameters combined
};

/// Shader configuration descriptor
pub const ShaderConfig = struct {
    name: []const u8,
    variant: VariantType,
};

/// MINIMAL shader catalog - only standalone shaders that compile without defines
pub const shader_catalog = blk: {
    var catalog: []const ShaderConfig = &.{};

    // Only our custom shaders that compile standalone without defines
    const standalone_shaders = [_][]const u8{
        "add_f32",
        "scale_f32",
        "clamp_f32",
        "sgn_f32",
        "sgn_f16",
        "elu_f32",
        "elu_f16",
    };

    for (standalone_shaders) |name| {
        catalog = catalog ++ &[_]ShaderConfig{.{
            .name = name,
            .variant = .simple,
        }};
    }

    // Precompiled standalone kernels present in generated/
    const extra_shaders = [_][]const u8{
        "flash_attn_split_k_reduce",
        "mul_mat_split_k_reduce",
        "quantize_q8_1",
        "cpy_f32_f32",
        "cpy_f16_f32",
        "cpy_f32_f16",
        "ssm_conv",
        "ssm_scan",
        "topk_moe",
    };

    for (extra_shaders) |name| {
        catalog = catalog ++ &[_]ShaderConfig{.{
            .name = name,
            .variant = .simple,
        }};
    }

    // Fusion shaders remain excluded from the minimal catalog until their
    // variant-specific SPIR-V assets are generated under generated/.

    break :blk catalog;
};

/// Generate variant name (simple pass-through for standalone shaders)
pub inline fn variantName(comptime config: ShaderConfig) []const u8 {
    return config.name;
}

// Tests
test "minimal shader catalog contains expected entries" {
    const testing = std.testing;

    // This catalog is the small set of shaders we embed/ship for now, including
    // a few fusion kernels that are referenced by higher-level code.
    try testing.expect(shader_catalog.len >= 2);

    var has_add_f32 = false;
    var has_scale_f32 = false;
    var has_sgn_f32 = false;
    var has_elu_f32 = false;

    for (shader_catalog) |cfg| {
        if (std.mem.eql(u8, cfg.name, "add_f32")) has_add_f32 = true;
        if (std.mem.eql(u8, cfg.name, "scale_f32")) has_scale_f32 = true;
        if (std.mem.eql(u8, cfg.name, "sgn_f32")) has_sgn_f32 = true;
        if (std.mem.eql(u8, cfg.name, "elu_f32")) has_elu_f32 = true;
    }

    try testing.expect(has_add_f32);
    try testing.expect(has_scale_f32);
    try testing.expect(has_sgn_f32);
    try testing.expect(has_elu_f32);
}
