pub const VK_NAME: []const u8 = "Vulkan";

pub const API_VERSION: i32 = 2;

pub const VK_VENDOR_ID_AMD: u32 = 0x1002;
pub const VK_VENDOR_ID_APPLE: u32 = 0x106b;
pub const VK_VENDOR_ID_ARM: u32 = 0x13b5;
pub const VK_VENDOR_ID_INTEL: u32 = 0x8086;
pub const VK_VENDOR_ID_NVIDIA: u32 = 0x10de;
pub const VK_VENDOR_ID_QUALCOMM: u32 = 0x5143;

pub const VK_DEVICE_DESCRIPTOR_POOL_SIZE: usize = 256;

pub const GGML_VK_MAX_NODES: usize = 8192;

pub const MAX_PARAMETER_COUNT: usize = 12;
pub const MAX_FUSED_ADDS: usize = MAX_PARAMETER_COUNT - 3;

pub const VK_KHR_SHADER_BFLOAT16_EXTENSION_NAME: []const u8 = "VK_KHR_shader_bfloat16";
pub const VK_KHR_SHADER_BFLOAT16_SPEC_VERSION: u32 = 1;

// Refactor: Expanded to include all architectures detected by getDeviceArchitecture()
pub const VkDeviceArchitecture = enum {
    OTHER,
    // AMD architectures
    AMD_GCN, // Graphics Core Next (pre-Vega)
    AMD_GCN5, // Vega
    AMD_RDNA1, // RX 5000 series
    AMD_RDNA2, // RX 6000 series
    AMD_RDNA3, // RX 7000 series
    // NVIDIA architectures
    NVIDIA_PASCAL, // GTX 10 series
    NVIDIA_TURING, // RTX 20 series
    NVIDIA_AMPERE, // RTX 30 series
    NVIDIA_ADA_LOVELACE, // RTX 40 series
    NVIDIA_OTHER, // Unknown NVIDIA
    // Intel architectures
    INTEL_ARC, // Arc Alchemist
    INTEL_XE2, // Xe2
    INTEL_OTHER, // Unknown Intel
};

pub const VkConvShapes = enum {
    CONV_SHAPE_128x128,
    CONV_SHAPE_64x32,
    CONV_SHAPE_32x256,
    CONV_SHAPE_COUNT,
};

pub const DmmvWgSizes = enum {
    DMMV_WG_SIZE_SUBGROUP,
    DMMV_WG_SIZE_LARGE,
    DMMV_WG_SIZE_COUNT,
};

pub const FaCodePath = enum {
    FA_SCALAR,
    FA_COOPMAT1,
    FA_COOPMAT2,
};

pub const ShaderReductionMode = enum {
    SHADER_REDUCTION_MODE_SHMEM,
    SHADER_REDUCTION_MODE_HYBRID,
    SHADER_REDUCTION_MODE_SUBGROUP,
    SHADER_REDUCTION_MODE_COUNT,
};

pub const NUM_ARGSORT_PIPELINES: u32 = 11;
pub const NUM_TOPK_MOE_PIPELINES: u32 = 10;
pub const NUM_TOPK_PIPELINES: u32 = 11;

// Note: TopkMoeMode and conversion function moved to ops.zig to avoid duplication.
// Use ops.TopkMoeMode and ops.numAdditionalOpsToTopkMoeMode instead.

// ============================================================================
// Tests
// ============================================================================

const std = @import("std");

test "vendor ID constants" {
    // Verify well-known vendor IDs match expected values
    try std.testing.expectEqual(@as(u32, 0x1002), VK_VENDOR_ID_AMD);
    try std.testing.expectEqual(@as(u32, 0x13B5), VK_VENDOR_ID_ARM);
    try std.testing.expectEqual(@as(u32, 0x8086), VK_VENDOR_ID_INTEL);
    try std.testing.expectEqual(@as(u32, 0x10DE), VK_VENDOR_ID_NVIDIA);
    try std.testing.expectEqual(@as(u32, 0x106B), VK_VENDOR_ID_APPLE);
    try std.testing.expectEqual(@as(u32, 0x5143), VK_VENDOR_ID_QUALCOMM);
}

test "MAX_FUSED_ADDS derivation" {
    // Verify MAX_FUSED_ADDS is correctly derived from MAX_PARAMETER_COUNT
    try std.testing.expectEqual(@as(usize, 9), MAX_FUSED_ADDS);
    try std.testing.expectEqual(@as(usize, 12), MAX_PARAMETER_COUNT);
    try std.testing.expectEqual(MAX_PARAMETER_COUNT - 3, MAX_FUSED_ADDS);
}

test "VkDeviceArchitecture enum" {
    // Verify enum values exist and are distinct
    const archs = [_]VkDeviceArchitecture{
        .OTHER,
        .AMD_GCN,
        .AMD_RDNA3,
        .NVIDIA_AMPERE,
        .INTEL_ARC,
    };
    for (archs, 0..) |arch, i| {
        for (archs[i + 1 ..]) |other| {
            try std.testing.expect(arch != other);
        }
    }
}
