// Shader Optimization Configuration for Vulkan Backend
//
// Provides runtime and compile-time configuration for shader optimization:
// - Subgroup size tuning
// - Workgroup size optimization
// - Specialization constants
// - Architecture-specific tuning (NVIDIA, AMD, Intel)

const std = @import("std");
const vk_mod = @import("../core/vk.zig");
const vk = vk_mod.vk;
const device_mod = @import("../device/device.zig");
const constants = @import("../core/constants.zig");

fn isNvidiaArch(arch: constants.VkDeviceArchitecture) bool {
    return switch (arch) {
        .NVIDIA_PASCAL,
        .NVIDIA_TURING,
        .NVIDIA_AMPERE,
        .NVIDIA_ADA_LOVELACE,
        .NVIDIA_OTHER,
        => true,
        else => false,
    };
}

fn isAmdArch(arch: constants.VkDeviceArchitecture) bool {
    return switch (arch) {
        .AMD_GCN,
        .AMD_GCN5,
        .AMD_RDNA1,
        .AMD_RDNA2,
        .AMD_RDNA3,
        => true,
        else => false,
    };
}

fn isIntelArch(arch: constants.VkDeviceArchitecture) bool {
    return switch (arch) {
        .INTEL_ARC,
        .INTEL_XE2,
        .INTEL_OTHER,
        => true,
        else => false,
    };
}

// ============================================================================
// Subgroup Configuration
// ============================================================================

pub const SubgroupConfig = struct {
    /// Optimal subgroup size for device (16, 32, 64, 128)
    optimal_size: u32,

    /// Supported subgroup sizes (bitmask)
    supported_sizes: u32,

    /// Minimum required size
    min_size: u32,

    /// Maximum allowed size
    max_size: u32,

    /// Whether full subgroups are required
    require_full: bool,

    /// Detected architecture
    arch: constants.VkDeviceArchitecture,

    pub fn fromDevice(dev: *const device_mod.VkDevice) SubgroupConfig {
        return .{
            .optimal_size = dev.subgroup_size,
            .supported_sizes = determineSupportedSizes(dev),
            .min_size = dev.subgroup_min_size,
            .max_size = dev.subgroup_max_size,
            .require_full = dev.subgroup_require_full_support,
            .arch = dev.architecture,
        };
    }

    /// Get recommended subgroup size for operation type
    pub fn getRecommendedSize(self: *const SubgroupConfig, op_type: OperationType) u32 {
        if (isNvidiaArch(self.arch)) {
            return switch (op_type) {
                .matmul => 32, // Warp size
                .elementwise => 32,
                .reduction => 32,
                .fusion => 32,
            };
        }
        if (isAmdArch(self.arch)) {
            return switch (op_type) {
                .matmul => 64, // Wavefront size
                .elementwise => 64,
                .reduction => 64,
                .fusion => 64,
            };
        }
        if (isIntelArch(self.arch)) {
            return switch (op_type) {
                .matmul => blk: {
                    // Intel varies: 8, 16, 32
                    if (self.optimal_size >= 32) break :blk 32;
                    if (self.optimal_size >= 16) break :blk 16;
                    break :blk self.optimal_size;
                },
                .elementwise => self.optimal_size,
                .reduction => self.optimal_size,
                .fusion => self.optimal_size,
            };
        }
        return self.optimal_size;
    }

    fn determineSupportedSizes(dev: *const device_mod.VkDevice) u32 {
        var sizes: u32 = 0;
        if (dev.subgroup_size_control) {
            if (dev.subgroup_min_size == 0) return 0;
            // Query actual supported sizes without looping past u32 bit width.
            var test_size: u32 = dev.subgroup_min_size;
            while (test_size <= dev.subgroup_max_size) {
                sizes |= @as(u32, 1) << std.math.log2_int(u32, test_size);
                if (test_size > std.math.maxInt(u32) / 2) break;
                test_size *= 2;
            }
        } else if (dev.subgroup_size > 0) {
            // Only optimal size supported
            sizes = @as(u32, 1) << std.math.log2_int(u32, dev.subgroup_size);
        }
        return sizes;
    }
};

pub const OperationType = enum {
    matmul,
    elementwise,
    reduction,
    fusion,
};

// ============================================================================
// Workgroup Configuration
// ============================================================================

pub const WorkgroupConfig = struct {
    /// Workgroup size (x, y, z)
    size: [3]u32,

    /// Total invocations (x * y * z)
    total_invocations: u32,

    /// Subgroup count in workgroup
    subgroup_count: u32,

    pub fn init(size_x: u32, size_y: u32, size_z: u32, subgroup_size: u32) WorkgroupConfig {
        const total = size_x * size_y * size_z;
        return WorkgroupConfig{
            .size = [3]u32{ size_x, size_y, size_z },
            .total_invocations = total,
            .subgroup_count = (total + subgroup_size - 1) / subgroup_size,
        };
    }

    /// Get optimal workgroup for matrix multiply
    pub fn forMatMul(
        M: u32,
        N: u32,
        _: u32, // K parameter unused in workgroup sizing
        subgroup: *const SubgroupConfig,
    ) WorkgroupConfig {
        // Common warptile sizes: 16x16, 32x32, 64x64
        const recommended_size = subgroup.getRecommendedSize(.matmul);

        if (isNvidiaArch(subgroup.arch)) {
            // Use 32x32 warptile for NVIDIA (warp size 32)
            if (M >= 64 and N >= 64) {
                return WorkgroupConfig.init(64, 64, 1, recommended_size);
            } else if (M >= 32 and N >= 32) {
                return WorkgroupConfig.init(32, 32, 1, recommended_size);
            } else {
                return WorkgroupConfig.init(16, 16, 1, recommended_size);
            }
        }
        if (isAmdArch(subgroup.arch)) {
            // Use 64x64 for AMD (wavefront size 64)
            if (M >= 128 and N >= 128) {
                return WorkgroupConfig.init(128, 128, 1, recommended_size);
            } else if (M >= 64 and N >= 64) {
                return WorkgroupConfig.init(64, 64, 1, recommended_size);
            } else {
                return WorkgroupConfig.init(32, 32, 1, recommended_size);
            }
        }

        // Generic: use square workgroups
        const size = if (M >= 32 and N >= 32) @as(u32, 32) else @as(u32, 16);
        return WorkgroupConfig.init(size, size, 1, recommended_size);
    }

    /// Get optimal workgroup for elementwise operations
    pub fn forElementwise(
        element_count: u32,
        subgroup: *const SubgroupConfig,
    ) WorkgroupConfig {
        const recommended_size = subgroup.getRecommendedSize(.elementwise);

        // Use 1D workgroup: 256 or 512 threads
        const wg_size = if (element_count >= 1024 * 1024)
            @as(u32, 512)
        else
            @as(u32, 256);

        return WorkgroupConfig.init(wg_size, 1, 1, recommended_size);
    }
};

// ============================================================================
// Specialization Constants
// ============================================================================

pub const SpecializationConstants = struct {
    /// Subgroup size (if using VK_EXT_subgroup_size_control)
    subgroup_size: ?u32 = null,

    /// Workgroup size (x, y, z)
    workgroup_size: ?[3]u32 = null,

    /// Operation-specific constants
    tile_size: ?u32 = null,
    unroll_factor: ?u32 = null,
    use_shared_memory: ?bool = null,

    /// Build specialization info for Vulkan
    pub fn toVulkanInfo(
        self: *const SpecializationConstants,
        allocator: std.mem.Allocator,
    ) !vk.vk.SpecializationInfo {
        var entries: std.ArrayList(vk.vk.SpecializationMapEntry) = .empty;
        defer entries.deinit(allocator);

        var data: std.ArrayList(u8) = .empty;
        defer data.deinit(allocator);

        var constant_id: u32 = 0;

        // Add subgroup size constant
        if (self.subgroup_size) |sg_size| {
            try entries.append(.{
                .constant_id = constant_id,
                .offset = @intCast(data.items.len),
                .size = @sizeOf(u32),
            });
            const bytes = std.mem.asBytes(&sg_size);
            try data.appendSlice(bytes);
            constant_id += 1;
        }

        // Add workgroup size constants
        if (self.workgroup_size) |wg_size| {
            for (wg_size) |dim| {
                try entries.append(.{
                    .constant_id = constant_id,
                    .offset = @intCast(data.items.len),
                    .size = @sizeOf(u32),
                });
                const bytes = std.mem.asBytes(&dim);
                try data.appendSlice(bytes);
                constant_id += 1;
            }
        }

        // Allocate persistent storage (caller must free)
        const entries_slice = try allocator.dupe(vk.vk.SpecializationMapEntry, entries.items);
        const data_slice = try allocator.dupe(u8, data.items);

        return vk.vk.SpecializationInfo{
            .map_entry_count = @intCast(entries_slice.len),
            .p_map_entries = entries_slice.ptr,
            .data_size = data_slice.len,
            .p_data = data_slice.ptr,
        };
    }
};

// ============================================================================
// Architecture-Specific Tuning
// ============================================================================

pub const ArchitectureTuning = struct {
    arch: constants.VkDeviceArchitecture,

    /// Get optimal tile size for matrix multiply
    pub fn getMatMulTileSize(self: *const ArchitectureTuning, M: u32, N: u32) u32 {
        if (isNvidiaArch(self.arch)) {
            if (M >= 128 and N >= 128) return 64;
            if (M >= 64 and N >= 64) return 32;
            return 16;
        }
        if (isAmdArch(self.arch)) {
            if (M >= 256 and N >= 256) return 128;
            if (M >= 128 and N >= 128) return 64;
            return 32;
        }
        if (isIntelArch(self.arch)) {
            return 16;
        }
        return 16;
    }

    /// Get recommended unroll factor
    pub fn getUnrollFactor(self: *const ArchitectureTuning, op_type: OperationType) u32 {
        if (isNvidiaArch(self.arch)) {
            return switch (op_type) {
                .matmul => 8,
                .elementwise => 4,
                .reduction => 4,
                .fusion => 2,
            };
        }
        if (isAmdArch(self.arch)) {
            return switch (op_type) {
                .matmul => 8,
                .elementwise => 8,
                .reduction => 4,
                .fusion => 4,
            };
        }
        return 2; // Conservative
    }

    /// Whether to use shared memory for this operation
    pub fn useSharedMemory(self: *const ArchitectureTuning, op_type: OperationType, data_size: u32) bool {
        _ = data_size;
        if (isNvidiaArch(self.arch)) {
            return switch (op_type) {
                .matmul => true, // Always beneficial
                .elementwise => false, // Usually bandwidth-bound
                .reduction => true,
                .fusion => true,
            };
        }
        if (isAmdArch(self.arch)) {
            return switch (op_type) {
                .matmul => true,
                .elementwise => false,
                .reduction => true,
                .fusion => true,
            };
        }
        return false; // Conservative
    }
};

// ============================================================================
// Optimization Profile
// ============================================================================

pub const OptimizationProfile = struct {
    device: *const device_mod.VkDevice,
    subgroup: SubgroupConfig,
    tuning: ArchitectureTuning,

    pub fn init(dev: *const device_mod.VkDevice) OptimizationProfile {
        return OptimizationProfile{
            .device = dev,
            .subgroup = SubgroupConfig.fromDevice(dev),
            .tuning = ArchitectureTuning{ .arch = dev.architecture },
        };
    }

    /// Get workgroup configuration for operation
    pub fn getWorkgroupConfig(
        self: *const OptimizationProfile,
        op_type: OperationType,
        params: anytype,
    ) WorkgroupConfig {
        return switch (op_type) {
            .matmul => WorkgroupConfig.forMatMul(
                params.M,
                params.N,
                params.K,
                &self.subgroup,
            ),
            .elementwise => WorkgroupConfig.forElementwise(
                params.element_count,
                &self.subgroup,
            ),
            .reduction, .fusion => WorkgroupConfig.forElementwise(
                params.element_count,
                &self.subgroup,
            ),
        };
    }

    /// Get specialization constants for shader
    pub fn getSpecializationConstants(
        self: *const OptimizationProfile,
        op_type: OperationType,
        workgroup: *const WorkgroupConfig,
    ) SpecializationConstants {
        const sg_size = self.subgroup.getRecommendedSize(op_type);
        const tile = self.tuning.getMatMulTileSize(64, 64); // Example
        const unroll = self.tuning.getUnrollFactor(op_type);

        return SpecializationConstants{
            .subgroup_size = sg_size,
            .workgroup_size = workgroup.size,
            .tile_size = tile,
            .unroll_factor = unroll,
            .use_shared_memory = self.tuning.useSharedMemory(op_type, 1024),
        };
    }

    /// Print optimization summary
    pub fn printSummary(self: *const OptimizationProfile) void {
        std.log.info("=== Shader Optimization Profile ===", .{});
        std.log.info("Architecture: {s}", .{@tagName(self.tuning.arch)});
        std.log.info("Subgroup size: {d}", .{self.subgroup.optimal_size});
        std.log.info("Subgroup range: {d}-{d}", .{ self.subgroup.min_size, self.subgroup.max_size });
        std.log.info("MatMul tile: {d}x{d}", .{
            self.tuning.getMatMulTileSize(64, 64),
            self.tuning.getMatMulTileSize(64, 64),
        });
        std.log.info("Unroll factor: {d} (matmul)", .{self.tuning.getUnrollFactor(.matmul)});
    }
};

// ============================================================================
// Tests
// ============================================================================

test "SubgroupConfig recommended sizes" {
    // Test subgroup size recommendations for different architectures
    const nvidia_cfg = SubgroupConfig{
        .optimal_size = 32,
        .supported_sizes = 0b100000, // 32 only
        .min_size = 32,
        .max_size = 32,
        .require_full = true,
        .arch = .NVIDIA_AMPERE,
    };

    try std.testing.expectEqual(@as(u32, 32), nvidia_cfg.getRecommendedSize(.matmul));

    const amd_cfg = SubgroupConfig{
        .optimal_size = 64,
        .supported_sizes = 0b1000000, // 64 only
        .min_size = 64,
        .max_size = 64,
        .require_full = true,
        .arch = .AMD_RDNA3,
    };

    try std.testing.expectEqual(@as(u32, 64), amd_cfg.getRecommendedSize(.matmul));
}

test "WorkgroupConfig for matmul" {
    const subgroup = SubgroupConfig{
        .optimal_size = 32,
        .supported_sizes = 0b100000,
        .min_size = 32,
        .max_size = 32,
        .require_full = false,
        .arch = .NVIDIA_AMPERE,
    };

    const wg = WorkgroupConfig.forMatMul(128, 128, 64, &subgroup);
    try std.testing.expectEqual(@as(u32, 64), wg.size[0]);
    try std.testing.expectEqual(@as(u32, 64), wg.size[1]);
}
