// Vulkan shader loading and SPIR-V management
// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/vulkan-shaders-gen.cpp
// and vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp

const std = @import("std");
const vk_mod = @import("../core/vk.zig");
const vk = vk_mod.vk;
const pipeline = @import("pipeline.zig");
const spirv_validate = @import("spirv_validate.zig");

// =============================================================================
// Shader Data Structures
// =============================================================================

// Ported from vendor generated code pattern (vulkan-shaders-gen.cpp output)
// Each shader is stored as raw SPIR-V bytecode with a length.
// Example vendor output:
//   extern unsigned char add_f32_data[];
//   extern uint64_t add_f32_len;
pub const ShaderData = struct {
    name: []const u8, // Shader name for logging/lookup
    data: []const u8, // SPIR-V bytecode (raw bytes)
    entrypoint: []const u8 = "main", // Entry point name (usually "main")

    // Validation: minimal structural SPIR-V validation.
    pub fn isValidSpirV(self: *const ShaderData) !void {
        try spirv_validate.validateSpirVBytes(self.data);
    }

    pub fn size(self: *const ShaderData) usize {
        return self.data.len;
    }
};

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: shader variant arrays
// Vendor pattern (line 1114+):
//   extern const void * arr_dmmv_f32_f16_f32_data[3];
//   extern const uint64_t arr_dmmv_f32_f16_f32_len[3];
// Array indices correspond to: [default, subgroup, subgroup_no_shmem]
pub const ShaderVariantType = enum(u8) {
    default = 0,
    subgroup = 1,
    subgroup_no_shmem = 2,
};

// Shader variant array (3 variants per shader for subgroup optimization)
pub const ShaderVariantArray = struct {
    variants: [3]?ShaderData = [3]?ShaderData{ null, null, null },

    pub fn get(self: *const ShaderVariantArray, variant: ShaderVariantType) ?ShaderData {
        return self.variants[@intFromEnum(variant)];
    }

    pub fn getDefault(self: *const ShaderVariantArray) ?ShaderData {
        return self.variants[0];
    }
};

const OwnedShader = struct {
    name: []u8,
    data: []u8,
};

// =============================================================================
// Shader Registry
// =============================================================================

// Ported from vendor pattern: shader name -> bytecode lookup table
// Vendor uses external declarations, we use a hash map for flexibility.
// This allows both compile-time embedded shaders and runtime-loaded shaders.
pub const ShaderRegistry = struct {
    shaders: std.StringHashMap(ShaderData),
    variant_arrays: std.StringHashMap(ShaderVariantArray),
    owned_shaders: std.ArrayList(OwnedShader),
    allocator: std.mem.Allocator,

    pub fn init(allocator: std.mem.Allocator) ShaderRegistry {
        return ShaderRegistry{
            .shaders = std.StringHashMap(ShaderData).init(allocator),
            .variant_arrays = std.StringHashMap(ShaderVariantArray).init(allocator),
            .owned_shaders = std.ArrayList(OwnedShader).empty,
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *ShaderRegistry) void {
        self.shaders.deinit();
        self.variant_arrays.deinit();
        for (self.owned_shaders.items) |owned| {
            self.allocator.free(owned.name);
            self.allocator.free(owned.data);
        }
        self.owned_shaders.deinit(self.allocator);
    }

    // Register a simple shader (no variants)
    pub fn register(self: *ShaderRegistry, name: []const u8, data: []const u8, entrypoint: []const u8) !void {
        try self.shaders.put(name, ShaderData{
            .name = name,
            .data = data,
            .entrypoint = entrypoint,
        });
    }

    // Register a shader and transfer ownership of its name/data allocations.
    pub fn registerOwnedTake(self: *ShaderRegistry, name_owned: []u8, data_owned: []u8, entrypoint: []const u8) !void {
        errdefer self.allocator.free(name_owned);
        errdefer self.allocator.free(data_owned);

        try self.shaders.put(name_owned, ShaderData{
            .name = name_owned,
            .data = data_owned,
            .entrypoint = entrypoint,
        });
        errdefer _ = self.shaders.remove(name_owned);

        try self.owned_shaders.append(self.allocator, .{
            .name = name_owned,
            .data = data_owned,
        });
    }

    // Register a shader by copying its name/data into registry-owned storage.
    pub fn registerOwned(self: *ShaderRegistry, name: []const u8, data: []const u8, entrypoint: []const u8) !void {
        const name_owned = try self.allocator.dupe(u8, name);
        errdefer self.allocator.free(name_owned);

        const data_owned = try self.allocator.dupe(u8, data);
        errdefer self.allocator.free(data_owned);

        try self.registerOwnedTake(name_owned, data_owned, entrypoint);
    }

    // Register a shader variant array (3 variants)
    pub fn registerVariants(self: *ShaderRegistry, name: []const u8, variants: ShaderVariantArray) !void {
        try self.variant_arrays.put(name, variants);
    }

    // Get shader by name
    pub fn get(self: *const ShaderRegistry, name: []const u8) ?ShaderData {
        return self.shaders.get(name);
    }

    // Get shader variant array by name
    pub fn getVariants(self: *const ShaderRegistry, name: []const u8) ?ShaderVariantArray {
        return self.variant_arrays.get(name);
    }
};

// =============================================================================
// Shader Loading
// =============================================================================

// Ported from vendor CMake shader compilation system
// In vendor: vulkan-shaders-gen compiles .comp files to SPIR-V at build time
// In Zig: We support both compile-time embedding and runtime loading

// Load SPIR-V bytecode from disk
pub fn loadShaderFromDisk(allocator: std.mem.Allocator, path: []const u8) !ShaderData {
    const file = try std.fs.cwd().openFile(path, .{});
    defer file.close();

    const stat = try file.stat();
    const data = try allocator.alloc(u8, stat.size);
    errdefer allocator.free(data);

    const bytes_read = try file.readAll(data);
    if (bytes_read != stat.size) {
        return error.IncompleteRead;
    }

    const shader = ShaderData{
        .name = path, // Use path as name, caller should copy if needed
        .data = data,
        .entrypoint = "main",
    };

    shader.isValidSpirV() catch return error.InvalidSpirV;

    return shader;
}

// Free shader data loaded from disk
pub fn freeShaderData(allocator: std.mem.Allocator, shader: *ShaderData) void {
    allocator.free(shader.data);
    shader.data = &[_]u8{};
}

// =============================================================================
// Shader Variant Selection (L/M/S Strategy)
// =============================================================================

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: pipeline variant selection
// Vendor uses different pipelines for different matrix sizes (lines 2754-2890+)
//
// Strategy:
//   Large (L): For matrices > 128 in both M and N dimensions (prefer throughput)
//   Medium (M): For matrices > 64 in both M and N dimensions (balanced)
//   Small (S): For smaller matrices (prefer latency)
//
// Aligned variants (a_l, a_m, a_s) are used when matrix dimensions are
// multiples of the alignment requirement (e.g., 128, 64, 32).

pub const PipelineVariant = enum {
    large,
    medium,
    small,
};

// Select pipeline variant based on matrix dimensions
// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp:6369-6375
// (non-coopmat2 path in ggml_vk_guess_matmul_pipeline)
//
// Parameters:
//   m: Matrix M dimension (rows)
//   n: Matrix N dimension (columns)
//   l_threshold: Upper bound for medium variant (vendor uses 64)
//   m_threshold: Upper bound for small variant (vendor uses 32)
//
// Vendor logic: Use small if EITHER dimension is small, medium if EITHER is medium
pub fn selectPipelineVariant(m: u32, n: u32, l_threshold: u32, m_threshold: u32) PipelineVariant {
    // CRITICAL: Vendor uses OR logic with <= comparison, NOT AND logic with >=
    // Ported from vendor lines 6369-6375:
    //   if (m <= 32 || n <= 32) return small;
    //   if (m <= 64 || n <= 64) return medium;
    //   return large;
    //
    // This means: select SMALLER variant if ANY dimension is small (not both large)
    if (m <= m_threshold or n <= m_threshold) {
        return .small;
    } else if (m <= l_threshold or n <= l_threshold) {
        return .medium;
    } else {
        return .large;
    }
}

// Check if dimensions are aligned for optimal performance
pub fn isAligned(value: u32, alignment: u32) bool {
    if (alignment == 0) return true;
    return (value % alignment) == 0;
}

// Get appropriate pipeline from matmul pipeline struct
// Based on matrix dimensions and alignment requirements
pub fn selectMatmulPipeline(
    pipelines: *const pipeline.VkMatmulPipeline,
    m: u32,
    n: u32,
    l_align: u32,
    m_align: u32,
    s_align: u32,
) ?*pipeline.VkPipeline {
    // CRITICAL FIX: Use correct thresholds matching vendor (64, 32) not (128, 64)
    // Vendor: small if m<=32||n<=32, medium if m<=64||n<=64
    const variant = selectPipelineVariant(m, n, 64, 32);

    switch (variant) {
        .large => {
            // Try aligned variant first
            if (isAligned(m, l_align) and isAligned(n, l_align)) {
                if (pipelines.a_l) |p| return p;
            }
            return pipelines.l;
        },
        .medium => {
            if (isAligned(m, m_align) and isAligned(n, m_align)) {
                if (pipelines.a_m) |p| return p;
            }
            return pipelines.m;
        },
        .small => {
            if (isAligned(m, s_align) and isAligned(n, s_align)) {
                if (pipelines.a_s) |p| return p;
            }
            return pipelines.s;
        },
    }
}

// =============================================================================
// Shader Subgroup Size Selection
// =============================================================================

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: get_subgroup_size() (line ~2680)
// Returns recommended subgroup size for a given shader based on architecture.
// Some shaders perform better with specific subgroup sizes on certain GPUs.

pub const GpuArchitecture = enum {
    unknown,
    amd_gcn,
    amd_rdna1,
    amd_rdna2,
    amd_rdna3,
    nvidia_turing,
    nvidia_ampere,
    nvidia_ada,
    intel_arc,
    apple_m1,
    apple_m2,
    apple_m3,
};

// Ported from vendor: get_subgroup_size() function
// Returns 0 if no specific requirement, otherwise the recommended subgroup size
pub fn getSubgroupSize(shader_name: []const u8, arch: GpuArchitecture) u32 {
    _ = shader_name; // Some shaders have specific requirements

    // Default subgroup sizes per architecture
    return switch (arch) {
        .amd_gcn => 64, // GCN always uses 64-wide wavefronts
        .amd_rdna1, .amd_rdna2, .amd_rdna3 => 32, // RDNA prefers 32 (wave32)
        .nvidia_turing, .nvidia_ampere, .nvidia_ada => 32, // NVIDIA uses 32-wide warps
        .intel_arc => 16, // Intel Arc subgroup size
        .apple_m1, .apple_m2, .apple_m3 => 32, // Apple GPU subgroup size
        .unknown => 0, // Let driver decide
    };
}

// =============================================================================
// Specialization Constants
// =============================================================================

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: specialization constant pattern
// Specialization constants allow compile-time configuration of shaders.
// They're used for block sizes, subgroup sizes, and other tuning parameters.
//
// Example from vendor (line 2936+):
//   std::vector<uint32_t> warptile = { 128, 128, 128, 16, ... }
//   ggml_vk_create_pipeline(device, pipeline, name, len, data, "main",
//       parameter_count, push_constant_size, wg_denoms, warptile, align, ...);

pub const SpecializationConstants = struct {
    values: std.ArrayList(u32),
    allocator: std.mem.Allocator,

    pub fn init(allocator: std.mem.Allocator) SpecializationConstants {
        return SpecializationConstants{
            .values = std.ArrayList(u32).empty,
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *SpecializationConstants) void {
        self.values.deinit(self.allocator);
    }

    pub fn append(self: *SpecializationConstants, value: u32) !void {
        try self.values.append(self.allocator, value);
    }

    pub fn appendSlice(self: *SpecializationConstants, values: []const u32) !void {
        try self.values.appendSlice(self.allocator, values);
    }

    pub fn len(self: *const SpecializationConstants) usize {
        return self.values.items.len;
    }

    pub fn data(self: *const SpecializationConstants) []const u32 {
        return self.values.items;
    }

    // Common warptile configurations from vendor (lines 2749-2830)
    // These are specialization constant patterns for different tile sizes

    // Large warptile for matrix multiply (coopmat path)
    pub fn warptileLargeCoopmat(allocator: std.mem.Allocator) !SpecializationConstants {
        var sc = SpecializationConstants.init(allocator);
        // { 256, 128, 256, 64, 1 }
        try sc.appendSlice(&[_]u32{ 256, 128, 256, 64, 1 });
        return sc;
    }

    // Medium warptile for matrix multiply (coopmat path)
    pub fn warptileMediumCoopmat(allocator: std.mem.Allocator) !SpecializationConstants {
        var sc = SpecializationConstants.init(allocator);
        // { 256, 128, 128, 64, 0 }
        try sc.appendSlice(&[_]u32{ 256, 128, 128, 64, 0 });
        return sc;
    }

    // Small warptile for matrix multiply (coopmat path)
    pub fn warptileSmallCoopmat(allocator: std.mem.Allocator) !SpecializationConstants {
        var sc = SpecializationConstants.init(allocator);
        // { 128, 64, 64, 64, 0 }
        try sc.appendSlice(&[_]u32{ 128, 64, 64, 64, 0 });
        return sc;
    }

    // Standard large warptile (non-coopmat)
    // { 128, 128, 128, 16, subgroup_size * 2, 64, 2, tm, tn, tk, subgroup_size }
    // CRITICAL FIX (Bug #9): Vendor uses subgroup_size_8 = max(subgroup_size, 8) for last value
    // See vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp:2723,2799
    pub fn warptileLargeStandard(allocator: std.mem.Allocator, subgroup_size: u32, tm: u32, tn: u32, tk: u32) !SpecializationConstants {
        var sc = SpecializationConstants.init(allocator);
        const subgroup_size_8 = @max(subgroup_size, 8);
        try sc.append(128);
        try sc.append(128);
        try sc.append(128);
        try sc.append(16);
        try sc.append(subgroup_size_8 * 2);
        try sc.append(64);
        try sc.append(2);
        try sc.append(tm);
        try sc.append(tn);
        try sc.append(tk);
        try sc.append(subgroup_size_8);
        return sc;
    }

    // Standard medium warptile (non-coopmat)
    // CRITICAL FIX (Bug #9): Vendor uses subgroup_size_8 = max(subgroup_size, 8) for last value
    // See vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp:2723,2800
    pub fn warptileMediumStandard(allocator: std.mem.Allocator, subgroup_size: u32, tm: u32, tn: u32, tk: u32) !SpecializationConstants {
        var sc = SpecializationConstants.init(allocator);
        const subgroup_size_8 = @max(subgroup_size, 8);
        try sc.append(128);
        try sc.append(64);
        try sc.append(64);
        try sc.append(16);
        try sc.append(subgroup_size_8);
        try sc.append(32);
        try sc.append(2);
        try sc.append(tm);
        try sc.append(tn);
        try sc.append(tk);
        try sc.append(subgroup_size_8);
        return sc;
    }

    // Standard small warptile (non-coopmat)
    // CRITICAL FIX (Bug #9): Vendor uses subgroup_size_16 for first value, subgroup_size_8 for last
    // See vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp:2723,2801
    pub fn warptileSmallStandard(allocator: std.mem.Allocator, subgroup_size: u32, tm: u32, tn: u32, tk: u32) !SpecializationConstants {
        var sc = SpecializationConstants.init(allocator);
        const subgroup_size_8 = @max(subgroup_size, 8);
        const subgroup_size_16 = @max(subgroup_size, 16);
        try sc.append(subgroup_size_16);
        try sc.append(32);
        try sc.append(32);
        try sc.append(16);
        try sc.append(32);
        try sc.append(32);
        try sc.append(2);
        try sc.append(tm);
        try sc.append(tn);
        try sc.append(tk);
        try sc.append(subgroup_size_8);
        return sc;
    }
};

// =============================================================================
// Pipeline Cache
// =============================================================================

// Ported from vendor implicit pattern: avoid recompiling identical pipelines
// Vendor tracks compiled pipelines in device->all_pipelines vector.
// We implement an explicit cache with shader+config key.

pub const PipelineCacheKey = struct {
    shader_name: []const u8,
    wg_denoms: [3]u32,
    spec_constants_hash: u64, // Hash of specialization constants
    disable_robustness: bool,
    require_full_subgroups: bool,
    required_subgroup_size: u32,

    pub fn hash(self: *const PipelineCacheKey) u64 {
        var h = std.hash.Wyhash.init(0);
        h.update(self.shader_name);
        h.update(std.mem.asBytes(&self.wg_denoms));
        h.update(std.mem.asBytes(&self.spec_constants_hash));
        h.update(std.mem.asBytes(&self.disable_robustness));
        h.update(std.mem.asBytes(&self.require_full_subgroups));
        h.update(std.mem.asBytes(&self.required_subgroup_size));
        return h.final();
    }

    pub fn eql(a: PipelineCacheKey, b: PipelineCacheKey) bool {
        return std.mem.eql(u8, a.shader_name, b.shader_name) and
            std.meta.eql(a.wg_denoms, b.wg_denoms) and
            a.spec_constants_hash == b.spec_constants_hash and
            a.disable_robustness == b.disable_robustness and
            a.require_full_subgroups == b.require_full_subgroups and
            a.required_subgroup_size == b.required_subgroup_size;
    }
};

// Context for PipelineCacheKey hash map
const PipelineCacheContext = struct {
    pub fn hash(_: @This(), key: PipelineCacheKey) u64 {
        return key.hash();
    }

    pub fn eql(_: @This(), a: PipelineCacheKey, b: PipelineCacheKey) bool {
        return PipelineCacheKey.eql(a, b);
    }
};

pub const PipelineCache = struct {
    pipelines: std.HashMap(PipelineCacheKey, pipeline.VkPipeline, PipelineCacheContext, 80),
    allocator: std.mem.Allocator,

    pub fn init(allocator: std.mem.Allocator) PipelineCache {
        return PipelineCache{
            .pipelines = std.HashMap(PipelineCacheKey, pipeline.VkPipeline, PipelineCacheContext, 80).init(allocator),
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *PipelineCache) void {
        self.pipelines.deinit();
    }

    pub fn get(self: *const PipelineCache, key: PipelineCacheKey) ?pipeline.VkPipeline {
        return self.pipelines.get(key);
    }

    pub fn put(self: *PipelineCache, key: PipelineCacheKey, p: pipeline.VkPipeline) !void {
        try self.pipelines.put(key, p);
    }

    // Helper to compute hash of specialization constants
    pub fn hashSpecConstants(spec_constants: []const u32) u64 {
        var h = std.hash.Wyhash.init(0);
        h.update(std.mem.sliceAsBytes(spec_constants));
        return h.final();
    }
};

// =============================================================================
// Shader Module Creation
// =============================================================================

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `ggml_vk_create_pipeline_func` (line 1919)
// Creates a VkShaderModule from SPIR-V bytecode.
//
// Parameters:
//   vkd: Vulkan device wrapper for API calls
//   spv_data: SPIR-V bytecode as byte slice (must be 4-byte aligned length)
//
// Returns: VkShaderModule handle
// Error: ShaderModuleCreationFailed if vkCreateShaderModule fails
pub fn createShaderModule(vkd: vk.DeviceWrapper, spv_data: []const u8) !vk.ShaderModule {
    // SPIR-V must be u32-aligned
    if (spv_data.len % 4 != 0) {
        return error.InvalidSpirVAlignment;
    }

    const shader_module_info = vk.ShaderModuleCreateInfo{
        .flags = .{},
        .code_size = spv_data.len,
        .p_code = @ptrCast(@alignCast(spv_data.ptr)),
    };

    const shader_module = vkd.createShaderModule(&shader_module_info, null) catch |err| {
        std.log.err("Failed to create shader module: {}", .{err});
        return error.ShaderModuleCreationFailed;
    };

    return shader_module;
}

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: destructor
// Destroys a VkShaderModule.
pub fn destroyShaderModule(vkd: vk.DeviceWrapper, shader_module: vk.ShaderModule) void {
    if (shader_module != .null_handle) {
        vkd.destroyShaderModule(shader_module, null);
    }
}

// =============================================================================
// Tests
// =============================================================================

test "ShaderData validation" {
    // Minimal structurally-valid SPIR-V (header + single OpNop).
    const valid_spv: [24]u8 align(4) = .{
        0x03, 0x02, 0x23, 0x07, // magic
        0x00, 0x00, 0x01, 0x00, // version
        0x00, 0x00, 0x00, 0x00, // generator
        0x01, 0x00, 0x00, 0x00, // bound
        0x00, 0x00, 0x00, 0x00, // schema
        0x00, 0x00, 0x01, 0x00, // OpNop
    };
    const valid_shader = ShaderData{
        .name = "test",
        .data = &valid_spv,
        .entrypoint = "main",
    };
    try valid_shader.isValidSpirV();

    // Invalid/truncated SPIR-V blob
    const invalid_spv = [_]u8{ 0x00, 0x00, 0x00, 0x00 };
    const invalid_shader = ShaderData{
        .name = "test",
        .data = &invalid_spv,
        .entrypoint = "main",
    };
    try std.testing.expectError(error.TooShort, invalid_shader.isValidSpirV());
}

test "PipelineVariant selection" {
    // Large variant for large matrices (both dims > 64)
    try std.testing.expectEqual(PipelineVariant.large, selectPipelineVariant(256, 256, 64, 32));
    try std.testing.expectEqual(PipelineVariant.large, selectPipelineVariant(128, 128, 64, 32));

    // Medium variant for medium matrices (both dims > 32, at least one <= 64)
    try std.testing.expectEqual(PipelineVariant.medium, selectPipelineVariant(64, 64, 64, 32));
    try std.testing.expectEqual(PipelineVariant.medium, selectPipelineVariant(50, 50, 64, 32));

    // Small variant for small matrices (at least one dim <= 32)
    try std.testing.expectEqual(PipelineVariant.small, selectPipelineVariant(32, 32, 64, 32));
    try std.testing.expectEqual(PipelineVariant.small, selectPipelineVariant(10, 100, 64, 32));
}

test "Alignment check" {
    try std.testing.expect(isAligned(128, 128));
    try std.testing.expect(isAligned(256, 128));
    try std.testing.expect(!isAligned(100, 128));
    try std.testing.expect(isAligned(64, 32));
    try std.testing.expect(isAligned(0, 32));
}

test "SpecializationConstants" {
    const allocator = std.testing.allocator;

    var sc = SpecializationConstants.init(allocator);
    defer sc.deinit();

    try sc.append(128);
    try sc.append(64);
    try sc.append(32);

    try std.testing.expectEqual(@as(usize, 3), sc.len());
    try std.testing.expectEqual(@as(u32, 128), sc.data()[0]);
    try std.testing.expectEqual(@as(u32, 64), sc.data()[1]);
    try std.testing.expectEqual(@as(u32, 32), sc.data()[2]);
}

test "ShaderRegistry" {
    const allocator = std.testing.allocator;

    var registry = ShaderRegistry.init(allocator);
    defer registry.deinit();

    const test_spv = [_]u8{ 0x03, 0x02, 0x23, 0x07 };
    try registry.register("test_shader", &test_spv, "main");

    const shader = registry.get("test_shader");
    try std.testing.expect(shader != null);
    try std.testing.expectEqualStrings("test_shader", shader.?.name);
}

test "ShaderRegistry registerOwned" {
    const allocator = std.testing.allocator;

    var registry = ShaderRegistry.init(allocator);
    defer registry.deinit();

    const valid_spv: [24]u8 align(4) = .{
        0x03, 0x02, 0x23, 0x07,
        0x00, 0x00, 0x01, 0x00,
        0x00, 0x00, 0x00, 0x00,
        0x01, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x01, 0x00,
    };

    try registry.registerOwned("owned_shader", &valid_spv, "main");

    const owned = registry.get("owned_shader") orelse return error.TestUnexpectedResult;
    try std.testing.expectEqualStrings("owned_shader", owned.name);
    try std.testing.expectEqualSlices(u8, &valid_spv, owned.data);
    try owned.isValidSpirV();
}

test "PipelineCache" {
    const allocator = std.testing.allocator;

    var cache = PipelineCache.init(allocator);
    defer cache.deinit();

    const key = PipelineCacheKey{
        .shader_name = "matmul_f32_f32",
        .wg_denoms = [3]u32{ 128, 128, 1 },
        .spec_constants_hash = 12345,
        .disable_robustness = false,
        .require_full_subgroups = true,
        .required_subgroup_size = 32,
    };

    // Create a mock pipeline
    const p = pipeline.VkPipeline{
        .name = "test",
        .shader_module = .null_handle,
        .layout = .null_handle,
        .pipeline = .null_handle,
        .dsl = .null_handle,
        .push_constant_size = 64,
        .parameter_count = 3,
        .wg_denoms = [3]u32{ 128, 128, 1 },
        .alignment = 128,
        .initialized = false,
    };

    try cache.put(key, p);

    const retrieved = cache.get(key);
    try std.testing.expect(retrieved != null);
    try std.testing.expectEqualStrings("test", retrieved.?.name);
}
