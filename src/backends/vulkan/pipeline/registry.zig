// Pipeline Registry Module
//
// This module manages the mapping from GGML operations to Vulkan compute pipelines.
//
// Key vendor functions ported:
// - ggml_vk_create_pipeline (line 1909) - pipeline creation
// - ggml_vk_load_shaders (line 3330) - shader loading into pipelines
// - Pipeline lookup patterns in ggml_vk_build_graph (line 8500+)

const std = @import("std");
const env = @import("../env.zig");
const vk_mod = @import("../core/vk.zig");
const vk = vk_mod.vk;

const ops = @import("../compute/ops.zig");
const constants = @import("../core/constants.zig");
const pipeline = @import("pipeline.zig");
const registry_fields = @import("registry_fields.zig");
const pipeline_specs = @import("specs.zig");
const shader = @import("shader.zig");
const push_constants = @import("push_constants.zig");
const descriptor = @import("descriptor.zig");
const device_mod = @import("../device/device.zig");
const device_profiles = @import("../device/profiles.zig");
const graph = @import("../compute/graph.zig");
const embedded = @import("shaders/embedded.zig");
const embedded_vendored = @import("shaders/embedded_vendored.zig");

const StaticPipelineSpecialization = pipeline_specs.StaticPipelineSpecialization;
const StaticPipelineSpec = pipeline_specs.StaticPipelineSpec;
const ResolvedShaderNames = pipeline_specs.ResolvedShaderNames;
const ResolvedDevicePipelineSpec = pipeline_specs.ResolvedDevicePipelineSpec;
const FixedOpLookupSpec = pipeline_specs.FixedOpLookupSpec;
const TypePipelineLookupSpec = pipeline_specs.TypePipelineLookupSpec;
const MatmulLoadSpec = pipeline_specs.MatmulLoadSpec;
const TypedMatmulLoadSpec = pipeline_specs.TypedMatmulLoadSpec;
const CopyPipelineSpec = pipeline_specs.CopyPipelineSpec;
const PipelineLoadCondition = pipeline_specs.PipelineLoadCondition;
const PipelineLoadGroup = pipeline_specs.PipelineLoadGroup;
const Pipelines = registry_fields.Pipelines;
const DynamicPipelines = registry_fields.DynamicPipelines;
const MatmulPipelines = registry_fields.MatmulPipelines;
const opToName = pipeline_specs.opToName;
const typeToName = pipeline_specs.typeToName;
const supportedTypeName = pipeline_specs.supportedTypeName;

const binary_pipeline_lookup_specs = pipeline_specs.binary_pipeline_lookup_specs;
const unary_pipeline_lookup_specs = pipeline_specs.unary_pipeline_lookup_specs;
const norm_pipeline_lookup_specs = pipeline_specs.norm_pipeline_lookup_specs;
const attention_pipeline_lookup_specs = pipeline_specs.attention_pipeline_lookup_specs;
const flash_attn_pipeline_lookup_specs = pipeline_specs.flash_attn_pipeline_lookup_specs;
const general_op_pipeline_lookup_specs = pipeline_specs.general_op_pipeline_lookup_specs;
const matmul_f16_load_specs = pipeline_specs.matmul_f16_load_specs;
const matmul_f32_load_specs = pipeline_specs.matmul_f32_load_specs;
const matmul_bf16_load_specs = pipeline_specs.matmul_bf16_load_specs;
const matmul_f32_input_load_specs = pipeline_specs.matmul_f32_input_load_specs;
const matmul_f16_input_load_specs = pipeline_specs.matmul_f16_input_load_specs;
const matmul_q8_1_input_load_specs = pipeline_specs.matmul_q8_1_input_load_specs;
const matmul_id_f32_input_load_specs = pipeline_specs.matmul_id_f32_input_load_specs;
const matmul_id_f16_input_load_specs = pipeline_specs.matmul_id_f16_input_load_specs;
const matmul_id_bf16_input_load_specs = pipeline_specs.matmul_id_bf16_input_load_specs;
const matmul_id_q8_1_input_load_specs = pipeline_specs.matmul_id_q8_1_input_load_specs;
const copy_pipeline_specs = pipeline_specs.copy_pipeline_specs;

fn selectRmsNormPipeline(
    pipelines: [3]?*pipeline.VkPipeline,
    n_cols: u64,
) ?*pipeline.VkPipeline {
    if (n_cols <= 128) {
        if (pipelines[0]) |p| return p;
    }
    if (n_cols <= 256) {
        if (pipelines[1]) |p| return p;
    }
    return pipelines[2];
}

fn selectRmsNormPipelineWithFallback(
    subgroup: [3]?*pipeline.VkPipeline,
    regular: [3]?*pipeline.VkPipeline,
    n_cols: u64,
) ?*pipeline.VkPipeline {
    return selectRmsNormPipeline(subgroup, n_cols) orelse selectRmsNormPipeline(regular, n_cols);
}

fn rmsNormSubgroupsSupported(dev: *const device_mod.VkDevice) bool {
    return dev.kernel.rms_backends.subgroup and dev.subgroup_arithmetic and dev.subgroup_require_full_support;
}

fn preferredWidth(dev: *const device_mod.VkDevice, specific: ?u32, minimum: u32, fallback: u32) u32 {
    const width = specific orelse dev.kernel.simd orelse return fallback;
    const has_matching_width = width == dev.subgroup_size;
    if (width < minimum or (!has_matching_width and !dev.canRequireSubgroupSize(width)) or !dev.fitsComputeWorkgroupX(width, width)) return fallback;
    return width;
}

fn cm1SubgroupSize(dev: *const device_mod.VkDevice) u32 {
    const minimum_matrix_width = @max(@max(dev.coopmat_m, dev.coopmat_n), 8);
    const minimum_supported_width = @max(minimum_matrix_width, dev.subgroup_min_size);
    const conservative_width = if (minimum_supported_width > 0 and dev.canRequireSubgroupSize(minimum_supported_width))
        minimum_supported_width
    else
        dev.subgroup_size;
    return preferredWidth(dev, dev.kernel.cm1_simd, minimum_matrix_width, conservative_width);
}

const all_static_pipeline_specs = pipeline_specs.all_static_pipeline_specs;
const resolved_device_pipeline_specs = pipeline_specs.resolved_device_pipeline_specs;
const load_groups = pipeline_specs.load_groups;
const runtime_destroy_pipeline_specs = registry_fields.runtime_destroy_pipeline_specs;
const matmul_pipeline_field_specs = registry_fields.matmul_pipeline_field_specs;
const dynamic_pipeline_map_field_specs = registry_fields.dynamic_pipeline_map_field_specs;
const matmulVariantWgDenoms = pipeline_specs.matmulVariantWgDenoms;
const matmulVariantAlignment = pipeline_specs.matmulVariantAlignment;

const DynamicPipelineCreateError = error{
    OutOfMemory,
    ShaderNotFound,
    NameGenerationFailed,
    PipelineCreationFailed,
};

const DynamicPipelineConfig = struct {
    pipeline_name: []const u8,
    shader_name: []const u8,
    push_constant_size: u32,
    parameter_count: u32,
    wg_denoms: [3]u32,
    alignment: u32 = 1,
    disable_robustness: bool = false,
    require_full_subgroups: bool = false,
    required_subgroup_size: u32 = 0,
};

const ResolvedDynamicBinaryShader = struct {
    name: []const u8,
    used_rte: u64,
};

fn dynamicName(buf: []u8, comptime fmt: []const u8, args: anytype) DynamicPipelineCreateError![]const u8 {
    return std.fmt.bufPrint(buf, fmt, args) catch error.NameGenerationFailed;
}

fn hashMatVecKey(dev_idx: usize, fields: []const u32) u64 {
    const dev_idx_u64: u64 = @intCast(dev_idx);
    var hasher = std.hash.Wyhash.init(0);
    hasher.update(std.mem.asBytes(&dev_idx_u64));
    hasher.update(std.mem.sliceAsBytes(fields));
    return hasher.final();
}

const TopkMoeKey = packed struct(u32) {
    mode: u2,
    pipeline_log2: u30,
};

const SolveTriKey = packed struct(u64) {
    k: u32,
    n: u32,
};

const TypePairKey = packed struct(u64) {
    second: u32,
    first: u32,
};

const BinaryElementwiseKey = packed struct(u64) {
    used_rte: u8,
    dst_type: u8,
    src1_type: u8,
    src0_type: u8,
    op: u32,
};

const UnaryElementwiseKey = packed struct(u64) {
    used_rte: u16,
    dst_type: u16,
    src_type: u16,
    unary_op: u16,
};

const SetRowsKey = packed struct(u64) {
    use_rte: u1,
    idx_type: u31,
    dst_type: u32,
};

const QuantizeQ8_1Key = packed struct(u64) {
    subgroup_size: u32,
    use_subgroup: u1,
    can_pin: u1,
    _pad: u30 = 0,
};

const FlashAttnKey = packed struct(u64) {
    kv_type: u8,
    hsk: u16,
    hsv: u16,
    clamp: u1,
    use_cm1: u1,
    use_f16acc: u1,
    br: u8,
    d_split: u8,
    _pad: u5 = 0,
};

const FlashAttnSelection = struct {
    shader_name: []const u8,
    use_cm1: bool,
    use_f16acc: bool,
    br: u32,
    bc: u32,
    d_split: u32,
};

fn resolveFlashAttnShader(
    dev: *const device_mod.VkDevice,
    kv_type: ops.GgmlType,
    hsk: u32,
    hsv: u32,
    n: u32,
    f32acc: bool,
    has_shader: *const fn (*const device_mod.VkDevice, []const u8) bool,
) ?FlashAttnSelection {
    if (hsk == 0 or hsv == 0 or hsk > 256 or hsv > 256) return null;
    if ((hsk % 16) != 0 or (hsv % 16) != 0) return null;

    const base_name: []const u8 = switch (kv_type) {
        .f16 => "flash_attn_f32_f16_f16",
        .f32 => "flash_attn_f32_f16_f32",
        else => return null,
    };
    const cm1_f16acc_name: []const u8 = switch (kv_type) {
        .f16 => "flash_attn_f32_f16_f16_f16acc_cm1",
        .f32 => "flash_attn_f32_f16_f32_f16acc_cm1",
        else => return null,
    };
    const cm1_name: []const u8 = switch (kv_type) {
        .f16 => "flash_attn_f32_f16_f16_cm1",
        .f32 => "flash_attn_f32_f16_f32_cm1",
        else => return null,
    };
    const scalar_f16acc_name: []const u8 = switch (kv_type) {
        .f16 => "flash_attn_f32_f16_f16_f16acc",
        .f32 => "flash_attn_f32_f16_f32_f16acc",
        else => return null,
    };

    const cm1_d_split: u32 = if ((hsk % 64) == 0 and (hsv % 64) == 0)
        16
    else if ((hsk % 32) == 0 and (hsv % 32) == 0)
        8
    else
        0;
    const can_cm1 = dev.coopmat1_fa_support and
        dev.subgroup_size == 32 and
        n > 1 and
        hsk <= 128 and
        hsv <= 128 and
        cm1_d_split != 0;
    const use_cm1 = dev.kernel.flash_attn_backends.cm1 and can_cm1;
    if (use_cm1) {
        const want_f16acc = dev.kernel.flash_attn_f16acc orelse true;
        if (want_f16acc and !f32acc and dev.coopmat_support_16x16x16_f16acc and dev.fp16 and has_shader(dev, cm1_f16acc_name)) {
            return .{ .shader_name = cm1_f16acc_name, .use_cm1 = true, .use_f16acc = true, .br = 16, .bc = 64, .d_split = cm1_d_split };
        }
        if (!(dev.kernel.flash_attn_f16acc == true and !f32acc) and has_shader(dev, cm1_name)) {
            return .{ .shader_name = cm1_name, .use_cm1 = true, .use_f16acc = false, .br = 16, .bc = 64, .d_split = cm1_d_split };
        }
    }

    const scalar_d_split: u32 = if ((hsk % 64) == 0 and (hsv % 64) == 0)
        16
    else if ((hsk % 32) == 0 and (hsv % 32) == 0)
        8
    else
        4;
    if (!dev.kernel.flash_attn_backends.scalar) return null;
    const scalar_f16acc = dev.kernel.flash_attn_f16acc orelse true;
    if (scalar_f16acc and !f32acc and dev.fp16 and has_shader(dev, scalar_f16acc_name)) {
        return .{ .shader_name = scalar_f16acc_name, .use_cm1 = false, .use_f16acc = true, .br = 1, .bc = 32, .d_split = scalar_d_split };
    }
    if (dev.kernel.flash_attn_f16acc == true and !f32acc) return null;
    if (has_shader(dev, base_name)) {
        return .{ .shader_name = base_name, .use_cm1 = false, .use_f16acc = false, .br = 1, .bc = 32, .d_split = scalar_d_split };
    }
    return null;
}

fn topkMoePipelineKey(pipeline_log2: u32, mode: ops.TopkMoeMode) u32 {
    return @bitCast(TopkMoeKey{
        .mode = @intCast(@backingInt(mode)),
        .pipeline_log2 = @intCast(pipeline_log2),
    });
}

fn topkMoeModeSuffix(mode: ops.TopkMoeMode) []const u8 {
    return switch (mode) {
        .early_softmax_norm => "early_softmax_norm",
        .early_softmax => "early_softmax",
        .late_softmax => "late_softmax",
        .count => "count",
    };
}

fn solveTriPipelineKey(n: u32, k: u32) u64 {
    return @bitCast(SolveTriKey{ .k = k, .n = n });
}

// ============================================================================
// Pipeline Name Generation
// ============================================================================

/// Generate pipeline name for binary operations
pub fn binaryOpPipelineName(
    buf: []u8,
    op: ops.GgmlOp,
    src0_type: ops.GgmlType,
    src1_type: ops.GgmlType,
    dst_type: ops.GgmlType,
) []const u8 {
    const op_name = opToName(op);
    const src0_name = typeToName(src0_type);
    const src1_name = typeToName(src1_type);
    const dst_name = typeToName(dst_type);

    // Vendor naming uses explicit src0/src1/dst suffixes (see vendor ggml-vulkan.cpp CREATE_BINARY).
    return std.fmt.bufPrint(buf, "{s}_{s}_{s}_{s}", .{ op_name, src0_name, src1_name, dst_name }) catch "";
}

/// Generate pipeline name for unary operations
pub fn unaryOpPipelineName(
    buf: []u8,
    op: ops.GgmlOp,
    src_type: ops.GgmlType,
    dst_type: ops.GgmlType,
) []const u8 {
    const op_name = opToName(op);
    const src_name = typeToName(src_type);
    const dst_name = typeToName(dst_type);

    if (src_type == dst_type) {
        return std.fmt.bufPrint(buf, "{s}_{s}", .{ op_name, src_name }) catch "";
    } else {
        return std.fmt.bufPrint(buf, "{s}_{s}_{s}", .{ op_name, src_name, dst_name }) catch "";
    }
}

fn mulMatVecPipelineName(
    buf: []u8,
    src0_type: ops.GgmlType,
    src1_type: ops.GgmlType,
    dst_type: ops.GgmlType,
) DynamicPipelineCreateError!?[]const u8 {
    // Vendor naming patterns present in vendored shader pack:
    //   mul_mat_vec_<src0>_<src1>_<dst>
    // Examples:
    //   mul_mat_vec_f16_f32_f32
    //   mul_mat_vec_q4_k_f16_f32
    //   mul_mat_vec_q4_k_q8_1_f32
    const s0 = supportedTypeName(src0_type) orelse return null;
    const s1 = supportedTypeName(src1_type) orelse return null;
    const sd = supportedTypeName(dst_type) orelse return null;
    return try dynamicName(buf, "mul_mat_vec_{s}_{s}_{s}", .{ s0, s1, sd });
}

fn mulMatVecIdPipelineName(
    buf: []u8,
    src0_type: ops.GgmlType,
    src1_type: ops.GgmlType,
    dst_type: ops.GgmlType,
) DynamicPipelineCreateError!?[]const u8 {
    const s0 = supportedTypeName(src0_type) orelse return null;
    const s1 = supportedTypeName(src1_type) orelse return null;
    const sd = supportedTypeName(dst_type) orelse return null;
    return try dynamicName(buf, "mul_mat_vec_id_{s}_{s}_{s}", .{ s0, s1, sd });
}

const supportsQ8_1MatVecSrcType = ops.supportsQ8_1MatVecSrcType;

fn setRowsPipelineName(
    buf: []u8,
    dst_type: ops.GgmlType,
    idx_type: ops.GgmlType,
    rte: bool,
) DynamicPipelineCreateError!?[]const u8 {
    // Vendor naming patterns present in vendored shader pack:
    //   set_rows_<dst>_<idx>
    // Optional: _rte suffix when float controls are enabled.
    const dt = supportedTypeName(dst_type) orelse return null;
    const it = supportedTypeName(idx_type) orelse return null;
    if (rte) {
        return try dynamicName(buf, "set_rows_{s}_{s}_rte", .{ dt, it });
    }
    return try dynamicName(buf, "set_rows_{s}_{s}", .{ dt, it });
}

fn resolveBinaryElementwiseShaderName(
    dev: *const device_mod.VkDevice,
    op: ops.GgmlOp,
    src0_type: ops.GgmlType,
    src1_type: ops.GgmlType,
    dst_type: ops.GgmlType,
    base_buf: []u8,
    rte_buf: []u8,
) ?ResolvedDynamicBinaryShader {
    const base_name = binaryOpPipelineName(base_buf, op, src0_type, src1_type, dst_type);
    if (base_name.len == 0) return null;

    const want_rte = dev.float_controls_rte_fp16 and
        (src0_type == .f16 or src1_type == .f16 or dst_type == .f16);

    if (want_rte) {
        const rte_name = std.fmt.bufPrint(rte_buf, "{s}_rte", .{base_name}) catch return null;
        if (hasConfiguredShader(dev, rte_name)) {
            return .{ .name = rte_name, .used_rte = 1 };
        }
    }

    if (hasConfiguredShader(dev, base_name)) {
        return .{ .name = base_name, .used_rte = 0 };
    }

    return null;
}

fn hasConfiguredShader(dev: *const device_mod.VkDevice, name: []const u8) bool {
    const selected_name = dev.kernel.shaderFor(name) orelse name;
    return dev.getShader(selected_name) != null;
}

fn supportsBinaryElementwiseTypes(
    op: ops.GgmlOp,
    src0_type: ops.GgmlType,
    src1_type: ops.GgmlType,
    dst_type: ops.GgmlType,
) bool {
    const standard_types = (src0_type == .f32 or src0_type == .f16) and
        (src1_type == .f32 or src1_type == .f16) and
        (dst_type == .f32 or dst_type == .f16);
    const qwen4_bf16_mul = op == .mul and
        src0_type == .f32 and src1_type == .bf16 and dst_type == .f32;
    return standard_types or qwen4_bf16_mul;
}

// ============================================================================
// Pipeline Registry
// ============================================================================

pub const MatVecWgMode = enum(u2) {
    auto = 0,
    subgroup = 1,
    large = 2,
};

pub const MatVecRowsMode = enum(u2) {
    auto = 0,
    default_rows = 1,
    four_rows = 2,
};

pub const MatVecTuningOverride = struct {
    wg_mode: MatVecWgMode = .auto,
    rows_mode: MatVecRowsMode = .auto,
};

/// Registry for all compute pipelines used by the Vulkan backend
const matmul_type_count = @import("../../../types.zig").GGML_TYPE_COUNT;

pub const PipelineRegistry = struct {
    allocator: std.mem.Allocator,
    device: ?*device_mod.VkDevice,

    // Shader registry for SPIR-V bytecode
    shaders: shader.ShaderRegistry,

    // Pipeline cache for compiled pipelines
    cache: shader.PipelineCache,

    // Fixed optional pipeline slots generated from the registry field metadata.
    pipelines: Pipelines = .{},

    // Dynamically-created pipeline caches grouped by operation family.
    dynamic_pipelines: DynamicPipelines = .{},

    // Matrix ops (L/M/S variants) grouped by source type.
    matmul_pipelines: MatmulPipelines = .{},
    matmul_pipelines_f16: MatmulPipelines = .{},
    matmul_pipelines_q8_1: MatmulPipelines = .{},
    matmul_pipelines_f16acc: MatmulPipelines = .{},
    matmul_pipelines_f16_f16acc: MatmulPipelines = .{},

    // Dedicated mul_mat_id families use four descriptors and separate shader families.
    matmul_id_pipelines: MatmulPipelines = .{},
    matmul_id_pipelines_f16: MatmulPipelines = .{},
    matmul_id_pipelines_q8_1: MatmulPipelines = .{},
    matmul_id_pipelines_bf16: MatmulPipelines = .{},
    matmul_id_pipelines_f16acc: MatmulPipelines = .{},
    matmul_id_pipelines_f16_f16acc: MatmulPipelines = .{},

    // Track per-family lazy load attempts so `_cm2` and `_f16acc` variants compile only on first use.
    matmul_f16_input_attempted: [matmul_type_count]bool = std.mem.zeroes([matmul_type_count]bool),
    matmul_f16acc_attempted: [2][matmul_type_count]bool = std.mem.zeroes([2][matmul_type_count]bool),
    matmul_id_attempted: [4][matmul_type_count]bool = std.mem.zeroes([4][matmul_type_count]bool),
    matmul_id_f16acc_attempted: [2][matmul_type_count]bool = std.mem.zeroes([2][matmul_type_count]bool),

    // Mul-mat variant selection thresholds.
    // FIXED: Match vendor ggml-vulkan.cpp:6369-6375 (non-coopmat2 path)
    // Vendor uses: small if m<=32||n<=32, medium if m<=64||n<=64, large otherwise
    mul_mat_threshold_l: u32 = 64, // medium/large boundary
    mul_mat_threshold_m: u32 = 32, // small/medium boundary

    // State
    initialized: bool = false,

    pub fn init(allocator: std.mem.Allocator, dev: ?*device_mod.VkDevice) PipelineRegistry {
        return PipelineRegistry{
            .allocator = allocator,
            .device = dev,
            .shaders = shader.ShaderRegistry.init(allocator),
            .cache = shader.PipelineCache.init(allocator),
            .dynamic_pipelines = blk: {
                var dynamic_pipelines: DynamicPipelines = .{};

                inline for (dynamic_pipeline_map_field_specs) |spec| {
                    @field(dynamic_pipelines, spec.field_name) = std.AutoHashMap(spec.key_type, *pipeline.VkPipeline).init(allocator);
                }

                break :blk dynamic_pipelines;
            },
        };
    }

    pub fn deinit(self: *PipelineRegistry) void {
        self.shaders.deinit();
        self.cache.deinit();

        // Destroy all allocated pipelines
        self.destroyPipelines();

        self.deinitDynamicPipelineMapFieldSpecs(dynamic_pipeline_map_field_specs);
    }

    pub fn clearMulMatVecDynamic(self: *PipelineRegistry) void {
        self.destroyDynamicPipelineMap(self.device, &self.dynamic_pipelines.mul_mat_vec);
        self.destroyDynamicPipelineMap(self.device, &self.dynamic_pipelines.mul_mat_vec_id);
    }

    fn getEnsuredPipeline(
        self: *PipelineRegistry,
        comptime ensure_fn: anytype,
        ensure_args: anytype,
        comptime warn_fmt: []const u8,
        warn_args: anytype,
    ) ?*pipeline.VkPipeline {
        const dev = self.device orelse return null;

        return @call(.auto, ensure_fn, .{ self, dev } ++ ensure_args) catch |err| {
            std.log.warn(warn_fmt, warn_args ++ .{err});
            return null;
        };
    }

    fn destroyPipelinePtr(self: *PipelineRegistry, dev: ?*device_mod.VkDevice, pp: *?*pipeline.VkPipeline) void {
        if (pp.*) |p| {
            p.deinit(dev, self.allocator);
            pp.* = null;
        }
    }

    fn destroyDynamicPipelineMap(
        self: *PipelineRegistry,
        dev: ?*device_mod.VkDevice,
        map: anytype,
    ) void {
        var it = map.iterator();
        while (it.next()) |entry| {
            const p = entry.value_ptr.*;
            p.deinit(dev, self.allocator);
        }
        map.clearRetainingCapacity();
    }

    fn createPipelinePtr(
        self: *PipelineRegistry,
        pipeline_name: []const u8,
        push_constant_size: u32,
        parameter_count: u32,
        wg_denoms: [3]u32,
        alignment: u32,
    ) DynamicPipelineCreateError!*pipeline.VkPipeline {
        const pipeline_name_owned = self.allocator.dupe(u8, pipeline_name) catch return error.OutOfMemory;
        errdefer self.allocator.free(pipeline_name_owned);

        const pipeline_ptr = self.allocator.create(pipeline.VkPipeline) catch return error.OutOfMemory;
        errdefer self.allocator.destroy(pipeline_ptr);

        pipeline_ptr.* = .{
            .name = pipeline_name_owned,
            .push_constant_size = push_constant_size,
            .parameter_count = parameter_count,
            .wg_denoms = wg_denoms,
            .alignment = alignment,
        };

        return pipeline_ptr;
    }

    fn createPipelineByNamePtr(
        self: *PipelineRegistry,
        dev: *device_mod.VkDevice,
        config: DynamicPipelineConfig,
        spec: shader.SpecializationConstants,
    ) DynamicPipelineCreateError!*pipeline.VkPipeline {
        const pipeline_ptr = try self.createPipelinePtr(
            config.pipeline_name,
            config.push_constant_size,
            config.parameter_count,
            config.wg_denoms,
            config.alignment,
        );
        errdefer pipeline_ptr.deinit(dev, self.allocator);

        pipeline.create_pipeline_by_name(
            dev,
            pipeline_ptr,
            config.shader_name,
            config.parameter_count,
            config.push_constant_size,
            config.wg_denoms,
            spec,
            config.alignment,
            config.disable_robustness,
            config.require_full_subgroups,
            config.required_subgroup_size,
            self.allocator,
        ) catch |err| {
            std.log.warn(
                "vk create_pipeline_by_name failed for pipeline='{s}' shader='{s}': {s}",
                .{ config.pipeline_name, config.shader_name, @errorName(err) },
            );
            return switch (err) {
                error.OutOfMemory => error.OutOfMemory,
                error.ShaderNotFound => error.ShaderNotFound,
                else => error.PipelineCreationFailed,
            };
        };

        if (!pipeline_ptr.initialized or pipeline_ptr.pipeline == .null_handle) {
            return error.PipelineCreationFailed;
        }

        return pipeline_ptr;
    }

    fn destroyPipelineFieldSpecs(
        self: *PipelineRegistry,
        dev: ?*device_mod.VkDevice,
        comptime specs: anytype,
    ) void {
        inline for (specs) |spec| {
            self.destroyPipelinePtr(dev, &@field(self.pipelines, spec.slot_field));
        }
    }

    fn destroyMatmulPipelineFieldSpecs(
        self: *PipelineRegistry,
        dev: ?*device_mod.VkDevice,
        comptime specs: anytype,
        comptime group_field: []const u8,
    ) void {
        inline for (specs) |spec| {
            const groups = &@field(self, group_field);
            const mp = &@field(groups.*, spec.slot_field);
            mp.deinit(dev, self.allocator);
        }
    }

    fn destroyDynamicPipelineMapFieldSpecs(
        self: *PipelineRegistry,
        dev: ?*device_mod.VkDevice,
        comptime specs: anytype,
    ) void {
        inline for (specs) |spec| {
            self.destroyDynamicPipelineMap(dev, &@field(self.dynamic_pipelines, spec.field_name));
        }
    }

    fn deinitDynamicPipelineMapFieldSpecs(
        self: *PipelineRegistry,
        comptime specs: anytype,
    ) void {
        inline for (specs) |spec| {
            @field(self.dynamic_pipelines, spec.field_name).deinit();
        }
    }

    fn lookupFixedPipeline(
        self: *const PipelineRegistry,
        op: ops.GgmlOp,
        comptime specs: []const FixedOpLookupSpec,
    ) ?*pipeline.VkPipeline {
        inline for (specs) |spec| {
            if (op == spec.op) {
                return @field(self.pipelines, spec.slot_field);
            }
        }

        return null;
    }

    fn lookupBinaryPipeline(
        self: *const PipelineRegistry,
        op: ops.GgmlOp,
        pipeline_type: ops.GgmlType,
    ) ?*pipeline.VkPipeline {
        inline for (binary_pipeline_lookup_specs) |spec| {
            if (op == spec.op) {
                return switch (pipeline_type) {
                    .f32 => @field(self.pipelines, spec.f32_slot_field),
                    .f16 => if (spec.f16_slot_field) |field| @field(self.pipelines, field) else null,
                    else => null,
                };
            }
        }

        return null;
    }

    fn lookupTypedPipeline(
        self: *const PipelineRegistry,
        pipeline_type: ops.GgmlType,
        comptime specs: []const TypePipelineLookupSpec,
    ) ?*pipeline.VkPipeline {
        inline for (specs) |spec| {
            if (pipeline_type == spec.pipeline_type) {
                return @field(self.pipelines, spec.slot_field);
            }
        }

        return null;
    }

    fn destroyPipelines(self: *PipelineRegistry) void {
        const dev = self.device;

        self.destroyPipelineFieldSpecs(dev, all_static_pipeline_specs);
        self.destroyPipelineFieldSpecs(dev, resolved_device_pipeline_specs);

        self.destroyPipelineFieldSpecs(dev, runtime_destroy_pipeline_specs);
        self.destroyMatmulPipelineFieldSpecs(dev, matmul_pipeline_field_specs, "matmul_pipelines");
        self.destroyMatmulPipelineFieldSpecs(dev, matmul_pipeline_field_specs, "matmul_pipelines_f16");
        self.destroyMatmulPipelineFieldSpecs(dev, matmul_pipeline_field_specs, "matmul_pipelines_q8_1");
        self.destroyMatmulPipelineFieldSpecs(dev, matmul_pipeline_field_specs, "matmul_pipelines_f16acc");
        self.destroyMatmulPipelineFieldSpecs(dev, matmul_pipeline_field_specs, "matmul_pipelines_f16_f16acc");
        self.destroyMatmulPipelineFieldSpecs(dev, matmul_pipeline_field_specs, "matmul_id_pipelines");
        self.destroyMatmulPipelineFieldSpecs(dev, matmul_pipeline_field_specs, "matmul_id_pipelines_f16");
        self.destroyMatmulPipelineFieldSpecs(dev, matmul_pipeline_field_specs, "matmul_id_pipelines_q8_1");
        self.destroyMatmulPipelineFieldSpecs(dev, matmul_pipeline_field_specs, "matmul_id_pipelines_bf16");
        self.destroyMatmulPipelineFieldSpecs(dev, matmul_pipeline_field_specs, "matmul_id_pipelines_f16acc");
        self.destroyMatmulPipelineFieldSpecs(dev, matmul_pipeline_field_specs, "matmul_id_pipelines_f16_f16acc");
        self.matmul_f16_input_attempted = std.mem.zeroes([matmul_type_count]bool);
        self.matmul_f16acc_attempted = std.mem.zeroes([2][matmul_type_count]bool);
        self.matmul_id_attempted = std.mem.zeroes([4][matmul_type_count]bool);
        self.matmul_id_f16acc_attempted = std.mem.zeroes([2][matmul_type_count]bool);
        self.destroyDynamicPipelineMapFieldSpecs(dev, dynamic_pipeline_map_field_specs);
    }

    // ========================================================================
    // Pipeline Lookup Functions
    // ========================================================================

    /// Get pipeline for binary operation
    pub fn getPipelineForBinaryOp(
        self: *PipelineRegistry,
        op: ops.GgmlOp,
        src0_type: ops.GgmlType,
        src1_type: ops.GgmlType,
        dst_type: ops.GgmlType,
    ) ?*pipeline.VkPipeline {
        const all_f32 = src0_type == .f32 and src1_type == .f32 and dst_type == .f32;
        const all_f16 = src0_type == .f16 and src1_type == .f16 and dst_type == .f16;

        if (all_f32) {
            return self.lookupBinaryPipeline(op, .f32);
        }
        if (all_f16) {
            return self.lookupBinaryPipeline(op, .f16);
        }

        return self.getEnsuredPipeline(
            ensureBinaryElementwisePipeline,
            .{ op, src0_type, src1_type, dst_type },
            "Failed to ensure mixed binary pipeline {s} for {s}/{s}->{s}: {}",
            .{ opToName(op), typeToName(src0_type), typeToName(src1_type), typeToName(dst_type) },
        );
    }

    fn ensureBinaryElementwisePipeline(
        self: *PipelineRegistry,
        dev: *device_mod.VkDevice,
        op: ops.GgmlOp,
        src0_type: ops.GgmlType,
        src1_type: ops.GgmlType,
        dst_type: ops.GgmlType,
    ) DynamicPipelineCreateError!?*pipeline.VkPipeline {
        // The vendor Vulkan scheduler declines F32/BF16->F32 binary MUL,
        // leaving this valid combination for another backend. Qwen4 stores HC
        // normalization weights as BF16, so add the directly equivalent
        // F32*BF16->F32 specialization generated from the unchanged vendor
        // `mul.comp` source. Other BF16 binary combinations remain unsupported.
        if (!supportsBinaryElementwiseTypes(op, src0_type, src1_type, dst_type)) return null;

        if ((src0_type == .f32 and src1_type == .f32 and dst_type == .f32) or
            (src0_type == .f16 and src1_type == .f16 and dst_type == .f16))
        {
            return null;
        }

        const want_rte = dev.float_controls_rte_fp16 and
            (src0_type == .f16 or src1_type == .f16 or dst_type == .f16);
        const key_base_struct = BinaryElementwiseKey{
            .used_rte = 0,
            .dst_type = @intCast(@backingInt(dst_type)),
            .src1_type = @intCast(@backingInt(src1_type)),
            .src0_type = @intCast(@backingInt(src0_type)),
            .op = @backingInt(op),
        };
        const key_base: u64 = @bitCast(key_base_struct);
        if (want_rte) {
            var key_rte = key_base_struct;
            key_rte.used_rte = 1;
            if (self.dynamic_pipelines.binary_elementwise.get(@bitCast(key_rte))) |p| return p;
        }
        if (self.dynamic_pipelines.binary_elementwise.get(key_base)) |p| return p;

        var base_buf: [96]u8 = undefined;
        var rte_buf: [112]u8 = undefined;
        const resolved = resolveBinaryElementwiseShaderName(
            dev,
            op,
            src0_type,
            src1_type,
            dst_type,
            base_buf[0..],
            rte_buf[0..],
        ) orelse return null;

        var final_key = key_base_struct;
        final_key.used_rte = @intCast(resolved.used_rte);
        const key: u64 = @bitCast(final_key);
        var spec = shader.SpecializationConstants.init(self.allocator);
        defer spec.deinit();
        try spec.append(@as(u32, 0));

        return try self.ensureCachedDynamicPipeline(
            dev,
            &self.dynamic_pipelines.binary_elementwise,
            key,
            .{
                .pipeline_name = resolved.name,
                .shader_name = resolved.name,
                .push_constant_size = @sizeOf(push_constants.OpBinaryPushConstants),
                .parameter_count = 3,
                .wg_denoms = .{ 512, 1, 1 },
                .alignment = 1,
            },
            spec,
        );
    }

    /// Get pipeline for unary operation
    pub fn getPipelineForUnaryOp(
        self: *const PipelineRegistry,
        op: ops.GgmlOp,
        src_type: ops.GgmlType,
        dst_type: ops.GgmlType,
    ) ?*pipeline.VkPipeline {
        _ = dst_type;

        if (src_type != .f32) return null;

        return self.lookupFixedPipeline(op, unary_pipeline_lookup_specs[0..]);
    }

    /// Get pipeline for normalization operation
    pub fn getPipelineForNormOp(
        self: *const PipelineRegistry,
        op: ops.GgmlOp,
        src_type: ops.GgmlType,
        dst_type: ops.GgmlType,
    ) ?*pipeline.VkPipeline {
        // Matches vendor Vulkan backend: norm-family ops are wired for f32->f32.
        if (src_type != .f32 or dst_type != .f32) return null;

        return self.lookupFixedPipeline(op, norm_pipeline_lookup_specs[0..]);
    }

    pub fn getPipelineForRmsNorm(
        self: *const PipelineRegistry,
        src_type: ops.GgmlType,
        dst_type: ops.GgmlType,
        n_cols: u64,
    ) ?*pipeline.VkPipeline {
        if (src_type != .f32 or dst_type != .f32) return null;
        if (self.device) |dev| {
            const subgroup = if (rmsNormSubgroupsSupported(dev))
                selectRmsNormPipeline(.{
                    self.pipelines.pipeline_rms_norm_f32_subgroup_128,
                    self.pipelines.pipeline_rms_norm_f32_subgroup_256,
                    self.pipelines.pipeline_rms_norm_f32_subgroup_512,
                }, n_cols)
            else
                null;
            if (subgroup) |pipeline_ptr| return pipeline_ptr;
            if (!dev.kernel.rms_backends.base) return null;
        } else {
            return selectRmsNormPipeline(.{
                self.pipelines.pipeline_rms_norm_f32_128,
                self.pipelines.pipeline_rms_norm_f32_256,
                self.pipelines.pipeline_rms_norm_f32_512,
            }, n_cols);
        }
        return selectRmsNormPipeline(.{
            self.pipelines.pipeline_rms_norm_f32_128,
            self.pipelines.pipeline_rms_norm_f32_256,
            self.pipelines.pipeline_rms_norm_f32_512,
        }, n_cols);
    }

    /// Matches vendor `ggml_vk_get_mul_mat_mat_f16acc`: allow FP16 accumulation
    /// when caller precision permits it and the active path supports f16acc.
    pub fn shouldUseMatmulF16Acc(
        dev: *const device_mod.VkDevice,
        src_type: ops.GgmlType,
        src1_type: ops.GgmlType,
        allow_f16acc: bool,
    ) bool {
        if (!allow_f16acc) return false;
        if (dev.kernel.matmul_f16acc == false) return false;
        if (src_type == .f32 or src_type == .bf16) return false;
        if (src1_type != .f32 and src1_type != .f16) return false;
        if (src_type == .f16) {
            return dev.fp16 and !(dev.coopmat_support and !dev.coopmat_acc_f16_support) and
                (dev.kernel.matmul_f16acc orelse true);
        }
        if (dev.coopmat2) return dev.kernel.matmul_f16acc orelse true;
        if (dev.coopmat_support) {
            return dev.fp16 and dev.coopmat_acc_f16_support and (dev.kernel.matmul_f16acc orelse true);
        }
        return dev.fp16 and (dev.kernel.matmul_f16acc orelse true);
    }

    fn preferredTile(dev: *const device_mod.VkDevice, mp: *const pipeline.VkMatmulPipeline, m: u32, n: u32, k: u32) ?*pipeline.VkPipeline {
        return switch (dev.kernel.matmul_tile) {
            .auto => null,
            .small => selectMatmulPipelineOrder(mp, .small, .medium, .large, m, n, k),
            .medium => selectMatmulPipelineOrder(mp, .medium, .large, .small, m, n, k),
            .large => selectMatmulPipelineOrder(mp, .large, .medium, .small, m, n, k),
        };
    }

    fn isCm1MatmulFamily(mp: *const pipeline.VkMatmulPipeline) bool {
        var saw_pipeline = false;
        for ([_]?*pipeline.VkPipeline{ mp.s, mp.m, mp.l }) |maybe_pipeline| {
            const p = maybe_pipeline orelse continue;
            saw_pipeline = true;
            if (!p.is_cm1) return false;
        }
        return saw_pipeline;
    }

    fn selectMulMatFromGroup(
        self: *const PipelineRegistry,
        mp: *const pipeline.VkMatmulPipeline,
        m: u32,
        n: u32,
        k: u32,
    ) ?*pipeline.VkPipeline {
        if (self.device) |dev| {
            if (dev.kernel.matmul_tile != .auto) return preferredTile(dev, mp, m, n, k);
            // Profile `cm1_large` overrides CM1 large-tile selection without affecting scalar/cm2.
            const cap_cm1_large = isCm1MatmulFamily(mp) and (dev.kernel.cm1_large == false or
                (dev.kernel.cm1_large == null and dev.kernel.mul_mat_large != true and cm1SubgroupSize(dev) <= 8));
            if (cap_cm1_large and m > self.mul_mat_threshold_l and n > self.mul_mat_threshold_l) {
                return selectMatmulPipelineOrder(mp, .medium, .small, .large, m, n, k);
            }
        }
        // Vendor picks the size family from M/N and only uses the aligned variant when
        // K is already padded for that family and the problem is not tiny.
        if ((mp.s != null and (m <= self.mul_mat_threshold_m or n <= self.mul_mat_threshold_m)) or
            (mp.m == null and mp.l == null))
        {
            return selectMatmulPipelineOrder(mp, .small, .medium, .large, m, n, k);
        }

        if ((mp.m != null and (m <= self.mul_mat_threshold_l or n <= self.mul_mat_threshold_l)) or
            mp.l == null)
        {
            return selectMatmulPipelineOrder(mp, .medium, .small, .large, m, n, k);
        }

        return selectMatmulPipelineOrder(mp, .large, .medium, .small, m, n, k);
    }

    fn selectMulMatIdFromGroup(
        self: *const PipelineRegistry,
        mp: *const pipeline.VkMatmulPipeline,
        src_type: ops.GgmlType,
        m: u32,
        n: u32,
        k: u32,
    ) ?*pipeline.VkPipeline {
        const dev = self.device orelse {
            if (m <= 32 or n <= 32) {
                return selectMatmulPipelineOrder(mp, .small, .medium, .large, m, n, k);
            }
            if (m <= 64 or n <= 64) {
                return selectMatmulPipelineOrder(mp, .medium, .small, .large, m, n, k);
            }
            return selectMatmulPipelineOrder(mp, .large, .medium, .small, m, n, k);
        };
        if (dev.kernel.matmul_tile != .auto) return preferredTile(dev, mp, m, n, k);
        const src_type_index: usize = @backingInt(src_type);
        if (src_type_index < dev.mul_mat_id_l.len) {
            const supports_large = dev.mul_mat_id_l[src_type_index];
            const supports_medium = dev.mul_mat_id_m[src_type_index];
            const supports_small = dev.mul_mat_id_s[src_type_index];

            const is_cm2_family = if (mp.l orelse mp.m orelse mp.s) |p| p.is_cm2 else false;
            if (is_cm2_family) {
                const crossover_large: u32 = if (mp.m) |medium| medium.wg_denoms[1] else 64;
                if ((supports_large and n > crossover_large) or (!supports_medium and !supports_small)) {
                    return selectMatmulPipelineOrder(mp, .large, .medium, .small, m, n, k);
                }

                const crossover_medium: u32 = if (mp.s) |small| small.wg_denoms[1] else 32;
                if ((supports_medium and n > crossover_medium) or !supports_small) {
                    return selectMatmulPipelineOrder(mp, .medium, .small, .large, m, n, k);
                }

                return selectMatmulPipelineOrder(mp, .small, .medium, .large, m, n, k);
            }

            if ((supports_small and (m <= 32 or n <= 32)) or (!supports_medium and !supports_large)) {
                return selectMatmulPipelineOrder(mp, .small, .medium, .large, m, n, k);
            }

            if ((supports_medium and (m <= 64 or n <= 64)) or !supports_large) {
                return selectMatmulPipelineOrder(mp, .medium, .small, .large, m, n, k);
            }

            return selectMatmulPipelineOrder(mp, .large, .medium, .small, m, n, k);
        }

        if (m <= 32 or n <= 32) {
            return selectMatmulPipelineOrder(mp, .small, .medium, .large, m, n, k);
        }
        if (m <= 64 or n <= 64) {
            return selectMatmulPipelineOrder(mp, .medium, .small, .large, m, n, k);
        }

        return selectMatmulPipelineOrder(mp, .large, .medium, .small, m, n, k);
    }

    /// Get pipeline for matrix multiplication
    pub fn getPipelineForMulMat(
        self: *PipelineRegistry,
        src_type: ops.GgmlType,
        src1_type: ops.GgmlType,
        m: u32,
        n: u32,
        k: u32,
        allow_f16acc: bool,
    ) ?*pipeline.VkPipeline {
        if (self.device) |dev| {
            if (shouldUseMatmulF16Acc(dev, src_type, src1_type, allow_f16acc)) {
                self.ensureMatmulF16AccFamily(dev, src_type, src1_type);
                const f16acc_groups: ?*const MatmulPipelines = switch (src1_type) {
                    .f16 => &self.matmul_pipelines_f16_f16acc,
                    .f32 => &self.matmul_pipelines_f16acc,
                    else => null,
                };
                if (f16acc_groups) |groups| {
                    if (getMatmulPipelineGroup(groups, src_type)) |mp| {
                        if (!mp.is_empty()) {
                            return self.selectMulMatFromGroup(mp, m, n, k);
                        }
                    }
                }
            }
        }

        const mp = switch (src1_type) {
            .f16 => blk: {
                if (self.device) |dev| {
                    self.ensureMatmulF16InputFamily(dev, src_type);
                }
                if (getMatmulPipelineGroup(&self.matmul_pipelines_f16, src_type)) |f16_mp| {
                    if (f16_mp.s != null or f16_mp.m != null or f16_mp.l != null) break :blk f16_mp;
                }
                break :blk getMatmulPipelineGroup(&self.matmul_pipelines, src_type) orelse return null;
            },
            .q8_1 => getMatmulPipelineGroup(&self.matmul_pipelines_q8_1, src_type) orelse return null,
            else => getMatmulPipelineGroup(&self.matmul_pipelines, src_type) orelse return null,
        };

        return self.selectMulMatFromGroup(mp, m, n, k);
    }

    pub fn getPipelineForMulMatId(
        self: *PipelineRegistry,
        src_type: ops.GgmlType,
        src1_type: ops.GgmlType,
        m: u32,
        n: u32,
        k: u32,
        allow_f16acc: bool,
    ) ?*pipeline.VkPipeline {
        if (self.device) |dev| {
            if (shouldUseMatmulF16Acc(dev, src_type, src1_type, allow_f16acc)) {
                self.ensureMatmulIdF16AccFamily(dev, src_type, src1_type);
                const f16acc_groups: ?*const MatmulPipelines = switch (src1_type) {
                    .f16 => &self.matmul_id_pipelines_f16_f16acc,
                    .f32 => &self.matmul_id_pipelines_f16acc,
                    else => null,
                };
                if (f16acc_groups) |groups| {
                    if (getMatmulPipelineGroup(groups, src_type)) |mp| {
                        if (!mp.is_empty()) {
                            return self.selectMulMatIdFromGroup(mp, src_type, m, n, k);
                        }
                    }
                }
            }
            self.ensureMatmulIdFamily(dev, src_type, src1_type);
        }

        const groups = switch (src1_type) {
            .f32 => &self.matmul_id_pipelines,
            .f16 => &self.matmul_id_pipelines_f16,
            .q8_1 => &self.matmul_id_pipelines_q8_1,
            .bf16 => &self.matmul_id_pipelines_bf16,
            else => return null,
        };

        const mp = getMatmulPipelineGroup(groups, src_type) orelse return null;
        return self.selectMulMatIdFromGroup(mp, src_type, m, n, k);
    }

    const MatmulSizeFamily = enum {
        small,
        medium,
        large,
    };

    fn getMatmulPipelineGroup(
        groups: *const MatmulPipelines,
        src_type: ops.GgmlType,
    ) ?*const pipeline.VkMatmulPipeline {
        return switch (src_type) {
            .f32 => &groups.f32,
            .f16 => &groups.f16,
            .bf16 => &groups.bf16,
            .q4_0 => &groups.q4_0,
            .q4_1 => &groups.q4_1,
            .q5_0 => &groups.q5_0,
            .q5_1 => &groups.q5_1,
            .q8_0 => &groups.q8_0,
            .q2_k => &groups.q2_k,
            .q3_k => &groups.q3_k,
            .q4_k => &groups.q4_k,
            .q5_k => &groups.q5_k,
            .q6_k => &groups.q6_k,
            .iq1_s => &groups.iq1_s,
            .iq1_m => &groups.iq1_m,
            .iq2_xxs => &groups.iq2_xxs,
            .iq2_xs => &groups.iq2_xs,
            .iq2_s => &groups.iq2_s,
            .iq3_xxs => &groups.iq3_xxs,
            .iq3_s => &groups.iq3_s,
            .iq4_xs => &groups.iq4_xs,
            .iq4_nl => &groups.iq4_nl,
            else => null,
        };
    }

    fn selectMatmulPipelineOrder(
        mp: *const pipeline.VkMatmulPipeline,
        first: MatmulSizeFamily,
        second: MatmulSizeFamily,
        third: MatmulSizeFamily,
        m: u32,
        n: u32,
        k: u32,
    ) ?*pipeline.VkPipeline {
        return selectMatmulPipelineFamily(mp, first, m, n, k) orelse
            selectMatmulPipelineFamily(mp, second, m, n, k) orelse
            selectMatmulPipelineFamily(mp, third, m, n, k);
    }

    fn selectMatmulPipelineFamily(
        mp: *const pipeline.VkMatmulPipeline,
        family: MatmulSizeFamily,
        m: u32,
        n: u32,
        k: u32,
    ) ?*pipeline.VkPipeline {
        return switch (family) {
            .small => blk: {
                // The small-tile shader lacks a full M/N tail guard; only use it
                // when the tile divides both dimensions, else fall through to the
                // tail-safe medium/large base.
                if (mp.s) |s| {
                    const tm = s.wg_denoms[0];
                    const tn = s.wg_denoms[1];
                    if (tm == 0 or tn == 0 or (m % tm) != 0 or (n % tn) != 0) break :blk null;
                }
                break :blk selectMatmulPipelineSlot(mp.s, mp.a_s, m, n, k);
            },
            .medium => selectMatmulPipelineSlot(mp.m, mp.a_m, m, n, k),
            .large => selectMatmulPipelineSlot(mp.l, mp.a_l, m, n, k),
        };
    }

    fn selectMatmulPipelineSlot(
        base: ?*pipeline.VkPipeline,
        aligned: ?*pipeline.VkPipeline,
        m: u32,
        n: u32,
        k: u32,
    ) ?*pipeline.VkPipeline {
        if (aligned) |aligned_pipeline| {
            const tile_m = aligned_pipeline.wg_denoms[0];
            const tile_n = aligned_pipeline.wg_denoms[1];
            if (m > 8 and n > 8 and
                aligned_pipeline.alignment > 0 and (k % aligned_pipeline.alignment) == 0 and
                tile_m > 0 and tile_n > 0 and (m % tile_m) == 0 and (n % tile_n) == 0)
            {
                return aligned_pipeline;
            }
        }

        return base;
    }

    const VendorF32MatmulKind = enum {
        cm2,
        cm1,
        scalar,
    };

    const VendorMatmulShaderNames = struct {
        kind: VendorF32MatmulKind,
        base: []const u8,
        aligned: []const u8,
    };

    const ResolvedVendorMatmulShader = struct {
        kind: VendorF32MatmulKind,
        name: []const u8,
    };

    fn deviceHasShader(dev: *const device_mod.VkDevice, name: []const u8) bool {
        return hasConfiguredShader(dev, name);
    }

    const Coopmat2TileKind = enum {
        dense,
        quant,
        quant_id,
    };

    fn coopmat2WgDenoms(variant: shader.PipelineVariant, kind: Coopmat2TileKind) [3]u32 {
        return switch (kind) {
            .quant_id => switch (variant) {
                .large => .{ 128, 128, 1 },
                .medium, .small => .{ 128, 64, 1 },
            },
            .quant => switch (variant) {
                .large => .{ 128, 256, 1 },
                .medium => .{ 128, 128, 1 },
                .small => .{ 32, 64, 1 },
            },
            .dense => switch (variant) {
                .large => .{ 128, 256, 1 },
                .medium => .{ 128, 128, 1 },
                .small => .{ 64, 64, 1 },
            },
        };
    }

    fn coopmat2Alignment(variant: shader.PipelineVariant) u32 {
        return switch (variant) {
            .large => 128,
            .medium => 64,
            .small => 32,
        };
    }

    fn buildCoopmat2MatmulSpec(
        allocator: std.mem.Allocator,
        variant: shader.PipelineVariant,
        kind: Coopmat2TileKind,
        maybe_subgroup_size: ?u32,
    ) !shader.SpecializationConstants {
        var sc = shader.SpecializationConstants.init(allocator);
        errdefer sc.deinit();

        switch (kind) {
            .quant_id => switch (variant) {
                .large => try sc.appendSlice(&[_]u32{ 256, 128, 128, 32, 1 }),
                .medium, .small => try sc.appendSlice(&[_]u32{ 256, 128, 64, 32, 0 }),
            },
            .quant => switch (variant) {
                .large => try sc.appendSlice(&[_]u32{ 256, 128, 256, 64, 1 }),
                .medium => try sc.appendSlice(&[_]u32{ 256, 128, 128, 64, 1 }),
                .small => try sc.appendSlice(&[_]u32{ 256, 32, 64, 128, 0 }),
            },
            .dense => switch (variant) {
                .large => try sc.appendSlice(&[_]u32{ 256, 128, 256, 64, 1 }),
                .medium => try sc.appendSlice(&[_]u32{ 256, 128, 128, 64, 0 }),
                .small => try sc.appendSlice(&[_]u32{ 128, 64, 64, 64, 0 }),
            },
        }

        if (maybe_subgroup_size) |sg| {
            try sc.append(sg);
        }
        return sc;
    }

    fn resolveVendorMatmulShaderNameFull(
        dev: *const device_mod.VkDevice,
        base_name: []const u8,
        cm2_buf: []u8,
        cm1_buf: []u8,
        fp32_buf: []u8,
        allow_cm2: bool,
        allow_cm1: bool,
        has_shader: *const fn (*const device_mod.VkDevice, []const u8) bool,
    ) ?ResolvedVendorMatmulShader {
        // Vendor only registers cooperative-matrix BF16 pipelines when the
        // device reports a compatible BF16 cooperative-matrix configuration.
        const is_id_subgroup_bf16 = std.mem.startsWith(u8, base_name, "matmul_id_subgroup_bf16");
        const is_bf16_family = std.mem.startsWith(u8, base_name, "matmul_bf16") or
            std.mem.startsWith(u8, base_name, "matmul_id_bf16") or
            is_id_subgroup_bf16;
        const is_id_subgroup = std.mem.startsWith(u8, base_name, "matmul_id_subgroup_");

        const skip_cm2 = !allow_cm2 or !dev.kernel.matmul_backends.cm2 or
            !dev.coopmat2 or
            (is_bf16_family and !dev.coopmat2_bf16_support) or
            (is_id_subgroup and !dev.subgroup_ballot);
        if (!skip_cm2) {
            if (std.fmt.bufPrint(cm2_buf, "{s}_cm2", .{base_name})) |cm2_name| {
                if (has_shader(dev, cm2_name)) {
                    return .{ .kind = .cm2, .name = cm2_name };
                }
            } else |_| {}
        }
        const cm1_name = std.fmt.bufPrint(cm1_buf, "{s}_cm1", .{base_name}) catch return null;
        // cm1 specialization width is the device default or an explicit valid override.
        const skip_cm1 = !allow_cm1 or !dev.kernel.matmul_backends.cm1 or
            (is_bf16_family and !dev.coopmat_bf16_support) or
            (is_id_subgroup_bf16 and !dev.subgroup_ballot);
        if (!skip_cm1 and dev.coopmat_support and has_shader(dev, cm1_name)) {
            return .{ .kind = .cm1, .name = cm1_name };
        }
        if (dev.kernel.matmul_backends.scalar and dev.fp16 and has_shader(dev, base_name)) {
            return .{ .kind = .scalar, .name = base_name };
        }

        const fp32_name = std.fmt.bufPrint(fp32_buf, "{s}_fp32", .{base_name}) catch return null;
        if (dev.kernel.matmul_backends.scalar and has_shader(dev, fp32_name)) {
            return .{ .kind = .scalar, .name = fp32_name };
        }

        if (dev.kernel.matmul_backends.scalar and has_shader(dev, base_name)) {
            return .{ .kind = .scalar, .name = base_name };
        }

        return null;
    }

    fn resolveVendorMatmulShaderNameWithLookup(
        dev: *const device_mod.VkDevice,
        base_name: []const u8,
        cm1_buf: []u8,
        fp32_buf: []u8,
        allow_cm1: bool,
        has_shader: *const fn (*const device_mod.VkDevice, []const u8) bool,
    ) ?ResolvedVendorMatmulShader {
        var cm2_buf: [160]u8 = undefined;
        return resolveVendorMatmulShaderNameFull(dev, base_name, &cm2_buf, cm1_buf, fp32_buf, false, allow_cm1, has_shader);
    }

    fn resolveVendorMatmulShaderName(
        dev: *const device_mod.VkDevice,
        base_name: []const u8,
        cm1_buf: []u8,
        fp32_buf: []u8,
    ) ?ResolvedVendorMatmulShader {
        return resolveVendorMatmulShaderNameWithLookup(dev, base_name, cm1_buf, fp32_buf, true, deviceHasShader);
    }

    fn resolveVendorMatmulShaderPairWithLookup(
        dev: *const device_mod.VkDevice,
        base_name: []const u8,
        aligned_name: []const u8,
        base_cm2_buf: []u8,
        base_cm1_buf: []u8,
        base_fp32_buf: []u8,
        aligned_cm2_buf: []u8,
        aligned_cm1_buf: []u8,
        aligned_fp32_buf: []u8,
        has_shader: *const fn (*const device_mod.VkDevice, []const u8) bool,
    ) ?VendorMatmulShaderNames {
        const base = resolveVendorMatmulShaderNameFull(dev, base_name, base_cm2_buf, base_cm1_buf, base_fp32_buf, true, true, has_shader) orelse return null;
        const aligned = resolveVendorMatmulShaderNameFull(dev, aligned_name, aligned_cm2_buf, aligned_cm1_buf, aligned_fp32_buf, true, true, has_shader) orelse return null;
        if (base.kind == aligned.kind) {
            return .{ .kind = base.kind, .base = base.name, .aligned = aligned.name };
        }

        if (base.kind == .cm2 or aligned.kind == .cm2) {
            if (resolveVendorMatmulShaderNameFull(dev, base_name, base_cm2_buf, base_cm1_buf, base_fp32_buf, false, true, has_shader)) |cm1_base| {
                if (resolveVendorMatmulShaderNameFull(dev, aligned_name, aligned_cm2_buf, aligned_cm1_buf, aligned_fp32_buf, false, true, has_shader)) |cm1_aligned| {
                    if (cm1_base.kind == cm1_aligned.kind) {
                        return .{ .kind = cm1_base.kind, .base = cm1_base.name, .aligned = cm1_aligned.name };
                    }
                }
            }
        }

        // Prevent passing coopmat specialization dims into a scalar shader when only one variant has `_cm1`/`_cm2`.
        const scalar_base = resolveVendorMatmulShaderNameFull(dev, base_name, base_cm2_buf, base_cm1_buf, base_fp32_buf, false, false, has_shader) orelse return null;
        const scalar_aligned = resolveVendorMatmulShaderNameFull(dev, aligned_name, aligned_cm2_buf, aligned_cm1_buf, aligned_fp32_buf, false, false, has_shader) orelse return null;
        return .{ .kind = .scalar, .base = scalar_base.name, .aligned = scalar_aligned.name };
    }

    fn resolveVendorMatmulShaderPair(
        dev: *const device_mod.VkDevice,
        base_name: []const u8,
        aligned_name: []const u8,
        base_cm2_buf: []u8,
        base_cm1_buf: []u8,
        base_fp32_buf: []u8,
        aligned_cm2_buf: []u8,
        aligned_cm1_buf: []u8,
        aligned_fp32_buf: []u8,
    ) ?VendorMatmulShaderNames {
        return resolveVendorMatmulShaderPairWithLookup(
            dev,
            base_name,
            aligned_name,
            base_cm2_buf,
            base_cm1_buf,
            base_fp32_buf,
            aligned_cm2_buf,
            aligned_cm1_buf,
            aligned_fp32_buf,
            deviceHasShader,
        );
    }

    fn resolveVendorF32MatmulShaderNames(
        dev: *const device_mod.VkDevice,
        base_cm2_buf: []u8,
        base_cm1_buf: []u8,
        base_fp32_buf: []u8,
        aligned_cm2_buf: []u8,
        aligned_cm1_buf: []u8,
        aligned_fp32_buf: []u8,
    ) ?VendorMatmulShaderNames {
        return resolveVendorMatmulShaderPair(dev, "matmul_f32_f32", "matmul_f32_f32_aligned", base_cm2_buf, base_cm1_buf, base_fp32_buf, aligned_cm2_buf, aligned_cm1_buf, aligned_fp32_buf);
    }

    fn resolveVendorBf16MatmulShaderNames(
        dev: *const device_mod.VkDevice,
        base_cm2_buf: []u8,
        base_cm1_buf: []u8,
        base_fp32_buf: []u8,
        aligned_cm2_buf: []u8,
        aligned_cm1_buf: []u8,
        aligned_fp32_buf: []u8,
    ) ?VendorMatmulShaderNames {
        return resolveVendorMatmulShaderPair(dev, "matmul_bf16", "matmul_bf16_aligned", base_cm2_buf, base_cm1_buf, base_fp32_buf, aligned_cm2_buf, aligned_cm1_buf, aligned_fp32_buf);
    }

    fn matmulVariantEnabled(dev: *const device_mod.VkDevice, src_type: ops.GgmlType, variant: shader.PipelineVariant) bool {
        const type_index: usize = @backingInt(src_type);
        return switch (variant) {
            .large => dev.mul_mat_l[type_index],
            .medium => dev.mul_mat_m[type_index],
            .small => dev.mul_mat_s[type_index],
        };
    }

    fn buildVendorF32MatmulSpec(
        allocator: std.mem.Allocator,
        dev: *const device_mod.VkDevice,
        family: VendorMatmulShaderNames,
        variant: shader.PipelineVariant,
    ) !shader.SpecializationConstants {
        // Only cooperative-matrix (_cm1) shaders use coopmat tile dims.
        // Passing coopmat dims into a scalar shader makes
        // WNITER = (WM*WN)/(WARP*TM*TN*WMITER) round to 0, producing
        // zero-length arrays and invalid pipelines.
        const use_coop_dims = family.kind == .cm1;
        const subgroup_size = if (use_coop_dims) cm1SubgroupSize(dev) else dev.subgroup_size;
        return buildStandardMatmulSpecWithSubgroupSize(allocator, dev, variant, subgroup_size, use_coop_dims);
    }

    fn buildStandardMatmulSpecWithSubgroupSize(
        allocator: std.mem.Allocator,
        dev: *const device_mod.VkDevice,
        variant: shader.PipelineVariant,
        subgroup_size: u32,
        use_coop_dims: bool,
    ) !shader.SpecializationConstants {
        const coop_tm = if (use_coop_dims and dev.coopmat_m != 0) dev.coopmat_m else 4;
        const coop_tn = if (use_coop_dims and dev.coopmat_n != 0) dev.coopmat_n else 4;
        const coop_tk = if (use_coop_dims and dev.coopmat_k != 0) dev.coopmat_k else 1;

        if (variant == .small and use_coop_dims and subgroup_size == 16 and coop_tm <= 16 and coop_tn <= 16) {
            // 4x SIMD16 subgroups per 32x32 tile (16x16 per subgroup) halves
            // per-subgroup register pressure and matches vendor Xe2 s_warptile.
            var sc = shader.SpecializationConstants.init(allocator);
            errdefer sc.deinit();
            try sc.appendSlice(&[_]u32{ 64, 32, 32, 16, 16, 16, 2, coop_tm, coop_tn, coop_tk, 16 });
            return sc;
        }

        return switch (variant) {
            .large => shader.SpecializationConstants.warptileLargeStandard(allocator, subgroup_size, coop_tm, coop_tn, coop_tk),
            .medium => shader.SpecializationConstants.warptileMediumStandard(allocator, subgroup_size, coop_tm, if (use_coop_dims) coop_tn else 2, coop_tk),
            .small => shader.SpecializationConstants.warptileSmallStandard(allocator, subgroup_size, if (use_coop_dims) coop_tm else 2, if (use_coop_dims) coop_tn else 2, coop_tk),
        };
    }

    fn applyQuantizedMatmulBk(spec: *shader.SpecializationConstants, is_cm2: bool, is_quant: bool) void {
        // Vendor parity (`warptile_mmq`): quantized mul_mm/mul_mm_cm1 shaders require BK = 32
        // so dequantized pairs (e.g. q4_0 k_pair + 8) stay within the BK tile window.
        if (!is_cm2 and is_quant and spec.values.items.len > 3) {
            spec.values.items[3] = 32;
        }
    }

    fn createVendorMatmulPipelineSlot(
        self: *PipelineRegistry,
        dev: *device_mod.VkDevice,
        slot: *?*pipeline.VkPipeline,
        src_type: ops.GgmlType,
        family_kind: VendorF32MatmulKind,
        pipeline_name: []const u8,
        shader_name: []const u8,
        variant: shader.PipelineVariant,
        wg_denoms: [3]u32,
        alignment: u32,
        is_aligned_variant: bool,
    ) bool {
        if (slot.* != null or !deviceHasShader(dev, shader_name) or !matmulVariantEnabled(dev, src_type, variant)) return false;

        const cm2_tile_kind: Coopmat2TileKind = if (src_type.isQuantized()) .quant else .dense;
        const eff_wg_denoms = if (family_kind == .cm2) coopmat2WgDenoms(variant, cm2_tile_kind) else wg_denoms;
        const eff_alignment = if (family_kind == .cm2) coopmat2Alignment(variant) else alignment;

        const pipeline_ptr = self.createPipelinePtr(
            pipeline_name,
            @sizeOf(push_constants.MatMatPushConstants),
            3,
            eff_wg_denoms,
            eff_alignment,
        ) catch |err| {
            std.log.warn("Failed to allocate {s} pipeline struct: {s}", .{ pipeline_name, @errorName(err) });
            return false;
        };
        var transferred = false;
        defer if (!transferred) pipeline_ptr.deinit(dev, self.allocator);

        var spec = (if (family_kind == .cm2)
            buildCoopmat2MatmulSpec(self.allocator, variant, cm2_tile_kind, null)
        else
            buildVendorF32MatmulSpec(
                self.allocator,
                dev,
                .{ .kind = family_kind, .base = shader_name, .aligned = shader_name },
                variant,
            )) catch |err| {
            std.log.warn("Failed to build specialization constants for {s} ({s}): {s}", .{ pipeline_name, shader_name, @errorName(err) });
            return false;
        };
        defer spec.deinit();
        applyQuantizedMatmulBk(&spec, family_kind == .cm2, src_type.isQuantized());

        const require_full_subgroups = family_kind == .cm1;
        const disable_robustness = family_kind == .cm2;
        const selected_subgroup_size = if (family_kind == .cm1) cm1SubgroupSize(dev) else 0;
        const required_subgroup_size = if (dev.canRequireSubgroupSize(selected_subgroup_size)) selected_subgroup_size else 0;

        pipeline.create_pipeline_by_name(
            dev,
            pipeline_ptr,
            shader_name,
            3,
            @sizeOf(push_constants.MatMatPushConstants),
            eff_wg_denoms,
            spec,
            eff_alignment,
            disable_robustness,
            require_full_subgroups,
            required_subgroup_size,
            self.allocator,
        ) catch |err| {
            std.log.warn(
                "Failed to create {s} pipeline from {s} ({s} variant): {}",
                .{ pipeline_name, shader_name, if (is_aligned_variant) "aligned" else "base", err },
            );
            return false;
        };

        if (!pipeline_ptr.initialized or pipeline_ptr.pipeline == .null_handle) {
            return false;
        }

        pipeline_ptr.is_cm1 = family_kind == .cm1;
        pipeline_ptr.is_cm2 = family_kind == .cm2;
        slot.* = pipeline_ptr;
        transferred = true;
        return true;
    }

    fn ensureRuntimeSlotPipeline(
        self: *PipelineRegistry,
        dev: *device_mod.VkDevice,
        slot: *?*pipeline.VkPipeline,
        config: DynamicPipelineConfig,
        spec: shader.SpecializationConstants,
    ) DynamicPipelineCreateError!*pipeline.VkPipeline {
        if (slot.*) |existing| {
            return existing;
        }
        if (!deviceHasShader(dev, config.shader_name)) {
            return error.ShaderNotFound;
        }

        const pipeline_ptr = try self.createPipelineByNamePtr(dev, config, spec);

        slot.* = pipeline_ptr;
        return pipeline_ptr;
    }

    fn ensureCachedDynamicPipeline(
        self: *PipelineRegistry,
        dev: *device_mod.VkDevice,
        map: anytype,
        key: anytype,
        config: DynamicPipelineConfig,
        spec: shader.SpecializationConstants,
    ) DynamicPipelineCreateError!*pipeline.VkPipeline {
        if (map.get(key)) |existing| {
            return existing;
        }
        if (!deviceHasShader(dev, config.shader_name)) {
            return error.ShaderNotFound;
        }

        const pipeline_ptr = try self.createPipelineByNamePtr(dev, config, spec);
        var transferred = false;
        defer if (!transferred) pipeline_ptr.deinit(dev, self.allocator);
        map.put(key, pipeline_ptr) catch return error.OutOfMemory;
        transferred = true;
        return pipeline_ptr;
    }

    fn createMatmulPipelineSlotByName(
        self: *PipelineRegistry,
        dev: *device_mod.VkDevice,
        slot: *?*pipeline.VkPipeline,
        pipeline_name: []const u8,
        shader_name: []const u8,
        variant: shader.PipelineVariant,
    ) bool {
        return self.createMatmulPipelineSlotByNameEx(
            dev,
            slot,
            pipeline_name,
            shader_name,
            variant,
            @sizeOf(push_constants.MatMatPushConstants),
            3,
            dev.subgroup_size,
            false,
            0,
            false,
            false,
        );
    }

    fn createMatmulPipelineSlotByNameEx(
        self: *PipelineRegistry,
        dev: *device_mod.VkDevice,
        slot: *?*pipeline.VkPipeline,
        pipeline_name: []const u8,
        shader_name: []const u8,
        variant: shader.PipelineVariant,
        push_constant_size: u32,
        parameter_count: u32,
        spec_subgroup_size: u32,
        require_full_subgroups: bool,
        required_subgroup_size: u32,
        is_mul_mat_id: bool,
        is_quant: bool,
    ) bool {
        if (slot.* != null) return false;

        const is_cm2 = std.mem.endsWith(u8, shader_name, "_cm2");
        const cm2_tile_kind: Coopmat2TileKind = if (is_quant)
            (if (is_mul_mat_id) .quant_id else .quant)
        else
            .dense;
        const use_coop_dims = std.mem.endsWith(u8, shader_name, "_cm1");
        const cm1_sg: ?u32 = if (use_coop_dims and required_subgroup_size == 0)
            cm1SubgroupSize(dev)
        else
            null;
        const effective_spec_subgroup_size: u32 = cm1_sg orelse spec_subgroup_size;
        var spec = (if (is_cm2)
            buildCoopmat2MatmulSpec(self.allocator, variant, cm2_tile_kind, if (is_mul_mat_id) spec_subgroup_size else null)
        else
            buildStandardMatmulSpecWithSubgroupSize(self.allocator, dev, variant, effective_spec_subgroup_size, use_coop_dims)) catch |err| {
            std.log.warn("Failed to build matmul specialization for {s} ({s}): {s}", .{ pipeline_name, shader_name, @errorName(err) });
            return false;
        };
        defer spec.deinit();
        applyQuantizedMatmulBk(&spec, is_cm2, is_quant);

        const eff_wg_denoms = if (is_cm2) coopmat2WgDenoms(variant, cm2_tile_kind) else matmulVariantWgDenoms(variant);
        const eff_alignment = if (is_cm2) coopmat2Alignment(variant) else matmulVariantAlignment(variant);

        const effective_required_subgroup_size: u32 = if (required_subgroup_size != 0)
            required_subgroup_size
        else if (cm1_sg) |sg|
            (if (dev.canRequireSubgroupSize(sg)) sg else 0)
        else
            0;

        const created = self.ensureRuntimeSlotPipeline(
            dev,
            slot,
            .{
                .pipeline_name = pipeline_name,
                .shader_name = shader_name,
                .push_constant_size = push_constant_size,
                .parameter_count = parameter_count,
                .wg_denoms = eff_wg_denoms,
                .alignment = eff_alignment,
                .disable_robustness = is_cm2,
                .require_full_subgroups = if (is_cm2) false else (require_full_subgroups or use_coop_dims),
                .required_subgroup_size = if (is_cm2) 0 else effective_required_subgroup_size,
            },
            spec,
        ) catch |err| {
            if (err != error.ShaderNotFound) {
                std.log.warn("Failed to create {s} pipeline from {s}: {}", .{ pipeline_name, shader_name, err });
            }
            return false;
        };
        created.is_cm2 = is_cm2;
        created.is_cm1 = use_coop_dims;

        return true;
    }

    fn loadMatmulF16Pipelines(self: *PipelineRegistry, dev: *device_mod.VkDevice) usize {
        var loaded_count: usize = 0;

        var cm2_buf: [128]u8 = undefined;
        var cm1_buf: [128]u8 = undefined;
        var fp32_buf: [128]u8 = undefined;
        const resolved = resolveVendorMatmulShaderNameFull(dev, "matmul_f16", &cm2_buf, &cm1_buf, &fp32_buf, true, true, deviceHasShader) orelse return 0;
        const shader_name = resolved.name;

        inline for (matmul_f16_load_specs) |spec| {
            if (self.createMatmulPipelineSlotByName(
                dev,
                &@field(self.matmul_pipelines.f16, spec.slot_field),
                spec.pipeline_name,
                shader_name,
                spec.variant,
            )) {
                loaded_count += 1;
            }
        }

        return loaded_count;
    }

    fn loadMatmulBf16Pipelines(
        self: *PipelineRegistry,
        dev: *device_mod.VkDevice,
        family: VendorMatmulShaderNames,
    ) usize {
        var loaded_count: usize = 0;

        inline for (matmul_bf16_load_specs) |spec| {
            if (self.createVendorMatmulPipelineSlot(
                dev,
                &@field(self.matmul_pipelines.bf16, spec.slot_field),
                .bf16,
                family.kind,
                spec.pipeline_name,
                if (spec.aligned) family.aligned else family.base,
                spec.variant,
                matmulVariantWgDenoms(spec.variant),
                matmulVariantAlignment(spec.variant),
                spec.aligned,
            )) {
                loaded_count += 1;
            }
        }

        return loaded_count;
    }

    fn ensureMatmulIdFamily(
        self: *PipelineRegistry,
        dev: *device_mod.VkDevice,
        src_type: ops.GgmlType,
        src1_type: ops.GgmlType,
    ) void {
        const bucket: usize = switch (src1_type) {
            .f32 => 0,
            .f16 => 1,
            .q8_1 => 2,
            .bf16 => 3,
            else => return,
        };
        const type_idx: usize = @backingInt(src_type);
        if (type_idx >= self.matmul_id_attempted[bucket].len or self.matmul_id_attempted[bucket][type_idx]) return;
        self.matmul_id_attempted[bucket][type_idx] = true;

        _ = switch (src1_type) {
            .f32 => self.loadTypedMatmulIdFamily(dev, src_type, matmul_id_f32_input_load_specs[0..], "matmul_id_pipelines", false),
            .f16 => self.loadTypedMatmulIdFamily(dev, src_type, matmul_id_f16_input_load_specs[0..], "matmul_id_pipelines_f16", false),
            .q8_1 => self.loadTypedMatmulIdFamily(dev, src_type, matmul_id_q8_1_input_load_specs[0..], "matmul_id_pipelines_q8_1", false),
            .bf16 => self.loadTypedMatmulIdFamily(dev, src_type, matmul_id_bf16_input_load_specs[0..], "matmul_id_pipelines_bf16", false),
            else => 0,
        };
    }

    fn ensureMatmulIdF16AccFamily(
        self: *PipelineRegistry,
        dev: *device_mod.VkDevice,
        src_type: ops.GgmlType,
        src1_type: ops.GgmlType,
    ) void {
        const bucket: usize = switch (src1_type) {
            .f32 => 0,
            .f16 => 1,
            else => return,
        };
        const type_idx: usize = @backingInt(src_type);
        if (type_idx >= self.matmul_id_f16acc_attempted[bucket].len or self.matmul_id_f16acc_attempted[bucket][type_idx]) return;
        self.matmul_id_f16acc_attempted[bucket][type_idx] = true;

        _ = switch (src1_type) {
            .f32 => self.loadTypedMatmulIdFamily(dev, src_type, matmul_id_f32_input_load_specs[0..], "matmul_id_pipelines_f16acc", true),
            .f16 => self.loadTypedMatmulIdFamily(dev, src_type, matmul_id_f16_input_load_specs[0..], "matmul_id_pipelines_f16_f16acc", true),
            else => 0,
        };
    }

    fn loadTypedMatmulIdFamily(
        self: *PipelineRegistry,
        dev: *device_mod.VkDevice,
        src_type: ops.GgmlType,
        comptime specs: []const TypedMatmulLoadSpec,
        comptime group_field: []const u8,
        f16acc: bool,
    ) usize {
        var loaded_count: usize = 0;

        inline for (specs) |spec| {
            const family_type: ops.GgmlType = @field(ops.GgmlType, spec.family_field);
            if (family_type == src_type) {
                const base_shader_name = if (f16acc) spec.shader_name ++ "_f16acc" else spec.shader_name;
                const pipeline_name = if (f16acc) spec.pipeline_name ++ "_f16acc" else spec.pipeline_name;

                var cm2_name_buf: [160]u8 = undefined;
                var cm1_name_buf: [160]u8 = undefined;
                var fp32_name_buf: [160]u8 = undefined;
                var subgroup_base_buf: [160]u8 = undefined;
                const use_subgroup = shouldUseSubgroupMatmulIdShader(dev, base_shader_name);
                const resolved_opt = blk: {
                    if (use_subgroup) {
                        if (resolveSubgroupMatmulIdShaderName(base_shader_name, &subgroup_base_buf)) |subgroup_base| {
                            if (resolveVendorMatmulShaderNameFull(dev, subgroup_base, &cm2_name_buf, &cm1_name_buf, &fp32_name_buf, true, true, deviceHasShader)) |resolved_subgroup| {
                                break :blk resolved_subgroup;
                            }
                        }
                    }
                    break :blk resolveVendorMatmulShaderNameFull(dev, base_shader_name, &cm2_name_buf, &cm1_name_buf, &fp32_name_buf, false, false, deviceHasShader);
                };
                if (resolved_opt) |resolved| {
                    var subgroup_name_buf: [160]u8 = undefined;
                    const shader_name, const spec_subgroup_size, const require_full_subgroups, const required_subgroup_size = blk: {
                        if (resolved.kind == .cm2) {
                            break :blk .{ resolved.name, dev.subgroup_size, false, 0 };
                        }
                        if (use_subgroup) {
                            if (resolveSubgroupMatmulIdShaderName(resolved.name, &subgroup_name_buf)) |subgroup_shader_name| {
                                if (!deviceHasShader(dev, subgroup_shader_name)) {
                                    break :blk .{ resolved.name, dev.subgroup_size, false, 0 };
                                }
                                const subgroup_size = matmulIdSubgroupSize16(dev);
                                const required_subgroup_size = if (dev.canRequireSubgroupSize(subgroup_size)) subgroup_size else 0;
                                break :blk .{ subgroup_shader_name, subgroup_size, dev.subgroup_require_full_support, required_subgroup_size };
                            }
                        }
                        break :blk .{ resolved.name, dev.subgroup_size, false, 0 };
                    };

                    const groups = &@field(self, group_field);
                    const group = &@field(groups.*, spec.family_field);
                    if (self.createMatmulPipelineSlotByNameEx(
                        dev,
                        &@field(group.*, spec.slot_field),
                        pipeline_name,
                        shader_name,
                        spec.variant,
                        spec.push_constant_size,
                        spec.parameter_count,
                        spec_subgroup_size,
                        require_full_subgroups,
                        required_subgroup_size,
                        true,
                        family_type.isQuantized(),
                    )) {
                        loaded_count += 1;
                    }
                }
            }
        }

        return loaded_count;
    }

    fn shouldUseSubgroupMatmulIdShader(dev: *const device_mod.VkDevice, shader_name: []const u8) bool {
        if (!std.mem.startsWith(u8, shader_name, "matmul_id_")) {
            return false;
        }

        if (!dev.kernel.matvec_backends.subgroup and !dev.kernel.matvec_backends.no_shmem) return false;
        const subgroup_size_16 = dev.subgroup_size >= 16 or dev.canRequireSubgroupSize(16);

        return dev.subgroup_ballot and dev.subgroup_require_full_support and subgroup_size_16;
    }

    fn resolveSubgroupMatmulIdShaderName(base_shader_name: []const u8, buf: []u8) ?[]const u8 {
        if (std.mem.startsWith(u8, base_shader_name, "matmul_id_subgroup_")) return base_shader_name;
        if (!std.mem.startsWith(u8, base_shader_name, "matmul_id_")) return null;

        return std.fmt.bufPrint(buf, "matmul_id_subgroup_{s}", .{base_shader_name["matmul_id_".len..]}) catch null;
    }

    fn matmulIdSubgroupSize16(dev: *const device_mod.VkDevice) u32 {
        const fallback = if (dev.canRequireSubgroupSize(16)) @as(u32, 16) else dev.subgroup_size;
        return preferredWidth(dev, dev.kernel.matmul_id_simd, 16, fallback);
    }

    fn loadMatmulF32Pipelines(
        self: *PipelineRegistry,
        dev: *device_mod.VkDevice,
        family: VendorMatmulShaderNames,
    ) usize {
        var loaded_count: usize = 0;

        inline for (matmul_f32_load_specs) |spec| {
            if (self.createVendorMatmulPipelineSlot(
                dev,
                &@field(self.matmul_pipelines.f32, spec.slot_field),
                .f32,
                family.kind,
                spec.pipeline_name,
                if (spec.aligned) family.aligned else family.base,
                spec.variant,
                matmulVariantWgDenoms(spec.variant),
                matmulVariantAlignment(spec.variant),
                spec.aligned,
            )) {
                loaded_count += 1;
            }
        }

        return loaded_count;
    }

    fn ensureMatmulF16InputFamily(
        self: *PipelineRegistry,
        dev: *device_mod.VkDevice,
        src_type: ops.GgmlType,
    ) void {
        if ((!dev.coopmat2 and !dev.coopmat_support) or !dev.fp16) return;
        const type_idx: usize = @backingInt(src_type);
        if (type_idx >= self.matmul_f16_input_attempted.len or self.matmul_f16_input_attempted[type_idx]) return;
        self.matmul_f16_input_attempted[type_idx] = true;
        _ = self.loadTypedMatmulF16InputFamily(dev, src_type);
    }

    fn ensureMatmulF16AccFamily(
        self: *PipelineRegistry,
        dev: *device_mod.VkDevice,
        src_type: ops.GgmlType,
        src1_type: ops.GgmlType,
    ) void {
        const bucket: usize = switch (src1_type) {
            .f32 => 0,
            .f16 => 1,
            else => return,
        };
        const type_idx: usize = @backingInt(src_type);
        if (type_idx >= self.matmul_f16acc_attempted[bucket].len or self.matmul_f16acc_attempted[bucket][type_idx]) return;
        self.matmul_f16acc_attempted[bucket][type_idx] = true;

        switch (src1_type) {
            .f32 => {
                _ = self.loadTypedMatmulF16AccFamily(dev, src_type, matmul_f32_input_load_specs[0..], "matmul_pipelines_f16acc", false, true);
            },
            .f16 => {
                if (src_type == .f16) {
                    var cm2_buf: [128]u8 = undefined;
                    var cm1_buf: [128]u8 = undefined;
                    var fp32_buf: [128]u8 = undefined;
                    const resolved = resolveVendorMatmulShaderNameFull(dev, "matmul_f16_f16acc", &cm2_buf, &cm1_buf, &fp32_buf, true, true, deviceHasShader) orelse return;
                    inline for (matmul_f16_load_specs) |spec| {
                        _ = self.createMatmulPipelineSlotByName(
                            dev,
                            &@field(self.matmul_pipelines_f16_f16acc.f16, spec.slot_field),
                            spec.pipeline_name ++ "_f16acc",
                            resolved.name,
                            spec.variant,
                        );
                    }
                } else if (dev.coopmat2 and dev.fp16) {
                    _ = self.loadTypedMatmulF16AccFamily(dev, src_type, matmul_f16_input_load_specs[0..], "matmul_pipelines_f16_f16acc", true, false);
                }
            },
            else => {},
        }
    }

    fn loadTypedMatmulF16AccFamily(
        self: *PipelineRegistry,
        dev: *device_mod.VkDevice,
        src_type: ops.GgmlType,
        comptime specs: []const TypedMatmulLoadSpec,
        comptime group_field: []const u8,
        allow_cm2: bool,
        allow_cm1: bool,
    ) usize {
        var loaded_count: usize = 0;
        inline for (specs) |spec| {
            const family_type: ops.GgmlType = @field(ops.GgmlType, spec.family_field);
            if (family_type == src_type) {
                var cm2_name_buf: [160]u8 = undefined;
                var cm1_name_buf: [160]u8 = undefined;
                var fp32_name_buf: [160]u8 = undefined;
                const base_name = spec.shader_name ++ "_f16acc";
                const pipeline_name = spec.pipeline_name ++ "_f16acc";
                if (resolveVendorMatmulShaderNameFull(dev, base_name, &cm2_name_buf, &cm1_name_buf, &fp32_name_buf, allow_cm2, allow_cm1, deviceHasShader)) |resolved| {
                    if (!allow_cm2 or resolved.kind == .cm2) {
                        const groups = &@field(self, group_field);
                        const group = &@field(groups.*, spec.family_field);
                        if (self.createVendorMatmulPipelineSlot(
                            dev,
                            &@field(group.*, spec.slot_field),
                            family_type,
                            resolved.kind,
                            pipeline_name,
                            resolved.name,
                            spec.variant,
                            matmulVariantWgDenoms(spec.variant),
                            matmulVariantAlignment(spec.variant),
                            spec.aligned,
                        )) {
                            loaded_count += 1;
                        }
                    }
                }
            }
        }
        return loaded_count;
    }

    fn loadTypedMatmulF16InputFamily(
        self: *PipelineRegistry,
        dev: *device_mod.VkDevice,
        src_type: ops.GgmlType,
    ) usize {
        var loaded_count: usize = 0;
        inline for (matmul_f16_input_load_specs) |spec| {
            const family_type: ops.GgmlType = @field(ops.GgmlType, spec.family_field);
            if (family_type == src_type) {
                var cm2_name_buf: [128]u8 = undefined;
                var cm1_name_buf: [128]u8 = undefined;
                var fp32_name_buf: [128]u8 = undefined;
                if (resolveVendorMatmulShaderNameFull(dev, spec.shader_name, cm2_name_buf[0..], cm1_name_buf[0..], fp32_name_buf[0..], true, true, deviceHasShader)) |resolved| {
                    if (resolved.kind == .cm1 or resolved.kind == .cm2) {
                        const wg_denoms = if (resolved.kind == .cm2)
                            coopmat2WgDenoms(spec.variant, if (family_type.isQuantized()) .quant else .dense)
                        else
                            matmulVariantWgDenoms(spec.variant);
                        const alignment = if (resolved.kind == .cm2)
                            coopmat2Alignment(spec.variant)
                        else
                            matmulVariantAlignment(spec.variant);
                        const group = &@field(self.matmul_pipelines_f16, spec.family_field);
                        if (self.createVendorMatmulPipelineSlot(
                            dev,
                            &@field(group.*, spec.slot_field),
                            family_type,
                            resolved.kind,
                            spec.pipeline_name,
                            resolved.name,
                            spec.variant,
                            wg_denoms,
                            alignment,
                            spec.aligned,
                        )) {
                            loaded_count += 1;
                        }
                    }
                }
            }
        }

        return loaded_count;
    }

    fn loadTypedMatmulF32InputPipelines(self: *PipelineRegistry, dev: *device_mod.VkDevice) usize {
        var loaded_count: usize = 0;

        inline for (matmul_f32_input_load_specs) |spec| {
            var cm1_name_buf: [128]u8 = undefined;
            var fp32_name_buf: [128]u8 = undefined;
            if (resolveVendorMatmulShaderName(dev, spec.shader_name, cm1_name_buf[0..], fp32_name_buf[0..])) |resolved| {
                const family_type: ops.GgmlType = @field(ops.GgmlType, spec.family_field);
                const group = &@field(self.matmul_pipelines, spec.family_field);
                if (self.createVendorMatmulPipelineSlot(
                    dev,
                    &@field(group.*, spec.slot_field),
                    family_type,
                    resolved.kind,
                    spec.pipeline_name,
                    resolved.name,
                    spec.variant,
                    matmulVariantWgDenoms(spec.variant),
                    matmulVariantAlignment(spec.variant),
                    spec.aligned,
                )) {
                    loaded_count += 1;
                }
            }
        }

        return loaded_count;
    }

    fn loadTypedMatmulQ8_1InputPipelines(self: *PipelineRegistry, dev: *device_mod.VkDevice) usize {
        var loaded_count: usize = 0;

        inline for (matmul_q8_1_input_load_specs) |spec| {
            var cm1_name_buf: [128]u8 = undefined;
            var fp32_name_buf: [128]u8 = undefined;
            if (resolveVendorMatmulShaderName(dev, spec.shader_name, cm1_name_buf[0..], fp32_name_buf[0..])) |resolved| {
                const family_type: ops.GgmlType = @field(ops.GgmlType, spec.family_field);
                const group = &@field(self.matmul_pipelines_q8_1, spec.family_field);
                if (self.createVendorMatmulPipelineSlot(
                    dev,
                    &@field(group.*, spec.slot_field),
                    family_type,
                    resolved.kind,
                    spec.pipeline_name,
                    resolved.name,
                    spec.variant,
                    matmulVariantWgDenoms(spec.variant),
                    matmulVariantAlignment(spec.variant),
                    spec.aligned,
                )) {
                    loaded_count += 1;
                }
            }
        }

        return loaded_count;
    }

    fn shouldForceMatVecBase(dev: *const device_mod.VkDevice, src0_type: ops.GgmlType) bool {
        const base_only = dev.kernel.matvec_backends.base and
            !dev.kernel.matvec_backends.subgroup and !dev.kernel.matvec_backends.no_shmem;
        return base_only or dev.kernel.matvec_base_types.has(src0_type);
    }

    fn resolveMulMatVecShaderName(
        dev: *const device_mod.VkDevice,
        tuning: MulMatVecTuning,
        force_base: bool,
        base_name: []const u8,
        subgroup_buf_primary: []u8,
        subgroup_buf_secondary: []u8,
    ) DynamicPipelineCreateError![]const u8 {
        const trace = env.trace();
        const backends = dev.kernel.matvec_backends;
        if (force_base) {
            if (!backends.base) return error.ShaderNotFound;
            if (trace.trace_pipeline_creation) {
                std.debug.print("debug: forcing base matvec shader for '{s}' via device profile\n", .{base_name});
            }
            return base_name;
        }
        if (tuning.use_subgroup_shader and (backends.subgroup or backends.no_shmem)) {
            const prefer_no_shmem = backends.no_shmem and
                (!backends.subgroup or (tuning.required_subgroup_size > 0 and tuning.wg_size == tuning.required_subgroup_size));
            const first_suffix: []const u8 = if (prefer_no_shmem) "_subgroup_no_shmem" else "_subgroup";
            const second_suffix: []const u8 = if (prefer_no_shmem) "_subgroup" else "_subgroup_no_shmem";
            const first_allowed = if (prefer_no_shmem) backends.no_shmem else backends.subgroup;
            const second_allowed = if (prefer_no_shmem) backends.subgroup else backends.no_shmem;

            if (first_allowed) {
                const first_name = try dynamicName(subgroup_buf_primary, "{s}{s}", .{ base_name, first_suffix });
                if (deviceHasShader(dev, first_name)) return first_name;
            }
            if (second_allowed) {
                const second_name = try dynamicName(subgroup_buf_secondary, "{s}{s}", .{ base_name, second_suffix });
                if (deviceHasShader(dev, second_name)) return second_name;
            }
        }
        if (backends.base) return base_name;
        if (trace.trace_pipeline_creation) {
            std.debug.print("debug: no allowed matvec shader is available for '{s}'\n", .{base_name});
        }
        return error.ShaderNotFound;
    }

    fn ensureMulMatVecPipeline(
        self: *PipelineRegistry,
        dev: *device_mod.VkDevice,
        src0_type: ops.GgmlType,
        src1_type: ops.GgmlType,
        dst_type: ops.GgmlType,
        n_cols: u32,
        m: u32,
        k: u32,
        tuning_override: MatVecTuningOverride,
    ) DynamicPipelineCreateError!?*pipeline.VkPipeline {
        if (n_cols == 0 or n_cols > ops.MUL_MAT_VEC_MAX_COLS) return null;
        if (src1_type == .q8_1 and !supportsQ8_1MatVecSrcType(src0_type)) return null;

        const tuning = mulMatVecTuning(dev, src0_type, src1_type, m, k, false, tuning_override) orelse return null;
        const force_base = shouldForceMatVecBase(dev, src0_type);
        const prefer_no_shmem = dev.kernel.matvec_backends.no_shmem and
            (!dev.kernel.matvec_backends.subgroup or (tuning.required_subgroup_size > 0 and tuning.wg_size == tuning.required_subgroup_size));
        const key_flags: u32 = (@as(u32, @intCast(dev.kernel.matvec_backends.toRaw())) << 4) |
            (@as(u32, @intFromBool(force_base)) << 3) |
            (@as(u32, @intFromBool(prefer_no_shmem)) << 2) |
            (@as(u32, @intFromBool(tuning.require_full_subgroups)) << 1) |
            @as(u32, @intFromBool(tuning.use_subgroup_shader));
        const key_fields = [_]u32{
            @backingInt(src0_type),
            @backingInt(src1_type),
            @backingInt(dst_type),
            n_cols,
            tuning.wg_size,
            tuning.rows_per_shader,
            tuning.required_subgroup_size,
            key_flags,
        };
        const key = hashMatVecKey(dev.idx, &key_fields);
        if (self.dynamic_pipelines.mul_mat_vec.get(key)) |p| return p;

        var name_buf: [128]u8 = undefined;
        const base_name = (try mulMatVecPipelineName(name_buf[0..], src0_type, src1_type, dst_type)) orelse return null;

        var subgroup_buf_primary: [192]u8 = undefined;
        var subgroup_buf_secondary: [192]u8 = undefined;
        const shader_name = try resolveMulMatVecShaderName(dev, tuning, force_base, base_name, subgroup_buf_primary[0..], subgroup_buf_secondary[0..]);

        var spec = shader.SpecializationConstants.init(self.allocator);
        defer spec.deinit();

        const trace = env.trace();
        if (trace.debug_spec_const) {
            std.debug.print("SPEC_CONST: Creating pipeline with wg_size={} rows_per_shader={} NUM_COLS={}\n", .{ tuning.wg_size, tuning.rows_per_shader, n_cols });
        }
        spec.appendSlice(&[_]u32{ tuning.wg_size, tuning.rows_per_shader, n_cols }) catch return error.OutOfMemory;

        if (trace.trace_matmul_id) {
            std.debug.print(
                "matvec-pipeline-create: base={s} shader={s} src0={s} src1={s} dst={s} cols={} m={} k={} wg={} rows={} subgroup_req={} full={} use_subgroup={} dev_subgroup={}\n",
                .{
                    base_name,
                    shader_name,
                    typeToName(src0_type),
                    typeToName(src1_type),
                    typeToName(dst_type),
                    n_cols,
                    m,
                    k,
                    tuning.wg_size,
                    tuning.rows_per_shader,
                    tuning.required_subgroup_size,
                    tuning.require_full_subgroups,
                    tuning.use_subgroup_shader,
                    dev.subgroup_size,
                },
            );
        }

        return try self.ensureCachedDynamicPipeline(
            dev,
            &self.dynamic_pipelines.mul_mat_vec,
            key,
            .{
                .pipeline_name = shader_name,
                .shader_name = shader_name,
                .push_constant_size = @sizeOf(push_constants.MatVecPushConstants),
                .parameter_count = 5,
                .wg_denoms = .{ tuning.rows_per_shader, 1, 1 },
                .alignment = 1,
                .disable_robustness = true,
                .require_full_subgroups = tuning.require_full_subgroups,
                .required_subgroup_size = tuning.required_subgroup_size,
            },
            spec,
        );
    }

    /// Get (or create) a pipeline for matrix-vector multiplication.
    /// Backed by vendored shader pack (mul_mat_vec_*).
    ///
    /// Ported conceptually from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp:
    /// `ggml_vk_get_mul_mat_vec` shader selection and creation.
    pub fn getPipelineForMulMatVec(
        self: *PipelineRegistry,
        src0_type: ops.GgmlType,
        src1_type: ops.GgmlType,
        dst_type: ops.GgmlType,
        n_cols: u32,
        m: u32,
        k: u32,
    ) ?*pipeline.VkPipeline {
        return self.getPipelineForMulMatVecWithOverride(src0_type, src1_type, dst_type, n_cols, m, k, .{});
    }

    pub fn getPipelineForMulMatVecWithOverride(
        self: *PipelineRegistry,
        src0_type: ops.GgmlType,
        src1_type: ops.GgmlType,
        dst_type: ops.GgmlType,
        n_cols: u32,
        m: u32,
        k: u32,
        tuning_override: MatVecTuningOverride,
    ) ?*pipeline.VkPipeline {
        return self.getEnsuredPipeline(
            ensureMulMatVecPipeline,
            .{ src0_type, src1_type, dst_type, n_cols, m, k, tuning_override },
            "Failed to ensure mul_mat_vec pipeline for {s}/{s}->{s} cols={d} m={d} k={d}: {}",
            .{ typeToName(src0_type), typeToName(src1_type), typeToName(dst_type), n_cols, m, k },
        );
    }

    fn ensureMulMatVecIdPipeline(
        self: *PipelineRegistry,
        dev: *device_mod.VkDevice,
        src0_type: ops.GgmlType,
        src1_type: ops.GgmlType,
        dst_type: ops.GgmlType,
        m: u32,
        k: u32,
        tuning_override: MatVecTuningOverride,
    ) DynamicPipelineCreateError!?*pipeline.VkPipeline {
        if ((src1_type != .f32 and src1_type != .q8_1) or dst_type != .f32) return null;
        if (src1_type == .q8_1 and !supportsQ8_1MatVecSrcType(src0_type)) return null;

        const tuning = mulMatVecTuning(dev, src0_type, src1_type, m, k, true, tuning_override) orelse return null;
        const force_base = shouldForceMatVecBase(dev, src0_type);
        const prefer_no_shmem = dev.kernel.matvec_backends.no_shmem and
            (!dev.kernel.matvec_backends.subgroup or (tuning.required_subgroup_size > 0 and tuning.wg_size == tuning.required_subgroup_size));
        const key_flags: u32 = (@as(u32, @intCast(dev.kernel.matvec_backends.toRaw())) << 4) |
            (@as(u32, @intFromBool(force_base)) << 3) |
            (@as(u32, @intFromBool(prefer_no_shmem)) << 2) |
            (@as(u32, @intFromBool(tuning.require_full_subgroups)) << 1) |
            @as(u32, @intFromBool(tuning.use_subgroup_shader));
        const key_fields = [_]u32{
            @backingInt(src0_type),
            @backingInt(src1_type),
            @backingInt(dst_type),
            tuning.wg_size,
            tuning.rows_per_shader,
            tuning.required_subgroup_size,
            key_flags,
        };
        const key = hashMatVecKey(dev.idx, &key_fields);
        if (self.dynamic_pipelines.mul_mat_vec_id.get(key)) |p| return p;

        var name_buf: [128]u8 = undefined;
        const base_name = (try mulMatVecIdPipelineName(name_buf[0..], src0_type, src1_type, dst_type)) orelse return null;

        var subgroup_buf_primary: [192]u8 = undefined;
        var subgroup_buf_secondary: [192]u8 = undefined;
        const shader_name = try resolveMulMatVecShaderName(dev, tuning, force_base, base_name, subgroup_buf_primary[0..], subgroup_buf_secondary[0..]);

        var spec = shader.SpecializationConstants.init(self.allocator);
        defer spec.deinit();
        try spec.appendSlice(&[_]u32{ tuning.wg_size, tuning.rows_per_shader, 1 });

        if (env.trace().trace_matmul_id) {
            std.debug.print(
                "matvec_id-pipeline-create: base={s} shader={s} src0={s} src1={s} dst={s} m={} k={} wg={} rows={} subgroup_req={} full={} use_subgroup={} dev_subgroup={}\n",
                .{
                    base_name,
                    shader_name,
                    typeToName(src0_type),
                    typeToName(src1_type),
                    typeToName(dst_type),
                    m,
                    k,
                    tuning.wg_size,
                    tuning.rows_per_shader,
                    tuning.required_subgroup_size,
                    tuning.require_full_subgroups,
                    tuning.use_subgroup_shader,
                    dev.subgroup_size,
                },
            );
        }

        return try self.ensureCachedDynamicPipeline(
            dev,
            &self.dynamic_pipelines.mul_mat_vec_id,
            key,
            .{
                .pipeline_name = shader_name,
                .shader_name = shader_name,
                .push_constant_size = @sizeOf(push_constants.MatVecIdPushConstants),
                .parameter_count = 6,
                .wg_denoms = .{ tuning.rows_per_shader, 1, 1 },
                .alignment = 1,
                .disable_robustness = true,
                .require_full_subgroups = tuning.require_full_subgroups,
                .required_subgroup_size = tuning.required_subgroup_size,
            },
            spec,
        );
    }

    /// Get (or create) a pipeline for vendored mul_mat_vec_id execution.
    pub fn getPipelineForMulMatVecId(
        self: *PipelineRegistry,
        src0_type: ops.GgmlType,
        src1_type: ops.GgmlType,
        dst_type: ops.GgmlType,
        m: u32,
        k: u32,
    ) ?*pipeline.VkPipeline {
        return self.getPipelineForMulMatVecIdWithOverride(src0_type, src1_type, dst_type, m, k, .{});
    }

    pub fn getPipelineForMulMatVecIdWithOverride(
        self: *PipelineRegistry,
        src0_type: ops.GgmlType,
        src1_type: ops.GgmlType,
        dst_type: ops.GgmlType,
        m: u32,
        k: u32,
        tuning_override: MatVecTuningOverride,
    ) ?*pipeline.VkPipeline {
        return self.getEnsuredPipeline(
            ensureMulMatVecIdPipeline,
            .{ src0_type, src1_type, dst_type, m, k, tuning_override },
            "Failed to ensure mul_mat_vec_id pipeline for {s}/{s}->{s} m={d} k={d}: {}",
            .{ typeToName(src0_type), typeToName(src1_type), typeToName(dst_type), m, k },
        );
    }

    fn ensureQuantizeQ8_1Pipeline(
        self: *PipelineRegistry,
        dev: *device_mod.VkDevice,
    ) DynamicPipelineCreateError!?*pipeline.VkPipeline {
        const subgroup_size = preferredWidth(dev, dev.kernel.quantize_simd, 8, if (dev.canRequireSubgroupSize(16)) 16 else dev.subgroup_size);
        if (subgroup_size == 0) return null;

        const can_pin = dev.canRequireSubgroupSize(subgroup_size);
        const want_subgroup = dev.kernel.quantize_backends.subgroup and subgroup_size >= 8 and dev.subgroup_clustered and
            dev.subgroup_require_full_support and
            (!dev.subgroup_size_control or can_pin) and
            dev.fitsComputeWorkgroupX(subgroup_size, if (can_pin) subgroup_size else 0);
        const key_base: u64 = @bitCast(QuantizeQ8_1Key{
            .subgroup_size = subgroup_size,
            .use_subgroup = 0,
            .can_pin = @intFromBool(can_pin),
        });
        const key_subgroup: u64 = @bitCast(QuantizeQ8_1Key{
            .subgroup_size = subgroup_size,
            .use_subgroup = 1,
            .can_pin = @intFromBool(can_pin),
        });
        const use_subgroup = try selectQ8_1QuantizeSubgroup(
            dev.kernel.quantize_backends,
            want_subgroup,
            deviceHasShader(dev, "quantize_q8_1_x4_subgroup"),
        );
        const key = if (use_subgroup) key_subgroup else key_base;
        if (self.dynamic_pipelines.quantize_q8_1.get(key)) |pipeline_ptr| return pipeline_ptr;

        const shader_name: []const u8 = if (use_subgroup) "quantize_q8_1_x4_subgroup" else "quantize_q8_1_x4";

        var spec = shader.SpecializationConstants.init(self.allocator);
        defer spec.deinit();
        try spec.append(subgroup_size);

        return try self.ensureCachedDynamicPipeline(
            dev,
            &self.dynamic_pipelines.quantize_q8_1,
            key,
            .{
                .pipeline_name = "quantize_q8_1_x4",
                .shader_name = shader_name,
                .push_constant_size = @sizeOf(push_constants.QuantizeQ8_1PushConstants),
                .parameter_count = 2,
                .wg_denoms = .{ 4 * subgroup_size, 1, 1 },
                .alignment = 1,
                .disable_robustness = use_subgroup,
                .require_full_subgroups = use_subgroup,
                // Pin subgroup size to match SpecId 0 (`GROUP_SIZE`) when supported so drivers cannot pick SIMD8/32.
                .required_subgroup_size = if (use_subgroup and can_pin) subgroup_size else 0,
            },
            spec,
        );
    }

    fn selectQ8_1QuantizeSubgroup(
        backends: device_profiles.QuantizeBackends,
        can_use_subgroup: bool,
        has_subgroup_shader: bool,
    ) error{ShaderNotFound}!bool {
        if (backends.subgroup and can_use_subgroup and has_subgroup_shader) return true;
        if (backends.base) return false;
        return error.ShaderNotFound;
    }

    // `ggml_vk_get_quantize_pipeline` for the q8_1 x4 path used by MMVQ.
    pub fn getPipelineForQuantizeQ8_1(
        self: *PipelineRegistry,
    ) ?*pipeline.VkPipeline {
        return self.getEnsuredPipeline(
            ensureQuantizeQ8_1Pipeline,
            .{},
            "Failed to ensure quantize_q8_1 pipeline: {}",
            .{},
        );
    }

    fn ensureMulMatVecP021Pipeline(
        self: *PipelineRegistry,
        dev: *device_mod.VkDevice,
        gqa_ratio: u32,
    ) DynamicPipelineCreateError!?*pipeline.VkPipeline {
        if (gqa_ratio == 0 or gqa_ratio > 8) return null;

        const backends = dev.kernel.p021_backends;
        if (backends.isEmpty()) return null;
        const subgroup_shader_name = "mul_mat_vec_p021_f16_f32_subgroup_add";
        const subgroup_supported = dev.subgroup_arithmetic and dev.subgroup_require_full_support;
        const use_subgroup = backends.subgroup and subgroup_supported and deviceHasShader(dev, subgroup_shader_name);
        if (!use_subgroup and !backends.base) return error.ShaderNotFound;
        const shader_name: []const u8 = if (use_subgroup)
            subgroup_shader_name
        else
            "mul_mat_vec_p021_f16_f32";

        const subgroup_size = preferredWidth(dev, dev.kernel.p021_simd, 8, if (dev.canRequireSubgroupSize(16)) 16 else dev.subgroup_size);
        const max_wg: u32 = dev.maxComputeWorkgroupSizeX(if (use_subgroup) subgroup_size else 0);
        const block_size: u32 = @max(1, @min(max_wg, subgroup_size));
        const req_sg: u32 = if (use_subgroup and dev.canRequireSubgroupSize(subgroup_size) and block_size == subgroup_size) subgroup_size else 0;
        const P021Key = packed struct(u32) {
            gqa_ratio: u4,
            use_subgroup: u1,
            block_size: u12,
            req_sg: u12,
            _pad: u3 = 0,
        };
        const key: u32 = @bitCast(P021Key{
            .gqa_ratio = @intCast(gqa_ratio),
            .use_subgroup = @intFromBool(use_subgroup),
            .block_size = @intCast(@min(block_size, std.math.maxInt(u12))),
            .req_sg = @intCast(@min(req_sg, std.math.maxInt(u12))),
        });
        if (self.dynamic_pipelines.mul_mat_vec_p021.get(key)) |pipeline_ptr| {
            return pipeline_ptr;
        }

        var spec = shader.SpecializationConstants.init(self.allocator);
        defer spec.deinit();
        spec.appendSlice(&[_]u32{ block_size, gqa_ratio }) catch return error.OutOfMemory;

        return try self.ensureCachedDynamicPipeline(
            dev,
            &self.dynamic_pipelines.mul_mat_vec_p021,
            key,
            .{
                .pipeline_name = shader_name,
                .shader_name = shader_name,
                .push_constant_size = @sizeOf(push_constants.MatVecP021PushConstants),
                .required_subgroup_size = req_sg,
                .parameter_count = 5,
                .wg_denoms = .{ 1, 1, 1 },
                .alignment = 1,
            },
            spec,
        );
    }

    /// Get (or create) a pipeline for permuted-0213 matrix-vector multiplication.
    /// Backed by vendored shader `mul_mat_vec_p021`.
    pub fn getPipelineForMulMatVecP021(
        self: *PipelineRegistry,
        gqa_ratio: u32,
    ) ?*pipeline.VkPipeline {
        return self.getEnsuredPipeline(
            ensureMulMatVecP021Pipeline,
            .{gqa_ratio},
            "Failed to ensure mul_mat_vec_p021 pipeline for gqa_ratio={d}: {}",
            .{gqa_ratio},
        );
    }

    fn ensureMulMatVecNCPipeline(
        self: *PipelineRegistry,
        dev: *device_mod.VkDevice,
        src0_type: ops.GgmlType,
        src1_type: ops.GgmlType,
    ) DynamicPipelineCreateError!?*pipeline.VkPipeline {
        if (src0_type != .f16 or src1_type != .f32) return null;

        const key: u64 = @bitCast(TypePairKey{
            .second = @backingInt(src1_type),
            .first = @backingInt(src0_type),
        });

        if (self.dynamic_pipelines.mul_mat_vec_nc.get(key)) |pipeline_ptr| {
            return pipeline_ptr;
        }

        var spec = shader.SpecializationConstants.init(self.allocator);
        defer spec.deinit();

        return try self.ensureCachedDynamicPipeline(
            dev,
            &self.dynamic_pipelines.mul_mat_vec_nc,
            key,
            .{
                .pipeline_name = "mul_mat_vec_nc_f16_f32",
                .shader_name = "mul_mat_vec_nc_f16_f32",
                .push_constant_size = @sizeOf(push_constants.MatVecNcPushConstants),
                .parameter_count = 5,
                .wg_denoms = .{ 1, 1, 1 },
                .alignment = 1,
            },
            spec,
        );
    }

    /// Get (or create) a pipeline for non-contiguous mat-vec (nc) specialized for f16->f32.
    /// Backed by vendored shader `mul_mat_vec_nc_f16_f32`.
    pub fn getPipelineForMulMatVecNC(
        self: *PipelineRegistry,
        src0_type: ops.GgmlType,
        src1_type: ops.GgmlType,
    ) ?*pipeline.VkPipeline {
        return self.getEnsuredPipeline(
            ensureMulMatVecNCPipeline,
            .{ src0_type, src1_type },
            "Failed to ensure mul_mat_vec_nc pipeline for {s}/{s}: {}",
            .{ typeToName(src0_type), typeToName(src1_type) },
        );
    }

    const MulMatVecTuning = struct {
        wg_size: u32,
        rows_per_shader: u32,
        require_full_subgroups: bool,
        required_subgroup_size: u32,
        use_subgroup_shader: bool,
    };

    fn shouldUseLargeSubgroupMatVec(
        dev: *const device_mod.VkDevice,
        src0_type: ops.GgmlType,
        src1_type: ops.GgmlType,
        m: u32,
        k: u32,
        selected_width: u32,
    ) bool {
        if (dev.kernel.matvec_backends.no_shmem and !dev.kernel.matvec_backends.subgroup) return false;
        const wg_setting = if (src1_type == .q8_1 and dev.kernel.matvec_wg_q8_1 != .auto)
            dev.kernel.matvec_wg_q8_1
        else
            dev.kernel.matvec_wg;
        if (wg_setting != .auto) return wg_setting == .large;
        if (k < 1024 or (src1_type == .q8_1 and selected_width < 16)) return false;

        if (src0_type == .q6_k) {
            return m < 4096;
        }

        return m <= 8192;
    }

    // "// mul mat vec" tuning (rm_stdq/rm_kq/rm_iq) and pipeline spec constants.
    pub fn mulMatVecTuning(
        dev: *const device_mod.VkDevice,
        src0_type: ops.GgmlType,
        src1_type: ops.GgmlType,
        m: u32,
        k: u32,
        is_mul_mat_id: bool,
        tuning_override: MatVecTuningOverride,
    ) ?MulMatVecTuning {
        const narrow = dev.canRequireSubgroupSize(16) and dev.subgroup_min_size < 32;
        const rm_stdq: u32 = if (narrow) 2 else 1;
        const rm_kq: u32 = 2;
        const rm_stdq_int = rm_stdq;
        const rm_kq_int: u32 = 1;
        const rm_iq: u32 = 2 * rm_kq;
        const use_subgroups = dev.subgroup_arithmetic and dev.subgroup_require_full_support and
            (dev.kernel.matvec_backends.subgroup or dev.kernel.matvec_backends.no_shmem);
        const default_use_rm_id_4 = dev.kernel.mmvq_id_four_rows orelse false;
        const use_rm_id_4: bool = if (is_mul_mat_id and src1_type == .q8_1) switch (tuning_override.rows_mode) {
            .auto => default_use_rm_id_4,
            .default_rows => false,
            .four_rows => true,
        } else false;
        const default_rows: u32 = if (src1_type == .q8_1)
            if (use_rm_id_4) 4 else switch (src0_type) {
                .q4_0, .q4_1, .q5_0, .q5_1, .q8_0 => 1 * rm_stdq_int,
                .mxfp4 => 2 * rm_stdq_int,
                .q2_k => 2 * rm_kq_int,
                .q3_k, .q4_k, .q5_k, .q6_k => 1 * rm_kq_int,
                else => return null,
            }
        else switch (src0_type) {
            .f32 => 1,
            .f16, .bf16 => 2,

            .q4_0, .q4_1, .q5_0, .q5_1 => 2 * rm_stdq,
            .q8_0 => 1 * rm_stdq,

            .q2_k, .q3_k, .q4_k, .q5_k, .q6_k => rm_kq,

            .mxfp4, .iq1_s, .iq1_m, .iq2_s, .iq2_xs, .iq2_xxs, .iq3_s, .iq3_xxs, .iq4_xs, .iq4_nl => rm_iq,

            else => return null,
        };

        // Only non-q8_1 K/IQ/MXFP4 shaders require subgroup_size >= 16; q8_1 shaders use subgroup_size_int.
        const use_16: bool = (src1_type != .q8_1) and switch (src0_type) {
            .q2_k,
            .q3_k,
            .q4_k,
            .q5_k,
            .q6_k,
            .mxfp4,
            .iq1_s,
            .iq1_m,
            .iq2_s,
            .iq2_xs,
            .iq2_xxs,
            .iq3_s,
            .iq3_xxs,
            .iq4_xs,
            .iq4_nl,
            => true,
            else => false,
        };

        const q8 = src1_type == .q8_1;
        const override_rows = if (q8)
            (if (is_mul_mat_id) dev.kernel.mmvq_id_rows else dev.kernel.mmvq_rows)
        else
            (if (is_mul_mat_id) dev.kernel.matvec_id_rows else dev.kernel.matvec_rows);
        const rows_per_shader = override_rows orelse default_rows;
        const min_width: u32 = if (use_16) 16 else 8;
        const fallback: u32 = if (q8 and dev.subgroup_min_size >= 8 and dev.canRequireSubgroupSize(dev.subgroup_min_size))
            dev.subgroup_min_size
        else if (narrow) 16 else dev.subgroup_size;
        const selected = preferredWidth(dev, if (q8) dev.kernel.mmvq_simd else dev.kernel.matvec_simd, min_width, fallback);
        const subgroup_lane_count = @max(min_width, selected);
        const can_pin_subgroup: bool = dev.canRequireSubgroupSize(subgroup_lane_count);
        const subgroup_stage_ok: bool = !dev.subgroup_size_control or can_pin_subgroup;
        const use_subgroups_for_type = subgroup_stage_ok and use_subgroups and selected >= min_width;
        const required_subgroup_size: u32 = if (use_subgroups_for_type and can_pin_subgroup)
            subgroup_lane_count
        else
            0;
        const max_wg: u32 = dev.maxComputeWorkgroupSizeX(if (use_subgroups_for_type) subgroup_lane_count else 0);
        const force_no_shmem = dev.kernel.matvec_backends.no_shmem and !dev.kernel.matvec_backends.subgroup;
        const use_large_subgroup: bool = if (force_no_shmem) false else switch (tuning_override.wg_mode) {
            .auto => shouldUseLargeSubgroupMatVec(dev, src0_type, src1_type, m, k, selected),
            .subgroup => false,
            .large => !force_no_shmem,
        };
        const wg_size: u32 = if (use_subgroups_for_type)
            @max(
                1,
                @min(
                    max_wg,
                    if (use_large_subgroup) subgroup_lane_count * 4 else subgroup_lane_count,
                ),
            )
        else
            // DMMV_WG_SIZE_LARGE (SHMEM reduction)
            @max(1, @min(max_wg, subgroup_lane_count * 4));

        return .{
            .wg_size = wg_size,
            .rows_per_shader = rows_per_shader,
            .require_full_subgroups = use_subgroups_for_type,
            .required_subgroup_size = required_subgroup_size,
            .use_subgroup_shader = use_subgroups_for_type,
        };
    }

    /// Get pipeline for attention operations
    pub fn getPipelineForAttention(
        self: *const PipelineRegistry,
        op: ops.GgmlOp,
        src_type: ops.GgmlType,
    ) ?*pipeline.VkPipeline {
        if (src_type != .f32) return null;

        return self.lookupFixedPipeline(op, attention_pipeline_lookup_specs[0..]);
    }

    /// Get pipeline for ROPE operation, selecting the correct shader variant based on mode.
    ///
    pub fn getPipelineForRope(
        self: *const PipelineRegistry,
        mode: i32,
        src_type: ops.GgmlType,
    ) ?*pipeline.VkPipeline {
        if (src_type != .f32) return null;

        const GGML_ROPE_TYPE_NORMAL: i32 = 0;
        const GGML_ROPE_TYPE_NEOX: i32 = 2;
        const GGML_ROPE_TYPE_MROPE: i32 = 8;
        const GGML_ROPE_TYPE_VISION: i32 = 24;

        // Prefer mode-specific variants when present.
        if (mode == GGML_ROPE_TYPE_VISION) {
            return self.pipelines.pipeline_rope_vision_f32 orelse self.pipelines.pipeline_rope_norm_f32;
        }
        if ((mode & GGML_ROPE_TYPE_MROPE) != 0) {
            return self.pipelines.pipeline_rope_multi_f32 orelse self.pipelines.pipeline_rope_norm_f32;
        }
        if ((mode & GGML_ROPE_TYPE_NEOX) != 0) {
            return self.pipelines.pipeline_rope_neox_f32 orelse self.pipelines.pipeline_rope_norm_f32;
        }
        if (mode == GGML_ROPE_TYPE_NORMAL) {
            return self.pipelines.pipeline_rope_norm_f32;
        }

        // Fallback: treat unknown modes as NORMAL.
        return self.pipelines.pipeline_rope_norm_f32;
    }

    /// Get pipeline for copy operation
    pub fn getPipelineForCopy(
        self: *PipelineRegistry,
        src_type: ops.GgmlType,
        dst_type: ops.GgmlType,
    ) ?*pipeline.VkPipeline {
        return self.getEnsuredPipeline(
            ensureCopyPipeline,
            .{ src_type, dst_type },
            "Failed to ensure copy pipeline for {s}->{s}: {}",
            .{ typeToName(src_type), typeToName(dst_type) },
        );
    }

    /// Get flat 1D pipeline for contiguous copy/dup/cont operations.
    pub fn getPipelineForCopyContig(
        self: *PipelineRegistry,
        src_type: ops.GgmlType,
        dst_type: ops.GgmlType,
    ) ?*pipeline.VkPipeline {
        return self.getEnsuredPipeline(
            ensureCopyContigPipeline,
            .{ src_type, dst_type },
            "Failed to ensure contiguous copy pipeline for {s}->{s}: {}",
            .{ typeToName(src_type), typeToName(dst_type) },
        );
    }

    /// Get 32x32 tiled transpose copy pipeline for same-type 2- or 4-byte tensors.
    pub fn getPipelineForCopyTranspose(
        self: *PipelineRegistry,
        elem_bytes: u32,
    ) ?*pipeline.VkPipeline {
        return self.getEnsuredPipeline(
            ensureCopyTransposePipeline,
            .{elem_bytes},
            "Failed to ensure copy transpose pipeline for {}B elements: {}",
            .{elem_bytes},
        );
    }

    fn ensureCopyTransposePipeline(
        self: *PipelineRegistry,
        dev: *device_mod.VkDevice,
        elem_bytes: u32,
    ) DynamicPipelineCreateError!?*pipeline.VkPipeline {
        const slot, const shader_name = switch (elem_bytes) {
            4 => .{ &self.pipelines.pipeline_cpy_transpose_32, "cpy_transpose_32" },
            2 => .{ &self.pipelines.pipeline_cpy_transpose_16, "cpy_transpose_16" },
            else => return null,
        };
        if (slot.*) |pipeline_ptr| return pipeline_ptr;

        var spec = shader.SpecializationConstants.init(self.allocator);
        defer spec.deinit();

        return try self.ensureRuntimeSlotPipeline(
            dev,
            slot,
            .{
                .pipeline_name = shader_name,
                .shader_name = shader_name,
                .push_constant_size = @sizeOf(push_constants.OpUnaryPushConstants),
                .parameter_count = 2,
                .wg_denoms = .{ 1, 1, 1 },
                .alignment = 1,
            },
            spec,
        );
    }

    fn ensureCopyPipelineFromSpecs(
        self: *PipelineRegistry,
        dev: *device_mod.VkDevice,
        src_type: ops.GgmlType,
        dst_type: ops.GgmlType,
        comptime specs: []const pipeline_specs.CopyPipelineSpec,
    ) DynamicPipelineCreateError!?*pipeline.VkPipeline {
        inline for (specs) |copy_spec| {
            if (copy_spec.src_type == src_type and copy_spec.dst_type == dst_type) {
                if (@field(self.pipelines, copy_spec.slot_field)) |pipeline_ptr| {
                    return pipeline_ptr;
                }

                var spec = shader.SpecializationConstants.init(self.allocator);
                defer spec.deinit();

                return try self.ensureRuntimeSlotPipeline(
                    dev,
                    &@field(self.pipelines, copy_spec.slot_field),
                    .{
                        .pipeline_name = copy_spec.shader_name,
                        .shader_name = copy_spec.shader_name,
                        .push_constant_size = @sizeOf(push_constants.OpUnaryPushConstants),
                        .parameter_count = 2,
                        .wg_denoms = .{ 512, 1, 1 },
                        .alignment = 1,
                    },
                    spec,
                );
            }
        }

        return null;
    }

    fn ensureCopyPipeline(
        self: *PipelineRegistry,
        dev: *device_mod.VkDevice,
        src_type: ops.GgmlType,
        dst_type: ops.GgmlType,
    ) DynamicPipelineCreateError!?*pipeline.VkPipeline {
        return self.ensureCopyPipelineFromSpecs(dev, src_type, dst_type, pipeline_specs.copy_pipeline_specs[0..]);
    }

    fn ensureCopyContigPipeline(
        self: *PipelineRegistry,
        dev: *device_mod.VkDevice,
        src_type: ops.GgmlType,
        dst_type: ops.GgmlType,
    ) DynamicPipelineCreateError!?*pipeline.VkPipeline {
        return self.ensureCopyPipelineFromSpecs(dev, src_type, dst_type, pipeline_specs.contig_copy_pipeline_specs[0..]);
    }

    fn ensureGetRowsPipeline(
        self: *PipelineRegistry,
        dev: *device_mod.VkDevice,
        src_type: ops.GgmlType,
        dst_type: ops.GgmlType,
    ) DynamicPipelineCreateError!?*pipeline.VkPipeline {
        if (dst_type == .f16) {
            switch (src_type) {
                .f32 => if (self.pipelines.pipeline_get_rows_f32) |p| return p,
                .f16 => if (self.pipelines.pipeline_get_rows_f16) |p| return p,
                .q4_0 => if (self.pipelines.pipeline_get_rows_q4_0) |p| return p,
                else => {},
            }
        }

        const key: u64 = @bitCast(TypePairKey{
            .second = @backingInt(dst_type),
            .first = @backingInt(src_type),
        });

        if (self.dynamic_pipelines.get_rows.get(key)) |pipeline_ptr| {
            return pipeline_ptr;
        }

        var name_buf: [96]u8 = undefined;
        const shader_name = (try getRowsPipelineName(name_buf[0..], src_type, dst_type)) orelse return null;

        var spec = shader.SpecializationConstants.init(self.allocator);
        defer spec.deinit();

        return try self.ensureCachedDynamicPipeline(
            dev,
            &self.dynamic_pipelines.get_rows,
            key,
            .{
                .pipeline_name = shader_name,
                .shader_name = shader_name,
                .push_constant_size = @sizeOf(push_constants.OpBinaryPushConstants),
                .parameter_count = 3,
                .wg_denoms = .{
                    if (src_type == .f32 or src_type == .f16 or src_type == .bf16 or src_type == .i32) 512 else 1024,
                    1,
                    1,
                },
                .alignment = 1,
            },
            spec,
        );
    }

    /// Get pipeline for get_rows operation
    pub fn getPipelineForGetRows(
        self: *PipelineRegistry,
        src_type: ops.GgmlType,
        dst_type: ops.GgmlType,
    ) ?*pipeline.VkPipeline {
        return self.getEnsuredPipeline(
            ensureGetRowsPipeline,
            .{ src_type, dst_type },
            "Failed to ensure get_rows pipeline for {s}->{s}: {}",
            .{ typeToName(src_type), typeToName(dst_type) },
        );
    }

    fn ensureSetRowsPipeline(
        self: *PipelineRegistry,
        dev: *device_mod.VkDevice,
        dst_type: ops.GgmlType,
        idx_type: ops.GgmlType,
    ) DynamicPipelineCreateError!?*pipeline.VkPipeline {
        const use_rte = dev.float_controls_rte_fp16;

        const key: u64 = @bitCast(SetRowsKey{
            .use_rte = @intFromBool(use_rte),
            .idx_type = @intCast(@backingInt(idx_type)),
            .dst_type = @backingInt(dst_type),
        });

        if (self.dynamic_pipelines.set_rows.get(key)) |pipeline_ptr| {
            return pipeline_ptr;
        }

        var name_buf: [96]u8 = undefined;
        const shader_name = (try setRowsPipelineName(name_buf[0..], dst_type, idx_type, use_rte)) orelse return null;

        var spec = shader.SpecializationConstants.init(self.allocator);
        defer spec.deinit();

        return try self.ensureCachedDynamicPipeline(
            dev,
            &self.dynamic_pipelines.set_rows,
            key,
            .{
                .pipeline_name = shader_name,
                .shader_name = shader_name,
                .push_constant_size = @sizeOf(push_constants.OpBinaryPushConstants),
                .parameter_count = 3,
                .wg_denoms = .{ 512, 1, 1 },
                .alignment = 1,
            },
            spec,
        );
    }

    /// Get pipeline for set_rows operation
    pub fn getPipelineForSetRows(
        self: *PipelineRegistry,
        dst_type: ops.GgmlType,
        idx_type: ops.GgmlType,
    ) ?*pipeline.VkPipeline {
        return self.getEnsuredPipeline(
            ensureSetRowsPipeline,
            .{ dst_type, idx_type },
            "Failed to ensure set_rows pipeline for {s}/{s}: {}",
            .{ typeToName(dst_type), typeToName(idx_type) },
        );
    }

    fn ensureUnaryElementwisePipeline(
        self: *PipelineRegistry,
        dev: *device_mod.VkDevice,
        unary_op: ops.GgmlUnaryOp,
        src_type: ops.GgmlType,
        dst_type: ops.GgmlType,
    ) DynamicPipelineCreateError!?*pipeline.VkPipeline {
        const src_name = supportedTypeName(src_type) orelse return null;
        const dst_name = supportedTypeName(dst_type) orelse return null;
        const want_rte = (src_type == .f16 or dst_type == .f16) and dev.float_controls_rte_fp16;
        const key_base_struct = UnaryElementwiseKey{
            .used_rte = 0,
            .dst_type = @intCast(@backingInt(dst_type)),
            .src_type = @intCast(@backingInt(src_type)),
            .unary_op = @intCast(@backingInt(unary_op)),
        };
        const key_base: u64 = @bitCast(key_base_struct);
        if (want_rte) {
            var key_rte = key_base_struct;
            key_rte.used_rte = 1;
            if (self.dynamic_pipelines.unary_elementwise.get(@bitCast(key_rte))) |p| return p;
        }
        if (self.dynamic_pipelines.unary_elementwise.get(key_base)) |p| return p;

        var name_buf: [96]u8 = undefined;
        const op_name: []const u8 = @tagName(unary_op);
        const base_name: []const u8 = if (src_type == dst_type)
            try dynamicName(name_buf[0..], "{s}_{s}", .{ op_name, src_name })
        else
            try dynamicName(name_buf[0..], "{s}_{s}_{s}", .{ op_name, src_name, dst_name });

        var shader_buf: [112]u8 = undefined;
        const shader_name: []const u8 = if (want_rte)
            try dynamicName(shader_buf[0..], "{s}_rte", .{base_name})
        else
            base_name;

        const chosen_name: []const u8 = blk: {
            if (deviceHasShader(dev, shader_name)) break :blk shader_name;
            if (want_rte and deviceHasShader(dev, base_name)) break :blk base_name;
            break :blk "";
        };
        if (chosen_name.len == 0) return null;

        var final_key = key_base_struct;
        final_key.used_rte = @intFromBool(want_rte and std.mem.eql(u8, chosen_name, shader_name));
        const key: u64 = @bitCast(final_key);

        var spec = shader.SpecializationConstants.init(self.allocator);
        defer spec.deinit();

        return try self.ensureCachedDynamicPipeline(
            dev,
            &self.dynamic_pipelines.unary_elementwise,
            key,
            .{
                .pipeline_name = chosen_name,
                .shader_name = chosen_name,
                .push_constant_size = @sizeOf(push_constants.OpUnaryPushConstants),
                .parameter_count = 2,
                .wg_denoms = .{ 512, 1, 1 },
                .alignment = 1,
            },
            spec,
        );
    }

    /// Get (or create) an elementwise unary pipeline (GGML_OP_UNARY sub-ops).
    ///
    /// This is used to implement GGML_OP_UNARY sub-ops by dispatching the corresponding
    /// vendored shader (e.g. `relu_f16`, `tanh_f32`, `exp_f16_rte`).
    ///
    /// Ported conceptually from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp:
    /// `CREATE_UNARY` shader naming and caching.
    pub fn getPipelineForUnaryElementwise(
        self: *PipelineRegistry,
        unary_op: ops.GgmlUnaryOp,
        src_type: ops.GgmlType,
        dst_type: ops.GgmlType,
    ) ?*pipeline.VkPipeline {
        return self.getEnsuredPipeline(
            ensureUnaryElementwisePipeline,
            .{ unary_op, src_type, dst_type },
            "Failed to ensure unary elementwise pipeline {s} for {s}->{s}: {}",
            .{ @tagName(unary_op), typeToName(src_type), typeToName(dst_type) },
        );
    }

    fn getRowsPipelineName(buf: []u8, src_type: ops.GgmlType, dst_type: ops.GgmlType) DynamicPipelineCreateError!?[]const u8 {
        // Vendor shader naming patterns present in vendored shader pack:
        // - float src:
        //     get_rows_f32
        //     get_rows_f16
        //     get_rows_f16_f32
        //     get_rows_f32_f32
        // - quant src:
        //     get_rows_q4_k
        //     get_rows_q4_k_f32
        // We select based on dst_type to avoid mismatches.
        const src_name = supportedTypeName(src_type) orelse return null;

        // Vendor exposes only this integer route: I32 table, I32 indices, I32 output.
        if (src_type == .i32) {
            return if (dst_type == .i32) "get_rows_i32" else null;
        }

        if (dst_type == .f32) {
            if (src_type == .f32) {
                return "get_rows_f32_f32";
            }
            return try dynamicName(buf, "get_rows_{s}_f32", .{src_name});
        }

        if (dst_type != .f16) return null;

        // Default to non-_f32 variant.
        return switch (src_type) {
            .f32 => "get_rows_f32",
            .f16 => "get_rows_f16",
            .bf16 => "get_rows_bf16",
            else => try dynamicName(buf, "get_rows_{s}", .{src_name}),
        };
    }

    /// Get pipeline for flash attention
    pub fn getPipelineForFlashAttn(
        self: *const PipelineRegistry,
        kv_type: ops.GgmlType,
    ) ?*pipeline.VkPipeline {
        return self.lookupTypedPipeline(kv_type, flash_attn_pipeline_lookup_specs[0..]);
    }

    pub fn getOrCreateFlashAttnPipeline(
        self: *PipelineRegistry,
        kv_type: ops.GgmlType,
        hsk: u32,
        hsv: u32,
        n: u32,
        kv: u32,
        f32acc: bool,
    ) ?*pipeline.VkPipeline {
        return self.getEnsuredPipeline(
            ensureFlashAttnPipeline,
            .{ kv_type, hsk, hsv, n, kv, f32acc },
            "Failed to ensure flash_attn pipeline for kv={s} hsk={d} hsv={d}: {}",
            .{ typeToName(kv_type), hsk, hsv },
        );
    }

    fn ensureFlashAttnPipeline(
        self: *PipelineRegistry,
        dev: *device_mod.VkDevice,
        kv_type: ops.GgmlType,
        hsk: u32,
        hsv: u32,
        n: u32,
        kv: u32,
        f32acc: bool,
    ) DynamicPipelineCreateError!?*pipeline.VkPipeline {
        const sel = resolveFlashAttnShader(dev, kv_type, hsk, hsv, n, f32acc, deviceHasShader) orelse return null;
        const clamp: u1 = @intFromBool((kv % sel.bc) != 0);
        const key: u64 = @bitCast(FlashAttnKey{
            .kv_type = @intCast(@backingInt(kv_type)),
            .hsk = @intCast(hsk),
            .hsv = @intCast(hsv),
            .clamp = clamp,
            .use_cm1 = @intFromBool(sel.use_cm1),
            .use_f16acc = @intFromBool(sel.use_f16acc),
            .br = @intCast(sel.br),
            .d_split = @intCast(sel.d_split),
        });
        if (self.dynamic_pipelines.flash_attn.get(key)) |existing| return existing;

        const wg_size: u32 = 128;
        var name_buf: [128]u8 = undefined;
        const pipeline_name = try dynamicName(
            name_buf[0..],
            "{s}_h{d}_v{d}_c{d}",
            .{ sel.shader_name, hsk, hsv, clamp },
        );
        var spec = shader.SpecializationConstants.init(self.allocator);
        defer spec.deinit();
        spec.appendSlice(&.{ wg_size, sel.br, sel.bc, hsk, hsv, clamp, sel.d_split }) catch return error.OutOfMemory;

        const required_sg: u32 = if (sel.use_cm1 and dev.canRequireSubgroupSize(dev.subgroup_size)) dev.subgroup_size else 0;
        return try self.ensureCachedDynamicPipeline(
            dev,
            &self.dynamic_pipelines.flash_attn,
            key,
            .{
                .pipeline_name = pipeline_name,
                .shader_name = sel.shader_name,
                .push_constant_size = @sizeOf(push_constants.FlashAttnPushConstants),
                .parameter_count = 6,
                .wg_denoms = .{ sel.br, 1, 1 },
                .alignment = 1,
                .disable_robustness = true,
                .require_full_subgroups = sel.use_cm1,
                .required_subgroup_size = required_sg,
            },
            spec,
        );
    }

    /// Get pipeline for matmul split-K reduction (`split_k_reduce.spv`).
    pub fn getPipelineForMulMatSplitKReduce(
        self: *const PipelineRegistry,
    ) ?*pipeline.VkPipeline {
        return self.pipelines.pipeline_matmul_split_k_reduce;
    }

    /// Get pipeline for general operation (fallback)
    pub fn getPipelineForOp(
        self: *const PipelineRegistry,
        op: ops.GgmlOp,
        src_type: ops.GgmlType,
    ) ?*pipeline.VkPipeline {
        if (op == .tri) {
            return switch (src_type) {
                .f32 => self.pipelines.pipeline_tri_f32,
                .f16 => self.pipelines.pipeline_tri_f16,
                else => null,
            };
        }

        if (src_type != .f32) return null;

        return self.lookupFixedPipeline(op, general_op_pipeline_lookup_specs[0..]);
    }

    pub fn getOrCreateSolveTriPipeline(
        self: *PipelineRegistry,
        n: u32,
        k: u32,
    ) ?*pipeline.VkPipeline {
        return self.getEnsuredPipeline(
            ensureSolveTriPipeline,
            .{ n, k },
            "Failed to ensure solve_tri pipeline for N={d} K={d}: {}",
            .{ n, k },
        );
    }

    fn ensureSolveTriPipeline(
        self: *PipelineRegistry,
        dev: *device_mod.VkDevice,
        n: u32,
        k: u32,
    ) DynamicPipelineCreateError!?*pipeline.VkPipeline {
        if (n == 0 or k == 0) return null;
        if (self.dynamic_pipelines.solve_tri.get(solveTriPipelineKey(n, k))) |existing| {
            return existing;
        }

        const max_workgroup_size = @as(u32, 1) << @intCast(dev.max_workgroup_size_log2);
        if (k > max_workgroup_size) return null;

        const shared_bytes_per_row = (@as(u64, n) + k) * @sizeOf(f32);
        const batch_n_u64 = @as(u64, dev.properties.limits.max_compute_shared_memory_size) / shared_bytes_per_row;
        if (batch_n_u64 == 0) return null;
        const batch_n: u32 = @intCast(batch_n_u64);

        const target_block: u32 = @max(@as(u32, 128), k);
        const block_size: u32 = std.math.ceilPowerOfTwo(u32, target_block) catch return null;
        if (block_size > max_workgroup_size) return null;

        var name_buf: [96]u8 = undefined;
        const pipeline_name = try dynamicName(name_buf[0..], "solve_tri_f32_{d}_{d}", .{ n, k });

        var spec = shader.SpecializationConstants.init(self.allocator);
        defer spec.deinit();
        spec.appendSlice(&.{ 0, n, k, batch_n, block_size }) catch return error.OutOfMemory;

        return try self.ensureCachedDynamicPipeline(
            dev,
            &self.dynamic_pipelines.solve_tri,
            solveTriPipelineKey(n, k),
            .{
                .pipeline_name = pipeline_name,
                .shader_name = "solve_tri_f32",
                .push_constant_size = @sizeOf(push_constants.OpBinaryPushConstants),
                .parameter_count = 3,
                .wg_denoms = .{ 1, 1, 1 },
                .alignment = 1,
                .disable_robustness = true,
            },
            spec,
        );
    }

    pub fn getOrCreateArgsortPipeline(
        self: *PipelineRegistry,
        ncols_padded_log2: u32,
    ) ?*pipeline.VkPipeline {
        return self.getEnsuredPipeline(
            ensureArgsortPipeline,
            .{ncols_padded_log2},
            "Failed to ensure argsort pipeline for log2={d}: {}",
            .{ncols_padded_log2},
        );
    }

    fn ensureArgsortPipeline(
        self: *PipelineRegistry,
        dev: *device_mod.VkDevice,
        ncols_padded_log2: u32,
    ) DynamicPipelineCreateError!?*pipeline.VkPipeline {
        if (ncols_padded_log2 >= 32) return null;

        if (self.dynamic_pipelines.argsort.get(ncols_padded_log2)) |pipeline_ptr| {
            return pipeline_ptr;
        }

        if (ncols_padded_log2 > dev.max_workgroup_size_log2) return null;

        const block_size: u32 = @as(u32, 1) << @intCast(ncols_padded_log2);
        if ((2 * @sizeOf(i32) * block_size) > dev.properties.limits.max_compute_shared_memory_size) {
            return null;
        }

        var name_buf: [64]u8 = undefined;
        const pipeline_name = try dynamicName(name_buf[0..], "argsort_f32_{d}", .{ncols_padded_log2});

        var spec = shader.SpecializationConstants.init(self.allocator);
        defer spec.deinit();
        spec.appendSlice(&[_]u32{ block_size, ncols_padded_log2 }) catch return error.OutOfMemory;

        return try self.ensureCachedDynamicPipeline(
            dev,
            &self.dynamic_pipelines.argsort,
            ncols_padded_log2,
            .{
                .pipeline_name = pipeline_name,
                .shader_name = "argsort_f32",
                .push_constant_size = @sizeOf(push_constants.OpArgsortPushConstants),
                .parameter_count = 3,
                .wg_denoms = .{ block_size, 1, 1 },
                .alignment = 1,
                .disable_robustness = true,
            },
            spec,
        );
    }

    pub fn getOrCreateArgsortLargePipeline(
        self: *PipelineRegistry,
        pipeline_log2: u32,
    ) ?*pipeline.VkPipeline {
        return self.getEnsuredPipeline(
            ensureArgsortLargePipeline,
            .{pipeline_log2},
            "Failed to ensure large argsort pipeline for log2={d}: {}",
            .{pipeline_log2},
        );
    }

    fn ensureArgsortLargePipeline(
        self: *PipelineRegistry,
        dev: *device_mod.VkDevice,
        pipeline_log2: u32,
    ) DynamicPipelineCreateError!?*pipeline.VkPipeline {
        if (pipeline_log2 >= constants.NUM_ARGSORT_PIPELINES) return null;
        if (!dev.vulkan_memory_model) return null;

        if (self.dynamic_pipelines.argsort_large.get(pipeline_log2)) |pipeline_ptr| {
            return pipeline_ptr;
        }

        var block_size: u32 = @as(u32, 1) << @intCast(@min(pipeline_log2, dev.max_workgroup_size_log2));
        const wg_unroll_factor: u32 = if (block_size > 1) 2 else 1;
        block_size /= wg_unroll_factor;

        var name_buf: [80]u8 = undefined;
        const pipeline_name = try dynamicName(name_buf[0..], "argsort_large_f32_{d}", .{pipeline_log2});

        var spec = shader.SpecializationConstants.init(self.allocator);
        defer spec.deinit();
        spec.appendSlice(&[_]u32{ block_size, wg_unroll_factor }) catch return error.OutOfMemory;

        return try self.ensureCachedDynamicPipeline(
            dev,
            &self.dynamic_pipelines.argsort_large,
            pipeline_log2,
            .{
                .pipeline_name = pipeline_name,
                .shader_name = "argsort_large_f32",
                .push_constant_size = @sizeOf(push_constants.OpArgsortPushConstants),
                .parameter_count = 3,
                .wg_denoms = .{ block_size * wg_unroll_factor, 1, 1 },
                .alignment = 1,
                .disable_robustness = true,
            },
            spec,
        );
    }

    pub fn getOrCreateTopKPipeline(
        self: *PipelineRegistry,
        pipeline_log2: u32,
    ) ?*pipeline.VkPipeline {
        return self.getEnsuredPipeline(
            ensureTopKPipeline,
            .{pipeline_log2},
            "Failed to ensure topk pipeline for log2={d}: {}",
            .{pipeline_log2},
        );
    }

    fn ensureTopKPipeline(
        self: *PipelineRegistry,
        dev: *device_mod.VkDevice,
        pipeline_log2: u32,
    ) DynamicPipelineCreateError!?*pipeline.VkPipeline {
        if (pipeline_log2 >= constants.NUM_TOPK_PIPELINES) return null;

        if (self.dynamic_pipelines.topk.get(pipeline_log2)) |pipeline_ptr| {
            return pipeline_ptr;
        }

        if (pipeline_log2 > dev.max_workgroup_size_log2) return null;

        const block_size: u32 = @as(u32, 1) << @intCast(pipeline_log2);
        const max_shared_memory = dev.properties.limits.max_compute_shared_memory_size;

        var name_buf: [64]u8 = undefined;
        const pipeline_name = try dynamicName(name_buf[0..], "topk_f32_{d}", .{pipeline_log2});

        const subgroup_size = dev.subgroup_size;
        const nary_shared_memory: u64 = 2 * @sizeOf(i32) * @as(u64, block_size) +
            @sizeOf(i32) * @as(u64, subgroup_size) +
            2 * @sizeOf(i32) +
            2 * @sizeOf(i32) * @as(u64, block_size / @max(subgroup_size, 1));

        if (dev.subgroup_arithmetic and
            dev.subgroup_require_full_support and
            dev.subgroup_shuffle and
            dev.subgroup_ballot and
            nary_shared_memory <= max_shared_memory and
            (!dev.subgroup_size_control or dev.canRequireSubgroupSize(subgroup_size)) and
            dev.fitsComputeWorkgroupX(block_size, subgroup_size))
        {
            var spec = shader.SpecializationConstants.init(self.allocator);
            defer spec.deinit();
            spec.appendSlice(&[_]u32{ block_size, subgroup_size, dev.subgroup_size_log2 }) catch {
                return error.OutOfMemory;
            };

            return try self.ensureCachedDynamicPipeline(
                dev,
                &self.dynamic_pipelines.topk,
                pipeline_log2,
                .{
                    .pipeline_name = pipeline_name,
                    .shader_name = "topk_nary_search_f32",
                    .push_constant_size = @sizeOf(push_constants.OpTopkPushConstants),
                    .parameter_count = 2,
                    .wg_denoms = .{ block_size, 1, 1 },
                    .alignment = 1,
                    .disable_robustness = true,
                    .require_full_subgroups = true,
                    .required_subgroup_size = if (dev.canRequireSubgroupSize(subgroup_size)) subgroup_size else 0,
                },
                spec,
            );
        }

        if ((2 * @sizeOf(i32) * @as(u64, block_size)) > max_shared_memory) {
            return null;
        }

        var spec = shader.SpecializationConstants.init(self.allocator);
        defer spec.deinit();
        spec.appendSlice(&[_]u32{ block_size, pipeline_log2 }) catch return error.OutOfMemory;

        return try self.ensureCachedDynamicPipeline(
            dev,
            &self.dynamic_pipelines.topk,
            pipeline_log2,
            .{
                .pipeline_name = pipeline_name,
                .shader_name = "topk_argsort_f32",
                .push_constant_size = @sizeOf(push_constants.OpTopkPushConstants),
                .parameter_count = 2,
                .wg_denoms = .{ block_size, 1, 1 },
                .alignment = 1,
                .disable_robustness = true,
            },
            spec,
        );
    }

    pub fn getOrCreateTopkMoePipeline(
        self: *PipelineRegistry,
        pipeline_log2: u32,
        mode: ops.TopkMoeMode,
    ) ?*pipeline.VkPipeline {
        return self.getEnsuredPipeline(
            ensureTopkMoePipeline,
            .{ pipeline_log2, mode },
            "Failed to ensure topk_moe pipeline for log2={d} mode={s}: {}",
            .{ pipeline_log2, @tagName(mode) },
        );
    }

    fn ensureTopkMoePipeline(
        self: *PipelineRegistry,
        dev: *device_mod.VkDevice,
        pipeline_log2: u32,
        mode: ops.TopkMoeMode,
    ) DynamicPipelineCreateError!?*pipeline.VkPipeline {
        if (pipeline_log2 >= constants.NUM_TOPK_MOE_PIPELINES) return null;
        if (!dev.subgroup_arithmetic or !dev.subgroup_shuffle or !dev.subgroup_require_full_support) {
            return null;
        }

        const key = topkMoePipelineKey(pipeline_log2, mode);
        if (self.dynamic_pipelines.topk_moe.get(key)) |pipeline_ptr| {
            return pipeline_ptr;
        }

        const subgroup_size = dev.subgroup_size;
        if (dev.subgroup_size_control and !dev.canRequireSubgroupSize(subgroup_size)) {
            return null;
        }
        const n_experts: u32 = @as(u32, 1) << @intCast(pipeline_log2);
        const with_norm: u32 = if (mode == .early_softmax_norm) 1 else 0;
        const late_softmax: u32 = if (mode == .late_softmax) 1 else 0;

        var name_buf: [96]u8 = undefined;
        const pipeline_name = try dynamicName(
            name_buf[0..],
            "topk_moe_f32_{s}_{d}",
            .{ topkMoeModeSuffix(mode), pipeline_log2 },
        );

        var spec = shader.SpecializationConstants.init(self.allocator);
        defer spec.deinit();
        spec.appendSlice(&[_]u32{ subgroup_size, n_experts, with_norm, late_softmax }) catch {
            return error.OutOfMemory;
        };

        return try self.ensureCachedDynamicPipeline(
            dev,
            &self.dynamic_pipelines.topk_moe,
            key,
            .{
                .pipeline_name = pipeline_name,
                .shader_name = "topk_moe_f32",
                .push_constant_size = @sizeOf(push_constants.OpTopkMoePushConstants),
                .parameter_count = 3,
                .wg_denoms = .{ 1, 1, 1 },
                .alignment = 1,
                .disable_robustness = true,
                .require_full_subgroups = true,
                .required_subgroup_size = if (dev.canRequireSubgroupSize(subgroup_size)) subgroup_size else 0,
            },
            spec,
        );
    }

    fn buildStaticPipelineSpecialization(
        self: *PipelineRegistry,
        dev: *const device_mod.VkDevice,
        specialization: StaticPipelineSpecialization,
    ) !shader.SpecializationConstants {
        var spec = shader.SpecializationConstants.init(self.allocator);

        switch (specialization) {
            .none => {},
            .u32 => |value| try spec.append(value),
            .pair => |value| try spec.appendSlice(value[0..]),
            .rms_norm_block_size => |block_size| try spec.appendSlice(&.{
                0,
                0,
                0,
                block_size,
                @intFromBool(dev.kernel.rms_unroll orelse dev.subgroup_arithmetic),
            }),
            .rms_norm_mul_block_size => |block_size| try spec.appendSlice(&.{
                0,
                1,
                0,
                block_size,
                @intFromBool(dev.kernel.rms_unroll orelse dev.subgroup_arithmetic),
            }),
            .cumsum => try spec.appendSlice(&.{ 256, dev.subgroup_size }),
            .subgroup_size => try spec.append(@as(u32, @intCast(dev.subgroup_size))),
        }

        return spec;
    }

    fn createFixedPipelineSlot(
        self: *PipelineRegistry,
        dev: *device_mod.VkDevice,
        slot: *?*pipeline.VkPipeline,
        pipeline_name: []const u8,
        shader_data: shader.ShaderData,
        push_constant_size: u32,
        parameter_count: u32,
        wg_denoms: [3]u32,
        alignment: u32,
        disable_robustness: bool,
        require_full_subgroups: bool,
        required_subgroup_size: u32,
        specialization: StaticPipelineSpecialization,
    ) bool {
        if (slot.* != null) return false;

        const pipeline_ptr = self.createPipelinePtr(
            pipeline_name,
            push_constant_size,
            parameter_count,
            wg_denoms,
            alignment,
        ) catch {
            std.log.warn("Failed to allocate {s} pipeline", .{pipeline_name});
            return false;
        };
        var transferred = false;
        defer if (!transferred) pipeline_ptr.deinit(dev, self.allocator);

        var specializations = self.buildStaticPipelineSpecialization(dev, specialization) catch |err| {
            std.log.warn("Failed to build specialization constants for {s}: {}", .{ pipeline_name, err });
            return false;
        };
        defer specializations.deinit();

        pipeline.create_pipeline_from_shader(
            dev,
            pipeline_ptr,
            pipeline_name,
            shader_data,
            parameter_count,
            push_constant_size,
            wg_denoms,
            specializations,
            alignment,
            disable_robustness,
            require_full_subgroups,
            required_subgroup_size,
            self.allocator,
        ) catch |err| {
            std.log.warn("Failed to create {s} pipeline: {}", .{ pipeline_name, err });
            return false;
        };

        if (!pipeline_ptr.initialized or pipeline_ptr.pipeline == .null_handle) {
            return false;
        }

        slot.* = pipeline_ptr;
        transferred = true;
        return true;
    }

    fn resolveDeviceShaderName(dev: *const device_mod.VkDevice, shader_names: ResolvedShaderNames) ?[]const u8 {
        // A direct base-name override is an explicit profile choice and takes
        // precedence over the automatic RTE variant selection.
        if (dev.kernel.shaderFor(shader_names.base)) |selected_name| {
            return if (dev.getShader(selected_name) != null) selected_name else null;
        }

        if (shader_names.rte) |rte_name| {
            if (dev.float_controls_rte_fp16) {
                const selected_name = dev.kernel.shaderFor(rte_name) orelse rte_name;
                if (dev.getShader(selected_name) != null) return selected_name;
            }
        }

        if (dev.getShader(shader_names.base) != null) {
            return shader_names.base;
        }

        return null;
    }

    fn resolveStaticShaderData(
        dev: *const device_mod.VkDevice,
        source: pipeline_specs.StaticPipelineSource,
        requested_name: []const u8,
    ) ?shader.ShaderData {
        if (dev.kernel.shaderFor(requested_name)) |selected_name| {
            if (dev.getShader(selected_name)) |selected| return selected;
            if (source == .embedded) {
                const blob = embedded.getShader(selected_name) orelse return null;
                return .{ .name = blob.name, .data = blob.data, .entrypoint = blob.entrypoint };
            }
            return null;
        }

        if (source == .embedded) {
            if (dev.external_shaders.get(requested_name)) |external| return external;
            const blob = embedded.getShader(requested_name) orelse return null;
            return .{ .name = blob.name, .data = blob.data, .entrypoint = blob.entrypoint };
        }

        return dev.getShader(requested_name);
    }

    fn loadStaticPipelineSpec(
        self: *PipelineRegistry,
        dev: *device_mod.VkDevice,
        comptime spec: StaticPipelineSpec,
    ) bool {
        const shader_name = spec.shader_name orelse spec.pipeline_name;
        const shader_data = resolveStaticShaderData(dev, spec.source, shader_name) orelse return false;

        return self.createFixedPipelineSlot(
            dev,
            &@field(self.pipelines, spec.slot_field),
            spec.pipeline_name,
            shader_data,
            spec.push_constant_size,
            spec.parameter_count,
            spec.wg_denoms,
            spec.alignment,
            spec.disable_robustness,
            spec.require_full_subgroups,
            if (spec.specialization == .cumsum) dev.subgroup_size else spec.required_subgroup_size,
            spec.specialization,
        );
    }

    fn loadStaticPipelineSpecs(
        self: *PipelineRegistry,
        dev: *device_mod.VkDevice,
        comptime specs: []const StaticPipelineSpec,
    ) usize {
        var loaded_count: usize = 0;

        inline for (specs) |spec| {
            if (self.loadStaticPipelineSpec(dev, spec)) {
                loaded_count += 1;
            }
        }

        return loaded_count;
    }

    fn loadResolvedDevicePipelineSpec(
        self: *PipelineRegistry,
        dev: *device_mod.VkDevice,
        comptime spec: ResolvedDevicePipelineSpec,
    ) bool {
        const shader_name = resolveDeviceShaderName(dev, spec.shader_names) orelse return false;
        const shader_data = dev.getShader(shader_name) orelse return false;

        return self.createFixedPipelineSlot(
            dev,
            &@field(self.pipelines, spec.slot_field),
            shader_name,
            shader_data,
            spec.push_constant_size,
            spec.parameter_count,
            spec.wg_denoms,
            spec.alignment,
            spec.disable_robustness,
            spec.require_full_subgroups,
            spec.required_subgroup_size,
            spec.specialization,
        );
    }

    fn loadResolvedDevicePipelineSpecs(
        self: *PipelineRegistry,
        dev: *device_mod.VkDevice,
        comptime specs: []const ResolvedDevicePipelineSpec,
    ) usize {
        var loaded_count: usize = 0;

        inline for (specs) |spec| {
            if (self.loadResolvedDevicePipelineSpec(dev, spec)) {
                loaded_count += 1;
            }
        }

        return loaded_count;
    }

    fn pipelineLoadConditionMet(dev: *const device_mod.VkDevice, comptime condition: PipelineLoadCondition) bool {
        return switch (condition) {
            .always => true,
            .multi_add_shader_available => deviceHasShader(dev, "multi_add_f32"),
            .fp16_supported => dev.fp16,
            .cumsum_supported => deviceHasShader(dev, "cumsum_f32") and
                dev.subgroup_arithmetic and dev.subgroup_require_full_support and
                dev.subgroup_size_control and
                dev.subgroup_size >= dev.subgroup_min_size and
                dev.subgroup_size <= dev.subgroup_max_size and
                dev.subgroup_size > 0 and dev.subgroup_size <= 256 and
                256 % dev.subgroup_size == 0 and
                dev.properties.limits.max_compute_work_group_invocations >= 256 and
                dev.properties.limits.max_compute_work_group_size[0] >= 256,
            .rms_subgroups => rmsNormSubgroupsSupported(dev),
        };
    }

    fn loadPipelineGroup(
        self: *PipelineRegistry,
        dev: *device_mod.VkDevice,
        comptime group: PipelineLoadGroup,
    ) usize {
        if (group.debug_log) |message| {
            std.log.debug("{s}", .{message});
        }

        if (!pipelineLoadConditionMet(dev, group.condition)) {
            if (group.unmet_condition_warning) |message| {
                std.log.warn("{s}", .{message});
            }
            return 0;
        }

        return switch (group.specs) {
            .static => |specs| self.loadStaticPipelineSpecs(dev, specs),
            .resolved => |specs| self.loadResolvedDevicePipelineSpecs(dev, specs),
        };
    }

    // ========================================================================
    // Pipeline Loading
    // ========================================================================

    /// Load all shaders and create pipelines
    ///
    /// This function initializes all compute pipelines from SPIR-V shader bytecode.
    /// The shaders can be:
    /// 1. Embedded at compile time (preferred for production)
    /// 2. Loaded from disk at runtime (for development/testing)
    /// 3. Registered dynamically via the shader registry
    ///
    /// Pipeline creation follows the vendor pattern:
    /// - Subgroup size calculation based on device limits and profile
    /// - Warptile specialization constants for matmul variants
    /// - L/M/S pipeline variants for different problem sizes
    pub fn loadShaders(self: *PipelineRegistry) !void {
        if (self.initialized) return;

        const dev = self.device orelse {
            std.log.warn("loadShaders: No device set, cannot load pipelines", .{});
            self.initialized = true;
            return;
        };

        const vkd = dev.vkd orelse {
            std.log.warn("loadShaders: No device wrapper, cannot load pipelines", .{});
            self.initialized = true;
            return;
        };

        // =====================================================================
        // Load Embedded Shaders
        // =====================================================================
        // Load shaders from embedded SPIR-V bytecode compiled at build time.

        var loaded_count: usize = 0;
        inline for (load_groups) |group| {
            loaded_count += self.loadPipelineGroup(dev, group);
        }

        // =====================================================================
        // Mat-Mat (GEMM) Pipelines for f16 and f32
        // =====================================================================
        // These are created on-demand from vendored shaders.
        // The vendor creates small/medium/large variants based on matrix size thresholds.

        // Load only the matrix families requested by the resolved device profile.
        if (dev.kernel.matmul_f16 orelse dev.fp16) {
            loaded_count += self.loadMatmulF16Pipelines(dev);
        }

        // f32 mat-mat pipelines.
        // Prefer the exact vendored family that matches the current device path:
        // coopmat1 -> scalar/fp16 -> scalar/fp32.
        if (dev.kernel.matmul_f32) {
            var base_cm2_buf: [96]u8 = undefined;
            var base_cm1_buf: [96]u8 = undefined;
            var base_fp32_buf: [96]u8 = undefined;
            var aligned_cm2_buf: [128]u8 = undefined;
            var aligned_cm1_buf: [128]u8 = undefined;
            var aligned_fp32_buf: [128]u8 = undefined;
            if (resolveVendorF32MatmulShaderNames(dev, base_cm2_buf[0..], base_cm1_buf[0..], base_fp32_buf[0..], aligned_cm2_buf[0..], aligned_cm1_buf[0..], aligned_fp32_buf[0..])) |family| {
                loaded_count += self.loadMatmulF32Pipelines(dev, family);
            }
            loaded_count += self.loadTypedMatmulF32InputPipelines(dev);
            loaded_count += self.loadTypedMatmulQ8_1InputPipelines(dev);
        }

        // matmul_pipelines_f16 (_cm2) and matmul_id_pipelines* load lazily per family on first lookup.
        var bf16_base_cm2_buf: [96]u8 = undefined;
        var bf16_base_cm1_buf: [96]u8 = undefined;
        var bf16_base_fp32_buf: [96]u8 = undefined;
        var bf16_aligned_cm2_buf: [128]u8 = undefined;
        var bf16_aligned_cm1_buf: [128]u8 = undefined;
        var bf16_aligned_fp32_buf: [128]u8 = undefined;
        if (resolveVendorBf16MatmulShaderNames(dev, bf16_base_cm2_buf[0..], bf16_base_cm1_buf[0..], bf16_base_fp32_buf[0..], bf16_aligned_cm2_buf[0..], bf16_aligned_cm1_buf[0..], bf16_aligned_fp32_buf[0..])) |family| {
            loaded_count += self.loadMatmulBf16Pipelines(dev, family);
        }

        std.log.info("✅ Loaded {d} total pipelines (includes fusion)", .{loaded_count});

        // Log shader loading status
        const valid_shaders = embedded.validShaderCount();
        std.log.debug("loadShaders: Loaded {}/{} embedded shaders", .{ loaded_count, valid_shaders });
        if (dev.properties.device_name[0] != 0) {
            const name: []const u8 = std.mem.sliceTo(&dev.properties.device_name, 0);
            std.log.debug("  Device: {s}", .{name});
        }
        std.log.debug("  Subgroup size: {}", .{dev.subgroup_size});

        _ = vkd; // Will be used for more shader loading

        self.initialized = true;
    }

    /// Load shaders from a directory on disk
    ///
    /// This allows loading pre-compiled SPIR-V files from a directory.
    /// File naming convention: {op}_{type}.spv (e.g., add_f32_f32.spv)
    pub fn loadShadersFromDisk(self: *PipelineRegistry, shader_dir: []const u8) !void {
        var threaded: std.Io.Threaded = .init_single_threaded;
        const io = threaded.io();

        var dir = std.Io.Dir.cwd().openDir(io, shader_dir, .{ .iterate = true }) catch |err| {
            std.log.warn("Failed to open shader directory '{s}': {}", .{ shader_dir, err });
            return;
        };
        defer dir.close(io);

        var iter = dir.iterate();
        while (try iter.next(io)) |entry| {
            if (entry.kind != .file) continue;

            // Check for .spv extension
            if (!std.mem.endsWith(u8, entry.name, ".spv")) continue;

            // Strip .spv extension to get shader name
            const name_len = entry.name.len - 4;
            const shader_name = entry.name[0..name_len];

            // Read from the provided directory handle so loading does not depend on cwd.
            const spv_data = dir.readFileAlloc(io, entry.name, self.allocator, @fromBackingInt(@intCast(1024 * 1024))) catch |err| {
                std.log.warn("Failed to read shader '{s}': {}", .{ entry.name, err });
                continue;
            };

            const shader_data = shader.ShaderData{
                .name = shader_name,
                .data = spv_data,
                .entrypoint = "main",
            };

            shader_data.isValidSpirV() catch |err| {
                std.log.warn("Failed to validate shader '{s}': {}", .{ entry.name, err });
                self.allocator.free(spv_data);
                continue;
            };

            const name_owned = self.allocator.dupe(u8, shader_name) catch |err| {
                std.log.warn("Failed to own shader name '{s}': {}", .{ shader_name, err });
                self.allocator.free(spv_data);
                continue;
            };

            // Register shader and transfer ownership of loaded bytes into the registry.
            self.shaders.registerOwnedTake(name_owned, spv_data, shader_data.entrypoint) catch |err| {
                std.log.warn("Failed to register shader '{s}': {}", .{ shader_name, err });
                continue;
            };

            std.log.debug("Loaded shader: {s}", .{shader_name});
        }
    }

    /// Register a single shader from embedded SPIR-V data
    /// Use this to register shaders compiled at build time.
    pub fn registerShader(
        self: *PipelineRegistry,
        name: []const u8,
        spv_data: []const u8,
        entrypoint: []const u8,
    ) !void {
        try self.shaders.register(name, spv_data, entrypoint);
    }
};

fn assertStructFieldType(comptime T: type, comptime field_name: []const u8, comptime expected_type: type) void {
    if (!@hasField(T, field_name)) {
        @compileError(std.fmt.comptimePrint("{s} is missing field '{s}'", .{ @typeName(T), field_name }));
    }
    if (@FieldType(T, field_name) != expected_type) {
        @compileError(std.fmt.comptimePrint(
            "{s}.{s} expected type {s}, found {s}",
            .{ @typeName(T), field_name, @typeName(expected_type), @typeName(@FieldType(T, field_name)) },
        ));
    }
}

fn validateFixedLookupSpecs(comptime specs: anytype) void {
    inline for (specs) |spec| {
        assertStructFieldType(Pipelines, spec.slot_field, ?*pipeline.VkPipeline);
    }
}

fn validateBinaryLookupSpecs(comptime specs: []const pipeline_specs.BinaryPipelineLookupSpec) void {
    inline for (specs) |spec| {
        assertStructFieldType(Pipelines, spec.f32_slot_field, ?*pipeline.VkPipeline);
        if (spec.f16_slot_field) |field_name| {
            assertStructFieldType(Pipelines, field_name, ?*pipeline.VkPipeline);
        }
    }
}

fn validateStaticPipelineSpecs(comptime specs: anytype) void {
    inline for (specs) |spec| {
        assertStructFieldType(Pipelines, spec.slot_field, ?*pipeline.VkPipeline);
    }
}

fn validateResolvedPipelineSpecs(comptime specs: anytype) void {
    inline for (specs) |spec| {
        assertStructFieldType(Pipelines, spec.slot_field, ?*pipeline.VkPipeline);
    }
}

fn validateMatmulLoadSpecs(comptime specs: anytype) void {
    inline for (specs) |spec| {
        assertStructFieldType(pipeline.VkMatmulPipeline, spec.slot_field, ?*pipeline.VkPipeline);
    }
}

fn validateTypedMatmulLoadSpecs(comptime specs: []const TypedMatmulLoadSpec) void {
    inline for (specs) |spec| {
        assertStructFieldType(MatmulPipelines, spec.family_field, pipeline.VkMatmulPipeline);
        assertStructFieldType(pipeline.VkMatmulPipeline, spec.slot_field, ?*pipeline.VkPipeline);
    }
}

fn validateMatmulPipelineFieldSpecs(comptime specs: anytype) void {
    inline for (specs) |spec| {
        assertStructFieldType(MatmulPipelines, spec.slot_field, pipeline.VkMatmulPipeline);
    }
}

fn validateDynamicPipelineMapFieldSpecs(comptime specs: anytype) void {
    inline for (specs) |spec| {
        assertStructFieldType(DynamicPipelines, spec.field_name, std.AutoHashMap(spec.key_type, *pipeline.VkPipeline));
    }
}

fn validateTypePipelineLookupSpecs(comptime specs: []const TypePipelineLookupSpec) void {
    inline for (specs) |spec| {
        assertStructFieldType(Pipelines, spec.slot_field, ?*pipeline.VkPipeline);
    }
}

comptime {
    @setEvalBranchQuota(20_000);
    validateStaticPipelineSpecs(all_static_pipeline_specs);
    validateResolvedPipelineSpecs(resolved_device_pipeline_specs);
    validateStaticPipelineSpecs(runtime_destroy_pipeline_specs);
    validateStaticPipelineSpecs(copy_pipeline_specs);
    validateBinaryLookupSpecs(binary_pipeline_lookup_specs[0..]);
    validateFixedLookupSpecs(unary_pipeline_lookup_specs);
    validateFixedLookupSpecs(norm_pipeline_lookup_specs);
    validateFixedLookupSpecs(attention_pipeline_lookup_specs);
    validateTypePipelineLookupSpecs(flash_attn_pipeline_lookup_specs[0..]);
    validateFixedLookupSpecs(general_op_pipeline_lookup_specs);
    validateDynamicPipelineMapFieldSpecs(dynamic_pipeline_map_field_specs);
    validateMatmulPipelineFieldSpecs(matmul_pipeline_field_specs);
    validateMatmulLoadSpecs(matmul_f16_load_specs);
    validateMatmulLoadSpecs(matmul_f32_load_specs);
    validateMatmulLoadSpecs(matmul_bf16_load_specs);
    validateTypedMatmulLoadSpecs(matmul_f32_input_load_specs[0..]);
    validateTypedMatmulLoadSpecs(matmul_f16_input_load_specs[0..]);
    validateTypedMatmulLoadSpecs(matmul_q8_1_input_load_specs[0..]);
    validateTypedMatmulLoadSpecs(matmul_id_f32_input_load_specs[0..]);
    validateTypedMatmulLoadSpecs(matmul_id_f16_input_load_specs[0..]);
    validateTypedMatmulLoadSpecs(matmul_id_q8_1_input_load_specs[0..]);
    validateTypedMatmulLoadSpecs(matmul_id_bf16_input_load_specs[0..]);
}

// ============================================================================
// Global Registry Access
// ============================================================================

/// Thread-local/context-local registry accessor
/// The registry is typically stored in the device or backend context
pub fn getRegistryFromContext(ctx: *graph.GraphComputeContext) ?*PipelineRegistry {
    const dev = ctx.device orelse return null;
    return &dev.pipeline_registry;
}

// ============================================================================
// Tests
// ============================================================================

test "binaryOpPipelineName" {
    var buf: [64]u8 = undefined;

    const name1 = binaryOpPipelineName(&buf, .add, .f32, .f32, .f32);
    try std.testing.expectEqualStrings("add_f32_f32_f32", name1);

    const name2 = binaryOpPipelineName(&buf, .mul, .f16, .f32, .f32);
    try std.testing.expectEqualStrings("mul_f16_f32_f32", name2);

    const name3 = binaryOpPipelineName(&buf, .mul, .f32, .bf16, .f32);
    try std.testing.expectEqualStrings("mul_f32_bf16_f32", name3);
}

test "Qwen4 BF16 RHS MUL route is supported and its vendor shader is embedded" {
    try std.testing.expect(supportsBinaryElementwiseTypes(.mul, .f32, .bf16, .f32));
    try std.testing.expect(!supportsBinaryElementwiseTypes(.add, .f32, .bf16, .f32));
    try std.testing.expect(!supportsBinaryElementwiseTypes(.mul, .bf16, .f32, .f32));

    var registry = embedded_vendored.VendoredShaderRegistry.init(std.testing.allocator);
    defer registry.deinit();

    const shader_data = embedded_vendored.getShader(&registry, "mul_f32_bf16_f32") orelse return error.MissingShader;
    try std.testing.expect(shader_data.isValidSpirV());

    const rms_data = embedded_vendored.getShader(&registry, "rms_norm_f32") orelse return error.MissingShader;
    const rms_subgroup_data = embedded_vendored.getShader(&registry, "rms_norm_f32_subgroup") orelse return error.MissingShader;
    try std.testing.expect(rms_data.isValidSpirV());
    try std.testing.expect(rms_subgroup_data.isValidSpirV());
}

test "unaryOpPipelineName" {
    var buf: [64]u8 = undefined;

    const name1 = unaryOpPipelineName(&buf, .sqrt, .f32, .f32);
    try std.testing.expectEqualStrings("sqrt_f32", name1);

    const name2 = unaryOpPipelineName(&buf, .cpy, .f16, .f32);
    try std.testing.expectEqualStrings("cpy_f16_f32", name2);
}

test "opToName" {
    try std.testing.expectEqualStrings("add", opToName(.add));
    try std.testing.expectEqualStrings("mul_mat", opToName(.mul_mat));
    try std.testing.expectEqualStrings("rms_norm", opToName(.rms_norm));
}

test "typeToName" {
    try std.testing.expectEqualStrings("f32", typeToName(.f32));
    try std.testing.expectEqualStrings("f16", typeToName(.f16));
    try std.testing.expectEqualStrings("q4_0", typeToName(.q4_0));
    try std.testing.expectEqualStrings("q4_0_4_4", typeToName(.q4_0_4_4));
}

test "supportedTypeName" {
    try std.testing.expectEqualStrings("iq2_xs", supportedTypeName(.iq2_xs).?);
    try std.testing.expect(supportedTypeName(.f64) == null);
}

test "PipelineRegistry init/deinit" {
    const allocator = std.testing.allocator;
    var reg = PipelineRegistry.init(allocator, null);
    defer reg.deinit();

    try std.testing.expect(!reg.initialized);
    try std.testing.expect(reg.pipelines.pipeline_add_f32 == null);
}

test "PipelineRegistry lookup returns null when not loaded" {
    const allocator = std.testing.allocator;
    var reg = PipelineRegistry.init(allocator, null);
    defer reg.deinit();

    // Before loading shaders, all lookups return null
    try std.testing.expect(reg.getPipelineForBinaryOp(.add, .f32, .f32, .f32) == null);
    try std.testing.expect(reg.getPipelineForUnaryOp(.sqrt, .f32, .f32) == null);
    try std.testing.expect(reg.getPipelineForNormOp(.rms_norm, .f32, .f32) == null);
}

test "RMS norm selects vendor 128, 256, and 512 block sizes" {
    var width_128 = pipeline.VkPipeline{
        .name = "rms_norm_f32_128",
        .push_constant_size = 0,
        .parameter_count = 0,
        .wg_denoms = .{ 1, 1, 1 },
        .alignment = 1,
    };
    var width_256 = pipeline.VkPipeline{
        .name = "rms_norm_f32_256",
        .push_constant_size = 0,
        .parameter_count = 0,
        .wg_denoms = .{ 1, 1, 1 },
        .alignment = 1,
    };
    var width_512 = pipeline.VkPipeline{
        .name = "rms_norm_f32_512",
        .push_constant_size = 0,
        .parameter_count = 0,
        .wg_denoms = .{ 1, 1, 1 },
        .alignment = 1,
    };

    const pipelines: [3]?*pipeline.VkPipeline = .{ &width_128, &width_256, &width_512 };
    try std.testing.expectEqual(@as(?*pipeline.VkPipeline, &width_128), selectRmsNormPipeline(pipelines, 128));
    try std.testing.expectEqual(@as(?*pipeline.VkPipeline, &width_256), selectRmsNormPipeline(pipelines, 129));
    try std.testing.expectEqual(@as(?*pipeline.VkPipeline, &width_256), selectRmsNormPipeline(pipelines, 256));
    try std.testing.expectEqual(@as(?*pipeline.VkPipeline, &width_512), selectRmsNormPipeline(pipelines, 257));
    try std.testing.expectEqual(@as(?*pipeline.VkPipeline, null), selectRmsNormPipeline(.{ null, null, null }, 256));
}

test "RMS subgroup pipeline falls back to the regular module when unavailable" {
    var regular = pipeline.VkPipeline{
        .name = "rms_norm_f32_128",
        .push_constant_size = 0,
        .parameter_count = 0,
        .wg_denoms = .{ 1, 1, 1 },
        .alignment = 1,
    };
    var subgroup = pipeline.VkPipeline{
        .name = "rms_norm_f32_128_subgroup",
        .push_constant_size = 0,
        .parameter_count = 0,
        .wg_denoms = .{ 1, 1, 1 },
        .alignment = 1,
    };

    try std.testing.expectEqual(
        @as(?*pipeline.VkPipeline, &regular),
        selectRmsNormPipelineWithFallback(.{ null, null, null }, .{ &regular, null, null }, 128),
    );
    try std.testing.expectEqual(
        @as(?*pipeline.VkPipeline, &subgroup),
        selectRmsNormPipelineWithFallback(.{ &subgroup, null, null }, .{ &regular, null, null }, 128),
    );
}

test "RMS subgroup reduction respects capabilities and profile" {
    var dev = device_mod.VkDevice.init(std.testing.allocator, 0);
    dev.subgroup_arithmetic = true;
    try std.testing.expect(!rmsNormSubgroupsSupported(&dev));
    dev.subgroup_require_full_support = true;
    dev.kernel.rms_backends = .{ .base = true, .subgroup = true };
    try std.testing.expect(rmsNormSubgroupsSupported(&dev));
    dev.kernel.rms_backends = .{ .base = true };
    try std.testing.expect(!rmsNormSubgroupsSupported(&dev));
    dev.kernel.rms_backends = .{ .subgroup = true };
    dev.subgroup_arithmetic = false;
    try std.testing.expect(!rmsNormSubgroupsSupported(&dev));
}

test "RMS block specialization follows subgroup capability, not driver ID" {
    var registry = PipelineRegistry.init(std.testing.allocator, null);
    defer registry.deinit();
    var dev = try std.testing.allocator.create(device_mod.VkDevice);
    defer std.testing.allocator.destroy(dev);
    dev.* = undefined;
    dev.kernel = .{};
    dev.driver_id = .intel_proprietary_windows;
    dev.subgroup_arithmetic = true;

    var spec = try registry.buildStaticPipelineSpecialization(dev, .{ .rms_norm_block_size = 256 });
    defer spec.deinit();
    try std.testing.expectEqualSlices(u32, &.{ 0, 0, 0, 256, 1 }, spec.values.items);

    dev.driver_id = .qualcomm_proprietary;
    dev.subgroup_arithmetic = false;
    var no_subgroup_spec = try registry.buildStaticPipelineSpecialization(dev, .{ .rms_norm_block_size = 128 });
    defer no_subgroup_spec.deinit();
    try std.testing.expectEqualSlices(u32, &.{ 0, 0, 0, 128, 0 }, no_subgroup_spec.values.items);

    dev.subgroup_arithmetic = true;
    dev.kernel.rms_unroll = false;
    var override_spec = try registry.buildStaticPipelineSpecialization(dev, .{ .rms_norm_block_size = 128 });
    defer override_spec.deinit();
    try std.testing.expectEqualSlices(u32, &.{ 0, 0, 0, 128, 0 }, override_spec.values.items);
    dev.kernel.rms_unroll = null;

    dev.driver_id = .nvidia_proprietary;
    dev.subgroup_arithmetic = true;
    var mul_spec = try registry.buildStaticPipelineSpecialization(dev, .{ .rms_norm_mul_block_size = 512 });
    defer mul_spec.deinit();
    try std.testing.expectEqualSlices(u32, &.{ 0, 1, 0, 512, 1 }, mul_spec.values.items);
}

test "aligned matmul pipeline rejects partial output tiles" {
    var base = pipeline.VkPipeline{
        .name = "matmul_base",
        .push_constant_size = 0,
        .parameter_count = 0,
        .wg_denoms = .{ 32, 32, 1 },
        .alignment = 1,
    };
    var aligned = pipeline.VkPipeline{
        .name = "matmul_aligned",
        .push_constant_size = 0,
        .parameter_count = 0,
        .wg_denoms = .{ 32, 32, 1 },
        .alignment = 32,
    };

    try std.testing.expectEqual(@as(?*pipeline.VkPipeline, &base), PipelineRegistry.selectMatmulPipelineSlot(&base, &aligned, 8192, 12, 2048));
    try std.testing.expectEqual(@as(?*pipeline.VkPipeline, &aligned), PipelineRegistry.selectMatmulPipelineSlot(&base, &aligned, 8192, 32, 2048));
    try std.testing.expectEqual(@as(?*pipeline.VkPipeline, &base), PipelineRegistry.selectMatmulPipelineSlot(&base, &aligned, 8193, 32, 2048));
}

test "Q5_K F32 tail-safe shaders are embedded and valid SPIR-V" {
    var registry = embedded_vendored.VendoredShaderRegistry.init(std.testing.allocator);
    defer registry.deinit();

    const base = embedded_vendored.getShader(&registry, "matmul_q5_k_f32") orelse return error.MissingShader;
    const aligned = embedded_vendored.getShader(&registry, "matmul_q5_k_f32_aligned") orelse return error.MissingShader;
    try std.testing.expect(base.isValidSpirV());
    try std.testing.expect(aligned.isValidSpirV());
}

fn allocTestPipeline(allocator: std.mem.Allocator, name: []const u8, alignment: u32) !*pipeline.VkPipeline {
    const name_owned = try allocator.dupe(u8, name);
    errdefer allocator.free(name_owned);

    const p = try allocator.create(pipeline.VkPipeline);
    errdefer allocator.destroy(p);
    p.* = .{
        .name = name_owned,
        .push_constant_size = 0,
        .parameter_count = 0,
        .wg_denoms = [3]u32{ 1, 1, 1 },
        .alignment = alignment,
    };
    return p;
}

test "mulMatVecPipelineName and setRowsPipelineName follow vendor naming" {
    var buf: [96]u8 = undefined;

    const matvec_name = (try mulMatVecPipelineName(buf[0..], .q4_k, .f16, .f32)) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqualStrings("mul_mat_vec_q4_k_f16_f32", matvec_name);

    const matvec_id_q8_1_name = (try mulMatVecIdPipelineName(buf[0..], .q4_k, .q8_1, .f32)) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqualStrings("mul_mat_vec_id_q4_k_q8_1_f32", matvec_id_q8_1_name);

    const iq_matvec_name = (try mulMatVecPipelineName(buf[0..], .iq2_xs, .f16, .f32)) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqualStrings("mul_mat_vec_iq2_xs_f16_f32", iq_matvec_name);

    const set_rows_name = (try setRowsPipelineName(buf[0..], .f16, .i32, false)) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqualStrings("set_rows_f16_i32", set_rows_name);

    const set_rows_rte_name = (try setRowsPipelineName(buf[0..], .f16, .i32, true)) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqualStrings("set_rows_f16_i32_rte", set_rows_rte_name);
}

test "Q8_1 matvec source-type gating matches vendor families" {
    try std.testing.expect(supportsQ8_1MatVecSrcType(.q4_0));
    try std.testing.expect(supportsQ8_1MatVecSrcType(.q6_k));
    try std.testing.expect(supportsQ8_1MatVecSrcType(.mxfp4));
    try std.testing.expect(!supportsQ8_1MatVecSrcType(.f32));
    try std.testing.expect(!supportsQ8_1MatVecSrcType(.bf16));
    try std.testing.expect(!supportsQ8_1MatVecSrcType(.iq2_xs));
}

test "mulMatVecTuning profile widths respect shader and device limits" {
    var dev = device_mod.VkDevice.init(std.testing.allocator, 0);
    dev.subgroup_arithmetic = true;
    dev.subgroup_require_full_support = true;
    dev.subgroup_size_control = true;
    dev.subgroup_required_size_stages_compute = true;
    dev.subgroup_min_size = 8;
    dev.subgroup_max_size = 32;
    dev.max_workgroup_size_log2 = 8;
    dev.kernel = .{ .simd = 8, .mmvq_simd = 32, .mmvq_id_rows = 2, .matvec_wg = .large, .matvec_backends = .{ .subgroup = true } };
    const plain = PipelineRegistry.mulMatVecTuning(&dev, .q4_0, .f32, 1024, 1024, false, .{}).?;
    try std.testing.expectEqual(8, plain.required_subgroup_size);
    try std.testing.expectEqual(32, plain.wg_size);
    const kq = PipelineRegistry.mulMatVecTuning(&dev, .q4_k, .f32, 1024, 1024, false, .{}).?;
    try std.testing.expectEqual(16, kq.required_subgroup_size);
    const id = PipelineRegistry.mulMatVecTuning(&dev, .q4_k, .q8_1, 1024, 1024, true, .{}).?;
    try std.testing.expectEqual(32, id.required_subgroup_size);
    try std.testing.expectEqual(2, id.rows_per_shader);
    dev.kernel.matvec_simd = 64;
    try std.testing.expectEqual(16, preferredWidth(&dev, dev.kernel.matvec_simd, 8, 16));
    dev.kernel.matvec_backends = .base_only;
    try std.testing.expect(!PipelineRegistry.mulMatVecTuning(&dev, .q4_k, .f32, 1024, 1024, false, .{}).?.use_subgroup_shader);
}

test "mulMatVecTuning uses identical row multipliers for identical capabilities" {
    var dev = device_mod.VkDevice.init(std.testing.allocator, 0);
    dev.vendor_id = constants.VK_VENDOR_ID_NVIDIA;
    dev.subgroup_require_full_support = true;
    dev.subgroup_arithmetic = true;
    dev.subgroup_size = 32;
    dev.subgroup_size_control = false;
    dev.subgroup_min_size = 32;
    dev.subgroup_max_size = 32;
    dev.max_workgroup_size_log2 = 8;
    dev.kernel.matvec_backends = .{ .subgroup = true };

    const q4_f16 = PipelineRegistry.mulMatVecTuning(&dev, .q4_0, .f16, 4096, 4096, false, .{}) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(u32, 2), q4_f16.rows_per_shader);

    const q4_q8_1 = PipelineRegistry.mulMatVecTuning(&dev, .q4_0, .q8_1, 4096, 4096, false, .{}) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(u32, 1), q4_q8_1.rows_per_shader);

    const q2k_q8_1 = PipelineRegistry.mulMatVecTuning(&dev, .q2_k, .q8_1, 4096, 4096, false, .{}) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(u32, 2), q2k_q8_1.rows_per_shader);

    const q4k_q8_1 = PipelineRegistry.mulMatVecTuning(&dev, .q4_k, .q8_1, 4096, 4096, false, .{}) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(u32, 1), q4k_q8_1.rows_per_shader);

    const q4_id_q8_1 = PipelineRegistry.mulMatVecTuning(&dev, .q4_0, .q8_1, 4096, 4096, true, .{}) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(u32, 1), q4_id_q8_1.rows_per_shader);

    dev.kernel.mmvq_id_four_rows = true;
    const q4_id_q8_1_four = PipelineRegistry.mulMatVecTuning(&dev, .q4_0, .q8_1, 4096, 4096, true, .{}) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(u32, 4), q4_id_q8_1_four.rows_per_shader);

    const q4_id_f16 = PipelineRegistry.mulMatVecTuning(&dev, .q4_0, .f16, 4096, 4096, true, .{}) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(u32, 2), q4_id_f16.rows_per_shader);

    dev.vendor_id = constants.VK_VENDOR_ID_AMD;
    const amd_id_q8_1 = PipelineRegistry.mulMatVecTuning(&dev, .q4_k, .q8_1, 4096, 4096, true, .{}) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(u32, 4), amd_id_q8_1.rows_per_shader);
    dev.kernel.mmvq_id_four_rows = false;
    const amd_id_q8_1_default = PipelineRegistry.mulMatVecTuning(&dev, .q4_k, .q8_1, 4096, 4096, true, .{}) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(u32, 1), amd_id_q8_1_default.rows_per_shader);
    dev.kernel.mmvq_id_four_rows = true;
    const rdna3_q8_1 = PipelineRegistry.mulMatVecTuning(&dev, .q4_k, .q8_1, 4096, 4096, false, .{}) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(u32, 1), rdna3_q8_1.rows_per_shader);

    // Explicit call-site overrides take precedence over profile defaults.
    const rdna3_id_def = PipelineRegistry.mulMatVecTuning(&dev, .q4_k, .q8_1, 4096, 4096, true, .{ .wg_mode = .large, .rows_mode = .default_rows }) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(u32, 1), rdna3_id_def.rows_per_shader);
    try std.testing.expectEqual(@as(u32, 128), rdna3_id_def.wg_size);
    const rdna3_id_sg = PipelineRegistry.mulMatVecTuning(&dev, .q4_k, .q8_1, 4096, 4096, true, .{ .wg_mode = .subgroup, .rows_mode = .four_rows }) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(u32, 4), rdna3_id_sg.rows_per_shader);
    try std.testing.expectEqual(@as(u32, 32), rdna3_id_sg.wg_size);
}

test "mulMatVecTuning selects legal widths on variable and fixed subgroups" {
    var dev = device_mod.VkDevice.init(std.testing.allocator, 0);
    dev.vendor_id = constants.VK_VENDOR_ID_INTEL;
    dev.subgroup_require_full_support = true;
    dev.subgroup_arithmetic = true;
    dev.subgroup_size = 32;
    dev.subgroup_size_control = true;
    dev.subgroup_required_size_stages_compute = true;
    dev.subgroup_min_size = 16;
    dev.subgroup_max_size = 32;
    dev.max_workgroup_size_log2 = 8;
    dev.kernel.matvec_backends = .{ .subgroup = true };

    const q4_q8_1 = PipelineRegistry.mulMatVecTuning(&dev, .q4_0, .q8_1, 4096, 4096, false, .{}) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(u32, 2), q4_q8_1.rows_per_shader);
    try std.testing.expectEqual(@as(u32, 16), q4_q8_1.required_subgroup_size);

    const q4_id_q8_1 = PipelineRegistry.mulMatVecTuning(&dev, .q4_0, .q8_1, 4096, 4096, true, .{}) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(u32, 2), q4_id_q8_1.rows_per_shader);

    const q4_f16 = PipelineRegistry.mulMatVecTuning(&dev, .q4_0, .f16, 4096, 4096, false, .{}) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(u32, 4), q4_f16.rows_per_shader);

    // Without compute stage support for required_subgroup_size, fall back instead of pinning.
    dev.subgroup_required_size_stages_compute = false;
    const no_pin = PipelineRegistry.mulMatVecTuning(&dev, .mxfp4, .q8_1, 4096, 4096, false, .{}) orelse return error.TestUnexpectedResult;
    try std.testing.expect(!no_pin.use_subgroup_shader);
    try std.testing.expectEqual(@as(u32, 0), no_pin.required_subgroup_size);

    // q8_1 MXFP4 uses subgroup_size_int (not use_16) on subgroup_size=8 devices.
    dev.vendor_id = constants.VK_VENDOR_ID_NVIDIA;
    dev.subgroup_size = 8;
    dev.subgroup_size_control = false;
    dev.subgroup_min_size = 8;
    dev.subgroup_max_size = 8;
    const mxfp4_q8_1 = PipelineRegistry.mulMatVecTuning(&dev, .mxfp4, .q8_1, 4096, 4096, false, .{}) orelse return error.TestUnexpectedResult;
    try std.testing.expect(mxfp4_q8_1.use_subgroup_shader);
    try std.testing.expectEqual(@as(u32, 8), mxfp4_q8_1.wg_size);
    const pascal_id_q8_1 = PipelineRegistry.mulMatVecTuning(&dev, .q4_0, .q8_1, 4096, 4096, true, .{}) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(u32, 1), pascal_id_q8_1.rows_per_shader);
}

test "getRowsPipelineName selects explicit f32 destination variants" {
    var buf: [96]u8 = undefined;

    const f32_to_f32 = (try PipelineRegistry.getRowsPipelineName(buf[0..], .f32, .f32)) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqualStrings("get_rows_f32_f32", f32_to_f32);

    const q4k_to_f32 = (try PipelineRegistry.getRowsPipelineName(buf[0..], .q4_k, .f32)) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqualStrings("get_rows_q4_k_f32", q4k_to_f32);

    const f32_default = (try PipelineRegistry.getRowsPipelineName(buf[0..], .f32, .f16)) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqualStrings("get_rows_f32", f32_default);
}

test "Qwen4 I32 GET_ROWS route uses the embedded vendor shader" {
    var buf: [96]u8 = undefined;

    const i32_to_i32 = (try PipelineRegistry.getRowsPipelineName(buf[0..], .i32, .i32)) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqualStrings("get_rows_i32", i32_to_i32);
    try std.testing.expect((try PipelineRegistry.getRowsPipelineName(buf[0..], .i32, .f32)) == null);
    try std.testing.expect((try PipelineRegistry.getRowsPipelineName(buf[0..], .f32, .i32)) == null);

    var registry = embedded_vendored.VendoredShaderRegistry.init(std.testing.allocator);
    defer registry.deinit();
    const shader_data = embedded_vendored.getShader(&registry, i32_to_i32) orelse return error.MissingShader;
    try std.testing.expect(shader_data.isValidSpirV());
}

test "PipelineRegistry rope lookup selects mode-specific variants and fallbacks" {
    const allocator = std.testing.allocator;
    var reg = PipelineRegistry.init(allocator, null);
    defer reg.deinit();

    reg.pipelines.pipeline_rope_norm_f32 = try allocTestPipeline(allocator, "rope_norm", 1);
    reg.pipelines.pipeline_rope_neox_f32 = try allocTestPipeline(allocator, "rope_neox", 1);
    reg.pipelines.pipeline_rope_multi_f32 = try allocTestPipeline(allocator, "rope_multi", 1);
    reg.pipelines.pipeline_rope_vision_f32 = try allocTestPipeline(allocator, "rope_vision", 1);

    try std.testing.expect(reg.getPipelineForRope(0, .f32) == reg.pipelines.pipeline_rope_norm_f32.?);
    try std.testing.expect(reg.getPipelineForRope(2, .f32) == reg.pipelines.pipeline_rope_neox_f32.?);
    try std.testing.expect(reg.getPipelineForRope(8, .f32) == reg.pipelines.pipeline_rope_multi_f32.?);
    try std.testing.expect(reg.getPipelineForRope(24, .f32) == reg.pipelines.pipeline_rope_vision_f32.?);
    try std.testing.expect(reg.getPipelineForRope(0, .f16) == null);

    const neox = reg.pipelines.pipeline_rope_neox_f32.?;
    reg.pipelines.pipeline_rope_neox_f32 = null;
    neox.deinit(null, allocator);
    try std.testing.expect(reg.getPipelineForRope(2, .f32) == reg.pipelines.pipeline_rope_norm_f32.?);

    const vision = reg.pipelines.pipeline_rope_vision_f32.?;
    reg.pipelines.pipeline_rope_vision_f32 = null;
    vision.deinit(null, allocator);
    try std.testing.expect(reg.getPipelineForRope(24, .f32) == reg.pipelines.pipeline_rope_norm_f32.?);
}

test "PipelineRegistry matmul lookup prefers aligned variant and family fallback" {
    const allocator = std.testing.allocator;
    var reg = PipelineRegistry.init(allocator, null);
    defer reg.deinit();

    reg.matmul_pipelines.f32.s = try allocTestPipeline(allocator, "small", 32);
    reg.matmul_pipelines.f32.a_s = try allocTestPipeline(allocator, "small_aligned", 32);
    reg.matmul_pipelines.f32.m = try allocTestPipeline(allocator, "medium", 64);
    reg.matmul_pipelines.f32.a_m = try allocTestPipeline(allocator, "medium_aligned", 64);
    reg.matmul_pipelines.f32.l = try allocTestPipeline(allocator, "large", 128);
    reg.matmul_pipelines.f32.a_l = try allocTestPipeline(allocator, "large_aligned", 128);
    reg.matmul_pipelines_q8_1.q4_0.s = try allocTestPipeline(allocator, "q8_1_small", 32);
    reg.matmul_pipelines.bf16.s = try allocTestPipeline(allocator, "bf16_small", 32);

    try std.testing.expect(reg.getPipelineForMulMat(.f32, .f32, 16, 16, 64, false) == reg.matmul_pipelines.f32.a_s.?);
    try std.testing.expect(reg.getPipelineForMulMat(.f32, .f32, 16, 16, 63, false) == reg.matmul_pipelines.f32.s.?);
    try std.testing.expect(reg.getPipelineForMulMat(.f32, .f32, 48, 80, 64, false) == reg.matmul_pipelines.f32.a_m.?);
    try std.testing.expect(reg.getPipelineForMulMat(.f32, .f32, 80, 80, 128, false) == reg.matmul_pipelines.f32.a_l.?);
    try std.testing.expect(reg.getPipelineForMulMat(.q4_0, .q8_1, 16, 16, 63, false) == reg.matmul_pipelines_q8_1.q4_0.s.?);
    try std.testing.expect(reg.getPipelineForMulMat(.bf16, .bf16, 16, 16, 63, false) == reg.matmul_pipelines.bf16.s.?);

    const small = reg.matmul_pipelines.f32.s.?;
    reg.matmul_pipelines.f32.s = null;
    small.deinit(null, allocator);
    const small_aligned = reg.matmul_pipelines.f32.a_s.?;
    reg.matmul_pipelines.f32.a_s = null;
    small_aligned.deinit(null, allocator);

    try std.testing.expect(reg.getPipelineForMulMat(.f32, .f32, 16, 16, 63, false) == reg.matmul_pipelines.f32.m.?);
}

test "PipelineRegistry matmul_id lookup uses dedicated four-descriptor family" {
    const allocator = std.testing.allocator;
    var reg = PipelineRegistry.init(allocator, null);
    defer reg.deinit();

    reg.matmul_pipelines.f32.s = try allocTestPipeline(allocator, "generic_small", 32);
    reg.matmul_id_pipelines.f32.s = try allocTestPipeline(allocator, "id_small", 32);
    reg.matmul_id_pipelines.f32.a_s = try allocTestPipeline(allocator, "id_small_aligned", 32);
    reg.matmul_id_pipelines.f32.m = try allocTestPipeline(allocator, "id_medium", 64);
    reg.matmul_id_pipelines_f16.f16.s = try allocTestPipeline(allocator, "id_f16_small", 32);
    reg.matmul_id_pipelines_q8_1.q4_0.s = try allocTestPipeline(allocator, "id_q8_1_small", 32);
    reg.matmul_id_pipelines_bf16.bf16.s = try allocTestPipeline(allocator, "id_bf16_small", 32);

    reg.matmul_pipelines.f32.s.?.parameter_count = 3;
    reg.matmul_id_pipelines.f32.s.?.parameter_count = 4;
    reg.matmul_id_pipelines.f32.a_s.?.parameter_count = 4;
    reg.matmul_id_pipelines.f32.m.?.parameter_count = 4;
    reg.matmul_id_pipelines_f16.f16.s.?.parameter_count = 4;
    reg.matmul_id_pipelines_q8_1.q4_0.s.?.parameter_count = 4;
    reg.matmul_id_pipelines_bf16.bf16.s.?.parameter_count = 4;

    try std.testing.expect(reg.getPipelineForMulMat(.f32, .f32, 16, 16, 63, false) == reg.matmul_pipelines.f32.s.?);
    try std.testing.expect(reg.getPipelineForMulMatId(.f32, .f32, 16, 16, 64, false) == reg.matmul_id_pipelines.f32.a_s.?);
    try std.testing.expect(reg.getPipelineForMulMatId(.f32, .f32, 16, 16, 63, false) == reg.matmul_id_pipelines.f32.s.?);
    try std.testing.expect(reg.getPipelineForMulMatId(.f16, .f16, 16, 16, 63, false) == reg.matmul_id_pipelines_f16.f16.s.?);
    try std.testing.expect(reg.getPipelineForMulMatId(.q4_0, .q8_1, 16, 16, 63, false) == reg.matmul_id_pipelines_q8_1.q4_0.s.?);
    try std.testing.expect(reg.getPipelineForMulMatId(.bf16, .bf16, 16, 16, 63, false) == reg.matmul_id_pipelines_bf16.bf16.s.?);
    try std.testing.expectEqual(@as(u32, 4), reg.getPipelineForMulMatId(.f32, .f32, 16, 16, 63, false).?.parameter_count);
}

test "PipelineRegistry copy lookup supports f32_bf16 and bitwise i32 copy" {
    const allocator = std.testing.allocator;
    var reg = PipelineRegistry.init(allocator, null);
    defer reg.deinit();
    var fake_dev: device_mod.VkDevice = undefined;

    reg.pipelines.pipeline_cpy_f32_bf16 = try allocTestPipeline(allocator, "cpy_f32_bf16", 2);
    reg.pipelines.pipeline_cpy_f32_f32 = try allocTestPipeline(allocator, "cpy_f32_f32", 2);
    reg.pipelines.pipeline_contig_cpy_f32_f32 = try allocTestPipeline(allocator, "contig_cpy_f32_f32", 2);

    try std.testing.expect((try reg.ensureCopyPipeline(&fake_dev, .f32, .bf16)) == reg.pipelines.pipeline_cpy_f32_bf16.?);
    try std.testing.expect((try reg.ensureCopyPipeline(&fake_dev, .i32, .i32)) == reg.pipelines.pipeline_cpy_f32_f32.?);
    try std.testing.expect((try reg.ensureCopyContigPipeline(&fake_dev, .f32, .f32)) == reg.pipelines.pipeline_contig_cpy_f32_f32.?);
    try std.testing.expect((try reg.ensureCopyContigPipeline(&fake_dev, .i32, .i32)) == reg.pipelines.pipeline_contig_cpy_f32_f32.?);
    try std.testing.expect((try reg.ensureCopyPipeline(&fake_dev, .f16, .bf16)) == null);
}

test "PipelineRegistry op lookups are source-type gated" {
    const allocator = std.testing.allocator;
    var reg = PipelineRegistry.init(allocator, null);
    defer reg.deinit();

    reg.pipelines.pipeline_soft_max_f32 = try allocTestPipeline(allocator, "soft_max", 1);
    reg.pipelines.pipeline_concat_f32 = try allocTestPipeline(allocator, "concat", 1);
    reg.pipelines.pipeline_arange_f32 = try allocTestPipeline(allocator, "arange", 1);
    reg.pipelines.pipeline_fill_f32 = try allocTestPipeline(allocator, "fill", 1);
    reg.pipelines.pipeline_tri_f32 = try allocTestPipeline(allocator, "tri_f32", 1);
    reg.pipelines.pipeline_tri_f16 = try allocTestPipeline(allocator, "tri_f16", 1);

    try std.testing.expect(reg.getPipelineForAttention(.soft_max, .f32) == reg.pipelines.pipeline_soft_max_f32.?);
    try std.testing.expect(reg.getPipelineForAttention(.soft_max, .f16) == null);
    try std.testing.expect(reg.getPipelineForOp(.concat, .f32) == reg.pipelines.pipeline_concat_f32.?);
    try std.testing.expect(reg.getPipelineForOp(.arange, .f32) == reg.pipelines.pipeline_arange_f32.?);
    try std.testing.expect(reg.getPipelineForOp(.fill, .f32) == reg.pipelines.pipeline_fill_f32.?);
    try std.testing.expect(reg.getPipelineForOp(.tri, .f32) == reg.pipelines.pipeline_tri_f32.?);
    try std.testing.expect(reg.getPipelineForOp(.tri, .f16) == reg.pipelines.pipeline_tri_f16.?);
    try std.testing.expect(reg.getPipelineForOp(.concat, .f16) == null);
    try std.testing.expect(reg.getPipelineForOp(.add, .f32) == null);
}

test "PipelineRegistry binary lookup returns add_f16 when loaded" {
    const allocator = std.testing.allocator;
    var reg = PipelineRegistry.init(allocator, null);
    defer reg.deinit();

    reg.pipelines.pipeline_add_f16 = try allocTestPipeline(allocator, "add_f16", 1);

    try std.testing.expect(reg.getPipelineForBinaryOp(.add, .f16, .f16, .f16) == reg.pipelines.pipeline_add_f16.?);
}

test "registry: clearMulMatVecDynamic clears cached pipelines" {
    const allocator = std.testing.allocator;
    var reg = PipelineRegistry.init(allocator, null);
    defer reg.deinit();

    const cached_a = try allocTestPipeline(allocator, "mul_mat_vec_cache_a", 32);
    const cached_b = try allocTestPipeline(allocator, "mul_mat_vec_cache_b", 64);

    try reg.dynamic_pipelines.mul_mat_vec.put(11, cached_a);
    try reg.dynamic_pipelines.mul_mat_vec.put(12, cached_b);
    try std.testing.expectEqual(@as(usize, 2), reg.dynamic_pipelines.mul_mat_vec.count());

    reg.clearMulMatVecDynamic();
    try std.testing.expectEqual(@as(usize, 0), reg.dynamic_pipelines.mul_mat_vec.count());
}

test "registry: profile selects base matvec shader globally or per quant type" {
    const allocator = std.testing.allocator;
    var dev = device_mod.VkDevice.init(allocator, 0);
    defer dev.deinit();

    dev.kernel.matvec_backends = .base_only;
    try std.testing.expect(PipelineRegistry.shouldForceMatVecBase(&dev, .q4_k));
    dev.kernel.matvec_backends = .all;
    try std.testing.expect(!PipelineRegistry.shouldForceMatVecBase(&dev, .q6_k));
    dev.kernel.matvec_base_types = device_profiles.QuantTypeMask.bit(.q6_k);
    try std.testing.expect(PipelineRegistry.shouldForceMatVecBase(&dev, .q6_k));
    try std.testing.expect(!PipelineRegistry.shouldForceMatVecBase(&dev, .q4_k));
}

test "registry: resolveVendorMatmulShaderPair falls back to scalar when only one variant has cm1" {
    const allocator = std.testing.allocator;
    var dev = device_mod.VkDevice.init(allocator, 0);
    defer dev.deinit();

    dev.coopmat_support = true;
    dev.fp16 = true;
    dev.kernel.matmul_backends = .all;
    const Lookup = struct {
        fn call(_: *const device_mod.VkDevice, name: []const u8) bool {
            return std.mem.eql(u8, name, "matmul_f32_f32_cm1") or
                std.mem.eql(u8, name, "matmul_f32_f32") or
                std.mem.eql(u8, name, "matmul_f32_f32_aligned");
        }
    };

    var b_cm2: [128]u8 = undefined;
    var b_cm1: [128]u8 = undefined;
    var b_fp32: [128]u8 = undefined;
    var a_cm2: [128]u8 = undefined;
    var a_cm1: [128]u8 = undefined;
    var a_fp32: [128]u8 = undefined;
    const pair = PipelineRegistry.resolveVendorMatmulShaderPairWithLookup(
        &dev,
        "matmul_f32_f32",
        "matmul_f32_f32_aligned",
        &b_cm2,
        &b_cm1,
        &b_fp32,
        &a_cm2,
        &a_cm1,
        &a_fp32,
        Lookup.call,
    ) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(PipelineRegistry.VendorF32MatmulKind.scalar, pair.kind);
    try std.testing.expectEqualStrings("matmul_f32_f32", pair.base);
    try std.testing.expectEqualStrings("matmul_f32_f32_aligned", pair.aligned);
}

test "registry: resolveVendorMatmulShaderPair prefers cm2 and gates bf16 on coopmat2_bf16_support" {
    const allocator = std.testing.allocator;
    var dev = device_mod.VkDevice.init(allocator, 0);
    defer dev.deinit();

    dev.coopmat2 = true;
    dev.kernel.matmul_backends = .all;
    dev.coopmat2_bf16_support = false;
    dev.coopmat_support = true;
    dev.coopmat_bf16_support = true;
    const Lookup = struct {
        fn call(_: *const device_mod.VkDevice, name: []const u8) bool {
            return std.mem.eql(u8, name, "matmul_bf16_cm2") or
                std.mem.eql(u8, name, "matmul_bf16_aligned_cm2") or
                std.mem.eql(u8, name, "matmul_bf16_cm1") or
                std.mem.eql(u8, name, "matmul_bf16_aligned_cm1");
        }
    };

    var b_cm2: [128]u8 = undefined;
    var b_cm1: [128]u8 = undefined;
    var b_fp32: [128]u8 = undefined;
    var a_cm2: [128]u8 = undefined;
    var a_cm1: [128]u8 = undefined;
    var a_fp32: [128]u8 = undefined;
    const fallback_cm1 = PipelineRegistry.resolveVendorMatmulShaderPairWithLookup(
        &dev,
        "matmul_bf16",
        "matmul_bf16_aligned",
        &b_cm2,
        &b_cm1,
        &b_fp32,
        &a_cm2,
        &a_cm1,
        &a_fp32,
        Lookup.call,
    ) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(PipelineRegistry.VendorF32MatmulKind.cm1, fallback_cm1.kind);

    dev.coopmat2_bf16_support = true;
    const cm2_pair = PipelineRegistry.resolveVendorMatmulShaderPairWithLookup(
        &dev,
        "matmul_bf16",
        "matmul_bf16_aligned",
        &b_cm2,
        &b_cm1,
        &b_fp32,
        &a_cm2,
        &a_cm1,
        &a_fp32,
        Lookup.call,
    ) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(PipelineRegistry.VendorF32MatmulKind.cm2, cm2_pair.kind);
    try std.testing.expectEqualStrings("matmul_bf16_cm2", cm2_pair.base);
    try std.testing.expectEqualStrings("matmul_bf16_aligned_cm2", cm2_pair.aligned);
}

test "registry: explicit matmul profile selects its cooperative matrix family" {
    var dev = device_mod.VkDevice.init(std.testing.allocator, 0);
    defer dev.deinit();
    dev.coopmat2 = true;
    dev.coopmat_support = true;
    dev.fp16 = true;

    const Lookup = struct {
        fn call(_: *const device_mod.VkDevice, name: []const u8) bool {
            return std.mem.eql(u8, name, "matmul_f32_f32_cm1") or
                std.mem.eql(u8, name, "matmul_f32_f32");
        }
    };
    var cm2_buf: [128]u8 = undefined;
    var cm1_buf: [128]u8 = undefined;
    var fp32_buf: [128]u8 = undefined;

    dev.kernel.matmul_backends = .{ .cm1 = true };
    const cm1 = PipelineRegistry.resolveVendorMatmulShaderNameFull(
        &dev,
        "matmul_f32_f32",
        &cm2_buf,
        &cm1_buf,
        &fp32_buf,
        true,
        true,
        Lookup.call,
    ) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(PipelineRegistry.VendorF32MatmulKind.cm1, cm1.kind);

    dev.kernel.matmul_backends = .{ .cm2 = true };
    const cm2_strict = PipelineRegistry.resolveVendorMatmulShaderNameFull(
        &dev,
        "matmul_f32_f32",
        &cm2_buf,
        &cm1_buf,
        &fp32_buf,
        true,
        true,
        Lookup.call,
    );
    try std.testing.expect(cm2_strict == null);
}

test "registry: coopmat2 tile specs match dense, quant, and quant_id layouts" {
    const allocator = std.testing.allocator;

    try std.testing.expectEqual([3]u32{ 32, 64, 1 }, PipelineRegistry.coopmat2WgDenoms(.small, .quant));
    try std.testing.expectEqual([3]u32{ 64, 64, 1 }, PipelineRegistry.coopmat2WgDenoms(.small, .dense));
    try std.testing.expectEqual([3]u32{ 128, 64, 1 }, PipelineRegistry.coopmat2WgDenoms(.small, .quant_id));
    try std.testing.expectEqual([3]u32{ 128, 128, 1 }, PipelineRegistry.coopmat2WgDenoms(.large, .quant_id));

    var q_small = try PipelineRegistry.buildCoopmat2MatmulSpec(allocator, .small, .quant, null);
    defer q_small.deinit();
    try std.testing.expectEqualSlices(u32, &.{ 256, 32, 64, 128, 0 }, q_small.data());

    var q_med = try PipelineRegistry.buildCoopmat2MatmulSpec(allocator, .medium, .quant, null);
    defer q_med.deinit();
    try std.testing.expectEqualSlices(u32, &.{ 256, 128, 128, 64, 1 }, q_med.data());

    var qid_large = try PipelineRegistry.buildCoopmat2MatmulSpec(allocator, .large, .quant_id, 32);
    defer qid_large.deinit();
    try std.testing.expectEqualSlices(u32, &.{ 256, 128, 128, 32, 1, 32 }, qid_large.data());
}

test "registry: lazy matmul_f16 and matmul_id attempted masks are idempotent" {
    const allocator = std.testing.allocator;
    var reg = PipelineRegistry.init(allocator, null);
    defer reg.deinit();

    var fake_dev: device_mod.VkDevice = undefined;
    fake_dev.coopmat2 = false;
    fake_dev.fp16 = true;
    reg.device = &fake_dev;

    const mxfp4_idx: usize = @backingInt(ops.GgmlType.mxfp4);
    reg.ensureMatmulF16InputFamily(&fake_dev, .mxfp4);
    try std.testing.expect(!reg.matmul_f16_input_attempted[mxfp4_idx]);

    fake_dev.coopmat2 = true;
    reg.ensureMatmulF16InputFamily(&fake_dev, .mxfp4);
    try std.testing.expect(reg.matmul_f16_input_attempted[mxfp4_idx]);
    // Second lookup must short-circuit with the attempted flag still set.
    reg.ensureMatmulF16InputFamily(&fake_dev, .mxfp4);
    try std.testing.expect(reg.matmul_f16_input_attempted[mxfp4_idx]);

    // Unsupported src1_type leaves all buckets untouched; .f16 marks bucket 1.
    reg.ensureMatmulIdFamily(&fake_dev, .mxfp4, .i32);
    for (reg.matmul_id_attempted) |bucket| {
        try std.testing.expect(!bucket[mxfp4_idx]);
    }
    reg.ensureMatmulIdFamily(&fake_dev, .mxfp4, .f16);
    try std.testing.expect(reg.matmul_id_attempted[1][mxfp4_idx]);
    try std.testing.expect(!reg.matmul_id_attempted[0][mxfp4_idx]);

    reg.destroyPipelines();
    try std.testing.expect(!reg.matmul_f16_input_attempted[mxfp4_idx]);
    try std.testing.expect(!reg.matmul_id_attempted[1][mxfp4_idx]);
}

test "registry: Q8_1 quantizer cache key follows selected shader mode" {
    try std.testing.expect(try PipelineRegistry.selectQ8_1QuantizeSubgroup(.all, true, true));
    try std.testing.expect(!(try PipelineRegistry.selectQ8_1QuantizeSubgroup(.all, true, false)));
    try std.testing.expect(!(try PipelineRegistry.selectQ8_1QuantizeSubgroup(.base_only, true, true)));
    try std.testing.expectError(
        error.ShaderNotFound,
        PipelineRegistry.selectQ8_1QuantizeSubgroup(.{ .subgroup = true }, false, true),
    );
}

test "registry: packed dynamic key layouts match bit shifts" {
    try std.testing.expectEqual((@as(u32, 5) << 2) | 2, topkMoePipelineKey(5, .late_softmax));
    try std.testing.expectEqual((@as(u64, 17) << 32) | 9, solveTriPipelineKey(17, 9));

    const bin_key: u64 = @bitCast(BinaryElementwiseKey{
        .used_rte = 1,
        .dst_type = 2,
        .src1_type = 3,
        .src0_type = 4,
        .op = 5,
    });
    try std.testing.expectEqual((@as(u64, 5) << 32) | (@as(u64, 4) << 24) | (@as(u64, 3) << 16) | (@as(u64, 2) << 8) | 1, bin_key);

    const unary_key: u64 = @bitCast(UnaryElementwiseKey{
        .used_rte = 1,
        .dst_type = 2,
        .src_type = 3,
        .unary_op = 4,
    });
    try std.testing.expectEqual((@as(u64, 4) << 48) | (@as(u64, 3) << 32) | (@as(u64, 2) << 16) | 1, unary_key);

    const set_rows_key: u64 = @bitCast(SetRowsKey{
        .use_rte = 1,
        .idx_type = 3,
        .dst_type = 7,
    });
    try std.testing.expectEqual((@as(u64, 7) << 32) | (@as(u64, 3) << 1) | 1, set_rows_key);

    const q8_key: u64 = @bitCast(QuantizeQ8_1Key{
        .subgroup_size = 32,
        .use_subgroup = 1,
        .can_pin = 1,
    });
    try std.testing.expectEqual((@as(u64, 1) << 33) | (@as(u64, 1) << 32) | 32, q8_key);
}

test "registry: resolveFlashAttnShader selects cm1, f16acc, and scalar fallbacks" {
    const hasAll = struct {
        fn call(_: *const device_mod.VkDevice, _: []const u8) bool {
            return true;
        }
    }.call;

    var dev = device_mod.VkDevice.init(std.testing.allocator, 0);
    dev.fp16 = true;
    dev.subgroup_size = 32;
    dev.coopmat1_fa_support = true;
    dev.coopmat_support_16x16x16_f16acc = true;
    dev.kernel.flash_attn_backends = .{ .scalar = true, .cm1 = true };
    dev.kernel.flash_attn_f16acc = null;

    const cm1_f16acc = resolveFlashAttnShader(&dev, .f16, 64, 64, 16, false, hasAll).?;
    try std.testing.expectEqualStrings("flash_attn_f32_f16_f16_f16acc_cm1", cm1_f16acc.shader_name);
    try std.testing.expect(cm1_f16acc.use_cm1 and cm1_f16acc.use_f16acc);
    try std.testing.expectEqual(@as(u32, 16), cm1_f16acc.br);
    try std.testing.expectEqual(@as(u32, 64), cm1_f16acc.bc);

    const cm1_f32acc = resolveFlashAttnShader(&dev, .f32, 128, 128, 16, true, hasAll).?;
    try std.testing.expectEqualStrings("flash_attn_f32_f16_f32_cm1", cm1_f32acc.shader_name);
    try std.testing.expect(cm1_f32acc.use_cm1 and !cm1_f32acc.use_f16acc);

    // HSK=256 exceeds 48 KiB cm1 shared memory; falls back to scalar f16acc.
    const big_scalar = resolveFlashAttnShader(&dev, .f16, 256, 256, 16, false, hasAll).?;
    try std.testing.expectEqualStrings("flash_attn_f32_f16_f16_f16acc", big_scalar.shader_name);
    try std.testing.expect(!big_scalar.use_cm1);

    // N=1 decode stays on scalar path.
    const decode_scalar = resolveFlashAttnShader(&dev, .f16, 64, 64, 1, true, hasAll).?;
    try std.testing.expectEqualStrings("flash_attn_f32_f16_f16", decode_scalar.shader_name);
    try std.testing.expect(!decode_scalar.use_cm1 and !decode_scalar.use_f16acc);
    try std.testing.expectEqual(@as(u32, 1), decode_scalar.br);

    // A CM1-only profile is strict: decode cannot silently use scalar.
    dev.kernel.flash_attn_backends = .{ .cm1 = true };
    try std.testing.expect(resolveFlashAttnShader(&dev, .f16, 64, 64, 1, true, hasAll) == null);

    // With both backends allowed, unavailable CM1 f16acc can fall back to scalar.
    dev.kernel.flash_attn_backends = .all;
    dev.kernel.flash_attn_f16acc = true;
    dev.coopmat_support_16x16x16_f16acc = false;
    const scalar_f16acc = resolveFlashAttnShader(&dev, .f16, 64, 64, 16, false, hasAll).?;
    try std.testing.expectEqualStrings("flash_attn_f32_f16_f16_f16acc", scalar_f16acc.shader_name);
    try std.testing.expect(!scalar_f16acc.use_cm1 and scalar_f16acc.use_f16acc);

    // Unsupported KV type / non-multiple-of-16 head dim rejected cleanly.
    try std.testing.expect(resolveFlashAttnShader(&dev, .q4_0, 64, 64, 16, false, hasAll) == null);
    try std.testing.expect(resolveFlashAttnShader(&dev, .f16, 48, 48, 16, false, hasAll) != null);
    try std.testing.expect(resolveFlashAttnShader(&dev, .f16, 40, 40, 16, false, hasAll) == null);
}

test "PipelineRegistry f16acc is profile-controlled and capability-limited" {
    var dev = device_mod.VkDevice.init(std.testing.allocator, 0);
    dev.fp16 = true;

    try std.testing.expect(!PipelineRegistry.shouldUseMatmulF16Acc(&dev, .q4_k, .f32, false));
    try std.testing.expect(!PipelineRegistry.shouldUseMatmulF16Acc(&dev, .f32, .f32, true));
    try std.testing.expect(!PipelineRegistry.shouldUseMatmulF16Acc(&dev, .bf16, .bf16, true));
    try std.testing.expect(!PipelineRegistry.shouldUseMatmulF16Acc(&dev, .q4_k, .q8_1, true));
    try std.testing.expect(!PipelineRegistry.shouldUseMatmulF16Acc(&dev, .q4_k, .bf16, true));
    try std.testing.expect(!PipelineRegistry.shouldUseMatmulF16Acc(&dev, .f16, .f16, true));
    dev.kernel.matmul_f16acc = null;

    // Scalar device with fp16 enables f16acc for f16 and quant.
    try std.testing.expect(PipelineRegistry.shouldUseMatmulF16Acc(&dev, .f16, .f16, true));
    try std.testing.expect(PipelineRegistry.shouldUseMatmulF16Acc(&dev, .q4_k, .f32, true));
    dev.fp16 = false;
    try std.testing.expect(!PipelineRegistry.shouldUseMatmulF16Acc(&dev, .f16, .f16, true));
    try std.testing.expect(!PipelineRegistry.shouldUseMatmulF16Acc(&dev, .q4_k, .f32, true));

    // Coopmat1 without f16acc disables f16acc; with f16acc enables it.
    dev.fp16 = true;
    dev.coopmat_support = true;
    dev.coopmat_acc_f16_support = false;
    try std.testing.expect(!PipelineRegistry.shouldUseMatmulF16Acc(&dev, .f16, .f16, true));
    try std.testing.expect(!PipelineRegistry.shouldUseMatmulF16Acc(&dev, .q4_k, .f32, true));
    dev.coopmat_acc_f16_support = true;
    try std.testing.expect(PipelineRegistry.shouldUseMatmulF16Acc(&dev, .f16, .f16, true));
    try std.testing.expect(PipelineRegistry.shouldUseMatmulF16Acc(&dev, .q4_k, .f32, true));

    // Coopmat2 enables quant f16acc even without fp16 / coopmat1 f16acc flag.
    dev.fp16 = false;
    dev.coopmat2 = true;
    dev.coopmat_acc_f16_support = false;
    try std.testing.expect(PipelineRegistry.shouldUseMatmulF16Acc(&dev, .q4_k, .f16, true));
    try std.testing.expect(!PipelineRegistry.shouldUseMatmulF16Acc(&dev, .f16, .f16, true));
}

test "PipelineRegistry f16acc lookup prefers f16acc slot and falls back cleanly" {
    const allocator = std.testing.allocator;
    var dev = device_mod.VkDevice.init(allocator, 0);
    dev.fp16 = true;
    dev.coopmat_support = true;
    dev.coopmat_acc_f16_support = true;
    dev.kernel.matmul_f16acc = null;

    var reg = PipelineRegistry.init(allocator, &dev);
    defer reg.deinit();

    // Mark attempted so lookup exercises slot selection + fallback without Vulkan calls.
    const q4_0_idx: usize = @backingInt(ops.GgmlType.q4_0);
    reg.matmul_f16acc_attempted[0][q4_0_idx] = true;
    reg.matmul_id_f16acc_attempted[0][q4_0_idx] = true;
    reg.matmul_id_attempted[0][q4_0_idx] = true;

    reg.matmul_pipelines.q4_0.s = try allocTestPipeline(allocator, "q4_0_f32acc", 32);
    reg.matmul_pipelines_f16acc.q4_0.s = try allocTestPipeline(allocator, "q4_0_f16acc", 32);
    reg.matmul_id_pipelines.q4_0.s = try allocTestPipeline(allocator, "id_q4_0_f32acc", 32);

    try std.testing.expect(reg.getPipelineForMulMat(.q4_0, .f32, 32, 32, 64, true) == reg.matmul_pipelines_f16acc.q4_0.s.?);
    try std.testing.expect(reg.getPipelineForMulMat(.q4_0, .f32, 32, 32, 64, false) == reg.matmul_pipelines.q4_0.s.?);
    // Missing f16acc matmul_id falls back to f32acc matmul_id.
    try std.testing.expect(reg.getPipelineForMulMatId(.q4_0, .f32, 32, 32, 64, true) == reg.matmul_id_pipelines.q4_0.s.?);
}

test "PipelineRegistry applyQuantizedMatmulBk sets BK=32 only for non-cm2 quantized" {
    const allocator = std.testing.allocator;
    var quant_spec = try shader.SpecializationConstants.warptileSmallStandard(allocator, 32, 8, 8, 16);
    defer quant_spec.deinit();
    try std.testing.expectEqual(@as(u32, 16), quant_spec.values.items[3]);

    PipelineRegistry.applyQuantizedMatmulBk(&quant_spec, false, false);
    try std.testing.expectEqual(@as(u32, 16), quant_spec.values.items[3]);

    PipelineRegistry.applyQuantizedMatmulBk(&quant_spec, true, true);
    try std.testing.expectEqual(@as(u32, 16), quant_spec.values.items[3]);

    PipelineRegistry.applyQuantizedMatmulBk(&quant_spec, false, true);
    try std.testing.expectEqual(@as(u32, 32), quant_spec.values.items[3]);
}

test "PipelineRegistry cm1 width uses the smallest supported size unless overridden" {
    const allocator = std.testing.allocator;
    var dev = device_mod.VkDevice.init(allocator, 0);
    dev.coopmat_support = true;
    dev.coopmat_m = 8;
    dev.coopmat_n = 8;
    dev.subgroup_size = 32;
    dev.subgroup_min_size = 8;
    dev.subgroup_max_size = 32;
    dev.subgroup_size_control = true;
    dev.subgroup_required_size_stages_compute = true;
    try std.testing.expectEqual(@as(u32, 8), cm1SubgroupSize(&dev));
    dev.kernel.cm1_simd = 8;
    try std.testing.expectEqual(@as(u32, 8), cm1SubgroupSize(&dev));
    dev.coopmat_m = 16;
    try std.testing.expectEqual(@as(u32, 16), cm1SubgroupSize(&dev));
    dev.kernel.cm1_simd = 16;
    try std.testing.expectEqual(@as(u32, 16), cm1SubgroupSize(&dev));
    dev.subgroup_size_control = false;
    try std.testing.expectEqual(@as(u32, 32), cm1SubgroupSize(&dev));
}

test "PipelineRegistry uses medium tiles for minimum-size CM1 subgroups" {
    var dev = device_mod.VkDevice.init(std.testing.allocator, 0);
    defer dev.deinit();
    dev.subgroup_size_control = true;
    dev.subgroup_size = 32;
    dev.subgroup_min_size = 8;
    dev.subgroup_max_size = 32;
    dev.subgroup_required_size_stages_compute = true;
    dev.coopmat_support = true;
    dev.subgroup_require_full_support = true;
    dev.coopmat_m = 8;
    dev.coopmat_n = 8;

    var med_cm1: pipeline.VkPipeline = .{
        .name = "matmul_q4_k_f32_cm1",
        .is_cm1 = true,
        .is_cm2 = false,
        .push_constant_size = 0,
        .parameter_count = 0,
        .wg_denoms = .{ 64, 64, 1 },
        .alignment = 64,
    };
    var med_scalar: pipeline.VkPipeline = .{
        .name = "matmul_q4_k_f32",
        .is_cm2 = false,
        .push_constant_size = 0,
        .parameter_count = 0,
        .wg_denoms = .{ 64, 64, 1 },
        .alignment = 64,
    };
    var large_pip: pipeline.VkPipeline = .{
        .name = "matmul_q4_k_f32_cm1",
        .is_cm1 = true,
        .is_cm2 = false,
        .push_constant_size = 0,
        .parameter_count = 0,
        .wg_denoms = .{ 128, 128, 1 },
        .alignment = 128,
    };
    var small_pip: pipeline.VkPipeline = .{
        .name = "matmul_q4_k_f32_cm1",
        .is_cm1 = true,
        .is_cm2 = false,
        .push_constant_size = 0,
        .parameter_count = 0,
        .wg_denoms = .{ 32, 32, 1 },
        .alignment = 32,
    };

    var reg: PipelineRegistry = undefined;
    reg.device = &dev;
    reg.mul_mat_threshold_m = 32;
    reg.mul_mat_threshold_l = 64;

    const mp_cm1: pipeline.VkMatmulPipeline = .{ .s = &small_pip, .m = &med_cm1, .l = &large_pip };
    try std.testing.expectEqual(@as(?*pipeline.VkPipeline, &med_cm1), reg.selectMulMatFromGroup(&mp_cm1, 2048, 512, 2048));

    dev.kernel.cm1_simd = 16;
    try std.testing.expectEqual(@as(?*pipeline.VkPipeline, &large_pip), reg.selectMulMatFromGroup(&mp_cm1, 2048, 512, 2048));
    dev.kernel.cm1_simd = null;

    // Scalar pipelines keep large tile selection.
    const mp_scalar: pipeline.VkMatmulPipeline = .{ .s = &small_pip, .m = &med_scalar, .l = &large_pip };
    try std.testing.expectEqual(@as(?*pipeline.VkPipeline, &large_pip), reg.selectMulMatFromGroup(&mp_scalar, 2048, 512, 2048));

    // Fixed wave32/Xe2 devices keep large tile selection.
    dev.subgroup_min_size = 16;
    try std.testing.expectEqual(@as(?*pipeline.VkPipeline, &large_pip), reg.selectMulMatFromGroup(&mp_cm1, 2048, 512, 2048));
}

test "PipelineRegistry configured matmul tile falls back for unsupported shapes" {
    var dev = device_mod.VkDevice.init(std.testing.allocator, 0);
    defer dev.deinit();
    dev.kernel.matmul_tile = .small;

    var small: pipeline.VkPipeline = .{
        .name = "small",
        .is_cm2 = false,
        .push_constant_size = 0,
        .parameter_count = 0,
        .wg_denoms = .{ 32, 32, 1 },
        .alignment = 32,
    };
    var medium: pipeline.VkPipeline = .{
        .name = "medium",
        .is_cm2 = false,
        .push_constant_size = 0,
        .parameter_count = 0,
        .wg_denoms = .{ 64, 64, 1 },
        .alignment = 64,
    };
    var large: pipeline.VkPipeline = .{
        .name = "large",
        .is_cm2 = false,
        .push_constant_size = 0,
        .parameter_count = 0,
        .wg_denoms = .{ 128, 128, 1 },
        .alignment = 128,
    };
    const group: pipeline.VkMatmulPipeline = .{ .s = &small, .m = &medium, .l = &large };

    try std.testing.expectEqual(@as(?*pipeline.VkPipeline, &medium), PipelineRegistry.preferredTile(&dev, &group, 97, 35, 2048));
    try std.testing.expectEqual(@as(?*pipeline.VkPipeline, &small), PipelineRegistry.preferredTile(&dev, &group, 96, 64, 2048));
}

test "PipelineRegistry static embedded shader honors profile alias" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();
    var dev = device_mod.VkDevice.init(allocator, 0);
    defer dev.deinit();

    const shader_name = try allocator.dupe(u8, "replacement_add_f32");
    const shader_bytes = try allocator.dupe(u8, "profile shader bytes");
    try dev.external_shaders.put(allocator, shader_name, .{ .name = shader_name, .data = shader_bytes });

    const requested_name = "add_f32";
    const override = &dev.kernel.shader_overrides[0];
    @memcpy(override.key[0..requested_name.len], requested_name);
    @memcpy(override.value[0..shader_name.len], shader_name);
    override.key_len = @intCast(requested_name.len);
    override.value_len = @intCast(shader_name.len);
    dev.kernel.shader_override_count = 1;

    const selected = PipelineRegistry.resolveStaticShaderData(&dev, .embedded, requested_name).?;
    try std.testing.expectEqualStrings(shader_name, selected.name);
}

test "PipelineRegistry resolved device shader overrides precede availability selection" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();
    var dev = device_mod.VkDevice.init(allocator, 0);
    defer dev.deinit();
    dev.float_controls_rte_fp16 = true;

    const register = struct {
        fn call(device: *device_mod.VkDevice, a: std.mem.Allocator, name: []const u8) !void {
            const owned_name = try a.dupe(u8, name);
            const bytes = try a.dupe(u8, "shader bytes");
            try device.external_shaders.put(a, owned_name, .{ .name = owned_name, .data = bytes });
        }
    }.call;
    try register(&dev, allocator, "base_rte");
    try register(&dev, allocator, "base_replacement");
    try register(&dev, allocator, "rte_replacement");

    const names: ResolvedShaderNames = .{ .base = "base", .rte = "base_rte" };
    try std.testing.expectEqualStrings("base_rte", PipelineRegistry.resolveDeviceShaderName(&dev, names).?);

    // An explicit base mapping wins even if the RTE variant is available and
    // the original base shader is not present.
    var override = &dev.kernel.shader_overrides[0];
    @memcpy(override.key[0..4], "base");
    @memcpy(override.value[0..16], "base_replacement");
    override.key_len = 4;
    override.value_len = 16;
    dev.kernel.shader_override_count = 1;
    try std.testing.expectEqualStrings("base_replacement", PipelineRegistry.resolveDeviceShaderName(&dev, names).?);

    // RTE mappings are also resolved before availability checks.
    dev.kernel.shader_override_count = 0;
    override = &dev.kernel.shader_overrides[0];
    @memcpy(override.key[0..8], "base_rte");
    @memcpy(override.value[0..15], "rte_replacement");
    override.key_len = 8;
    override.value_len = 15;
    dev.kernel.shader_override_count = 1;
    try std.testing.expectEqualStrings("rte_replacement", PipelineRegistry.resolveDeviceShaderName(&dev, names).?);
}
