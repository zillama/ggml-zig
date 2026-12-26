// Pipeline spec metadata extracted from pipeline_registry.zig.
// and fixed pipeline lookup patterns.

const std = @import("std");
const ops = @import("../compute/ops.zig");
const push_constants = @import("push_constants.zig");
const descriptor = @import("descriptor.zig");
const shader = @import("shader.zig");

pub const StaticPipelineSource = enum {
    embedded,
    device,
};

pub const StaticPipelineSpecialization = union(enum) {
    none,
    u32: u32,
    pair: [2]u32,
    rms_norm_block_size: u32,
    rms_norm_mul_block_size: u32,
    cumsum,
    subgroup_size,
};

pub const StaticPipelineSpec = struct {
    slot_field: []const u8,
    pipeline_name: []const u8,
    shader_name: ?[]const u8 = null,
    source: StaticPipelineSource,
    push_constant_size: u32,
    parameter_count: u32,
    wg_denoms: [3]u32,
    alignment: u32 = 1,
    disable_robustness: bool = false,
    require_full_subgroups: bool = false,
    required_subgroup_size: u32 = 0,
    specialization: StaticPipelineSpecialization = .none,
};

pub const ResolvedShaderNames = struct {
    base: []const u8,
    rte: ?[]const u8 = null,
};

pub const ResolvedDevicePipelineSpec = struct {
    slot_field: []const u8,
    shader_names: ResolvedShaderNames,
    push_constant_size: u32,
    parameter_count: u32,
    wg_denoms: [3]u32,
    alignment: u32 = 1,
    disable_robustness: bool = false,
    require_full_subgroups: bool = false,
    required_subgroup_size: u32 = 0,
    specialization: StaticPipelineSpecialization = .none,
};

pub const PipelineLoadCondition = enum {
    always,
    multi_add_shader_available,
    fp16_supported,
    cumsum_supported,
    rms_subgroups,
};

pub const PipelineLoadSpecGroup = union(enum) {
    static: []const StaticPipelineSpec,
    resolved: []const ResolvedDevicePipelineSpec,
};

pub const PipelineLoadGroup = struct {
    condition: PipelineLoadCondition = .always,
    debug_log: ?[]const u8 = null,
    unmet_condition_warning: ?[]const u8 = null,
    specs: PipelineLoadSpecGroup,
};

pub const FixedOpLookupSpec = struct {
    op: ops.GgmlOp,
    slot_field: []const u8,
};

pub const BinaryPipelineLookupSpec = struct {
    op: ops.GgmlOp,
    f32_slot_field: []const u8,
    f16_slot_field: ?[]const u8 = null,
};

pub const TypePipelineLookupSpec = struct {
    pipeline_type: ops.GgmlType,
    slot_field: []const u8,
};

pub const MatmulLoadSpec = struct {
    slot_field: []const u8,
    pipeline_name: []const u8,
    variant: shader.PipelineVariant,
    aligned: bool = false,
};

pub const TypedMatmulLoadSpec = struct {
    family_field: []const u8,
    slot_field: []const u8,
    pipeline_name: []const u8,
    shader_name: []const u8,
    variant: shader.PipelineVariant,
    push_constant_size: u32,
    parameter_count: u32,
    aligned: bool = false,
};

const TypedMatmulFamilySpec = struct {
    family_field: []const u8,
    shader_suffix: []const u8,
};

pub const CopyPipelineSpec = struct {
    src_type: ops.GgmlType,
    dst_type: ops.GgmlType,
    slot_field: []const u8,
    shader_name: []const u8,
};

pub fn opToName(op: ops.GgmlOp) []const u8 {
    return switch (op) {
        .flash_attn_ext => "flash_attn",
        else => @tagName(op),
    };
}

pub fn typeToName(t: ops.GgmlType) []const u8 {
    return @tagName(t);
}

pub fn supportedTypeName(t: ops.GgmlType) ?[]const u8 {
    return switch (t) {
        .f32,
        .f16,
        .bf16,
        .i8,
        .i16,
        .i32,
        .i64,
        .q4_0,
        .q4_1,
        .q5_0,
        .q5_1,
        .q8_0,
        .q8_1,
        .q2_k,
        .q3_k,
        .q4_k,
        .q5_k,
        .q6_k,
        .iq1_s,
        .iq1_m,
        .iq2_s,
        .iq2_xs,
        .iq2_xxs,
        .iq3_s,
        .iq3_xxs,
        .iq4_xs,
        .iq4_nl,
        .mxfp4,
        => @tagName(t),
        else => null,
    };
}

pub const binary_pipeline_lookup_specs = [_]BinaryPipelineLookupSpec{
    .{ .op = .add, .f32_slot_field = "pipeline_add_f32", .f16_slot_field = "pipeline_add_f16" },
    .{ .op = .sub, .f32_slot_field = "pipeline_sub_f32", .f16_slot_field = "pipeline_sub_f16" },
    .{ .op = .mul, .f32_slot_field = "pipeline_mul_f32", .f16_slot_field = "pipeline_mul_f16" },
    .{ .op = .div, .f32_slot_field = "pipeline_div_f32", .f16_slot_field = "pipeline_div_f16" },
};

pub const unary_pipeline_lookup_specs = [_]FixedOpLookupSpec{
    .{ .op = .sqr, .slot_field = "pipeline_sqr_f32" },
    .{ .op = .sqrt, .slot_field = "pipeline_sqrt_f32" },
    .{ .op = .sin, .slot_field = "pipeline_sin_f32" },
    .{ .op = .cos, .slot_field = "pipeline_cos_f32" },
    .{ .op = .log, .slot_field = "pipeline_log_f32" },
    .{ .op = .scale, .slot_field = "pipeline_scale_f32" },
    .{ .op = .clamp, .slot_field = "pipeline_clamp_f32" },
};

pub const norm_pipeline_lookup_specs = [_]FixedOpLookupSpec{
    .{ .op = .norm, .slot_field = "pipeline_norm_f32" },
    .{ .op = .group_norm, .slot_field = "pipeline_group_norm_f32" },
    .{ .op = .l2_norm, .slot_field = "pipeline_l2_norm_f32" },
};

pub const attention_pipeline_lookup_specs = [_]FixedOpLookupSpec{
    .{ .op = .soft_max, .slot_field = "pipeline_soft_max_f32" },
    .{ .op = .diag_mask_inf, .slot_field = "pipeline_diag_mask_inf_f32" },
};

pub const flash_attn_pipeline_lookup_specs = [_]TypePipelineLookupSpec{
    .{ .pipeline_type = .f16, .slot_field = "pipeline_flash_attn_f16" },
    .{ .pipeline_type = .f32, .slot_field = "pipeline_flash_attn_f32" },
};

pub const general_op_pipeline_lookup_specs = [_]FixedOpLookupSpec{
    .{ .op = .concat, .slot_field = "pipeline_concat_f32" },
    .{ .op = .repeat, .slot_field = "pipeline_repeat_f32" },
    .{ .op = .repeat_back, .slot_field = "pipeline_repeat_back_f32" },
    .{ .op = .sum_rows, .slot_field = "pipeline_sum_rows_f32" },
    .{ .op = .cumsum, .slot_field = "pipeline_cumsum_f32" },
    .{ .op = .leaky_relu, .slot_field = "pipeline_leaky_relu_f32" },
    .{ .op = .arange, .slot_field = "pipeline_arange_f32" },
    .{ .op = .fill, .slot_field = "pipeline_fill_f32" },
    .{ .op = .glu, .slot_field = "pipeline_glu_f32" },
    .{ .op = .timestep_embedding, .slot_field = "pipeline_timestep_embedding_f32" },
    .{ .op = .im2col, .slot_field = "pipeline_im2col_f32" },
    .{ .op = .pool_2d, .slot_field = "pipeline_pool_2d_f32" },
};

pub const embedded_basic_pipeline_specs = [_]StaticPipelineSpec{
    .{
        .slot_field = "pipeline_add_f32",
        .pipeline_name = "add_f32",
        .source = .embedded,
        .push_constant_size = @sizeOf(push_constants.OpBinaryPushConstants),
        .parameter_count = 3,
        .wg_denoms = .{ 256, 1, 1 },
    },
    .{
        .slot_field = "pipeline_scale_f32",
        .pipeline_name = "scale_f32",
        .source = .embedded,
        .push_constant_size = @sizeOf(push_constants.OpUnaryPushConstants),
        .parameter_count = 2,
        // Embedded `scale_f32.comp` uses `local_size_x = 256` (1 element/thread), not `scale.comp`'s 128*4=512.
        .wg_denoms = .{ 256, 1, 1 },
    },
    .{
        .slot_field = "pipeline_clamp_f32",
        .pipeline_name = "clamp_f32",
        .source = .embedded,
        .push_constant_size = @sizeOf(push_constants.OpUnaryPushConstants),
        .parameter_count = 2,
        .wg_denoms = .{ 512, 1, 1 },
    },
};

pub const multi_add_pipeline_specs = [_]StaticPipelineSpec{
    .{
        .slot_field = "pipeline_multi_add_2",
        .pipeline_name = "multi_add_f32_2",
        .shader_name = "multi_add_f32",
        .source = .device,
        .push_constant_size = @sizeOf(push_constants.OpMultiAddPushConstants),
        .parameter_count = descriptor.MAX_PARAMETER_COUNT,
        .wg_denoms = .{ 512, 1, 1 },
        .specialization = .{ .u32 = 3 },
    },
    .{
        .slot_field = "pipeline_multi_add_3",
        .pipeline_name = "multi_add_f32_3",
        .shader_name = "multi_add_f32",
        .source = .device,
        .push_constant_size = @sizeOf(push_constants.OpMultiAddPushConstants),
        .parameter_count = descriptor.MAX_PARAMETER_COUNT,
        .wg_denoms = .{ 512, 1, 1 },
        .specialization = .{ .u32 = 4 },
    },
    .{
        .slot_field = "pipeline_multi_add_4",
        .pipeline_name = "multi_add_f32_4",
        .shader_name = "multi_add_f32",
        .source = .device,
        .push_constant_size = @sizeOf(push_constants.OpMultiAddPushConstants),
        .parameter_count = descriptor.MAX_PARAMETER_COUNT,
        .wg_denoms = .{ 512, 1, 1 },
        .specialization = .{ .u32 = 5 },
    },
    .{
        .slot_field = "pipeline_multi_add_5",
        .pipeline_name = "multi_add_f32_5",
        .shader_name = "multi_add_f32",
        .source = .device,
        .push_constant_size = @sizeOf(push_constants.OpMultiAddPushConstants),
        .parameter_count = descriptor.MAX_PARAMETER_COUNT,
        .wg_denoms = .{ 512, 1, 1 },
        .specialization = .{ .u32 = 6 },
    },
    .{
        .slot_field = "pipeline_multi_add_6",
        .pipeline_name = "multi_add_f32_6",
        .shader_name = "multi_add_f32",
        .source = .device,
        .push_constant_size = @sizeOf(push_constants.OpMultiAddPushConstants),
        .parameter_count = descriptor.MAX_PARAMETER_COUNT,
        .wg_denoms = .{ 512, 1, 1 },
        .specialization = .{ .u32 = 7 },
    },
    .{
        .slot_field = "pipeline_multi_add_7",
        .pipeline_name = "multi_add_f32_7",
        .shader_name = "multi_add_f32",
        .source = .device,
        .push_constant_size = @sizeOf(push_constants.OpMultiAddPushConstants),
        .parameter_count = descriptor.MAX_PARAMETER_COUNT,
        .wg_denoms = .{ 512, 1, 1 },
        .specialization = .{ .u32 = 8 },
    },
    .{
        .slot_field = "pipeline_multi_add_8",
        .pipeline_name = "multi_add_f32_8",
        .shader_name = "multi_add_f32",
        .source = .device,
        .push_constant_size = @sizeOf(push_constants.OpMultiAddPushConstants),
        .parameter_count = descriptor.MAX_PARAMETER_COUNT,
        .wg_denoms = .{ 512, 1, 1 },
        .specialization = .{ .u32 = 9 },
    },
};

pub const embedded_fusion_pipeline_specs = [_]StaticPipelineSpec{
    .{
        .slot_field = "pipeline_rms_norm_mul",
        .pipeline_name = "rms_norm_mul_f32",
        .shader_name = "rms_norm_f32",
        .source = .device,
        .push_constant_size = @sizeOf(push_constants.OpBinaryPushConstants),
        .parameter_count = 4,
        .wg_denoms = .{ 1, 1, 1 },
        .disable_robustness = true,
        .specialization = .{ .rms_norm_mul_block_size = 512 },
    },
    .{
        .slot_field = "pipeline_rms_norm_mul_rope_norm",
        .pipeline_name = "rms_norm_mul_rope_f32_f32",
        .shader_name = "rms_norm_mul_rope_f32_f32",
        .source = .device,
        .push_constant_size = @sizeOf(push_constants.OpRmsNormMulRopePushConstants),
        .parameter_count = 7,
        .wg_denoms = .{ 1, 1, 1 },
        .disable_robustness = true,
        .specialization = .{ .rms_norm_mul_block_size = 512 },
    },
    .{
        .slot_field = "pipeline_rms_norm_mul_rope_neox",
        .pipeline_name = "rms_norm_mul_rope_neox_f32",
        .shader_name = "rms_norm_mul_rope_f32_f32",
        .source = .device,
        .push_constant_size = @sizeOf(push_constants.OpRmsNormMulRopePushConstants),
        .parameter_count = 7,
        .wg_denoms = .{ 1, 1, 1 },
        .disable_robustness = true,
        .specialization = .{ .rms_norm_mul_block_size = 512 },
    },
    .{
        .slot_field = "pipeline_rope_set_rows",
        .pipeline_name = "rope_set_rows_f32",
        .source = .embedded,
        .push_constant_size = @sizeOf(push_constants.OpRopePushConstants),
        .parameter_count = 5,
        .wg_denoms = .{ 1, 512, 1 },
    },
};

pub const vendored_rope_pipeline_specs = [_]StaticPipelineSpec{
    .{
        .slot_field = "pipeline_rope_norm_f32",
        .pipeline_name = "rope_norm_f32",
        .source = .device,
        .push_constant_size = @sizeOf(push_constants.OpRopePushConstants),
        .parameter_count = 5,
        .wg_denoms = .{ 1, 512, 1 },
    },
    .{
        .slot_field = "pipeline_rope_neox_f32",
        .pipeline_name = "rope_neox_f32",
        .source = .device,
        .push_constant_size = @sizeOf(push_constants.OpRopePushConstants),
        .parameter_count = 5,
        .wg_denoms = .{ 1, 512, 1 },
    },
    .{
        .slot_field = "pipeline_rope_multi_f32",
        .pipeline_name = "rope_multi_f32",
        .source = .device,
        .push_constant_size = @sizeOf(push_constants.OpRopePushConstants),
        .parameter_count = 5,
        .wg_denoms = .{ 1, 512, 1 },
    },
    .{
        .slot_field = "pipeline_rope_vision_f32",
        .pipeline_name = "rope_vision_f32",
        .source = .device,
        .push_constant_size = @sizeOf(push_constants.OpRopePushConstants),
        .parameter_count = 5,
        .wg_denoms = .{ 1, 512, 1 },
    },
};

pub const vendored_memory_pipeline_specs = [_]StaticPipelineSpec{
    .{
        .slot_field = "pipeline_concat_f32",
        .pipeline_name = "concat_f32",
        .source = .device,
        .push_constant_size = @sizeOf(push_constants.OpBinaryPushConstants),
        .parameter_count = 3,
        .wg_denoms = .{ 512, 1, 1 },
    },
    .{
        .slot_field = "pipeline_repeat_f32",
        .pipeline_name = "repeat_f32",
        .source = .device,
        .push_constant_size = @sizeOf(push_constants.OpUnaryPushConstants),
        .parameter_count = 2,
        .wg_denoms = .{ 512, 1, 1 },
        .specialization = .{ .u32 = 0 },
    },
    .{
        .slot_field = "pipeline_repeat_back_f32",
        .pipeline_name = "repeat_back_f32",
        .source = .device,
        .push_constant_size = @sizeOf(push_constants.OpUnaryPushConstants),
        .parameter_count = 2,
        .wg_denoms = .{ 512, 1, 1 },
        .specialization = .{ .u32 = 0 },
    },
};

pub const vendored_unary_pipeline_specs = [_]StaticPipelineSpec{
    .{
        .slot_field = "pipeline_sqr_f32",
        .pipeline_name = "sqr_f32",
        .source = .device,
        .push_constant_size = @sizeOf(push_constants.OpUnaryPushConstants),
        .parameter_count = 2,
        .wg_denoms = .{ 512, 1, 1 },
    },
    .{
        .slot_field = "pipeline_sqrt_f32",
        .pipeline_name = "sqrt_f32",
        .source = .device,
        .push_constant_size = @sizeOf(push_constants.OpUnaryPushConstants),
        .parameter_count = 2,
        .wg_denoms = .{ 512, 1, 1 },
    },
    .{
        .slot_field = "pipeline_sin_f32",
        .pipeline_name = "sin_f32",
        .source = .device,
        .push_constant_size = @sizeOf(push_constants.OpUnaryPushConstants),
        .parameter_count = 2,
        .wg_denoms = .{ 512, 1, 1 },
    },
    .{
        .slot_field = "pipeline_cos_f32",
        .pipeline_name = "cos_f32",
        .source = .device,
        .push_constant_size = @sizeOf(push_constants.OpUnaryPushConstants),
        .parameter_count = 2,
        .wg_denoms = .{ 512, 1, 1 },
    },
};

pub const vendored_norm_pipeline_specs = [_]StaticPipelineSpec{
    .{
        .slot_field = "pipeline_norm_f32",
        .pipeline_name = "norm_f32",
        .source = .device,
        .push_constant_size = @sizeOf(push_constants.OpPushConstants),
        .parameter_count = 2,
        .wg_denoms = .{ 1, 1, 1 },
    },
    .{
        .slot_field = "pipeline_group_norm_f32",
        .pipeline_name = "group_norm_f32",
        .source = .device,
        .push_constant_size = @sizeOf(push_constants.OpPushConstants),
        .parameter_count = 2,
        .wg_denoms = .{ 1, 1, 1 },
    },
    .{
        .slot_field = "pipeline_l2_norm_f32",
        .pipeline_name = "l2_norm_f32",
        .source = .device,
        .push_constant_size = @sizeOf(push_constants.OpPushConstants),
        .parameter_count = 2,
        .wg_denoms = .{ 1, 1, 1 },
    },
};

pub const rms_norm_pipeline_specs = [_]StaticPipelineSpec{
    .{
        .slot_field = "pipeline_rms_norm_f32_128",
        .pipeline_name = "rms_norm_f32_128",
        .shader_name = "rms_norm_f32",
        .source = .device,
        .push_constant_size = @sizeOf(push_constants.OpBinaryPushConstants),
        .parameter_count = 4,
        .wg_denoms = .{ 1, 1, 1 },
        .disable_robustness = true,
        .specialization = .{ .rms_norm_block_size = 128 },
    },
    .{
        .slot_field = "pipeline_rms_norm_f32_256",
        .pipeline_name = "rms_norm_f32_256",
        .shader_name = "rms_norm_f32",
        .source = .device,
        .push_constant_size = @sizeOf(push_constants.OpBinaryPushConstants),
        .parameter_count = 4,
        .wg_denoms = .{ 1, 1, 1 },
        .disable_robustness = true,
        .specialization = .{ .rms_norm_block_size = 256 },
    },
    .{
        .slot_field = "pipeline_rms_norm_f32_512",
        .pipeline_name = "rms_norm_f32_512",
        .shader_name = "rms_norm_f32",
        .source = .device,
        .push_constant_size = @sizeOf(push_constants.OpBinaryPushConstants),
        .parameter_count = 4,
        .wg_denoms = .{ 1, 1, 1 },
        .disable_robustness = true,
        .specialization = .{ .rms_norm_block_size = 512 },
    },
};

pub const rms_norm_subgroup_pipeline_specs = [_]StaticPipelineSpec{
    .{
        .slot_field = "pipeline_rms_norm_f32_subgroup_128",
        .pipeline_name = "rms_norm_f32_128_subgroup",
        .shader_name = "rms_norm_f32_subgroup",
        .source = .device,
        .push_constant_size = @sizeOf(push_constants.OpBinaryPushConstants),
        .parameter_count = 4,
        .wg_denoms = .{ 1, 1, 1 },
        .disable_robustness = true,
        .require_full_subgroups = true,
        .specialization = .{ .rms_norm_block_size = 128 },
    },
    .{
        .slot_field = "pipeline_rms_norm_f32_subgroup_256",
        .pipeline_name = "rms_norm_f32_256_subgroup",
        .shader_name = "rms_norm_f32_subgroup",
        .source = .device,
        .push_constant_size = @sizeOf(push_constants.OpBinaryPushConstants),
        .parameter_count = 4,
        .wg_denoms = .{ 1, 1, 1 },
        .disable_robustness = true,
        .require_full_subgroups = true,
        .specialization = .{ .rms_norm_block_size = 256 },
    },
    .{
        .slot_field = "pipeline_rms_norm_f32_subgroup_512",
        .pipeline_name = "rms_norm_f32_512_subgroup",
        .shader_name = "rms_norm_f32_subgroup",
        .source = .device,
        .push_constant_size = @sizeOf(push_constants.OpBinaryPushConstants),
        .parameter_count = 4,
        .wg_denoms = .{ 1, 1, 1 },
        .disable_robustness = true,
        .require_full_subgroups = true,
        .specialization = .{ .rms_norm_block_size = 512 },
    },
};

pub const vendored_attention_pipeline_specs = [_]StaticPipelineSpec{
    .{
        .slot_field = "pipeline_diag_mask_inf_f32",
        .pipeline_name = "diag_mask_inf_f32",
        .source = .device,
        .push_constant_size = @sizeOf(push_constants.OpDiagMaskPushConstants),
        .parameter_count = 2,
        .wg_denoms = .{ 1, 512, 1 },
        .disable_robustness = true,
    },
    .{
        .slot_field = "pipeline_soft_max_f32",
        .pipeline_name = "soft_max_f32",
        .source = .device,
        .push_constant_size = @sizeOf(push_constants.OpSoftMaxPushConstants),
        .parameter_count = 4,
        .wg_denoms = .{ 1, 1, 1 },
        .specialization = .subgroup_size,
    },
};

pub const vendored_special_pipeline_specs = [_]StaticPipelineSpec{
    .{
        .slot_field = "pipeline_sum_rows_f32",
        .pipeline_name = "sum_rows_f32",
        .source = .device,
        .push_constant_size = @sizeOf(push_constants.OpSumRowsPushConstants),
        .parameter_count = 2,
        .wg_denoms = .{ 1, 1, 1 },
        .specialization = .subgroup_size,
    },
    .{
        .slot_field = "pipeline_leaky_relu_f32",
        .pipeline_name = "leaky_relu_f32",
        .source = .device,
        .push_constant_size = @sizeOf(push_constants.OpPushConstants),
        .parameter_count = 2,
        .wg_denoms = .{ 512, 1, 1 },
    },
    .{
        .slot_field = "pipeline_arange_f32",
        .pipeline_name = "arange_f32",
        .source = .device,
        .push_constant_size = @sizeOf(push_constants.OpPushConstants),
        .parameter_count = 1,
        .wg_denoms = .{ 512, 1, 1 },
    },
    .{
        .slot_field = "pipeline_fill_f32",
        .pipeline_name = "fill_f32",
        .source = .device,
        .push_constant_size = @sizeOf(push_constants.OpPushConstants),
        .parameter_count = 1,
        .wg_denoms = .{ 512, 1, 1 },
    },
    .{
        .slot_field = "pipeline_timestep_embedding_f32",
        .pipeline_name = "timestep_embedding_f32",
        .source = .device,
        .push_constant_size = @sizeOf(push_constants.OpTimestepEmbeddingPushConstants),
        .parameter_count = 2,
        .wg_denoms = .{ 256, 1, 1 },
    },
    .{
        .slot_field = "pipeline_im2col_f32",
        .pipeline_name = "im2col_f32",
        .source = .device,
        .push_constant_size = @sizeOf(push_constants.OpIm2ColPushConstants),
        .parameter_count = 2,
        .wg_denoms = .{ 512, 1, 1 },
        .disable_robustness = true,
    },
    .{
        .slot_field = "pipeline_pool_2d_f32",
        .pipeline_name = "pool2d_f32",
        .source = .device,
        .push_constant_size = @sizeOf(push_constants.OpPool2dPushConstants),
        .parameter_count = 2,
        .wg_denoms = .{ 512, 1, 1 },
    },
    .{
        .slot_field = "pipeline_tri_f32",
        .pipeline_name = "tri_f32",
        .source = .device,
        .push_constant_size = @sizeOf(push_constants.OpUnaryPushConstants),
        .parameter_count = 2,
        .wg_denoms = .{ 512, 1, 1 },
    },
    .{
        .slot_field = "pipeline_tri_f16",
        .pipeline_name = "tri_f16",
        .source = .device,
        .push_constant_size = @sizeOf(push_constants.OpUnaryPushConstants),
        .parameter_count = 2,
        .wg_denoms = .{ 512, 1, 1 },
    },
    .{
        .slot_field = "pipeline_matmul_split_k_reduce",
        .pipeline_name = "split_k_reduce",
        .source = .device,
        .push_constant_size = @sizeOf(push_constants.MatMulSplitKReducePushConstants),
        .parameter_count = 2,
        .wg_denoms = .{ 256 * 4, 1, 1 },
        .disable_robustness = true,
    },
};

pub const vendored_cumsum_pipeline_specs = [_]StaticPipelineSpec{
    .{
        .slot_field = "pipeline_cumsum_f32",
        .pipeline_name = "cumsum_f32",
        .shader_name = "cumsum_f32",
        .source = .device,
        .push_constant_size = @sizeOf(push_constants.OpSumRowsPushConstants),
        .parameter_count = 2,
        .wg_denoms = .{ 1, 1, 1 },
        .disable_robustness = true,
        .require_full_subgroups = true,
        .specialization = .cumsum,
    },
};

pub const resolved_binary_f32_pipeline_specs = [_]ResolvedDevicePipelineSpec{
    .{
        .slot_field = "pipeline_mul_f32",
        .shader_names = .{ .base = "mul_f32_f32_f32", .rte = "mul_f32_f32_f32_rte" },
        .push_constant_size = @sizeOf(push_constants.OpBinaryPushConstants),
        .parameter_count = 3,
        .wg_denoms = .{ 512, 1, 1 },
        .specialization = .{ .u32 = 0 },
    },
    .{
        .slot_field = "pipeline_sub_f32",
        .shader_names = .{ .base = "sub_f32_f32_f32", .rte = "sub_f32_f32_f32_rte" },
        .push_constant_size = @sizeOf(push_constants.OpBinaryPushConstants),
        .parameter_count = 3,
        .wg_denoms = .{ 512, 1, 1 },
        .specialization = .{ .u32 = 0 },
    },
    .{
        .slot_field = "pipeline_div_f32",
        .shader_names = .{ .base = "div_f32_f32_f32", .rte = "div_f32_f32_f32_rte" },
        .push_constant_size = @sizeOf(push_constants.OpBinaryPushConstants),
        .parameter_count = 3,
        .wg_denoms = .{ 512, 1, 1 },
        .specialization = .{ .u32 = 0 },
    },
};

pub const resolved_binary_f16_pipeline_specs = [_]ResolvedDevicePipelineSpec{
    .{
        .slot_field = "pipeline_add_f16",
        .shader_names = .{ .base = "add_f16_f16_f16", .rte = "add_f16_f16_f16_rte" },
        .push_constant_size = @sizeOf(push_constants.OpBinaryPushConstants),
        .parameter_count = 3,
        .wg_denoms = .{ 512, 1, 1 },
        .specialization = .{ .u32 = 0 },
    },
    .{
        .slot_field = "pipeline_mul_f16",
        .shader_names = .{ .base = "mul_f16_f16_f16", .rte = "mul_f16_f16_f16_rte" },
        .push_constant_size = @sizeOf(push_constants.OpBinaryPushConstants),
        .parameter_count = 3,
        .wg_denoms = .{ 512, 1, 1 },
        .specialization = .{ .u32 = 0 },
    },
    .{
        .slot_field = "pipeline_sub_f16",
        .shader_names = .{ .base = "sub_f16_f16_f16", .rte = "sub_f16_f16_f16_rte" },
        .push_constant_size = @sizeOf(push_constants.OpBinaryPushConstants),
        .parameter_count = 3,
        .wg_denoms = .{ 512, 1, 1 },
        .specialization = .{ .u32 = 0 },
    },
    .{
        .slot_field = "pipeline_div_f16",
        .shader_names = .{ .base = "div_f16_f16_f16", .rte = "div_f16_f16_f16_rte" },
        .push_constant_size = @sizeOf(push_constants.OpBinaryPushConstants),
        .parameter_count = 3,
        .wg_denoms = .{ 512, 1, 1 },
        .specialization = .{ .u32 = 0 },
    },
};

pub const resolved_unary_pipeline_specs = [_]ResolvedDevicePipelineSpec{
    .{
        .slot_field = "pipeline_log_f32",
        .shader_names = .{ .base = "log_f32", .rte = "log_f32_rte" },
        .push_constant_size = @sizeOf(push_constants.OpUnaryPushConstants),
        .parameter_count = 2,
        .wg_denoms = .{ 512, 1, 1 },
    },
};

pub const matmul_f16_load_specs = [_]MatmulLoadSpec{
    .{ .slot_field = "s", .pipeline_name = "matmul_f16_s", .variant = .small },
    .{ .slot_field = "m", .pipeline_name = "matmul_f16_m", .variant = .medium },
    .{ .slot_field = "l", .pipeline_name = "matmul_f16_l", .variant = .large },
};

pub const matmul_f32_load_specs = [_]MatmulLoadSpec{
    .{ .slot_field = "s", .pipeline_name = "matmul_f32_s", .variant = .small },
    .{ .slot_field = "m", .pipeline_name = "matmul_f32_m", .variant = .medium },
    .{ .slot_field = "l", .pipeline_name = "matmul_f32_l", .variant = .large },
    .{ .slot_field = "a_s", .pipeline_name = "matmul_f32_aligned_s", .variant = .small, .aligned = true },
    .{ .slot_field = "a_m", .pipeline_name = "matmul_f32_aligned_m", .variant = .medium, .aligned = true },
    .{ .slot_field = "a_l", .pipeline_name = "matmul_f32_aligned_l", .variant = .large, .aligned = true },
};

pub const matmul_bf16_load_specs = [_]MatmulLoadSpec{
    .{ .slot_field = "s", .pipeline_name = "matmul_bf16_s", .variant = .small },
    .{ .slot_field = "m", .pipeline_name = "matmul_bf16_m", .variant = .medium },
    .{ .slot_field = "l", .pipeline_name = "matmul_bf16_l", .variant = .large },
    .{ .slot_field = "a_s", .pipeline_name = "matmul_bf16_aligned_s", .variant = .small, .aligned = true },
    .{ .slot_field = "a_m", .pipeline_name = "matmul_bf16_aligned_m", .variant = .medium, .aligned = true },
    .{ .slot_field = "a_l", .pipeline_name = "matmul_bf16_aligned_l", .variant = .large, .aligned = true },
};

const typed_matmul_slot_specs = [_]struct {
    slot_field: []const u8,
    pipeline_suffix: []const u8,
    variant: shader.PipelineVariant,
    aligned: bool,
}{
    .{ .slot_field = "s", .pipeline_suffix = "s", .variant = .small, .aligned = false },
    .{ .slot_field = "m", .pipeline_suffix = "m", .variant = .medium, .aligned = false },
    .{ .slot_field = "l", .pipeline_suffix = "l", .variant = .large, .aligned = false },
    .{ .slot_field = "a_s", .pipeline_suffix = "s", .variant = .small, .aligned = true },
    .{ .slot_field = "a_m", .pipeline_suffix = "m", .variant = .medium, .aligned = true },
    .{ .slot_field = "a_l", .pipeline_suffix = "l", .variant = .large, .aligned = true },
};

fn buildTypedMatmulLoadSpecs(
    comptime family_fields: []const []const u8,
    comptime pipeline_prefix: []const u8,
    comptime input_suffix: []const u8,
    comptime push_constant_size: u32,
    comptime parameter_count: u32,
) [family_fields.len * typed_matmul_slot_specs.len]TypedMatmulLoadSpec {
    @setEvalBranchQuota(1_000_000);
    comptime var specs: [family_fields.len * typed_matmul_slot_specs.len]TypedMatmulLoadSpec = undefined;
    comptime var index: usize = 0;

    inline for (family_fields) |family_field| {
        inline for (typed_matmul_slot_specs) |slot_spec| {
            const shader_name = if (slot_spec.aligned)
                std.fmt.comptimePrint("{s}_{s}_{s}_aligned", .{ pipeline_prefix, family_field, input_suffix })
            else
                std.fmt.comptimePrint("{s}_{s}_{s}", .{ pipeline_prefix, family_field, input_suffix });
            const pipeline_name = if (slot_spec.aligned)
                std.fmt.comptimePrint("{s}_{s}_{s}_aligned_{s}", .{ pipeline_prefix, family_field, input_suffix, slot_spec.pipeline_suffix })
            else
                std.fmt.comptimePrint("{s}_{s}_{s}_{s}", .{ pipeline_prefix, family_field, input_suffix, slot_spec.pipeline_suffix });

            specs[index] = .{
                .family_field = family_field,
                .slot_field = slot_spec.slot_field,
                .pipeline_name = pipeline_name,
                .shader_name = shader_name,
                .variant = slot_spec.variant,
                .push_constant_size = push_constant_size,
                .parameter_count = parameter_count,
                .aligned = slot_spec.aligned,
            };
            index += 1;
        }
    }

    return specs;
}

fn buildTypedMatmulLoadSpecsWithFamilies(
    comptime family_specs: []const TypedMatmulFamilySpec,
    comptime pipeline_prefix: []const u8,
    comptime push_constant_size: u32,
    comptime parameter_count: u32,
) [family_specs.len * typed_matmul_slot_specs.len]TypedMatmulLoadSpec {
    @setEvalBranchQuota(1_000_000);
    comptime var specs: [family_specs.len * typed_matmul_slot_specs.len]TypedMatmulLoadSpec = undefined;
    comptime var index: usize = 0;

    inline for (family_specs) |family_spec| {
        inline for (typed_matmul_slot_specs) |slot_spec| {
            const shader_name = if (slot_spec.aligned)
                std.fmt.comptimePrint("{s}_{s}_aligned", .{ pipeline_prefix, family_spec.shader_suffix })
            else
                std.fmt.comptimePrint("{s}_{s}", .{ pipeline_prefix, family_spec.shader_suffix });
            const pipeline_name = if (slot_spec.aligned)
                std.fmt.comptimePrint("{s}_{s}_aligned_{s}", .{ pipeline_prefix, family_spec.shader_suffix, slot_spec.pipeline_suffix })
            else
                std.fmt.comptimePrint("{s}_{s}_{s}", .{ pipeline_prefix, family_spec.shader_suffix, slot_spec.pipeline_suffix });

            specs[index] = .{
                .family_field = family_spec.family_field,
                .slot_field = slot_spec.slot_field,
                .pipeline_name = pipeline_name,
                .shader_name = shader_name,
                .variant = slot_spec.variant,
                .push_constant_size = push_constant_size,
                .parameter_count = parameter_count,
                .aligned = slot_spec.aligned,
            };
            index += 1;
        }
    }

    return specs;
}

const matmul_f32_input_family_fields = &.{
    "q4_0",
    "q4_1",
    "q5_0",
    "q5_1",
    "q8_0",
    "q2_k",
    "q3_k",
    "q4_k",
    "q5_k",
    "q6_k",
    "iq1_s",
    "iq1_m",
    "iq2_xxs",
    "iq2_xs",
    "iq2_s",
    "iq3_xxs",
    "iq3_s",
    "iq4_xs",
    "iq4_nl",
};

pub const matmul_f32_input_load_specs = buildTypedMatmulLoadSpecs(
    matmul_f32_input_family_fields,
    "matmul",
    "f32",
    @sizeOf(push_constants.MatMatPushConstants),
    3,
);

const matmul_f16_input_families = [_]TypedMatmulFamilySpec{
    .{ .family_field = "q4_0", .shader_suffix = "q4_0_f16" },
    .{ .family_field = "q4_1", .shader_suffix = "q4_1_f16" },
    .{ .family_field = "q5_0", .shader_suffix = "q5_0_f16" },
    .{ .family_field = "q5_1", .shader_suffix = "q5_1_f16" },
    .{ .family_field = "q8_0", .shader_suffix = "q8_0_f16" },
    .{ .family_field = "q2_k", .shader_suffix = "q2_k_f16" },
    .{ .family_field = "q3_k", .shader_suffix = "q3_k_f16" },
    .{ .family_field = "q4_k", .shader_suffix = "q4_k_f16" },
    .{ .family_field = "q5_k", .shader_suffix = "q5_k_f16" },
    .{ .family_field = "q6_k", .shader_suffix = "q6_k_f16" },
    .{ .family_field = "iq1_s", .shader_suffix = "iq1_s_f16" },
    .{ .family_field = "iq1_m", .shader_suffix = "iq1_m_f16" },
    .{ .family_field = "iq2_xxs", .shader_suffix = "iq2_xxs_f16" },
    .{ .family_field = "iq2_xs", .shader_suffix = "iq2_xs_f16" },
    .{ .family_field = "iq2_s", .shader_suffix = "iq2_s_f16" },
    .{ .family_field = "iq3_xxs", .shader_suffix = "iq3_xxs_f16" },
    .{ .family_field = "iq3_s", .shader_suffix = "iq3_s_f16" },
    .{ .family_field = "iq4_xs", .shader_suffix = "iq4_xs_f16" },
    .{ .family_field = "iq4_nl", .shader_suffix = "iq4_nl_f16" },
};

pub const matmul_f16_input_load_specs = buildTypedMatmulLoadSpecsWithFamilies(
    matmul_f16_input_families[0..],
    "matmul",
    @sizeOf(push_constants.MatMatPushConstants),
    3,
);

const matmul_q8_1_input_families = [_]TypedMatmulFamilySpec{
    .{ .family_field = "q4_0", .shader_suffix = "q4_0_q8_1" },
    .{ .family_field = "q4_1", .shader_suffix = "q4_1_q8_1" },
    .{ .family_field = "q5_0", .shader_suffix = "q5_0_q8_1" },
    .{ .family_field = "q5_1", .shader_suffix = "q5_1_q8_1" },
    .{ .family_field = "q8_0", .shader_suffix = "q8_0_q8_1" },
    .{ .family_field = "q2_k", .shader_suffix = "q2_k_q8_1" },
    .{ .family_field = "q3_k", .shader_suffix = "q3_k_q8_1" },
    .{ .family_field = "q4_k", .shader_suffix = "q4_k_q8_1" },
    .{ .family_field = "q5_k", .shader_suffix = "q5_k_q8_1" },
    .{ .family_field = "q6_k", .shader_suffix = "q6_k_q8_1" },
};

pub const matmul_q8_1_input_load_specs = buildTypedMatmulLoadSpecsWithFamilies(
    matmul_q8_1_input_families[0..],
    "matmul",
    @sizeOf(push_constants.MatMatPushConstants),
    3,
);

const matmul_id_f32_input_family_fields = &.{
    "f32",
    "f16",
    "q4_0",
    "q4_1",
    "q5_0",
    "q5_1",
    "q8_0",
    "q2_k",
    "q3_k",
    "q4_k",
    "q5_k",
    "q6_k",
    "iq1_s",
    "iq1_m",
    "iq2_xxs",
    "iq2_xs",
    "iq2_s",
    "iq3_xxs",
    "iq3_s",
    "iq4_xs",
    "iq4_nl",
};

pub const matmul_id_f32_input_load_specs = buildTypedMatmulLoadSpecs(
    matmul_id_f32_input_family_fields,
    "matmul_id",
    "f32",
    @sizeOf(push_constants.MatMatIdPushConstants),
    4,
);

const matmul_id_f16_input_families = [_]TypedMatmulFamilySpec{
    .{ .family_field = "f32", .shader_suffix = "f32_f16" },
    .{ .family_field = "f16", .shader_suffix = "f16" },
    .{ .family_field = "q4_0", .shader_suffix = "q4_0_f16" },
    .{ .family_field = "q4_1", .shader_suffix = "q4_1_f16" },
    .{ .family_field = "q5_0", .shader_suffix = "q5_0_f16" },
    .{ .family_field = "q5_1", .shader_suffix = "q5_1_f16" },
    .{ .family_field = "q8_0", .shader_suffix = "q8_0_f16" },
    .{ .family_field = "q2_k", .shader_suffix = "q2_k_f16" },
    .{ .family_field = "q3_k", .shader_suffix = "q3_k_f16" },
    .{ .family_field = "q4_k", .shader_suffix = "q4_k_f16" },
    .{ .family_field = "q5_k", .shader_suffix = "q5_k_f16" },
    .{ .family_field = "q6_k", .shader_suffix = "q6_k_f16" },
    .{ .family_field = "iq1_s", .shader_suffix = "iq1_s_f16" },
    .{ .family_field = "iq1_m", .shader_suffix = "iq1_m_f16" },
    .{ .family_field = "iq2_xxs", .shader_suffix = "iq2_xxs_f16" },
    .{ .family_field = "iq2_xs", .shader_suffix = "iq2_xs_f16" },
    .{ .family_field = "iq2_s", .shader_suffix = "iq2_s_f16" },
    .{ .family_field = "iq3_xxs", .shader_suffix = "iq3_xxs_f16" },
    .{ .family_field = "iq3_s", .shader_suffix = "iq3_s_f16" },
    .{ .family_field = "iq4_xs", .shader_suffix = "iq4_xs_f16" },
    .{ .family_field = "iq4_nl", .shader_suffix = "iq4_nl_f16" },
};

pub const matmul_id_f16_input_load_specs = buildTypedMatmulLoadSpecsWithFamilies(
    matmul_id_f16_input_families[0..],
    "matmul_id",
    @sizeOf(push_constants.MatMatIdPushConstants),
    4,
);

const matmul_id_bf16_input_families = [_]TypedMatmulFamilySpec{
    .{ .family_field = "bf16", .shader_suffix = "bf16" },
};

pub const matmul_id_bf16_input_load_specs = buildTypedMatmulLoadSpecsWithFamilies(
    matmul_id_bf16_input_families[0..],
    "matmul_id",
    @sizeOf(push_constants.MatMatIdPushConstants),
    4,
);

const matmul_id_q8_1_input_families = [_]TypedMatmulFamilySpec{
    .{ .family_field = "q4_0", .shader_suffix = "q4_0_q8_1" },
    .{ .family_field = "q4_1", .shader_suffix = "q4_1_q8_1" },
    .{ .family_field = "q5_0", .shader_suffix = "q5_0_q8_1" },
    .{ .family_field = "q5_1", .shader_suffix = "q5_1_q8_1" },
    .{ .family_field = "q8_0", .shader_suffix = "q8_0_q8_1" },
    .{ .family_field = "q2_k", .shader_suffix = "q2_k_q8_1" },
    .{ .family_field = "q3_k", .shader_suffix = "q3_k_q8_1" },
    .{ .family_field = "q4_k", .shader_suffix = "q4_k_q8_1" },
    .{ .family_field = "q5_k", .shader_suffix = "q5_k_q8_1" },
    .{ .family_field = "q6_k", .shader_suffix = "q6_k_q8_1" },
};

pub const matmul_id_q8_1_input_load_specs = buildTypedMatmulLoadSpecsWithFamilies(
    matmul_id_q8_1_input_families[0..],
    "matmul_id",
    @sizeOf(push_constants.MatMatIdPushConstants),
    4,
);

pub const copy_pipeline_specs = [_]CopyPipelineSpec{
    .{ .src_type = .f32, .dst_type = .f32, .slot_field = "pipeline_cpy_f32_f32", .shader_name = "cpy_f32_f32" },
    // Vendor ggml Vulkan routes equal-width I32 copies through its 32-bit word-copy shader.
    .{ .src_type = .i32, .dst_type = .i32, .slot_field = "pipeline_cpy_f32_f32", .shader_name = "cpy_f32_f32" },
    .{ .src_type = .f32, .dst_type = .f16, .slot_field = "pipeline_cpy_f32_f16", .shader_name = "cpy_f32_f16" },
    .{ .src_type = .f32, .dst_type = .bf16, .slot_field = "pipeline_cpy_f32_bf16", .shader_name = "cpy_f32_bf16" },
    .{ .src_type = .f16, .dst_type = .f32, .slot_field = "pipeline_cpy_f16_f32", .shader_name = "cpy_f16_f32" },
    .{ .src_type = .f16, .dst_type = .f16, .slot_field = "pipeline_cpy_f16_f16", .shader_name = "cpy_f16_f16" },
};

pub const contig_copy_pipeline_specs = [_]CopyPipelineSpec{
    .{ .src_type = .f32, .dst_type = .f32, .slot_field = "pipeline_contig_cpy_f32_f32", .shader_name = "contig_cpy_f32_f32" },
    .{ .src_type = .i32, .dst_type = .i32, .slot_field = "pipeline_contig_cpy_f32_f32", .shader_name = "contig_cpy_f32_f32" },
    .{ .src_type = .f32, .dst_type = .f16, .slot_field = "pipeline_contig_cpy_f32_f16", .shader_name = "contig_cpy_f32_f16" },
    .{ .src_type = .f32, .dst_type = .bf16, .slot_field = "pipeline_contig_cpy_f32_bf16", .shader_name = "contig_cpy_f32_bf16" },
    .{ .src_type = .f16, .dst_type = .f32, .slot_field = "pipeline_contig_cpy_f16_f32", .shader_name = "contig_cpy_f16_f32" },
    .{ .src_type = .f16, .dst_type = .f16, .slot_field = "pipeline_contig_cpy_f16_f16", .shader_name = "contig_cpy_f16_f16" },
};

pub fn matmulVariantWgDenoms(variant: shader.PipelineVariant) [3]u32 {
    return switch (variant) {
        .large => .{ 128, 128, 1 },
        .medium => .{ 64, 64, 1 },
        .small => .{ 32, 32, 1 },
    };
}

pub fn matmulVariantAlignment(variant: shader.PipelineVariant) u32 {
    return switch (variant) {
        .large => 128,
        .medium => 64,
        .small => 32,
    };
}

pub const all_static_pipeline_specs = embedded_basic_pipeline_specs ++
    multi_add_pipeline_specs ++
    embedded_fusion_pipeline_specs ++
    vendored_rope_pipeline_specs ++
    vendored_memory_pipeline_specs ++
    vendored_unary_pipeline_specs ++
    vendored_norm_pipeline_specs ++
    rms_norm_pipeline_specs ++
    rms_norm_subgroup_pipeline_specs ++
    vendored_attention_pipeline_specs ++
    vendored_special_pipeline_specs ++
    vendored_cumsum_pipeline_specs;

pub const resolved_device_pipeline_specs = resolved_binary_f32_pipeline_specs ++
    resolved_binary_f16_pipeline_specs ++
    resolved_unary_pipeline_specs;

pub const load_groups = [_]PipelineLoadGroup{
    .{
        .specs = .{ .static = embedded_basic_pipeline_specs[0..] },
    },
    .{
        .condition = .multi_add_shader_available,
        .debug_log = "Loading fusion pipelines...",
        .unmet_condition_warning = "Failed to find shared multi_add_f32 shader blob; multi-add fusion will fall back to chained ADD dispatch",
        .specs = .{ .static = multi_add_pipeline_specs[0..] },
    },
    .{
        .specs = .{ .static = embedded_fusion_pipeline_specs[0..] },
    },
    .{
        .specs = .{ .static = vendored_rope_pipeline_specs[0..] },
    },
    .{
        .specs = .{ .resolved = resolved_binary_f32_pipeline_specs[0..] },
    },
    .{
        .specs = .{ .static = vendored_memory_pipeline_specs[0..] },
    },
    .{
        .specs = .{ .static = vendored_unary_pipeline_specs[0..] },
    },
    .{
        .specs = .{ .resolved = resolved_unary_pipeline_specs[0..] },
    },
    .{
        .condition = .fp16_supported,
        .specs = .{ .resolved = resolved_binary_f16_pipeline_specs[0..] },
    },
    .{
        .specs = .{ .static = vendored_norm_pipeline_specs[0..] },
    },
    .{
        .specs = .{ .static = rms_norm_pipeline_specs[0..] },
    },
    .{
        .condition = .rms_subgroups,
        .specs = .{ .static = rms_norm_subgroup_pipeline_specs[0..] },
    },
    .{
        .specs = .{ .static = vendored_attention_pipeline_specs[0..] },
    },
    .{
        .specs = .{ .static = vendored_special_pipeline_specs[0..] },
    },
    .{
        .condition = .cumsum_supported,
        .specs = .{ .static = vendored_cumsum_pipeline_specs[0..] },
    },
};

test "pipeline_specs: flash attention op name preserves vendor alias" {
    try std.testing.expectEqualStrings("flash_attn", opToName(.flash_attn_ext));
    try std.testing.expectEqualStrings("add", opToName(.add));
}

test "pipeline_specs: multi add specs share shader blob with increasing specialization" {
    try std.testing.expectEqual(@as(usize, 7), multi_add_pipeline_specs.len);

    for (multi_add_pipeline_specs, 0..) |spec, index| {
        try std.testing.expectEqualStrings("multi_add_f32", spec.shader_name.?);
        try std.testing.expectEqual(descriptor.MAX_PARAMETER_COUNT, spec.parameter_count);
        try std.testing.expectEqual([3]u32{ 512, 1, 1 }, spec.wg_denoms);

        switch (spec.specialization) {
            .u32 => |value| try std.testing.expectEqual(@as(u32, @intCast(index + 3)), value),
            else => return error.TestUnexpectedResult,
        }
    }
}

test "pipeline_specs: load groups keep fusion and fp16 gating explicit" {
    try std.testing.expectEqual(PipelineLoadCondition.multi_add_shader_available, load_groups[1].condition);

    var has_fp16_group = false;
    var has_rms_subgroup_group = false;
    var has_rms_normal_group = false;
    for (load_groups) |group| {
        has_fp16_group = has_fp16_group or group.condition == .fp16_supported;
        if (group.condition == .always) {
            switch (group.specs) {
                .static => |specs| {
                    if (specs.len == rms_norm_pipeline_specs.len and
                        std.mem.eql(u8, specs[0].slot_field, "pipeline_rms_norm_f32_128"))
                    {
                        has_rms_normal_group = true;
                    }
                },
                else => {},
            }
        }
        if (group.condition == .rms_subgroups) {
            has_rms_subgroup_group = true;
            switch (group.specs) {
                .static => |specs| try std.testing.expectEqual(@as(usize, 3), specs.len),
                else => return error.TestUnexpectedResult,
            }
        }
    }
    try std.testing.expect(has_fp16_group);
    try std.testing.expect(has_rms_normal_group);
    try std.testing.expect(has_rms_subgroup_group);

    switch (load_groups[1].specs) {
        .static => |specs| try std.testing.expectEqual(@as(usize, multi_add_pipeline_specs.len), specs.len),
        else => return error.TestUnexpectedResult,
    }

    for (load_groups) |group| {
        if (group.condition == .fp16_supported) {
            switch (group.specs) {
                .resolved => |specs| try std.testing.expectEqual(@as(usize, resolved_binary_f16_pipeline_specs.len), specs.len),
                else => return error.TestUnexpectedResult,
            }
        }
    }
}

test "pipeline_specs: RMS variants match vendor block sizes and shader names" {
    try std.testing.expectEqual(@as(usize, 3), rms_norm_pipeline_specs.len);
    try std.testing.expectEqual(@as(usize, 3), rms_norm_subgroup_pipeline_specs.len);

    const block_sizes = [_]u32{ 128, 256, 512 };
    for (block_sizes, 0..) |block_size, index| {
        try std.testing.expectEqualStrings("rms_norm_f32", rms_norm_pipeline_specs[index].shader_name.?);
        try std.testing.expectEqualStrings("rms_norm_f32_subgroup", rms_norm_subgroup_pipeline_specs[index].shader_name.?);
        switch (rms_norm_pipeline_specs[index].specialization) {
            .rms_norm_block_size => |value| try std.testing.expectEqual(block_size, value),
            else => return error.TestUnexpectedResult,
        }
        try std.testing.expect(rms_norm_subgroup_pipeline_specs[index].require_full_subgroups);
    }
}

test "pipeline_specs: matmul helpers expose expected denoms and alignment" {
    try std.testing.expectEqual([3]u32{ 128, 128, 1 }, matmulVariantWgDenoms(.large));
    try std.testing.expectEqual([3]u32{ 64, 64, 1 }, matmulVariantWgDenoms(.medium));
    try std.testing.expectEqual([3]u32{ 32, 32, 1 }, matmulVariantWgDenoms(.small));

    try std.testing.expectEqual(@as(u32, 128), matmulVariantAlignment(.large));
    try std.testing.expectEqual(@as(u32, 64), matmulVariantAlignment(.medium));
    try std.testing.expectEqual(@as(u32, 32), matmulVariantAlignment(.small));
}

test "pipeline_specs: matmul_id F32-input specs keep four-descriptor contract" {
    try std.testing.expectEqual(
        @as(usize, matmul_id_f32_input_family_fields.len * typed_matmul_slot_specs.len),
        matmul_id_f32_input_load_specs.len,
    );

    for (matmul_id_f32_input_load_specs) |spec| {
        try std.testing.expectEqual(@as(u32, 4), spec.parameter_count);
        try std.testing.expectEqual(@as(u32, @sizeOf(push_constants.MatMatIdPushConstants)), spec.push_constant_size);
    }
}

test "pipeline_specs: matmul_id additional input specs keep four-descriptor contract" {
    try std.testing.expectEqual(
        @as(usize, matmul_id_f16_input_families.len * typed_matmul_slot_specs.len),
        matmul_id_f16_input_load_specs.len,
    );
    try std.testing.expectEqual(
        @as(usize, matmul_id_bf16_input_families.len * typed_matmul_slot_specs.len),
        matmul_id_bf16_input_load_specs.len,
    );
    try std.testing.expectEqual(
        @as(usize, matmul_id_q8_1_input_families.len * typed_matmul_slot_specs.len),
        matmul_id_q8_1_input_load_specs.len,
    );

    for (matmul_id_f16_input_load_specs) |spec| {
        try std.testing.expectEqual(@as(u32, 4), spec.parameter_count);
        try std.testing.expectEqual(@as(u32, @sizeOf(push_constants.MatMatIdPushConstants)), spec.push_constant_size);
    }
    for (matmul_id_bf16_input_load_specs) |spec| {
        try std.testing.expectEqual(@as(u32, 4), spec.parameter_count);
        try std.testing.expectEqual(@as(u32, @sizeOf(push_constants.MatMatIdPushConstants)), spec.push_constant_size);
    }
    for (matmul_id_q8_1_input_load_specs) |spec| {
        try std.testing.expectEqual(@as(u32, 4), spec.parameter_count);
        try std.testing.expectEqual(@as(u32, @sizeOf(push_constants.MatMatIdPushConstants)), spec.push_constant_size);
    }
}

test "pipeline_specs: matmul_id special families keep vendor shader names" {
    try std.testing.expect(std.mem.eql(u8, matmul_id_f16_input_load_specs[typed_matmul_slot_specs.len].shader_name, "matmul_id_f16"));
    try std.testing.expect(std.mem.eql(u8, matmul_id_bf16_input_load_specs[0].shader_name, "matmul_id_bf16"));
}

test "pipeline_specs: matmul F32-input specs keep three-descriptor contract" {
    try std.testing.expectEqual(
        @as(usize, matmul_f32_input_family_fields.len * typed_matmul_slot_specs.len),
        matmul_f32_input_load_specs.len,
    );

    for (matmul_f32_input_load_specs) |spec| {
        try std.testing.expectEqual(@as(u32, 3), spec.parameter_count);
        try std.testing.expectEqual(@as(u32, @sizeOf(push_constants.MatMatPushConstants)), spec.push_constant_size);
    }
}

test "pipeline_specs: matmul Q8_1-input specs keep three-descriptor contract" {
    try std.testing.expectEqual(
        @as(usize, matmul_q8_1_input_families.len * typed_matmul_slot_specs.len),
        matmul_q8_1_input_load_specs.len,
    );

    for (matmul_q8_1_input_load_specs) |spec| {
        try std.testing.expectEqual(@as(u32, 3), spec.parameter_count);
        try std.testing.expectEqual(@as(u32, @sizeOf(push_constants.MatMatPushConstants)), spec.push_constant_size);
    }
}
