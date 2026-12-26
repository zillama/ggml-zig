// Registry field-layout metadata extracted from pipeline_registry.zig.
// This file intentionally covers registry storage and teardown groupings,
// not shader/pipeline specification metadata.

const std = @import("std");
const pipeline = @import("pipeline.zig");

const default_pipeline_slot: ?*pipeline.VkPipeline = null;
const default_matmul_pipeline_group: pipeline.VkMatmulPipeline = .{};

pub const PipelineSlotFieldSpec = struct {
    slot_field: []const u8,
};

pub const DynamicPipelineMapFieldSpec = struct {
    field_name: []const u8,
    key_type: type,
};

// Single source of truth for the fixed optional pipeline slot declarations.
pub const fixed_pipeline_slot_names = &.{
    "pipeline_add_f32",
    "pipeline_add_f16",
    "pipeline_sub_f32",
    "pipeline_sub_f16",
    "pipeline_mul_f32",
    "pipeline_mul_f16",
    "pipeline_div_f32",
    "pipeline_div_f16",
    "pipeline_sqr_f32",
    "pipeline_sqrt_f32",
    "pipeline_sin_f32",
    "pipeline_cos_f32",
    "pipeline_log_f32",
    "pipeline_scale_f32",
    "pipeline_clamp_f32",
    "pipeline_norm_f32",
    "pipeline_rms_norm_f32_128",
    "pipeline_rms_norm_f32_256",
    "pipeline_rms_norm_f32_512",
    "pipeline_rms_norm_f32_subgroup_128",
    "pipeline_rms_norm_f32_subgroup_256",
    "pipeline_rms_norm_f32_subgroup_512",
    "pipeline_group_norm_f32",
    "pipeline_l2_norm_f32",
    "pipeline_soft_max_f32",
    "pipeline_diag_mask_inf_f32",
    "pipeline_rope_norm_f32",
    "pipeline_rope_neox_f32",
    "pipeline_rope_multi_f32",
    "pipeline_rope_vision_f32",
    "pipeline_cpy_f32_f32",
    "pipeline_cpy_f32_f16",
    "pipeline_cpy_f32_bf16",
    "pipeline_cpy_f16_f32",
    "pipeline_cpy_f16_f16",
    "pipeline_contig_cpy_f32_f32",
    "pipeline_contig_cpy_f32_f16",
    "pipeline_contig_cpy_f32_bf16",
    "pipeline_contig_cpy_f16_f32",
    "pipeline_contig_cpy_f16_f16",
    "pipeline_cpy_transpose_32",
    "pipeline_cpy_transpose_16",
    "pipeline_get_rows_f32",
    "pipeline_get_rows_f16",
    "pipeline_get_rows_q4_0",
    "pipeline_concat_f32",
    "pipeline_repeat_f32",
    "pipeline_repeat_back_f32",
    "pipeline_sum_rows_f32",
    "pipeline_cumsum_f32",
    "pipeline_leaky_relu_f32",
    "pipeline_glu_f32",
    "pipeline_timestep_embedding_f32",
    "pipeline_im2col_f32",
    "pipeline_pool_2d_f32",
    "pipeline_arange_f32",
    "pipeline_fill_f32",
    "pipeline_tri_f32",
    "pipeline_tri_f16",
    "pipeline_flash_attn_f16",
    "pipeline_flash_attn_f32",
    "pipeline_matmul_split_k_reduce",
    "pipeline_multi_add_2",
    "pipeline_multi_add_3",
    "pipeline_multi_add_4",
    "pipeline_multi_add_5",
    "pipeline_multi_add_6",
    "pipeline_multi_add_7",
    "pipeline_multi_add_8",
    "pipeline_rms_norm_mul",
    "pipeline_rms_norm_mul_rope_norm",
    "pipeline_rms_norm_mul_rope_neox",
    "pipeline_rope_set_rows",
};

pub const dynamic_pipeline_map_field_specs = [_]DynamicPipelineMapFieldSpec{
    .{ .field_name = "get_rows", .key_type = u64 },
    .{ .field_name = "mul_mat_vec", .key_type = u64 },
    .{ .field_name = "mul_mat_vec_id", .key_type = u64 },
    .{ .field_name = "quantize_q8_1", .key_type = u64 },
    .{ .field_name = "mul_mat_vec_p021", .key_type = u32 },
    .{ .field_name = "mul_mat_vec_nc", .key_type = u64 },
    .{ .field_name = "set_rows", .key_type = u64 },
    .{ .field_name = "binary_elementwise", .key_type = u64 },
    .{ .field_name = "unary_elementwise", .key_type = u64 },
    .{ .field_name = "argsort", .key_type = u32 },
    .{ .field_name = "argsort_large", .key_type = u32 },
    .{ .field_name = "topk", .key_type = u32 },
    .{ .field_name = "topk_moe", .key_type = u32 },
    .{ .field_name = "solve_tri", .key_type = u64 },
    .{ .field_name = "flash_attn", .key_type = u64 },
};

pub const matmul_family_slot_names = &.{
    "f32",
    "f16",
    "bf16",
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

pub const matmul_pipeline_field_specs = blk: {
    var specs: [matmul_family_slot_names.len]PipelineSlotFieldSpec = undefined;

    for (matmul_family_slot_names, 0..) |slot_field, index| {
        specs[index] = .{ .slot_field = slot_field };
    }

    break :blk specs;
};

fn makePipelinesType(comptime slot_names: []const []const u8) type {
    comptime var field_types: [slot_names.len]type = undefined;
    comptime var field_attrs: [slot_names.len]std.builtin.Type.Struct.FieldAttributes = undefined;

    inline for (slot_names, 0..) |_, index| {
        field_types[index] = ?*pipeline.VkPipeline;
        field_attrs[index] = .{
            .default_value_ptr = @ptrCast(&default_pipeline_slot),
        };
    }

    return @Struct(.auto, null, slot_names, &field_types, &field_attrs);
}

pub const Pipelines = makePipelinesType(fixed_pipeline_slot_names);

fn makeDynamicPipelinesType(comptime specs: []const DynamicPipelineMapFieldSpec) type {
    comptime var field_names: [specs.len][]const u8 = undefined;
    comptime var field_types: [specs.len]type = undefined;
    comptime var field_attrs: [specs.len]std.builtin.Type.Struct.FieldAttributes = undefined;

    inline for (specs, 0..) |spec, index| {
        const DynamicPipelineMap = std.AutoHashMap(spec.key_type, *pipeline.VkPipeline);

        field_names[index] = spec.field_name;
        field_types[index] = DynamicPipelineMap;
        field_attrs[index] = .{
            .default_value_ptr = @ptrCast(&struct {
                const value: DynamicPipelineMap = .{
                    .unmanaged = .empty,
                    .allocator = undefined,
                    .ctx = undefined,
                };
            }.value),
        };
    }

    return @Struct(.auto, null, &field_names, &field_types, &field_attrs);
}

pub const DynamicPipelines = makeDynamicPipelinesType(dynamic_pipeline_map_field_specs[0..]);

fn makeMatmulPipelinesType(comptime specs: []const PipelineSlotFieldSpec) type {
    comptime var field_names: [specs.len][]const u8 = undefined;
    comptime var field_types: [specs.len]type = undefined;
    comptime var field_attrs: [specs.len]std.builtin.Type.Struct.FieldAttributes = undefined;

    inline for (specs, 0..) |spec, index| {
        field_names[index] = spec.slot_field;
        field_types[index] = pipeline.VkMatmulPipeline;
        field_attrs[index] = .{
            .default_value_ptr = @ptrCast(&default_matmul_pipeline_group),
        };
    }

    return @Struct(.auto, null, &field_names, &field_types, &field_attrs);
}

pub const MatmulPipelines = makeMatmulPipelinesType(matmul_pipeline_field_specs[0..]);

pub const runtime_destroy_pipeline_specs = [_]PipelineSlotFieldSpec{
    .{ .slot_field = "pipeline_add_f16" },
    .{ .slot_field = "pipeline_cpy_f32_f32" },
    .{ .slot_field = "pipeline_cpy_f32_f16" },
    .{ .slot_field = "pipeline_cpy_f32_bf16" },
    .{ .slot_field = "pipeline_cpy_f16_f32" },
    .{ .slot_field = "pipeline_cpy_f16_f16" },
    .{ .slot_field = "pipeline_contig_cpy_f32_f32" },
    .{ .slot_field = "pipeline_contig_cpy_f32_f16" },
    .{ .slot_field = "pipeline_contig_cpy_f32_bf16" },
    .{ .slot_field = "pipeline_contig_cpy_f16_f32" },
    .{ .slot_field = "pipeline_contig_cpy_f16_f16" },
    .{ .slot_field = "pipeline_cpy_transpose_32" },
    .{ .slot_field = "pipeline_cpy_transpose_16" },
    .{ .slot_field = "pipeline_get_rows_f32" },
    .{ .slot_field = "pipeline_get_rows_f16" },
    .{ .slot_field = "pipeline_get_rows_q4_0" },
    .{ .slot_field = "pipeline_glu_f32" },
    .{ .slot_field = "pipeline_timestep_embedding_f32" },
    .{ .slot_field = "pipeline_im2col_f32" },
    .{ .slot_field = "pipeline_pool_2d_f32" },
    .{ .slot_field = "pipeline_flash_attn_f16" },
    .{ .slot_field = "pipeline_flash_attn_f32" },
    .{ .slot_field = "pipeline_matmul_split_k_reduce" },
};

fn containsName(names: []const []const u8, needle: []const u8) bool {
    for (names) |name| {
        if (std.mem.eql(u8, name, needle)) {
            return true;
        }
    }
    return false;
}

test "pipeline_registry_fields: fixed pipeline slots default to null" {
    const pipelines: Pipelines = .{};

    inline for (fixed_pipeline_slot_names) |field_name| {
        try std.testing.expect(@field(pipelines, field_name) == null);
    }
}

test "pipeline_registry_fields: matmul groups start empty" {
    const matmul_groups: MatmulPipelines = .{};

    inline for (matmul_pipeline_field_specs) |spec| {
        try std.testing.expect(@field(matmul_groups, spec.slot_field).is_empty());
    }
}

test "pipeline_registry_fields: metadata keeps fusion and dynamic cache entries" {
    var saw_mul_mat_vec = false;
    var saw_mul_mat_vec_id = false;
    var saw_quantize_q8_1 = false;
    var saw_mul_mat_vec_p021 = false;
    var saw_binary_elementwise = false;
    var saw_argsort = false;
    var saw_topk = false;

    try std.testing.expect(containsName(fixed_pipeline_slot_names, "pipeline_multi_add_8"));
    try std.testing.expect(containsName(fixed_pipeline_slot_names, "pipeline_rope_set_rows"));

    inline for (dynamic_pipeline_map_field_specs) |spec| {
        if (std.mem.eql(u8, spec.field_name, "mul_mat_vec")) {
            saw_mul_mat_vec = true;
            try std.testing.expect(spec.key_type == u64);
        }
        if (std.mem.eql(u8, spec.field_name, "mul_mat_vec_id")) {
            saw_mul_mat_vec_id = true;
            try std.testing.expect(spec.key_type == u64);
        }
        if (std.mem.eql(u8, spec.field_name, "quantize_q8_1")) {
            saw_quantize_q8_1 = true;
            try std.testing.expect(spec.key_type == u64);
        }
        if (std.mem.eql(u8, spec.field_name, "mul_mat_vec_p021")) {
            saw_mul_mat_vec_p021 = true;
            try std.testing.expect(spec.key_type == u32);
        }
        if (std.mem.eql(u8, spec.field_name, "binary_elementwise")) {
            saw_binary_elementwise = true;
            try std.testing.expect(spec.key_type == u64);
        }
        if (std.mem.eql(u8, spec.field_name, "argsort")) {
            saw_argsort = true;
            try std.testing.expect(spec.key_type == u32);
        }
        if (std.mem.eql(u8, spec.field_name, "topk")) {
            saw_topk = true;
            try std.testing.expect(spec.key_type == u32);
        }
    }

    try std.testing.expect(saw_mul_mat_vec);
    try std.testing.expect(saw_mul_mat_vec_id);
    try std.testing.expect(saw_quantize_q8_1);
    try std.testing.expect(saw_mul_mat_vec_p021);
    try std.testing.expect(saw_binary_elementwise);
    try std.testing.expect(saw_argsort);
    try std.testing.expect(saw_topk);
}
