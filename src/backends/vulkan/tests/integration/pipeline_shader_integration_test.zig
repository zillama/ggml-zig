const std = @import("std");
const instance = @import("../../device/instance.zig");
const device_init = @import("../../device/device_init.zig");
const descriptor = @import("../../pipeline/descriptor.zig");
const pipeline = @import("../../pipeline/pipeline.zig");
const pipeline_registry = @import("../../pipeline/pipeline_registry.zig");
const push_constants = @import("../../pipeline/push_constants.zig");
const shader = @import("../../pipeline/shader.zig");
const embedded = @import("../../pipeline/shaders/embedded.zig");

test "pipeline registry loads valid disk shaders from the provided directory" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const valid_a: [24]u8 align(4) = .{
        0x03, 0x02, 0x23, 0x07,
        0x00, 0x00, 0x01, 0x00,
        0x00, 0x00, 0x00, 0x00,
        0x01, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x01, 0x00,
    };
    const valid_b: [24]u8 align(4) = .{
        0x03, 0x02, 0x23, 0x07,
        0x00, 0x00, 0x01, 0x00,
        0x00, 0x00, 0x00, 0x00,
        0x02, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x01, 0x00,
    };
    const invalid_spv = [_]u8{ 0x00, 0x00, 0x00, 0x00 };

    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "alpha.spv", .data = &valid_a });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "beta.spv", .data = &valid_b });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "broken.spv", .data = &invalid_spv });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "notes.txt", .data = "ignore me" });

    const abs_dir = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(abs_dir);

    var reg = pipeline_registry.PipelineRegistry.init(allocator, null);
    defer reg.deinit();

    try reg.loadShadersFromDisk(abs_dir);

    const alpha = reg.shaders.get("alpha") orelse return error.TestUnexpectedResult;
    const beta = reg.shaders.get("beta") orelse return error.TestUnexpectedResult;

    try alpha.isValidSpirV();
    try beta.isValidSpirV();
    try std.testing.expectEqualSlices(u8, &valid_a, alpha.data);
    try std.testing.expectEqualSlices(u8, &valid_b, beta.data);
    try std.testing.expect(reg.shaders.get("broken") == null);
    try std.testing.expect(reg.shaders.get("notes") == null);
    try std.testing.expectEqual(@as(usize, 2), reg.shaders.shaders.count());
}

test "pipeline registry registerShader exposes shader bytes by name" {
    const allocator = std.testing.allocator;

    var reg = pipeline_registry.PipelineRegistry.init(allocator, null);
    defer reg.deinit();

    const valid_spv: [24]u8 align(4) = .{
        0x03, 0x02, 0x23, 0x07,
        0x00, 0x00, 0x01, 0x00,
        0x00, 0x00, 0x00, 0x00,
        0x01, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x01, 0x00,
    };

    try reg.registerShader("manual_shader", &valid_spv, "main");

    const manual = reg.shaders.get("manual_shader") orelse return error.TestUnexpectedResult;
    try manual.isValidSpirV();
    try std.testing.expectEqualStrings("manual_shader", manual.name);
    try std.testing.expectEqualSlices(u8, &valid_spv, manual.data);
}

test "descriptor allocator grows across pool boundary and reset reuses sets" {
    const allocator = std.testing.allocator;

    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
    const vkd = dev.vkd orelse return error.SkipZigTest;

    try std.testing.expect(dev.descriptor_pool_initialized);
    try std.testing.expect(dev.dsl != .null_handle);

    var dsa = try descriptor.DescriptorSetAllocator.initWithLayout(
        allocator,
        vkd,
        dev.device,
        dev.dsl,
    );
    defer dsa.deinit();

    try std.testing.expectEqual(@as(usize, 0), dsa.getAllocatedCount());
    try std.testing.expectEqual(@as(usize, 0), dsa.getUsageCount());
    try std.testing.expect(!dsa.owns_dsl);
    try std.testing.expect(dsa.dsl == dev.dsl);

    const target_count: u32 = descriptor.VK_DEVICE_DESCRIPTOR_POOL_SIZE + 3;
    const target_count_usize: usize = @intCast(target_count);

    try dsa.ensureCapacity(target_count);

    try std.testing.expectEqual(target_count_usize, dsa.getAllocatedCount());
    try std.testing.expectEqual(@as(usize, 2), dsa.pools.items.len);
    try std.testing.expectEqual(descriptor.VK_DEVICE_DESCRIPTOR_POOL_SIZE, dsa.pools.items[0].allocated_sets);
    try std.testing.expectEqual(@as(u32, 3), dsa.pools.items[1].allocated_sets);
    try std.testing.expectEqual(descriptor.VK_DEVICE_DESCRIPTOR_POOL_SIZE - 3, dsa.pools.items[1].remainingCapacity());

    const first_set = try dsa.getNext();
    try std.testing.expect(first_set != .null_handle);

    for (1..target_count_usize) |_| {
        const next_set = try dsa.getNext();
        try std.testing.expect(next_set != .null_handle);
    }

    try std.testing.expectEqual(target_count_usize, dsa.getUsageCount());

    dsa.reset();
    try std.testing.expectEqual(@as(usize, 0), dsa.getUsageCount());
    try std.testing.expectEqual(target_count_usize, dsa.getAllocatedCount());

    const reused_first = try dsa.getNext();
    try std.testing.expectEqual(first_set, reused_first);
    try std.testing.expectEqual(@as(usize, 1), dsa.getUsageCount());
}

test "create_pipeline_from_shader reuses the device shared descriptor layout" {
    const allocator = std.testing.allocator;

    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
    try std.testing.expect(dev.dsl != .null_handle);

    const embedded_shader = embedded.getShader("add_f32") orelse return error.SkipZigTest;
    const shader_data = shader.ShaderData{
        .name = embedded_shader.name,
        .data = embedded_shader.data,
        .entrypoint = embedded_shader.entrypoint,
    };

    var spec = shader.SpecializationConstants.init(allocator);
    defer spec.deinit();

    var p = pipeline.VkPipeline{
        .name = "add_f32_shared_layout",
        .push_constant_size = @sizeOf(push_constants.OpBinaryPushConstants),
        .parameter_count = 3,
        .wg_denoms = .{ 256, 1, 1 },
        .alignment = 1,
    };

    const shared_dsl = dev.dsl;
    const expected_pipeline_dsl = if (dev.push_descriptor) dev.push_dsl else dev.dsl;

    try pipeline.create_pipeline_from_shader(
        dev,
        &p,
        "add_f32_shared_layout",
        shader_data,
        3,
        @sizeOf(push_constants.OpBinaryPushConstants),
        .{ 256, 1, 1 },
        spec,
        1,
        false,
        false,
        0,
        allocator,
    );
    defer pipeline.destroy_pipeline(dev, &p);

    try std.testing.expect(p.initialized);
    try std.testing.expect(p.compiled.load(.acquire));
    try std.testing.expect(p.shader_module != .null_handle);
    try std.testing.expect(p.layout != .null_handle);
    try std.testing.expect(p.pipeline != .null_handle);
    try std.testing.expectEqual(expected_pipeline_dsl, p.dsl);
    try std.testing.expect(!p.owns_dsl);

    pipeline.destroy_pipeline(dev, &p);

    try std.testing.expect(dev.dsl == shared_dsl);
    try std.testing.expect(dev.dsl != .null_handle);
    try std.testing.expect(p.pipeline == .null_handle);
    try std.testing.expect(p.layout == .null_handle);
    try std.testing.expect(p.shader_module == .null_handle);
    try std.testing.expectEqual(expected_pipeline_dsl, p.dsl);
    try std.testing.expect(!p.compiled.load(.acquire));
    try std.testing.expect(!p.initialized);
}

test "create_pipeline_cached reuses the compiled pipeline for identical keys" {
    const allocator = std.testing.allocator;

    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
    try std.testing.expect(dev.dsl != .null_handle);

    const embedded_shader = embedded.getShader("add_f32") orelse return error.SkipZigTest;
    const shader_data = shader.ShaderData{
        .name = embedded_shader.name,
        .data = embedded_shader.data,
        .entrypoint = embedded_shader.entrypoint,
    };

    var spec = shader.SpecializationConstants.init(allocator);
    defer spec.deinit();

    var cache = shader.PipelineCache.init(allocator);
    defer cache.deinit();

    var first = pipeline.VkPipeline{
        .name = "add_f32_cached",
        .push_constant_size = @sizeOf(push_constants.OpBinaryPushConstants),
        .parameter_count = 3,
        .wg_denoms = .{ 256, 1, 1 },
        .alignment = 1,
    };
    defer pipeline.destroy_pipeline(dev, &first);

    try pipeline.create_pipeline_cached(
        dev,
        &first,
        "add_f32_cached",
        shader_data,
        3,
        @sizeOf(push_constants.OpBinaryPushConstants),
        .{ 256, 1, 1 },
        spec,
        1,
        false,
        false,
        0,
        &cache,
        allocator,
    );

    const key = shader.PipelineCacheKey{
        .shader_name = "add_f32_cached",
        .wg_denoms = .{ 256, 1, 1 },
        .spec_constants_hash = shader.PipelineCache.hashSpecConstants(spec.data()),
        .disable_robustness = false,
        .require_full_subgroups = false,
        .required_subgroup_size = 0,
    };

    const cached = cache.get(key) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(usize, 1), cache.pipelines.count());
    try std.testing.expectEqual(first.pipeline, cached.pipeline);
    try std.testing.expectEqual(first.layout, cached.layout);
    try std.testing.expectEqual(first.shader_module, cached.shader_module);
    const expected_pipeline_dsl = if (dev.push_descriptor) dev.push_dsl else dev.dsl;
    try std.testing.expectEqual(expected_pipeline_dsl, cached.dsl);

    var second = pipeline.VkPipeline{
        .name = "placeholder",
        .push_constant_size = 0,
        .parameter_count = 0,
        .wg_denoms = .{ 1, 1, 1 },
        .alignment = 1,
    };

    try pipeline.create_pipeline_cached(
        dev,
        &second,
        "add_f32_cached",
        shader_data,
        3,
        @sizeOf(push_constants.OpBinaryPushConstants),
        .{ 256, 1, 1 },
        spec,
        1,
        false,
        false,
        0,
        &cache,
        allocator,
    );

    try std.testing.expectEqual(first.pipeline, second.pipeline);
    try std.testing.expectEqual(first.layout, second.layout);
    try std.testing.expectEqual(first.shader_module, second.shader_module);
    try std.testing.expectEqual(first.dsl, second.dsl);
    try std.testing.expectEqualStrings(first.name, second.name);
    try std.testing.expect(second.initialized);
    try std.testing.expect(second.compiled.load(.acquire));
    try std.testing.expect(!second.owns_dsl);
}
