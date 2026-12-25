//! Real Vulkan integration test for generated (non-vendored) SPIR-V shaders.
//!
//! Validates that every `*.spv` in `pipeline/shaders/generated/`:
//! - is structurally valid SPIR-V
//! - can be accepted by Vulkan as a shader module
//! - (when compatible with the current device feature set) can be used to create a compute pipeline

const std = @import("std");

const vk_mod = @import("../../core/vk.zig");
const vk = vk_mod.vk;

const instance = @import("../../device/instance.zig");
const device_init = @import("../../device/device_init.zig");

const shader = @import("../../pipeline/shader.zig");
const pipeline = @import("../../pipeline/pipeline.zig");
const descriptor = @import("../../pipeline/descriptor.zig");

fn bytesAsU32Slice(allocator: std.mem.Allocator, bytes: []const u8) !struct { spv: []const u32, owned: ?[]u32 } {
    if (bytes.len % @sizeOf(u32) != 0) return error.InvalidSpirVLength;

    const u32_count: usize = bytes.len / @sizeOf(u32);

    if ((@intFromPtr(bytes.ptr) & (@alignOf(u32) - 1)) == 0) {
        const ptr: [*]const u32 = @ptrCast(@alignCast(bytes.ptr));
        return .{ .spv = ptr[0..u32_count], .owned = null };
    }

    const owned = try allocator.alignedAlloc(
        u32,
        comptime @fromBackingInt(@intCast(std.math.log2_int(usize, @as(usize, @alignOf(u32))))),
        u32_count,
    );
    @memcpy(std.mem.sliceAsBytes(owned), bytes);
    return .{ .spv = owned, .owned = owned };
}

fn supportsComputePipelineForShader(dev: anytype, shader_name: []const u8) bool {
    // Cooperative matrix variants are device-dependent.
    if (std.mem.containsAtLeast(u8, shader_name, 1, "cm2")) {
        return dev.coopmat2 or dev.coopmat_support;
    }
    if (std.mem.containsAtLeast(u8, shader_name, 1, "cm1")) {
        return dev.coopmat_support;
    }

    // Some kernels are specialized for fp16/bf16.
    if (std.mem.containsAtLeast(u8, shader_name, 1, "bf16")) {
        return dev.bf16;
    }
    if (std.mem.containsAtLeast(u8, shader_name, 1, "f16")) {
        return dev.fp16;
    }

    return true;
}

test "generated shaders: Vulkan module + pipeline creation" {
    const allocator = std.testing.allocator;

    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
    const vkd = dev.vkd orelse return error.SkipZigTest;

    // Use the device max to avoid invalid pipeline layouts.
    const max_pc: u32 = dev.properties.limits.max_push_constants_size;
    const push_constant_size: u32 = max_pc - (max_pc % 4);

    const shader_dir_path = "src/backends/vulkan/pipeline/shaders/generated";
    var dir = try std.Io.Dir.cwd().openDir(std.testing.io, shader_dir_path, .{ .iterate = true });
    defer dir.close(std.testing.io);

    var it = dir.iterate();

    var total: usize = 0;
    var modules_ok: usize = 0;
    var pipelines_ok: usize = 0;
    var pipelines_skipped: usize = 0;

    while (try it.next(std.testing.io)) |entry| {
        if (entry.kind != .file) continue;
        if (!std.mem.endsWith(u8, entry.name, ".spv")) continue;

        total += 1;

        const read_limit: std.Io.Limit = @fromBackingInt(@intCast(256 * 1024 * 1024));
        const bytes = try dir.readFileAlloc(std.testing.io, entry.name, allocator, read_limit);
        defer allocator.free(bytes);

        const shader_name = entry.name[0 .. entry.name.len - ".spv".len];
        const shader_data = shader.ShaderData{
            .name = shader_name,
            .data = bytes,
            .entrypoint = "main",
        };

        // 1) Structural SPIR-V validation.
        try shader_data.isValidSpirV();

        // 2) vkCreateShaderModule acceptance.
        const spv = try bytesAsU32Slice(allocator, bytes);
        defer if (spv.owned) |owned| allocator.free(owned);

        const shader_module_info = vk.ShaderModuleCreateInfo{
            .flags = .{},
            .code_size = spv.spv.len * @sizeOf(u32),
            .p_code = spv.spv.ptr,
        };

        const module = vkd.createShaderModule(dev.device, &shader_module_info, null) catch |err| {
            std.log.err("vkCreateShaderModule failed for '{s}': {any}", .{ shader_name, err });
            return error.ShaderModuleCreationFailed;
        };
        defer vkd.destroyShaderModule(dev.device, module, null);
        modules_ok += 1;

        // 3) vkCreateComputePipelines (feature-gated).
        if (!supportsComputePipelineForShader(dev, shader_name)) {
            pipelines_skipped += 1;
            continue;
        }

        var spec = shader.SpecializationConstants.init(allocator);
        defer spec.deinit();

        const name_owned = try allocator.dupe(u8, shader_name);
        errdefer allocator.free(name_owned);

        const p = try allocator.create(pipeline.VkPipeline);
        errdefer allocator.destroy(p);
        p.* = pipeline.VkPipeline{
            .name = name_owned,
            .push_constant_size = push_constant_size,
            .parameter_count = descriptor.MAX_PARAMETER_COUNT,
            .wg_denoms = [3]u32{ 1, 1, 1 },
            .alignment = 1,
        };
        errdefer p.deinit(dev, allocator);

        pipeline.create_pipeline_from_shader(
            dev,
            p,
            shader_name,
            shader_data,
            descriptor.MAX_PARAMETER_COUNT,
            push_constant_size,
            [3]u32{ 1, 1, 1 },
            spec,
            1,
            false,
            false,
            0,
            allocator,
        ) catch |err| {
            std.log.err("vkCreateComputePipelines failed for '{s}': {any}", .{ shader_name, err });
            return error.ComputePipelineCreationFailed;
        };

        p.deinit(dev, allocator);
        pipelines_ok += 1;
    }

    try std.testing.expect(total > 0);
    try std.testing.expectEqual(total, modules_ok);

    std.debug.print(
        "\nGenerated shaders checked: total={}, shader_modules_ok={}, pipelines_ok={}, pipelines_skipped={}\n",
        .{ total, modules_ok, pipelines_ok, pipelines_skipped },
    );
}
