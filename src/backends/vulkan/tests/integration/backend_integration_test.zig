// Vulkan Backend Integration Test
// Tests end-to-end backend initialization and basic operations

const std = @import("std");
const backend = @import("../../backend.zig");
const ops = @import("../../compute/ops.zig");
const instance = @import("../../device/instance.zig");
const device_init = @import("../../device/device_init.zig");
const buffer_type = @import("../../memory/buffer_type.zig");

fn expectPipelineReady(pipeline_ptr: anytype) !void {
    try std.testing.expect(pipeline_ptr != null);

    const pipeline_handle = pipeline_ptr.?;
    try std.testing.expect(pipeline_handle.initialized);
    try std.testing.expect(pipeline_handle.pipeline != .null_handle);
}

test "backend: device enumeration" {
    const allocator = std.testing.allocator;

    // Initialize instance
    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();
    _ = try backend.getRegistry(allocator);
    defer backend.deinitRegistry();

    // Get device count
    const dev_count = backend.getDeviceCount();
    std.debug.print("\nVulkan devices found: {}\n", .{dev_count});

    try std.testing.expect(dev_count > 0);
    _ = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;

    // Get description of first device
    var desc_buf: [256]u8 = undefined;
    const desc_len = backend.getDeviceDescription(0, &desc_buf);
    const desc = desc_buf[0..desc_len];
    std.debug.print("Device 0: {s}\n", .{desc});

    try std.testing.expect(desc_len > 0);
}

test "backend: device type detection" {
    const allocator = std.testing.allocator;

    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();
    _ = try backend.getRegistry(allocator);
    defer backend.deinitRegistry();

    const dev_count = backend.getDeviceCount();
    if (dev_count == 0) return error.SkipZigTest;
    _ = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;

    const dev_type = backend.getDeviceType(0);
    std.debug.print("Device 0 type: {s}\n", .{@tagName(dev_type)});

    // Should be either GPU or IGPU
    try std.testing.expect(dev_type == .gpu or dev_type == .igpu);
}

test "backend: memory query" {
    const allocator = std.testing.allocator;

    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();
    _ = try backend.getRegistry(allocator);
    defer backend.deinitRegistry();

    const dev_count = backend.getDeviceCount();
    if (dev_count == 0) return error.SkipZigTest;
    _ = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;

    var free: usize = 0;
    var total: usize = 0;
    backend.getDeviceMemory(0, &free, &total);

    std.debug.print("Device 0 memory: {} MB free / {} MB total\n", .{
        free / (1024 * 1024),
        total / (1024 * 1024),
    });

    try std.testing.expect(total > 0);
    try std.testing.expect(free <= total);
}

test "backend: operation support queries" {
    const allocator = std.testing.allocator;
    const dev_idx: usize = 0;

    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();
    _ = try backend.getRegistry(allocator);
    defer backend.deinitRegistry();
    _ = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;

    // Basic ops should be supported
    try std.testing.expect(backend.deviceSupportsOp(dev_idx, .add));
    try std.testing.expect(backend.deviceSupportsOp(dev_idx, .mul));
    try std.testing.expect(backend.deviceSupportsOp(dev_idx, .rms_norm));
    try std.testing.expect(backend.deviceSupportsOp(dev_idx, .mul_mat));

    // Some ops should NOT be supported
    try std.testing.expect(!backend.deviceSupportsOp(dev_idx, .out_prod));
    try std.testing.expect(!backend.deviceSupportsOp(dev_idx, .flash_attn_back));

    std.debug.print("✓ Operation support queries validated\n", .{});
}

test "backend: initialization and cleanup" {
    const allocator = std.testing.allocator;

    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();
    _ = try backend.getRegistry(allocator);
    defer backend.deinitRegistry();

    const dev_count = backend.getDeviceCount();
    if (dev_count == 0) return error.SkipZigTest;

    const vk_backend = backend.backendVkInit(allocator, 0) catch return error.SkipZigTest;
    defer backend.backendVkFree(allocator, vk_backend);

    try std.testing.expect(backend.isVkBackend(vk_backend));
    try std.testing.expectEqualStrings("Vulkan0", vk_backend.getName());

    const dev = vk_backend.device orelse return error.TestUnexpectedResult;
    const compute_ctx = vk_backend.compute_ctx orelse return error.TestUnexpectedResult;

    try std.testing.expect(compute_ctx.device == dev);
    try std.testing.expect(compute_ctx.compute_ctx != null);
    try std.testing.expect(dev.descriptor_pool_initialized);
    try std.testing.expect(dev.dsl != .null_handle);
    try std.testing.expect(dev.descriptor_pool.dsl == dev.dsl);
    try std.testing.expect(!dev.descriptor_pool.owns_dsl);
    try std.testing.expect(dev.pipeline_registry_initialized);
    try std.testing.expect(dev.pipeline_registry.initialized);
    try std.testing.expect(dev.pipeline_registry.device == dev);

    try expectPipelineReady(dev.pipeline_registry.pipelines.pipeline_add_f32);
    try expectPipelineReady(dev.pipeline_registry.pipelines.pipeline_scale_f32);
    try expectPipelineReady(dev.pipeline_registry.pipelines.pipeline_multi_add_2);

    try std.testing.expect(dev.pipeline_registry.getPipelineForBinaryOp(.add, .f32, .f32, .f32) == dev.pipeline_registry.pipelines.pipeline_add_f32.?);
    try std.testing.expect(dev.pipeline_registry.getPipelineForUnaryOp(.scale, .f32, .f32) == dev.pipeline_registry.pipelines.pipeline_scale_f32.?);

    if (dev.fp16) {
        const mixed_binary_ops = [_]ops.GgmlOp{ .add, .sub, .mul, .div };
        inline for (mixed_binary_ops) |op| {
            try std.testing.expect(dev.pipeline_registry.getPipelineForBinaryOp(op, .f16, .f32, .f16) != null);
            try std.testing.expect(dev.pipeline_registry.getPipelineForBinaryOp(op, .f32, .f16, .f32) != null);
        }
    }

    if (dev.getShader("soft_max_f32") != null) {
        try expectPipelineReady(dev.pipeline_registry.pipelines.pipeline_soft_max_f32);
        try std.testing.expect(dev.pipeline_registry.getPipelineForAttention(.soft_max, .f32) == dev.pipeline_registry.pipelines.pipeline_soft_max_f32.?);
    }

    if (dev.getShader("rope_norm_f32") != null) {
        try expectPipelineReady(dev.pipeline_registry.pipelines.pipeline_rope_norm_f32);
        try std.testing.expect(dev.pipeline_registry.getPipelineForRope(0, .f32) == dev.pipeline_registry.pipelines.pipeline_rope_norm_f32.?);
    }

    std.debug.print("✓ Backend init created shared descriptor layout and core pipelines\n", .{});
}

test "backend: buffer type query" {
    const allocator = std.testing.allocator;

    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();
    _ = try backend.getRegistry(allocator);
    defer backend.deinitRegistry();

    const dev_count = backend.getDeviceCount();
    if (dev_count == 0) return error.SkipZigTest;
    _ = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;

    // Get buffer type for device 0
    const buf_type = buffer_type.ggml_backend_vk_buffer_type(0);
    try std.testing.expect(buf_type != null);

    std.debug.print("✓ Buffer type query successful\n", .{});
}

test "backend: registry initialization" {
    const allocator = std.testing.allocator;

    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    // Get global registry
    const registry = try backend.getRegistry(allocator);
    defer backend.deinitRegistry();
    try std.testing.expect(registry.initialized);
    try std.testing.expect(registry.devices.items.len > 0);

    std.debug.print("Registry has {} devices\n", .{registry.devices.items.len});

    for (registry.devices.items, 0..) |dev_ctx, i| {
        std.debug.print("  Device {}: {s} ({s})\n", .{
            i,
            dev_ctx.getName(),
            if (dev_ctx.is_integrated_gpu) "integrated" else "discrete",
        });
    }

    std.debug.print("✓ Registry test passed\n", .{});
}

test "backend: end-to-end smoke test" {
    const allocator = std.testing.allocator;

    // 1. Initialize instance
    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();
    _ = try backend.getRegistry(allocator);
    defer backend.deinitRegistry();

    // 2. Enumerate devices
    const dev_count = backend.getDeviceCount();
    if (dev_count == 0) return error.SkipZigTest;

    std.debug.print("\n=== Vulkan Backend Smoke Test ===\n", .{});
    std.debug.print("Devices: {}\n", .{dev_count});

    // 3. Initialize first device
    _ = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;

    // 4. Query device properties
    var desc_buf: [256]u8 = undefined;
    const desc_len = backend.getDeviceDescription(0, &desc_buf);
    std.debug.print("Device: {s}\n", .{desc_buf[0..desc_len]});

    var free: usize = 0;
    var total: usize = 0;
    backend.getDeviceMemory(0, &free, &total);
    std.debug.print("Memory: {} MB / {} MB\n", .{
        free / (1024 * 1024),
        total / (1024 * 1024),
    });

    // 5. Check operation support
    const supported_ops = [_]backend.GgmlOp{ .add, .mul, .rms_norm, .mul_mat };
    for (supported_ops) |op| {
        const supported = backend.deviceSupportsOp(0, op);
        std.debug.print("  {s}: {s}\n", .{
            @tagName(op),
            if (supported) "✓" else "✗",
        });
        try std.testing.expect(supported);
    }

    std.debug.print("=== Smoke Test PASSED ===\n\n", .{});
}
