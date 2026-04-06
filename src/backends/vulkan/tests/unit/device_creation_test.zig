// Device Creation and Resource Allocation Tests
// Tests actual Vulkan device initialization, buffer creation, and resource management

const std = @import("std");
const instance = @import("../../device/instance.zig");
const device_init = @import("../../device/device_init.zig");
const buffer = @import("../../memory/buffer.zig");
const memory = @import("../../memory/memory.zig");
const vk_mod = @import("../../core/vk.zig");
const vk = vk_mod.vk;

fn makeStrategy(flags: []const memory.MemoryPropertyFlags) memory.MemoryAllocationStrategy {
    var strategy = memory.MemoryAllocationStrategy.init();
    for (flags) |flag| {
        strategy.add(flag);
    }
    return strategy;
}

test "device: create and destroy logical device" {
    const allocator = std.testing.allocator;

    // Initialize instance
    try instance.instanceInit(allocator);
    defer instance.instanceDeinit();

    const device_count = instance.getDeviceCount();
    if (device_count == 0) return error.SkipZigTest;

    std.debug.print("\nFound {} Vulkan device(s)\n", .{device_count});

    // Test creating device 0
    const physical_device = instance.getPhysicalDevice(0) orelse return error.SkipZigTest;

    // Get queue families
    const inst = instance.getInstance() orelse return error.NoInstance;
    const vki = inst.vki orelse return error.NoInstance;
    var queue_family_count: u32 = 0;
    vki.getPhysicalDeviceQueueFamilyProperties(physical_device, &queue_family_count, null);
    if (queue_family_count == 0) return error.SkipZigTest;

    const queue_families = try allocator.alloc(vk.QueueFamilyProperties, queue_family_count);
    defer allocator.free(queue_families);
    vki.getPhysicalDeviceQueueFamilyProperties(physical_device, &queue_family_count, queue_families.ptr);

    std.debug.print("Queue families: {}\n", .{queue_families.len});

    // Find compute queue family
    var compute_family: ?u32 = null;
    for (queue_families, 0..) |family, i| {
        if (family.queue_flags.compute_bit) {
            compute_family = @intCast(i);
            break;
        }
    }

    if (compute_family == null) return error.SkipZigTest;

    // Create logical device
    const queue_priorities = [_]f32{1.0};
    const queue_create_info = vk.DeviceQueueCreateInfo{
        .flags = .{},
        .queue_family_index = compute_family.?,
        .queue_count = 1,
        .p_queue_priorities = &queue_priorities,
    };

    const enabled_layer_names = [_][*:0]const u8{};

    const device_create_info = vk.DeviceCreateInfo{
        .flags = .{},
        .queue_create_info_count = 1,
        .p_queue_create_infos = @ptrCast(&queue_create_info),
        .enabled_layer_count = 0,
        .pp_enabled_layer_names = @ptrCast(&enabled_layer_names),
        .enabled_extension_count = 0,
        .pp_enabled_extension_names = null,
        .p_enabled_features = null,
    };

    const logical_device = try vki.createDevice(physical_device, &device_create_info, null);
    const vkd = vk_mod.loadDeviceDispatch(logical_device, vki);
    defer vkd.destroyDevice(logical_device, null);

    std.debug.print("✓ Created and destroyed logical device\n", .{});
}

test "device: query memory properties" {
    const allocator = std.testing.allocator;

    try instance.instanceInit(allocator);
    defer instance.instanceDeinit();

    const device_count = instance.getDeviceCount();
    if (device_count == 0) return error.SkipZigTest;

    const inst = instance.getInstance() orelse return error.NoInstance;
    const vki = inst.vki orelse return error.NoInstance;
    const physical_device = instance.getPhysicalDevice(0) orelse return error.SkipZigTest;

    // Query memory properties
    const mem_props = vki.getPhysicalDeviceMemoryProperties(physical_device);

    std.debug.print("\nMemory heaps: {}\n", .{mem_props.memory_heap_count});
    for (0..mem_props.memory_heap_count) |i| {
        const heap = mem_props.memory_heaps[i];
        std.debug.print("  Heap {}: {} MB (device_local: {})\n", .{
            i,
            heap.size / (1024 * 1024),
            heap.flags.device_local_bit,
        });
    }

    std.debug.print("Memory types: {}\n", .{mem_props.memory_type_count});
    for (0..mem_props.memory_type_count) |i| {
        const mem_type = mem_props.memory_types[i];
        std.debug.print("  Type {}: heap={} device_local={} host_visible={}\n", .{
            i,
            mem_type.heap_index,
            mem_type.property_flags.device_local_bit,
            mem_type.property_flags.host_visible_bit,
        });
    }

    try std.testing.expect(mem_props.memory_heap_count > 0);
    try std.testing.expect(mem_props.memory_type_count > 0);
}

test "device: allocate and free buffer" {
    const allocator = std.testing.allocator;

    try instance.instanceInit(allocator);
    defer instance.instanceDeinit();

    // Get device
    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;

    // Create a small test buffer (1 MB)
    const buffer_size: u64 = 1024 * 1024;
    const strategy = makeStrategy(&.{
        memory.MemoryPropertyPresets.DeviceLocalHostVisible,
        memory.MemoryPropertyPresets.HostVisible,
    });

    const test_buffer = try buffer.createBuffer(
        allocator,
        dev,
        buffer_size,
        &strategy,
    );
    defer buffer.destroyBuffer(allocator, test_buffer);

    std.debug.print("\n✓ Created buffer: {} bytes\n", .{test_buffer.size});
    std.debug.print("  Device local: {}\n", .{test_buffer.isDeviceLocal()});
    std.debug.print("  Host visible: {}\n", .{test_buffer.isHostVisible()});
    std.debug.print("  Host coherent: {}\n", .{test_buffer.isHostCoherent()});

    try std.testing.expect(test_buffer.size == buffer_size);
}

test "device: buffer read/write operations" {
    const allocator = std.testing.allocator;

    try instance.instanceInit(allocator);
    defer instance.instanceDeinit();

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;

    // Create host-visible buffer for testing
    const buffer_size: u64 = 4096;
    const strategy = makeStrategy(&.{memory.MemoryPropertyPresets.HostVisible});

    const test_buffer = try buffer.createBuffer(
        allocator,
        dev,
        buffer_size,
        &strategy,
    );
    defer buffer.destroyBuffer(allocator, test_buffer);

    if (!test_buffer.isHostVisible()) {
        std.debug.print("⚠ Buffer not host visible, skipping R/W test\n", .{});
        return error.SkipZigTest;
    }

    // Write test data
    var test_data: [256]u8 = undefined;
    for (&test_data, 0..) |*byte, i| {
        byte.* = @intCast(i % 256);
    }

    const write_ok = test_buffer.write(0, &test_data);
    try std.testing.expect(write_ok);
    std.debug.print("\n✓ Wrote {} bytes to buffer\n", .{test_data.len});

    // Read back and verify
    var read_data: [256]u8 = undefined;
    const read_ok = test_buffer.read(0, &read_data);
    try std.testing.expect(read_ok);

    try std.testing.expectEqualSlices(u8, &test_data, &read_data);
    std.debug.print("✓ Read back and verified {} bytes\n", .{read_data.len});
}

test "device: multiple buffer allocation" {
    const allocator = std.testing.allocator;

    try instance.instanceInit(allocator);
    defer instance.instanceDeinit();

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;

    const strategy = makeStrategy(&.{memory.MemoryPropertyPresets.DeviceLocal});

    // Allocate multiple buffers of different sizes
    const sizes = [_]u64{ 1024, 4096, 16384, 65536, 262144 };
    var buffers: [sizes.len]*buffer.VkBuffer = undefined;

    std.debug.print("\nAllocating {} buffers:\n", .{sizes.len});
    for (sizes, 0..) |size, i| {
        buffers[i] = try buffer.createBuffer(allocator, dev, size, &strategy);
        std.debug.print("  Buffer {}: {} bytes\n", .{ i, size });
    }

    // Cleanup
    for (buffers) |buf| {
        buffer.destroyBuffer(allocator, buf);
    }

    std.debug.print("✓ All buffers allocated and freed successfully\n", .{});
}

test "device: queue creation and properties" {
    const allocator = std.testing.allocator;

    try instance.instanceInit(allocator);
    defer instance.instanceDeinit();

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;

    // Check queue properties
    std.debug.print("\nQueue configuration:\n", .{});
    std.debug.print("  Compute queue family: {}\n", .{dev.compute_queue.queue_family_index});
    std.debug.print("  Transfer queue family: {}\n", .{dev.transfer_queue.queue_family_index});
    std.debug.print("  Single queue: {}\n", .{dev.single_queue});
    std.debug.print("  Async support: {}\n", .{dev.support_async});

    // Verify queue handles are valid
    try std.testing.expect(dev.compute_queue.queue != .null_handle);
    try std.testing.expect(dev.transfer_queue.queue != .null_handle);
}

test "device: feature detection" {
    const allocator = std.testing.allocator;

    try instance.instanceInit(allocator);
    defer instance.instanceDeinit();

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;

    std.debug.print("\nDevice features:\n", .{});
    std.debug.print("  FP16 support: {}\n", .{dev.fp16});
    std.debug.print("  BF16 support: {}\n", .{dev.bf16});
    std.debug.print("  Int64 support: {}\n", .{dev.shader_int64});
    std.debug.print("  Buffer device address: {}\n", .{dev.buffer_device_address});
    std.debug.print("  Subgroup size: {}\n", .{dev.subgroup_size});
    std.debug.print("  Subgroup arithmetic: {}\n", .{dev.subgroup_arithmetic});
    std.debug.print("  Subgroup shuffle: {}\n", .{dev.subgroup_shuffle});
    std.debug.print("  Cooperative matrix: {}\n", .{dev.coopmat_support});
    std.debug.print("  UMA: {}\n", .{dev.uma});

    // All devices should have at least some subgroup support
    try std.testing.expect(dev.subgroup_size > 0);
}

test "device: memory allocation strategy" {
    const allocator = std.testing.allocator;

    try instance.instanceInit(allocator);
    defer instance.instanceDeinit();

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;

    // Test different memory strategies
    const strategies = [_]struct {
        name: []const u8,
        strategy: memory.MemoryAllocationStrategy,
    }{
        .{
            .name = "Device Local",
            .strategy = makeStrategy(&.{memory.MemoryPropertyPresets.DeviceLocal}),
        },
        .{
            .name = "Host Visible",
            .strategy = makeStrategy(&.{memory.MemoryPropertyPresets.HostVisible}),
        },
        .{
            .name = "Device + Host Visible (with fallback)",
            .strategy = makeStrategy(&.{
                memory.MemoryPropertyPresets.DeviceLocalHostVisible,
                memory.MemoryPropertyPresets.HostVisible,
            }),
        },
    };

    std.debug.print("\nTesting memory allocation strategies:\n", .{});
    for (strategies) |strat| {
        const test_buffer = try buffer.createBuffer(
            allocator,
            dev,
            4096,
            &strat.strategy,
        );
        defer buffer.destroyBuffer(allocator, test_buffer);

        std.debug.print("  {s}: device_local={} host_visible={}\n", .{
            strat.name,
            test_buffer.isDeviceLocal(),
            test_buffer.isHostVisible(),
        });
    }

    std.debug.print("✓ All strategies tested successfully\n", .{});
}

test "device: large buffer allocation" {
    const allocator = std.testing.allocator;

    try instance.instanceInit(allocator);
    defer instance.instanceDeinit();

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;

    // Try to allocate a 100 MB buffer
    const large_size: u64 = 100 * 1024 * 1024;
    const strategy = makeStrategy(&.{memory.MemoryPropertyPresets.DeviceLocal});

    const large_buffer = buffer.createBuffer(
        allocator,
        dev,
        large_size,
        &strategy,
    ) catch |err| {
        std.debug.print("⚠ Cannot allocate {} MB: {}\n", .{ large_size / (1024 * 1024), err });
        return error.SkipZigTest;
    };
    defer buffer.destroyBuffer(allocator, large_buffer);

    std.debug.print("\n✓ Allocated and freed {} MB buffer\n", .{large_size / (1024 * 1024)});
    try std.testing.expect(large_buffer.size == large_size);
}
