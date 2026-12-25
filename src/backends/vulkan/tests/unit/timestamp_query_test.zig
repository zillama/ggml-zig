const std = @import("std");

const instance = @import("../../device/instance.zig");
const queue_mod = @import("../../device/queue.zig");
const vk_mod = @import("../../core/vk.zig");
const vk = vk_mod.vk;
const ts = @import("../../core/timestamp.zig");

test "timestamp: basic query pool + cmdWriteTimestamp" {
    const allocator = std.testing.allocator;

    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    const inst = instance.getInstance() orelse return error.SkipZigTest;
    const vki = inst.vki orelse return error.SkipZigTest;

    if (instance.getDeviceCount() == 0) return error.SkipZigTest;
    const physical_device = instance.getPhysicalDevice(0) orelse return error.SkipZigTest;

    const props = vki.getPhysicalDeviceProperties(physical_device);
    if (props.limits.timestamp_compute_and_graphics == .false) return error.SkipZigTest;

    var queue_family_count: u32 = 0;
    vki.getPhysicalDeviceQueueFamilyProperties(physical_device, &queue_family_count, null);
    if (queue_family_count == 0) return error.SkipZigTest;

    const queue_families = try allocator.alloc(vk.QueueFamilyProperties, queue_family_count);
    defer allocator.free(queue_families);
    vki.getPhysicalDeviceQueueFamilyProperties(physical_device, &queue_family_count, queue_families.ptr);

    var compute_family: ?u32 = null;
    for (queue_families, 0..) |family, i| {
        if (!family.queue_flags.compute) continue;
        if (family.timestamp_valid_bits == 0) continue;
        compute_family = @intCast(i);
        break;
    }
    if (compute_family == null) return error.SkipZigTest;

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
    const queue_handle = vkd.getDeviceQueue(logical_device, compute_family.?, 0);

    const pool_info = vk.CommandPoolCreateInfo{
        .flags = .{ .reset_command_buffer = true },
        .queue_family_index = compute_family.?,
    };

    const cmd_pool = try vkd.createCommandPool(logical_device, &pool_info, null);
    defer vkd.destroyCommandPool(logical_device, cmd_pool, null);

    const alloc_info = vk.CommandBufferAllocateInfo{
        .command_pool = cmd_pool,
        .level = .primary,
        .command_buffer_count = 1,
    };

    var cmd_bufs: [1]vk.CommandBuffer = undefined;
    try vkd.allocateCommandBuffers(logical_device, &alloc_info, &cmd_bufs);
    const cmd = cmd_bufs[0];

    var tq = try ts.TimestampQuery.init(vkd, logical_device, 2);
    defer tq.deinit(vkd, logical_device);

    const begin_info = vk.CommandBufferBeginInfo{
        .flags = .{ .one_time_submit = true },
        .p_inheritance_info = null,
    };

    try vkd.beginCommandBuffer(cmd, &begin_info);
    tq.cmdResetAll(vkd, cmd);

    tq.cmdWrite(vkd, cmd, .{ .top_of_pipe = true }, 0);
    // No-op region.
    tq.cmdWrite(vkd, cmd, .{ .bottom_of_pipe = true }, 1);

    try vkd.endCommandBuffer(cmd);

    const submit_info = vk.SubmitInfo{
        .p_next = null,
        .wait_semaphore_count = 0,
        .p_wait_semaphores = null,
        .p_wait_dst_stage_mask = null,
        .command_buffer_count = 1,
        .p_command_buffers = @ptrCast(&cmd),
        .signal_semaphore_count = 0,
        .p_signal_semaphores = null,
    };

    try queue_mod.submitSerialized(vkd, queue_handle, &.{submit_info}, .null_handle);
    try queue_mod.waitIdleSerialized(vkd, queue_handle);

    const pair = try tq.readU64Pair(vkd, logical_device, 0);
    const delta_ns = ts.TimestampQuery.deltaNs(props.limits.timestamp_period, pair.start, pair.end);

    // We don't assert a strict minimum; just sanity-check the query path returns something.
    try std.testing.expect(pair.end >= pair.start);
    _ = delta_ns;
}
