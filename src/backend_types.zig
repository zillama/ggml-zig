// Ported from vendor/llama.cpp/ggml/include/ggml-backend.h
// Purpose: provide opaque C-compatible types for registering vendor backends

const std = @import("std");

fn expectLayoutSize(comptime T: type, comptime expected_size: usize, comptime label: []const u8) void {
    if (@sizeOf(T) != expected_size) {
        @compileError(std.fmt.comptimePrint(
            "{s} size mismatch: expected {}, found {}",
            .{ label, expected_size, @sizeOf(T) },
        ));
    }
}

fn expectFieldOffset(comptime T: type, comptime field_name: []const u8, comptime expected_offset: usize, comptime label: []const u8) void {
    if (@offsetOf(T, field_name) != expected_offset) {
        @compileError(std.fmt.comptimePrint(
            "{s} offset mismatch: expected {}, found {}",
            .{ label, expected_offset, @offsetOf(T, field_name) },
        ));
    }
}

pub const ggml_backend_buffer_type = extern struct {};
pub const ggml_backend_buffer = extern struct {};
pub const ggml_backend_event = extern struct {};
pub const ggml_backend = extern struct {};
pub const ggml_backend_reg = extern struct {};
pub const ggml_backend_device = extern struct {};

pub const ggml_backend_buffer_type_t = *ggml_backend_buffer_type;
pub const ggml_backend_buffer_t = *ggml_backend_buffer;
pub const ggml_backend_event_t = *ggml_backend_event;
pub const ggml_backend_t = *ggml_backend;
pub const ggml_backend_reg_t = *ggml_backend_reg;
pub const ggml_backend_dev_t = *ggml_backend_device;

pub const ggml_backend_buffer_usage = enum(u32) {
    GGML_BACKEND_BUFFER_USAGE_ANY = 0,
    GGML_BACKEND_BUFFER_USAGE_WEIGHTS = 1,
    GGML_BACKEND_BUFFER_USAGE_COMPUTE = 2,
};

pub const ggml_backend_dev_type = enum(u32) {
    GGML_BACKEND_DEVICE_TYPE_CPU = 0,
    GGML_BACKEND_DEVICE_TYPE_GPU = 1,
    GGML_BACKEND_DEVICE_TYPE_IGPU = 2,
    GGML_BACKEND_DEVICE_TYPE_ACCEL = 3,
};

pub const ggml_backend_dev_caps = extern struct {
    async: bool,
    host_buffer: bool,
    buffer_from_host_ptr: bool,
    events: bool,
};

pub const ggml_backend_dev_props = extern struct {
    name: [*c]const u8,
    description: [*c]const u8,
    memory_free: usize,
    memory_total: usize,
    dev_type: ggml_backend_dev_type,
    device_id: [*c]const u8,
    caps: ggml_backend_dev_caps,
};

pub const ggml_backend_feature = extern struct {
    name: [*c]const u8,
    value: [*c]const u8,
};

// Exported helper: alias for C string
pub const CString = [*c]const u8;

comptime {
    const pointer_size = @sizeOf([*c]const u8);
    const pointer_align = @alignOf([*c]const u8);
    const dev_props_prefix = (2 * pointer_size) + (2 * @sizeOf(usize)) + @sizeOf(ggml_backend_dev_type);
    const device_id_offset = std.mem.alignForward(usize, dev_props_prefix, @alignOf(CString));
    const caps_offset = device_id_offset + @sizeOf(CString);
    const dev_props_size = std.mem.alignForward(usize, caps_offset + @sizeOf(ggml_backend_dev_caps), pointer_align);

    expectLayoutSize(ggml_backend_buffer_usage, 4, "ggml_backend_buffer_usage");
    expectLayoutSize(ggml_backend_dev_type, 4, "ggml_backend_dev_type");
    expectLayoutSize(ggml_backend_dev_caps, 4, "ggml_backend_dev_caps");

    expectFieldOffset(ggml_backend_dev_caps, "async", 0, "ggml_backend_dev_caps.async");
    expectFieldOffset(ggml_backend_dev_caps, "host_buffer", 1, "ggml_backend_dev_caps.host_buffer");
    expectFieldOffset(ggml_backend_dev_caps, "buffer_from_host_ptr", 2, "ggml_backend_dev_caps.buffer_from_host_ptr");
    expectFieldOffset(ggml_backend_dev_caps, "events", 3, "ggml_backend_dev_caps.events");

    expectLayoutSize(ggml_backend_dev_props, dev_props_size, "ggml_backend_dev_props");
    expectFieldOffset(ggml_backend_dev_props, "name", 0, "ggml_backend_dev_props.name");
    expectFieldOffset(ggml_backend_dev_props, "description", pointer_size, "ggml_backend_dev_props.description");
    expectFieldOffset(ggml_backend_dev_props, "memory_free", 2 * pointer_size, "ggml_backend_dev_props.memory_free");
    expectFieldOffset(ggml_backend_dev_props, "memory_total", (2 * pointer_size) + @sizeOf(usize), "ggml_backend_dev_props.memory_total");
    expectFieldOffset(ggml_backend_dev_props, "dev_type", 2 * pointer_size + (2 * @sizeOf(usize)), "ggml_backend_dev_props.dev_type");
    expectFieldOffset(ggml_backend_dev_props, "device_id", device_id_offset, "ggml_backend_dev_props.device_id");
    expectFieldOffset(ggml_backend_dev_props, "caps", caps_offset, "ggml_backend_dev_props.caps");
}

test "backend_types: enum values match expected C ABI" {
    try std.testing.expectEqual(@as(u32, 0), @intFromEnum(ggml_backend_buffer_usage.GGML_BACKEND_BUFFER_USAGE_ANY));
    try std.testing.expectEqual(@as(u32, 1), @intFromEnum(ggml_backend_buffer_usage.GGML_BACKEND_BUFFER_USAGE_WEIGHTS));
    try std.testing.expectEqual(@as(u32, 2), @intFromEnum(ggml_backend_buffer_usage.GGML_BACKEND_BUFFER_USAGE_COMPUTE));
    try std.testing.expectEqual(@as(u32, 0), @intFromEnum(ggml_backend_dev_type.GGML_BACKEND_DEVICE_TYPE_CPU));
    try std.testing.expectEqual(@as(u32, 1), @intFromEnum(ggml_backend_dev_type.GGML_BACKEND_DEVICE_TYPE_GPU));
    try std.testing.expectEqual(@as(u32, 2), @intFromEnum(ggml_backend_dev_type.GGML_BACKEND_DEVICE_TYPE_IGPU));
    try std.testing.expectEqual(@as(u32, 3), @intFromEnum(ggml_backend_dev_type.GGML_BACKEND_DEVICE_TYPE_ACCEL));
}

test "backend_types: device props layout stays C-compatible" {
    const pointer_size = @sizeOf([*c]const u8);
    const dev_props_prefix = (2 * pointer_size) + (2 * @sizeOf(usize)) + @sizeOf(ggml_backend_dev_type);
    const device_id_offset = std.mem.alignForward(usize, dev_props_prefix, @alignOf(CString));
    const caps_offset = device_id_offset + @sizeOf(CString);

    try std.testing.expectEqual(@as(usize, 4), @sizeOf(ggml_backend_dev_caps));
    try std.testing.expectEqual(@as(usize, 0), @offsetOf(ggml_backend_dev_props, "name"));
    try std.testing.expectEqual(pointer_size, @offsetOf(ggml_backend_dev_props, "description"));
    try std.testing.expectEqual(2 * pointer_size, @offsetOf(ggml_backend_dev_props, "memory_free"));
    try std.testing.expectEqual((2 * pointer_size) + @sizeOf(usize), @offsetOf(ggml_backend_dev_props, "memory_total"));
    try std.testing.expectEqual(2 * pointer_size + (2 * @sizeOf(usize)), @offsetOf(ggml_backend_dev_props, "dev_type"));
    try std.testing.expectEqual(device_id_offset, @offsetOf(ggml_backend_dev_props, "device_id"));
    try std.testing.expectEqual(caps_offset, @offsetOf(ggml_backend_dev_props, "caps"));
}
