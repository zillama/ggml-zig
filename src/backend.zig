const std = @import("std");
const builtin = @import("builtin");

// Simple runtime registry for backends. The goal is to allow registering
// multiple backend handles (opaque pointers) under string names and to
// select one at runtime. This file intentionally keeps the backend handle
// opaque (`*anyopaque`) to avoid creating circular imports with
// `ggml.zig` which already declares the concrete `ggml_backend` struct.

pub const BackendHandle = ?*anyopaque;

const Entry = struct {
    name: []u8,
    handle: BackendHandle,
};

const MAX_BACKENDS = 64;
var entries: [MAX_BACKENDS]Entry = undefined;
var entries_count: usize = 0;
var registry_allocator: ?std.mem.Allocator = null;
var registry_selected: BackendHandle = null;

pub const Error = error{
    NotInitialized,
    AlreadyRegistered,
    OutOfMemory,
};

pub fn init(allocator: std.mem.Allocator) !void {
    if (entries_count != 0) return;
    registry_allocator = allocator;
    entries_count = 0;
}

pub fn deinit() void {
    if (entries_count != 0) {
        const alloc = registry_allocator.?;
        // free copied names
        for (entries[0..entries_count]) |e| alloc.free(e.name);
        entries_count = 0;
        registry_allocator = null;
        registry_selected = null;
    }
}

pub fn registerBackend(name: []const u8, handle: BackendHandle) !void {
    if (entries_count == 0 and registry_allocator == null) return Error.NotInitialized;
    // ensure unique
    if (selectBackendByName(name) != null) return Error.AlreadyRegistered;
    const alloc = registry_allocator.?;
    const buf = try alloc.alloc(u8, name.len);
    // copy bytes manually to avoid depending on specific std.mem helpers
    var i: usize = 0;
    while (i < name.len) : (i += 1) {
        buf[i] = name[i];
    }
    if (entries_count >= MAX_BACKENDS) return Error.OutOfMemory;
    entries[entries_count] = Entry{ .name = buf[0..name.len], .handle = handle };
    entries_count += 1;
}

pub fn selectBackendByName(name: []const u8) BackendHandle {
    if (entries_count == 0) return null;
    for (entries[0..entries_count]) |e| {
        if (std.mem.eql(u8, e.name, name)) {
            registry_selected = e.handle;
            return e.handle;
        }
    }
    return null;
}

pub fn currentBackend() BackendHandle {
    return registry_selected;
}

// Comptime default name is provided by a generated module created by
// `build.zig` at build time. This allows the build script and environment
// to influence the default without requiring source edits.
const build_default = @import("backend_default.zig");
pub const COMPTIME_DEFAULT_BACKEND: []const u8 = build_default.BUILD_DEFAULT_BACKEND;

pub fn defaultBackendName() []const u8 {
    return COMPTIME_DEFAULT_BACKEND;
}

// Convenience: try to select the comptime default if available.
pub fn selectComptimeDefault() BackendHandle {
    return selectBackendByName(COMPTIME_DEFAULT_BACKEND);
}

// C interop: allow vendor backends (written in C) to register themselves
// by calling this exported function. Uses the opaque typedefs in
// `src/ggml/backend_types.zig` so we don't depend on the vendor headers
// directly at compile time.
const bt = @import("backend_types.zig");

pub export fn registerBackendC(name: [*c]const u8, reg: bt.ggml_backend_reg_t) u32 {
    if (registry_allocator == null) return 1; // Not initialized

    // compute C string length
    var len: usize = 0;
    while (name[len] != 0) : (len += 1) {}

    const nslice: []const u8 = name[0..len];

    const handle: BackendHandle = @as(*anyopaque, @ptrCast(reg));

    _ = registerBackend(nslice, handle) catch |err| {
        std.log.warn("registerBackend failed for '{s}': {s}", .{ nslice, @errorName(err) });
        // map any registration error to non-zero return value for C
        return 2;
    };

    return 0;
}

test "backend registry: register select and keep current backend" {
    deinit();
    defer deinit();

    try init(std.testing.allocator);

    var cpu_backend: u8 = 1;
    var vk_backend: u8 = 2;

    const cpu_handle: BackendHandle = @ptrCast(&cpu_backend);
    const vk_handle: BackendHandle = @ptrCast(&vk_backend);

    try registerBackend("cpu", cpu_handle);
    try registerBackend("vulkan", vk_handle);

    try std.testing.expect(currentBackend() == null);
    try std.testing.expect(selectBackendByName("cpu") == cpu_handle);
    try std.testing.expect(currentBackend() == cpu_handle);
    try std.testing.expect(selectBackendByName("vulkan") == vk_handle);
    try std.testing.expect(currentBackend() == vk_handle);
    try std.testing.expect(selectBackendByName("missing") == null);
    try std.testing.expect(currentBackend() == vk_handle);
}

test "backend registry: requires init and rejects duplicate names" {
    deinit();
    defer deinit();

    var backend_storage: u8 = 3;
    const handle: BackendHandle = @ptrCast(&backend_storage);

    try std.testing.expectError(Error.NotInitialized, registerBackend("cpu", handle));

    try init(std.testing.allocator);
    try registerBackend("cpu", handle);
    try std.testing.expectError(Error.AlreadyRegistered, registerBackend("cpu", handle));
}

test "backend registry: C registration wrapper maps status codes" {
    deinit();
    defer deinit();

    var reg_storage: bt.ggml_backend_reg = .{};
    const name = [_:0]u8{ 'v', 'u', 'l', 'k', 'a', 'n' };

    try std.testing.expectEqual(@as(u32, 1), registerBackendC(&name[0], &reg_storage));

    try init(std.testing.allocator);
    try std.testing.expectEqual(@as(u32, 0), registerBackendC(&name[0], &reg_storage));
    try std.testing.expectEqual(@as(u32, 2), registerBackendC(&name[0], &reg_storage));
}
