// Best-effort persistence utilities for Vulkan pipeline caches.
// Uses std.Io.Dir atomic temp-file + rename so concurrent processes never observe partial writes.

const std = @import("std");
const builtin = @import("builtin");
const root_env = @import("../../../env.zig");
const env = @import("../env.zig");

pub const DeviceCacheIdentity = struct {
    vendor_id: u32,
    device_id: u32,
    driver_version: u32,
    has_device_uuid: bool,
    device_uuid: [16]u8,
};

/// Resolve the cache directory path. Caller owns returned slice when non-null.
/// Precedence:
///   1. `GGML_VK_CACHE_DIR` (if non-empty)
///   2. `$XDG_CACHE_HOME/ggml-zig/vulkan` (if non-empty)
///   3. `$HOME/.cache/ggml-zig/vulkan` (if non-empty)
/// Returns null under `builtin.is_test` (unless `explicit_dir` is supplied) so tests
/// never pollute the user's real cache directory.
pub fn resolveCacheDir(allocator: std.mem.Allocator, explicit_dir: ?[]const u8) ?[]u8 {
    if (explicit_dir) |dir| {
        if (dir.len == 0) return null;
        return allocator.dupe(u8, dir) catch null;
    }
    if (builtin.is_test) return null;

    if (env.config().cache_dir) |cfg_dir| {
        if (cfg_dir.len > 0) return allocator.dupe(u8, cfg_dir) catch null;
    }
    if (root_env.getString("XDG_CACHE_HOME")) |xdg| {
        if (xdg.len > 0) {
            return std.fs.path.join(allocator, &.{ xdg, "ggml-zig", "vulkan" }) catch null;
        }
    }
    if (root_env.getString("HOME")) |home| {
        if (home.len > 0) {
            return std.fs.path.join(allocator, &.{ home, ".cache", "ggml-zig", "vulkan" }) catch null;
        }
    }
    return null;
}

/// Format a stable, filesystem-safe hex cache key for a physical device + driver version.
pub fn formatDeviceCacheKey(buf: []u8, id: DeviceCacheIdentity) []const u8 {
    if (id.has_device_uuid) {
        var uuid_hex: [32]u8 = undefined;
        const lut = "0123456789abcdef";
        for (id.device_uuid, 0..) |b, i| {
            uuid_hex[i * 2] = lut[b >> 4];
            uuid_hex[i * 2 + 1] = lut[b & 0x0f];
        }
        return std.fmt.bufPrint(buf, "{x:0>4}_{x:0>4}_{x:0>8}_{s}", .{
            id.vendor_id,
            id.device_id,
            id.driver_version,
            uuid_hex[0..],
        }) catch buf[0..0];
    }
    return std.fmt.bufPrint(buf, "{x:0>4}_{x:0>4}_{x:0>8}", .{
        id.vendor_id,
        id.device_id,
        id.driver_version,
    }) catch buf[0..0];
}

fn isSafeFilename(filename: []const u8) bool {
    if (filename.len == 0) return false;
    if (std.mem.eql(u8, filename, ".") or std.mem.eql(u8, filename, "..")) return false;
    if (std.mem.indexOfAny(u8, filename, "/\\") != null) return false;
    return true;
}

/// Best-effort read of `filename` inside `dir_path`. Caller owns returned slice.
pub fn readCacheFile(
    allocator: std.mem.Allocator,
    dir_path: []const u8,
    filename: []const u8,
    max_bytes: usize,
) ?[]u8 {
    if (dir_path.len == 0 or !isSafeFilename(filename)) return null;

    var threaded: std.Io.Threaded = .init_single_threaded;
    const io = threaded.io();

    var dir = std.Io.Dir.cwd().openDir(io, dir_path, .{}) catch return null;
    defer dir.close(io);

    return dir.readFileAlloc(io, filename, allocator, .limited(max_bytes)) catch null;
}

/// Best-effort atomic write of `data` to `dir_path/filename` via a temporary file + rename.
pub fn writeCacheFileAtomic(
    dir_path: []const u8,
    filename: []const u8,
    data: []const u8,
) !void {
    if (dir_path.len == 0 or !isSafeFilename(filename)) return;

    var threaded: std.Io.Threaded = .init_single_threaded;
    const io = threaded.io();

    try std.Io.Dir.cwd().createDirPath(io, dir_path);
    var dir = try std.Io.Dir.cwd().openDir(io, dir_path, .{});
    defer dir.close(io);

    var file = try dir.createFileAtomic(io, filename, .{ .replace = true });
    defer file.deinit(io);
    try file.file.writeStreamingAll(io, data);
    try file.replace(io);
}

pub const max_pipeline_bytes = 64 * 1024 * 1024;

// VkPipelineCacheHeaderVersionOne is little-endian, independent of host ABI.
pub fn matchesPipelineHeader(data: []const u8, vendor: u32, device: u32, uuid: [16]u8) bool {
    return data.len >= 32 and std.mem.readInt(u32, data[0..4], .little) == 32 and
        std.mem.readInt(u32, data[4..8], .little) == 1 and
        std.mem.readInt(u32, data[8..12], .little) == vendor and
        std.mem.readInt(u32, data[12..16], .little) == device and
        std.mem.eql(u8, data[16..32], &uuid);
}

// ============================================================================
// Tests
// ============================================================================

test "disk_cache: pipeline header must match the driver cache UUID and device" {
    const uuid: [16]u8 = @splat(9);
    var data: [32]u8 = @splat(0);
    data[0] = 32;
    data[4] = 1;
    data[8] = 2;
    data[12] = 3;
    @memcpy(data[16..], &uuid);
    try std.testing.expect(matchesPipelineHeader(&data, 2, 3, uuid));
    try std.testing.expect(!matchesPipelineHeader(data[0..31], 2, 3, uuid));
    try std.testing.expect(!matchesPipelineHeader(&data, 2, 4, uuid));
    try std.testing.expect(!matchesPipelineHeader(&data, 2, 3, @splat(0)));
    data[4] = 2;
    try std.testing.expect(!matchesPipelineHeader(&data, 2, 3, uuid));
}

test "disk_cache: formatDeviceCacheKey encodes uuid and fallback stably" {
    var buf: [96]u8 = undefined;
    const with_uuid = formatDeviceCacheKey(&buf, .{
        .vendor_id = 0x10de,
        .device_id = 0x2504,
        .driver_version = 0x9b154000,
        .has_device_uuid = true,
        .device_uuid = .{ 0x0f, 0xde, 0xd5, 0xd6, 0x1f, 0xad, 0xc6, 0x67, 0x33, 0x02, 0x31, 0xe1, 0x17, 0xab, 0x85, 0x8a },
    });
    try std.testing.expectEqualStrings("10de_2504_9b154000_0fded5d61fadc667330231e117ab858a", with_uuid);

    var buf2: [96]u8 = undefined;
    const no_uuid = formatDeviceCacheKey(&buf2, .{
        .vendor_id = 0x8086,
        .device_id = 0x7d51,
        .driver_version = 0x0680c003,
        .has_device_uuid = false,
        .device_uuid = @splat(0),
    });
    try std.testing.expectEqualStrings("8086_7d51_0680c003", no_uuid);
}

test "disk_cache: resolveCacheDir respects explicit dir and suppresses default in test" {
    const a = std.testing.allocator;
    try std.testing.expect(resolveCacheDir(a, null) == null);
    try std.testing.expect(resolveCacheDir(a, "") == null);

    const explicit = resolveCacheDir(a, "/tmp/ggml-zig-explicit-test") orelse return error.TestUnexpectedResult;
    defer a.free(explicit);
    try std.testing.expectEqualStrings("/tmp/ggml-zig-explicit-test", explicit);
}

test "disk_cache: writeCacheFileAtomic and readCacheFile round-trip" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    var threaded: std.Io.Threaded = .init_single_threaded;
    const io = threaded.io();
    const len = try tmp.dir.realPath(io, &path_buf);
    const dir_path = try std.fs.path.join(a, &.{ path_buf[0..len], "nested", "vulkan" });
    defer a.free(dir_path);

    try writeCacheFileAtomic(dir_path, "sample.bin", "hello-cache");
    const got = readCacheFile(a, dir_path, "sample.bin", 1024) orelse return error.TestUnexpectedResult;
    defer a.free(got);
    try std.testing.expectEqualStrings("hello-cache", got);

    try writeCacheFileAtomic(dir_path, "sample.bin", "updated-cache");
    const got2 = readCacheFile(a, dir_path, "sample.bin", 1024) orelse return error.TestUnexpectedResult;
    defer a.free(got2);
    try std.testing.expectEqualStrings("updated-cache", got2);
}
