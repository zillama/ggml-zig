const std = @import("std");
const builtin = @import("builtin");

const has_posix_environ = builtin.link_libc and switch (builtin.os.tag) {
    .windows, .wasi, .freestanding, .other => false,
    else => true,
};

const posix_libc = if (has_posix_environ) struct {
    extern "c" var environ: [*:null]?[*:0]u8;
} else struct {};

fn currentPosixEntries() []const ?[*:0]const u8 {
    if (!has_posix_environ) return &.{};

    var len: usize = 0;
    while (posix_libc.environ[len] != null) : (len += 1) {}
    return posix_libc.environ[0..len];
}

pub inline fn getBool(name: []const u8) bool {
    return getString(name) != null;
}

pub fn parseBoolValue(val: []const u8, default: bool) bool {
    const trimmed = std.mem.trim(u8, val, " \t\n\r");
    if (trimmed.len == 0) return default;

    if (std.ascii.eqlIgnoreCase(trimmed, "0") or
        std.ascii.eqlIgnoreCase(trimmed, "false") or
        std.ascii.eqlIgnoreCase(trimmed, "no") or
        std.ascii.eqlIgnoreCase(trimmed, "off"))
    {
        return false;
    }

    if (std.ascii.eqlIgnoreCase(trimmed, "1") or
        std.ascii.eqlIgnoreCase(trimmed, "true") or
        std.ascii.eqlIgnoreCase(trimmed, "yes") or
        std.ascii.eqlIgnoreCase(trimmed, "on"))
    {
        return true;
    }

    return true;
}

pub fn getBoolValue(name: []const u8, default: bool) bool {
    const val = getString(name) orelse return default;
    return parseBoolValue(val, default);
}

/// Calls `cb(ctx, key, value)` once for each entry in the process environment.
pub fn scan(ctx: anytype, comptime cb: fn (@TypeOf(ctx), []const u8, []const u8) void) void {
    for (currentPosixEntries()) |entry_opt| {
        const entry = entry_opt orelse continue;
        const entry_slice = std.mem.span(entry);
        const equal_index = std.mem.indexOfScalar(u8, entry_slice, '=') orelse continue;
        cb(ctx, entry_slice[0..equal_index], entry_slice[equal_index + 1 ..]);
    }
}

pub inline fn isSet(name: []const u8) bool {
    return getString(name) != null;
}

pub fn getU64(name: []const u8, default: u64) u64 {
    const val = getString(name) orelse return default;
    return std.fmt.parseInt(u64, val, 10) catch default;
}

pub fn getI64(name: []const u8, default: i64) i64 {
    const val = getString(name) orelse return default;
    return std.fmt.parseInt(i64, val, 10) catch default;
}

pub fn getUsizeValue(name: []const u8, default: usize) usize {
    const val = getString(name) orelse return default;
    return std.fmt.parseInt(usize, val, 10) catch default;
}

pub fn getString(name: []const u8) ?[]const u8 {
    if (name.len == 0 or std.mem.indexOfScalar(u8, name, '=') != null) return null;

    for (currentPosixEntries()) |entry_opt| {
        const entry = entry_opt orelse continue;
        const entry_slice = std.mem.span(entry);
        const equal_index = std.mem.indexOfScalar(u8, entry_slice, '=') orelse continue;
        if (std.mem.eql(u8, entry_slice[0..equal_index], name)) {
            return entry_slice[equal_index + 1 ..];
        }
    }

    return null;
}

pub fn getStringAlloc(allocator: std.mem.Allocator, name: []const u8) ?[]u8 {
    const val = getString(name) orelse return null;
    return allocator.dupe(u8, val) catch null;
}

pub fn getIndices(allocator: std.mem.Allocator, name: []const u8) !std.ArrayList(usize) {
    var result: std.ArrayList(usize) = .empty;
    errdefer result.deinit(allocator);

    const val = getString(name) orelse return result;

    var it = std.mem.splitScalar(u8, val, ',');
    while (it.next()) |part| {
        const trimmed = std.mem.trim(u8, part, " \t");
        if (trimmed.len == 0) continue;

        const idx = std.fmt.parseInt(usize, trimmed, 10) catch continue;
        try result.append(allocator, idx);
    }

    return result;
}

extern fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern fn unsetenv(name: [*:0]const u8) c_int;

fn requireLibcEnv() !void {
    if (!has_posix_environ) return error.SkipZigTest;
}

test "getBool returns false for unset var" {
    try std.testing.expect(!getBool("GGML_TEST_UNSET_VAR_12345"));
}

test "isSet returns false for unset var" {
    try std.testing.expect(!isSet("GGML_TEST_UNSET_VAR_12345"));
}

test "getU64 returns default for unset var" {
    const result = getU64("GGML_TEST_UNSET_VAR_12345", 42);
    try std.testing.expectEqual(@as(u64, 42), result);
}

test "getIndices returns empty for unset var" {
    const allocator = std.testing.allocator;
    var indices = try getIndices(allocator, "GGML_TEST_UNSET_VAR_12345");
    defer indices.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 0), indices.items.len);
}

test "env: getBoolValue parses explicit values while getBool is presence-based" {
    try requireLibcEnv();

    const name = "GGML_TEST_BOOL_VALUE_PARSE";
    defer _ = unsetenv(name);

    try std.testing.expectEqual(false, getBoolValue(name, false));

    _ = setenv(name, "0", 1);
    try std.testing.expect(getBool(name));
    try std.testing.expect(isSet(name));
    try std.testing.expectEqual(false, getBoolValue(name, true));

    _ = setenv(name, "true", 1);
    try std.testing.expectEqual(true, getBoolValue(name, false));

    _ = setenv(name, "off", 1);
    try std.testing.expectEqual(false, getBoolValue(name, true));

    _ = setenv(name, "mystery", 1);
    try std.testing.expectEqual(true, getBoolValue(name, false));

    _ = setenv(name, "", 1);
    try std.testing.expectEqual(true, getBoolValue(name, true));
    try std.testing.expectEqual(false, getBoolValue(name, false));
}

test "env: numeric and string helpers parse and fall back" {
    try requireLibcEnv();

    const allocator = std.testing.allocator;

    defer _ = unsetenv("GGML_TEST_U64_PARSE");
    defer _ = unsetenv("GGML_TEST_I64_PARSE");
    defer _ = unsetenv("GGML_TEST_USIZE_PARSE");
    defer _ = unsetenv("GGML_TEST_STRING_PARSE");

    _ = setenv("GGML_TEST_U64_PARSE", "1234", 1);
    _ = setenv("GGML_TEST_I64_PARSE", "-88", 1);
    _ = setenv("GGML_TEST_USIZE_PARSE", "55", 1);
    _ = setenv("GGML_TEST_STRING_PARSE", "hello", 1);

    try std.testing.expectEqual(@as(u64, 1234), getU64("GGML_TEST_U64_PARSE", 0));
    try std.testing.expectEqual(@as(i64, -88), getI64("GGML_TEST_I64_PARSE", 0));
    try std.testing.expectEqual(@as(usize, 55), getUsizeValue("GGML_TEST_USIZE_PARSE", 0));
    try std.testing.expectEqualStrings("hello", getString("GGML_TEST_STRING_PARSE").?);

    const copied = getStringAlloc(allocator, "GGML_TEST_STRING_PARSE").?;
    defer allocator.free(copied);
    try std.testing.expectEqualStrings("hello", copied);

    _ = setenv("GGML_TEST_U64_PARSE", "bogus", 1);
    try std.testing.expectEqual(@as(u64, 99), getU64("GGML_TEST_U64_PARSE", 99));
}

test "env: getIndices parses comma-separated values" {
    try requireLibcEnv();

    const allocator = std.testing.allocator;
    const name = "GGML_TEST_INDICES_PARSE";
    defer _ = unsetenv(name);

    _ = setenv(name, "1, 3, 7, nope, 11", 1);

    var indices = try getIndices(allocator, name);
    defer indices.deinit(allocator);

    try std.testing.expectEqual(@as(usize, 4), indices.items.len);
    try std.testing.expectEqual(@as(usize, 1), indices.items[0]);
    try std.testing.expectEqual(@as(usize, 3), indices.items[1]);
    try std.testing.expectEqual(@as(usize, 7), indices.items[2]);
    try std.testing.expectEqual(@as(usize, 11), indices.items[3]);
}

test "env: scan visits set environment entries once" {
    try requireLibcEnv();

    const name = "GGML_TEST_SCAN_VAR";
    defer _ = unsetenv(name);
    _ = setenv(name, "ok", 1);

    const State = struct {
        seen: bool = false,
        fn visit(self: *@This(), key: []const u8, val: []const u8) void {
            if (std.mem.eql(u8, key, "GGML_TEST_SCAN_VAR") and std.mem.eql(u8, val, "ok")) {
                self.seen = true;
            }
        }
    };
    var state = State{};
    scan(&state, State.visit);
    try std.testing.expect(state.seen);
}
