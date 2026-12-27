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

// Generic POSIX environ helpers, comptime `Schema` parser, and `Cached` loader.
// Backend-specific env definitions (e.g. Vulkan `VkConfig` and legacy `TraceFlags`)
// live with their respective backends.

pub const ParseRule = union(enum) {
    presence,
    bool_val: bool,
    u64_val: u64,
    min1_u64_val: u64,
    bounded_u64_val: struct { default: u64, min: u64, max: u64 },
    usize_val: usize,
    str_val,
};

pub const Override = struct { []const u8, ParseRule };

/// Builds a comptime env-variable schema mapping `"PREFIX" ++ UPPER(field)` to struct fields.
/// Unlisted fields default to presence-based booleans (`ParseRule.presence`).
/// Note: `.str_val` slices borrow directly from POSIX `environ` memory and remain valid
/// for the process lifetime unless the variable is concurrently mutated via `setenv`/`unsetenv`.
pub fn Schema(
    comptime StructType: type,
    comptime prefix: []const u8,
    comptime overrides: []const Override,
) type {
    return struct {
        const Spec = struct {
            name: []const u8,
            field: []const u8,
            parse: ParseRule,
        };

        const override_map = std.StaticStringMap(ParseRule).initComptime(overrides);

        fn makeName(comptime field_name: []const u8) []const u8 {
            comptime var buf: [prefix.len + field_name.len]u8 = undefined;
            inline for (prefix, 0..) |c, i| buf[i] = c;
            inline for (field_name, 0..) |c, i| buf[prefix.len + i] = std.ascii.toUpper(c);
            const final = buf;
            return final[0..];
        }

        const specs = blk: {
            @setEvalBranchQuota(50_000);
            const field_names = @typeInfo(StructType).@"struct".field_names;
            var out: [field_names.len]Spec = undefined;
            for (field_names, 0..) |field_name, i| {
                const parse: ParseRule = override_map.get(field_name) orelse .presence;
                out[i] = .{
                    .name = makeName(field_name),
                    .field = field_name,
                    .parse = parse,
                };
            }
            break :blk out;
        };

        const map = blk: {
            @setEvalBranchQuota(20_000);
            const KV = struct { []const u8, usize };
            var entries: [specs.len]KV = undefined;
            for (specs, 0..) |spec, idx| {
                entries[idx] = .{ spec.name, idx };
            }
            break :blk std.StaticStringMap(usize).initComptime(entries);
        };

        fn apply(self: *StructType, comptime spec: Spec, val: []const u8) void {
            @field(self, spec.field) = switch (spec.parse) {
                .presence => true,
                .bool_val => |default| parseBoolValue(val, default),
                .u64_val => |default| std.fmt.parseInt(u64, val, 10) catch default,
                .min1_u64_val => |default| @max(1, std.fmt.parseInt(u64, val, 10) catch default),
                .bounded_u64_val => |bounds| @min(bounds.max, @max(bounds.min, std.fmt.parseInt(u64, val, 10) catch bounds.default)),
                .usize_val => |default| std.fmt.parseInt(usize, val, 10) catch default,
                .str_val => val,
            };
        }

        pub fn record(self: *StructType, key: []const u8, val: []const u8) void {
            const idx = map.get(key) orelse return;
            switch (idx) {
                inline 0...specs.len - 1 => |i| apply(self, specs[i], val),
                else => {},
            }
        }
    };
}

/// Atomic once-cached env snapshot loader for any struct exposing `pub fn record(*T, []const u8, []const u8) void`.
/// Scans live under `builtin.is_test` so tests mutating env vars observe updates immediately.
pub fn Cached(comptime SnapshotType: type) type {
    return struct {
        var initialized: std.atomic.Value(bool) = .init(false);
        var mutex: std.Io.Mutex = .init;
        var snapshot: SnapshotType = .{};

        pub fn loadFresh() SnapshotType {
            var snap: SnapshotType = .{};
            scan(&snap, SnapshotType.record);
            return snap;
        }

        pub fn loadCached() SnapshotType {
            if (initialized.load(.acquire)) return snapshot;
            std.Io.Threaded.mutexLockUncancelable(&mutex);
            defer std.Io.Threaded.mutexUnlock(&mutex);
            if (initialized.load(.monotonic)) return snapshot;
            const fresh = loadFresh();
            snapshot = fresh;
            initialized.store(true, .release);
            return fresh;
        }

        pub fn load() SnapshotType {
            if (builtin.is_test) return loadFresh();
            return loadCached();
        }

        pub fn isInitialized() bool {
            return initialized.load(.acquire);
        }

        pub fn reset() void {
            std.Io.Threaded.mutexLockUncancelable(&mutex);
            defer std.Io.Threaded.mutexUnlock(&mutex);
            initialized.store(false, .release);
            snapshot = .{};
        }
    };
}

extern fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern fn unsetenv(name: [*:0]const u8) c_int;

fn requireLibcEnv() !void {
    if (!has_posix_environ) return error.SkipZigTest;
}

test "env: getBoolValue parses explicit values" {
    try requireLibcEnv();

    const name = "GGML_TEST_BOOL_VALUE_PARSE";
    defer _ = unsetenv(name);

    try std.testing.expectEqual(false, getBoolValue(name, false));

    _ = setenv(name, "0", 1);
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

test "env: string helpers read and duplicate values" {
    try requireLibcEnv();

    const allocator = std.testing.allocator;
    defer _ = unsetenv("GGML_TEST_STRING_PARSE");

    try std.testing.expectEqual(@as(?[]const u8, null), getString("GGML_TEST_UNSET_VAR_12345"));

    _ = setenv("GGML_TEST_STRING_PARSE", "hello", 1);
    try std.testing.expectEqualStrings("hello", getString("GGML_TEST_STRING_PARSE").?);

    const copied = getStringAlloc(allocator, "GGML_TEST_STRING_PARSE").?;
    defer allocator.free(copied);
    try std.testing.expectEqualStrings("hello", copied);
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
