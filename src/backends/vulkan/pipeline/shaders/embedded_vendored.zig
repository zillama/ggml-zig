//! Vendored Shader Registry - Compile-time embedded pre-compiled SPIR-V
//!
//! This module provides access to the vendored Vulkan shader pack without any
//! runtime shader-directory lookup. `build.zig` generates a manifest module that
//! embeds every `.spv` blob from `shaders/vendored/` at compile time.
//!

const std = @import("std");
const env = @import("../../env.zig");
const utils = @import("../../utils.zig");
const spirv_validate = @import("../spirv_validate.zig");
const vendored_manifest = @import("vendored_shader_manifest");

var global_mutex: std.Io.Mutex = .init;
var global_registry: VendoredShaderRegistry = .{};
var global_registry_initialized = false;

/// Shader source types
pub const ShaderSource = enum {
    compiled, // Compiled at build time from .comp source
    vendored, // Pre-compiled SPIR-V from vendor build
};

/// Shader data with SPIR-V bytecode and metadata
pub const ShaderData = struct {
    name: []const u8,
    data: []const u8,
    source: ShaderSource,
    entrypoint: []const u8 = "main",

    /// Validate SPIR-V blob is structurally sound.
    pub fn isValidSpirV(self: *const ShaderData) bool {
        spirv_validate.validateSpirVBytes(self.data) catch |err| {
            std.log.warn("Failed to validate shader '{s}': {s}", .{ self.name, @errorName(err) });
            return false;
        };
        return true;
    }

    /// Get SPIR-V data as u32 slice when length and pointer are 4-byte aligned.
    pub fn asU32Slice(self: *const ShaderData) ?[]const u32 {
        if (self.data.len % 4 != 0 or !std.mem.isAligned(@intFromPtr(self.data.ptr), @alignOf(u32))) {
            return null;
        }
        const ptr: [*]const u32 = @ptrCast(@alignCast(self.data.ptr));
        return ptr[0 .. self.data.len / 4];
    }
};

// =============================================================================
// Compile-Time Embedded Shaders (our custom shaders)
// =============================================================================

const shader_config = @import("shader_config_minimal.zig");

const compiled_shaders = blk: {
    @setEvalBranchQuota(10000);
    var shader_list: []const ShaderData = &.{};

    for (shader_config.shader_catalog) |config| {
        const spv_data = @embedFile(std.fmt.comptimePrint("generated/{s}.spv", .{config.name}));

        shader_list = shader_list ++ &[_]ShaderData{.{
            .name = config.name,
            .data = spv_data,
            .source = .compiled,
        }};
    }

    break :blk shader_list;
};

const compiled_shader_map = blk: {
    const KV = struct { []const u8, usize };
    var entries: [compiled_shaders.len]KV = undefined;
    for (compiled_shaders, 0..) |s, i| {
        entries[i] = .{ s.name, i };
    }
    break :blk std.StaticStringMap(usize).initComptime(entries);
};

const vendored_shader_map = vendored_manifest.entries;
const vendored_shader_values = vendored_shader_map.values();

// =============================================================================
// Compile-Time Embedded Vendored Shader Access
// =============================================================================

/// Shader registry for vendored pre-compiled SPIR-V.
/// The data lives in the binary and is shared across all devices.
pub const VendoredShaderRegistry = struct {
    pub fn init(allocator: std.mem.Allocator) VendoredShaderRegistry {
        _ = allocator;
        return .{};
    }

    pub fn deinit(self: *VendoredShaderRegistry) void {
        _ = self;
    }

    /// Get vendored shader by name.
    pub fn getShader(self: *const VendoredShaderRegistry, name: []const u8) ?[]const u8 {
        _ = self;
        return vendored_shader_map.get(name);
    }

    pub fn shaderCount(self: *const VendoredShaderRegistry) usize {
        _ = self;
        return vendored_shader_values.len;
    }

    pub const ValidationSummary = struct {
        total: usize,
        valid: usize,
        invalid: usize,
    };

    /// Validate every loaded shader blob.
    ///
    /// This is meant for debugging/triage; it is O(n) over all embedded blobs.
    pub fn validateAll(self: *const VendoredShaderRegistry) ValidationSummary {
        _ = self;
        var summary: ValidationSummary = .{ .total = vendored_shader_values.len, .valid = 0, .invalid = 0 };
        for (vendored_shader_values, 0..) |data, idx| {
            spirv_validate.validateSpirVBytes(data) catch |err| {
                std.log.warn("Failed to validate vendored shader index {}: {s}", .{ idx, @errorName(err) });
                summary.invalid += 1;
                continue;
            };
            summary.valid += 1;
        }
        return summary;
    }
};

/// Load the vendored shader registry once per-process and reuse it for every Vulkan device.
///
/// This avoids any runtime vendored-shader path lookup or disk IO.
pub fn getOrLoadGlobalVendoredShaders(
    allocator: std.mem.Allocator,
) !*const VendoredShaderRegistry {
    _ = allocator;
    std.Io.Threaded.mutexLockUncancelable(&global_mutex);
    defer std.Io.Threaded.mutexUnlock(&global_mutex);

    if (global_registry_initialized) return &global_registry;

    const cfg = env.config();
    const log_times = cfg.log_load_times;
    var timer = if (log_times) utils.Timer.start() else null;

    if (cfg.validate_shaders) {
        const summary = global_registry.validateAll();
        if (summary.invalid != 0) {
            std.log.err(
                "ggml_vulkan: Vendored shader validation failed: invalid={}/{}",
                .{ summary.invalid, summary.total },
            );
            return error.InvalidSpirV;
        }
        std.log.info(
            "ggml_vulkan: Vendored shader validation OK: {}/{}",
            .{ summary.valid, summary.total },
        );
    }

    if (timer) |*t| {
        const ns = t.read();
        const ms: f64 = @as(f64, @floatFromInt(ns)) / 1_000_000.0;
        std.log.info(
            "ggml_vulkan: Prepared {} embedded vendored shaders in {d:.2} ms",
            .{ global_registry.shaderCount(), ms },
        );
    } else {
        std.log.info(
            "ggml_vulkan: Prepared {} embedded vendored shaders",
            .{global_registry.shaderCount()},
        );
    }

    global_registry_initialized = true;
    return &global_registry;
}

pub fn deinitGlobalVendoredShaders() void {
    std.Io.Threaded.mutexLockUncancelable(&global_mutex);
    defer std.Io.Threaded.mutexUnlock(&global_mutex);
    global_registry_initialized = false;
}

// =============================================================================
// Unified Shader Lookup (compiled + vendored)
// =============================================================================

/// Get shader by name (checks compiled first, then vendored)
pub fn getShader(
    vendored_registry: ?*const VendoredShaderRegistry,
    name: []const u8,
) ?ShaderData {
    // Check compiled shaders first (O(1) comptime map instead of linear scan).
    if (compiled_shader_map.get(name)) |idx| {
        const s = &compiled_shaders[idx];
        if (s.isValidSpirV()) {
            return s.*;
        }
    }

    // Check vendored shaders
    if (vendored_registry) |registry| {
        if (registry.getShader(name)) |data| {
            return ShaderData{
                .name = name,
                .data = data,
                .source = .vendored,
            };
        }
    }

    return null;
}

/// Count of valid (compiled) shaders
pub fn compiledShaderCount() usize {
    var count: usize = 0;
    for (compiled_shaders) |*s| {
        if (s.isValidSpirV()) {
            count += 1;
        }
    }
    return count;
}

// =============================================================================
// Tests
// =============================================================================

test "ShaderData validation" {
    const empty_shader = ShaderData{
        .name = "test",
        .data = &[_]u8{},
        .source = .compiled,
    };
    try std.testing.expect(!empty_shader.isValidSpirV());

    // Minimal structurally-valid SPIR-V (header + single OpNop).
    // Words:
    //   magic=0x07230203, version=0x00010000, generator=0, bound=1, schema=0, OpNop
    const valid_spv: [24]u8 align(4) = .{
        0x03, 0x02, 0x23, 0x07, // magic
        0x00, 0x00, 0x01, 0x00, // version
        0x00, 0x00, 0x00, 0x00, // generator
        0x01, 0x00, 0x00, 0x00, // bound
        0x00, 0x00, 0x00, 0x00, // schema
        0x00, 0x00, 0x01, 0x00, // OpNop (word_count=1, opcode=0)
    };
    const valid_shader = ShaderData{
        .name = "test",
        .data = &valid_spv,
        .source = .compiled,
    };
    try std.testing.expect(valid_shader.isValidSpirV());
}

test "compiled shader catalog loaded" {
    // Verify we have shaders from catalog
    try std.testing.expect(compiled_shaders.len > 0);
    std.debug.print("\nLoaded {} compiled shaders\n", .{compiled_shaders.len});
}

test "vendored shader registry" {
    var registry = VendoredShaderRegistry.init(std.testing.allocator);
    defer registry.deinit();

    try std.testing.expect(registry.shaderCount() > 2000);

    const bytes = registry.getShader("rope_norm_f32") orelse return error.TestUnexpectedResult;
    try std.testing.expect(bytes.len >= 4);
    try std.testing.expectEqual(@as(u32, 0x07230203), std.mem.readInt(u32, bytes[0..4], .little));
}

test "vendored shader directory validates (opt-in)" {
    // This can take a bit (scans all embedded vendored SPIR-V blobs), so keep it
    // opt-in for CI and normal `zig build test` runs.
    const root_env = @import("../../../../env.zig");
    if (root_env.getString("GGML_TEST_VALIDATE_ALL_SHADERS") == null) return error.SkipZigTest;

    var registry = VendoredShaderRegistry.init(std.testing.allocator);
    defer registry.deinit();

    const summary = registry.validateAll();
    try std.testing.expectEqual(summary.total, summary.valid);
    try std.testing.expectEqual(@as(usize, 0), summary.invalid);
}
