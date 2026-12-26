// Embedded SPIR-V Shader Bytecode
// AUTO-GENERATED from shader_config.shader_catalog at compile time
//
// This module provides compiled SPIR-V shaders embedded at build time.
// Shaders are compiled from .comp files in the src/ directory by the build system.
//
// The vendor generates C arrays with extern declarations; we use @embedFile.

const std = @import("std");
const shader_config = @import("shader_config_minimal.zig");

/// Shader data with SPIR-V bytecode and metadata
pub const ShaderData = struct {
    name: []const u8,
    data: []const u8,
    entrypoint: []const u8 = "main",

    /// Validate SPIR-V magic number (0x07230203)
    pub fn isValidSpirV(self: *const ShaderData) bool {
        if (self.data.len < 4) return false;
        const magic = std.mem.readInt(u32, self.data[0..4], .little);
        return magic == 0x07230203;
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
// Auto-Generated Embedded Shader Declarations
// =============================================================================

// Generate ShaderData array from catalog at compile time
pub const shaders = blk: {
    @setEvalBranchQuota(100000);
    var shader_list: []const ShaderData = &.{};

    for (shader_config.shader_catalog) |config| {
        const spv_data = @embedFile(std.fmt.comptimePrint("generated/{s}.spv", .{config.name}));

        shader_list = shader_list ++ &[_]ShaderData{.{
            .name = config.name,
            .data = spv_data,
        }};
    }

    break :blk shader_list;
};

// =============================================================================
// Shader Lookup
// =============================================================================

/// Get shader by name
pub fn getShader(name: []const u8) ?*const ShaderData {
    for (shaders) |*s| {
        if (std.mem.eql(u8, s.name, name)) {
            if (s.isValidSpirV()) {
                return s;
            }
        }
    }
    return null;
}

/// Count of valid (compiled) shaders
pub fn validShaderCount() usize {
    var count: usize = 0;
    for (shaders) |*s| {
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
    const empty_shader = ShaderData{ .name = "test", .data = &[_]u8{} };
    try std.testing.expect(!empty_shader.isValidSpirV());

    const valid_magic = [_]u8{ 0x03, 0x02, 0x23, 0x07, 0x00, 0x00, 0x00, 0x00 };
    const valid_shader = ShaderData{ .name = "test", .data = &valid_magic };
    try std.testing.expect(valid_shader.isValidSpirV());
}

test "shader catalog loaded" {
    // Verify we have shaders from catalog
    try std.testing.expect(shaders.len > 0);
    std.debug.print("\nLoaded {} shaders from catalog\n", .{shaders.len});
}
