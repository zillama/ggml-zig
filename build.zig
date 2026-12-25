const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const test_filter = b.option([]const u8, "test-filter", "Run tests whose names contain this string");
    const test_filters: []const []const u8 = if (test_filter) |filter| &.{filter} else &.{};

    const vulkan_headers = b.dependency("vulkan_headers", .{});
    const vulkan_bindings = b.dependency("vulkan", .{
        .registry = vulkan_headers.path("registry/vk.xml"),
    }).module("vulkan-zig");
    const vendored_shader_manifest = createVendoredShaderManifestModule(b, target, optimize);

    const ggml_mod = b.addModule("ggml", .{
        .root_source_file = b.path("src/ggml.zig"),
        .target = target,
        .optimize = optimize,
    });
    ggml_mod.link_libc = true;
    ggml_mod.addImport("vulkan", vulkan_bindings);
    ggml_mod.addImport("vendored_shader_manifest", vendored_shader_manifest);

    const smoke_files = b.addWriteFiles();
    const smoke_test_source = smoke_files.add("dependency_import_smoke_test.zig",
        \\const std = @import("std");
        \\const ggml = @import("ggml");
        \\
        \\test "dependency import smoke" {
        \\    _ = ggml;
        \\    try std.testing.expect(true);
        \\}
    );

    const smoke_test_mod = b.createModule(.{
        .root_source_file = smoke_test_source,
        .target = target,
        .optimize = optimize,
    });
    smoke_test_mod.link_libc = true;
    smoke_test_mod.addImport("ggml", ggml_mod);

    const smoke_tests = b.addTest(.{
        .root_module = smoke_test_mod,
        .filters = test_filters,
    });
    const run_smoke_tests = b.addRunArtifact(smoke_tests);

    const vulkan_tests_mod = b.createModule(.{
        .root_source_file = b.path("src/vulkan_test_suite.zig"),
        .target = target,
        .optimize = optimize,
    });
    vulkan_tests_mod.link_libc = true;
    vulkan_tests_mod.addImport("ggml", ggml_mod);
    vulkan_tests_mod.addImport("vulkan", vulkan_bindings);
    vulkan_tests_mod.addImport("vendored_shader_manifest", vendored_shader_manifest);

    const vulkan_tests = b.addTest(.{
        .root_module = vulkan_tests_mod,
        .filters = test_filters,
    });
    const run_vulkan_tests = b.addRunArtifact(vulkan_tests);

    const test_step = b.step("test", "Run non-E2E tests and dependency import smoke check");
    test_step.dependOn(&run_smoke_tests.step);
    test_step.dependOn(&run_vulkan_tests.step);

    const check_step = b.step("check", "Compile the public ggml module via a dependency smoke test");
    check_step.dependOn(&smoke_tests.step);

    const e2e_tests_mod = b.createModule(.{
        .root_source_file = b.path("src/vulkan_e2e_suite.zig"),
        .target = target,
        .optimize = optimize,
    });
    e2e_tests_mod.link_libc = true;
    e2e_tests_mod.addImport("ggml", ggml_mod);
    e2e_tests_mod.addImport("vulkan", vulkan_bindings);
    e2e_tests_mod.addImport("vendored_shader_manifest", vendored_shader_manifest);

    const e2e_tests = b.addTest(.{
        .root_module = e2e_tests_mod,
    });
    const run_e2e_tests = b.addRunArtifact(e2e_tests);

    const e2e_step = b.step("test-e2e", "Run Vulkan end-to-end tests");
    e2e_step.dependOn(&run_e2e_tests.step);
}

const VendoredShaderFile = struct {
    stem: []const u8,
    source_sub_path: []const u8,
    embedded_sub_path: []const u8,
};

fn createVendoredShaderManifestModule(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
) *std.Build.Module {
    // Shader additions must update this generator so existing path-dependency
    // caches re-evaluate the directory. The scan happens while constructing the
    // build graph, and a new .spv file alone does not invalidate an older manifest.
    // (bump: rms_norm_f32_subgroup.spv added)
    const vendored_rel_dir = "src/backends/vulkan/pipeline/shaders/vendored";
    const vendored_dir = b.root.joinString(b.allocator, vendored_rel_dir) catch @panic("OOM");

    var threaded: std.Io.Threaded = .init_single_threaded;
    const io = threaded.io();

    // A package dependency can have a relative build root, so open from its root handle.
    var dir = b.root.openDir(io, vendored_rel_dir, .{ .iterate = true }) catch |err| {
        std.debug.panic("failed to open vendored shader directory '{s}': {}", .{ vendored_dir, err });
    };
    defer dir.close(io);

    var files: std.ArrayList(VendoredShaderFile) = .empty;

    var iter = dir.iterate();
    while (true) {
        const maybe_entry = iter.next(io) catch |err| {
            std.debug.panic("failed to iterate vendored shader directory '{s}': {}", .{ vendored_dir, err });
        };
        const entry = maybe_entry orelse break;

        if (entry.kind != .file) continue;
        if (!std.mem.endsWith(u8, entry.name, ".spv")) continue;

        const stem = b.allocator.dupe(u8, entry.name[0 .. entry.name.len - ".spv".len]) catch @panic("OOM");
        const source_sub_path = std.fs.path.join(b.allocator, &.{ vendored_rel_dir, entry.name }) catch @panic("OOM");
        const embedded_sub_path = std.fs.path.join(b.allocator, &.{ "vendored", entry.name }) catch @panic("OOM");
        files.append(b.allocator, .{
            .stem = stem,
            .source_sub_path = source_sub_path,
            .embedded_sub_path = embedded_sub_path,
        }) catch @panic("OOM");
    }

    if (files.items.len == 0) {
        std.debug.panic("no vendored shaders found in '{s}'", .{vendored_dir});
    }

    std.mem.sortUnstable(VendoredShaderFile, files.items, {}, struct {
        fn lessThan(_: void, lhs: VendoredShaderFile, rhs: VendoredShaderFile) bool {
            return std.mem.lessThan(u8, lhs.stem, rhs.stem);
        }
    }.lessThan);

    var contents: std.ArrayList(u8) = .empty;

    contents.appendSlice(b.allocator,
        \\// AUTO-GENERATED by build.zig. Do not edit.
        \\const std = @import("std");
        \\
        \\pub const entries = std.StaticStringMap([]const u8).initComptime(.{
    ) catch @panic("OOM");

    for (files.items) |file| {
        contents.appendSlice(b.allocator, "    .{ ") catch @panic("OOM");
        appendZigStringLiteral(&contents, b.allocator, file.stem) catch @panic("OOM");
        contents.appendSlice(b.allocator, ", @embedFile(") catch @panic("OOM");
        appendZigStringLiteral(&contents, b.allocator, file.embedded_sub_path) catch @panic("OOM");
        contents.appendSlice(b.allocator, ") },\n") catch @panic("OOM");
    }

    contents.appendSlice(b.allocator,
        \\});
        \\
    ) catch @panic("OOM");

    const write_files = b.addWriteFiles();
    for (files.items) |file| {
        _ = write_files.addCopyFile(b.path(file.source_sub_path), file.embedded_sub_path);
    }
    const manifest_source = write_files.add("vendored_shader_manifest.zig", contents.items);
    return b.createModule(.{
        .root_source_file = manifest_source,
        .target = target,
        .optimize = optimize,
    });
}

fn appendZigStringLiteral(contents: *std.ArrayList(u8), allocator: std.mem.Allocator, bytes: []const u8) !void {
    try contents.append(allocator, '"');
    for (bytes) |byte| {
        switch (byte) {
            '\\' => try contents.appendSlice(allocator, "\\\\"),
            '"' => try contents.appendSlice(allocator, "\\\""),
            '\n' => try contents.appendSlice(allocator, "\\n"),
            '\r' => try contents.appendSlice(allocator, "\\r"),
            '\t' => try contents.appendSlice(allocator, "\\t"),
            else => {
                if (std.ascii.isPrint(byte)) {
                    try contents.append(allocator, byte);
                } else {
                    try contents.print(allocator, "\\x{X:0>2}", .{byte});
                }
            },
        }
    }
    try contents.append(allocator, '"');
}
