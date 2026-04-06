// Vulkan backend smoke tests.
//
// These checks validate setup, registration, and minimal graph construction.
// They do not assert inference correctness and should not be counted as the
// main regression net for model behavior.

const std = @import("std");
const ggml = @import("ggml");
const env = ggml.backends.vulkan.env;
const backend = ggml.backend;
const vulkan_backend = ggml.backends.vulkan;

const instance = ggml.backends.vulkan.instance;
const device_init = ggml.backends.vulkan.device_init;
const backend_mod = ggml.backends.vulkan.backend;
const buffer_context = ggml.backends.vulkan.buffer_context;

const MODEL_PATH_ENV = "GGML_TEST_MODEL_PATH";

test "e2e smoke: model path is readable" {
    const allocator = std.testing.allocator;

    const model_path = env.getStringAlloc(allocator, MODEL_PATH_ENV) orelse {
        std.debug.print("{s} not set; skipping E2E model test\n", .{MODEL_PATH_ENV});
        return error.SkipZigTest;
    };
    defer allocator.free(model_path);

    const io = std.testing.io;
    const file = blk: {
        if (std.fs.path.isAbsolute(model_path)) {
            break :blk std.Io.Dir.openFileAbsolute(io, model_path, .{});
        }
        break :blk std.Io.Dir.cwd().openFile(io, model_path, .{});
    } catch |err| {
        std.debug.print("Model file not found: {s}={s}\n", .{ MODEL_PATH_ENV, model_path });
        std.debug.print("Error: {}\n", .{err});
        return error.SkipZigTest;
    };
    defer file.close(io);

    const stat = try file.stat(io);
    std.debug.print("Model file found: {} bytes\n", .{stat.size});

    // TODO: Load model using GGML API
    // This will require either:
    // 1. Porting GGUF loader from vendor
    // 2. Using existing llama.cpp API if available
    // 3. Creating minimal GGUF reader

    try std.testing.expect(stat.size > 0);
}

test "e2e smoke: simple tensor upload" {
    const allocator = std.testing.allocator;

    // Initialize Vulkan backend
    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    _ = try backend_mod.getRegistry(allocator);
    defer backend_mod.deinitRegistry();

    if (buffer_context.getGlobalContext() == null) {
        const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
        buffer_context.initGlobalContext(allocator, dev) catch return error.SkipZigTest;
    }
    const buf_ctx = buffer_context.getGlobalContext() orelse return error.SkipZigTest;

    // Create GGML context
    const params = ggml.ggml_init_params{
        .mem_size = 16 * 1024 * 1024, // 16MB
        .no_alloc = false,
        .pool_allocator = null,
    };
    const ctx = try ggml.ggml_init(allocator, params);
    defer ggml.ggml_free(ctx);

    std.debug.print("✓ Created GGML context\n", .{});

    // Create two test tensors for addition: a + b = c
    const tensor_a = try ctx.new_tensor_1d(.F32, 8);
    const tensor_b = try ctx.new_tensor_1d(.F32, 8);

    std.debug.print("✓ Created tensors: {} elements each\n", .{tensor_a.nelements()});

    // Fill tensors with test data
    if (tensor_a.get_data()) |data_a| {
        const slice_a = @as([*]f32, @ptrCast(@alignCast(data_a)))[0..8];
        for (slice_a, 0..) |*val, i| {
            val.* = @as(f32, @floatFromInt(i + 1)); // [1, 2, 3, 4, 5, 6, 7, 8]
        }
        std.debug.print("✓ Filled tensor_a: [1..8]\n", .{});
    }

    if (tensor_b.get_data()) |data_b| {
        const slice_b = @as([*]f32, @ptrCast(@alignCast(data_b)))[0..8];
        for (slice_b, 0..) |*val, i| {
            val.* = @as(f32, @floatFromInt(i * 10)); // [0, 10, 20, 30, 40, 50, 60, 70]
        }
        std.debug.print("✓ Filled tensor_b: [0, 10, 20, ...]\n", .{});
    }

    // Allocate buffers via buffer context
    _ = try buf_ctx.allocateAndUpload(tensor_a);
    _ = try buf_ctx.allocateAndUpload(tensor_b);
    std.debug.print("✓ Uploaded tensors to Vulkan buffers\n", .{});

    const stats = buf_ctx.getStats();
    std.debug.print("✓ Buffer stats: {} buffers, {} bytes\n", .{ stats.buffer_count, stats.total_allocated });
    try std.testing.expect(stats.buffer_count >= 2);
    try std.testing.expect(stats.total_allocated > 0);

    std.debug.print("✓ Vulkan backend tensor test complete\n", .{});
}

test "e2e smoke: backend availability" {
    const allocator = std.testing.allocator;

    // Initialize GGML backend system
    try backend.init(allocator);
    defer backend.deinit();

    // Register Vulkan backend
    try vulkan_backend.register(allocator);

    const handle = backend.selectBackendByName("vulkan");
    try std.testing.expect(handle != null);
    try std.testing.expect(backend.currentBackend() != null);
}

test "e2e smoke: graph construction" {
    const allocator = std.testing.allocator;

    // Initialize backends
    try backend.init(allocator);
    defer backend.deinit();

    try vulkan_backend.register(allocator);

    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    _ = try backend_mod.getRegistry(allocator);
    defer backend_mod.deinitRegistry();

    std.debug.print("\n=== Vulkan Graph Execution Test ===\n", .{});

    const ggml_ctx = try ggml.ggml_init(allocator, .{
        .mem_size = 16 * 1024 * 1024,
        .no_alloc = false,
        .pool_allocator = null,
    });
    defer ggml.ggml_free(ggml_ctx);

    const a = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, 4);
    const b = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, 4);
    const out = ggml.ggml_add(ggml_ctx, a, b);

    var cgraph = try ggml.ggml_cgraph.init(allocator, 8);
    defer cgraph.deinit(allocator);
    try cgraph.build_forward_expand(out);

    try std.testing.expect(cgraph.graph.n_nodes >= 1);
    const last_node_index: usize = @intCast(cgraph.graph.n_nodes - 1);
    try std.testing.expect(cgraph.graph.nodes[last_node_index] == out);

    std.debug.print("✓ Built computation graph with {} node(s)\n", .{cgraph.graph.n_nodes});

    // Keep this test hermetic: full Vulkan backend initialization currently performs
    // pipeline creation during startup, which can crash inside the driver on some
    // systems before any graph assertions run. The value here is verifying that a
    // real GGML graph can be constructed while the Vulkan backend is registered.
    const handle = backend.selectBackendByName("vulkan");
    try std.testing.expect(handle != null);
    std.debug.print("✓ Backend registry available for graph execution\n", .{});
}
