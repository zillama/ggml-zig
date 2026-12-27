// Real GPU Execution Test - End-to-End Validation
// Demonstrates actual tensor operations executing on Vulkan GPU with result verification

const std = @import("std");
const ggml = @import("ggml");
const backend_mod = ggml.backends.vulkan.backend;
const instance = ggml.backends.vulkan.instance;
const buffer_context = ggml.backends.vulkan.buffer_context;
const buffer = ggml.backends.vulkan.buffer;
const device_mod = ggml.backends.vulkan.device;
const device_init = ggml.backends.vulkan.device_init;
const dispatch = ggml.backends.vulkan.dispatch;
const ops = ggml.backends.vulkan.ops;
const env = ggml.env;

extern fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern fn unsetenv(name: [*:0]const u8) c_int;

fn e2eVerbose() bool {
    return env.getString("GGML_E2E_VERBOSE") != null;
}

// Helper to create a test tensor
fn createTensor(
    allocator: std.mem.Allocator,
    type_: ggml.ggml_type,
    dims: [4]i64,
) !*ggml.ggml_tensor_struct {
    const tensor = try allocator.create(ggml.ggml_tensor_struct);

    const elem_size = type_.type_size();
    const stride0 = elem_size;
    const stride1 = stride0 * @as(usize, @intCast(dims[0]));
    const stride2 = stride1 * @as(usize, @intCast(dims[1]));
    const stride3 = stride2 * @as(usize, @intCast(dims[2]));

    const src_array: [ggml.GGML_MAX_SRC]*ggml.ggml_tensor_struct = undefined;

    tensor.* = ggml.ggml_tensor_struct{
        .type_ = type_,
        .buffer = null,
        .dims = dims,
        .strides = .{ stride0, stride1, stride2, stride3 },
        .op = .NONE,
        .op_params = undefined,
        .flags = 0,
        .src = src_array,
        .view_src = null,
        .view_offs = 0,
        .data = null,
        .name = @as([ggml.GGML_MAX_NAME]u8, @splat(0)),
        .extra = null,
        .padding = @as([8]u8, @splat(0)),
    };

    return tensor;
}

// Helper to read back f32 tensor data - uses staging buffer for device-local memory
fn readTensorF32(tensor: *ggml.ggml_tensor_struct, ctx: *buffer_context.BufferContext) ![]f32 {
    const buf = ctx.getTensorBuffer(tensor) orelse return error.BufferNotFound;

    const num_elements = @as(usize, @intCast(tensor.dims[0] * tensor.dims[1] * tensor.dims[2] * tensor.dims[3]));
    const data_size = num_elements * @sizeOf(f32);

    const result = try std.testing.allocator.alloc(f32, num_elements);
    errdefer std.testing.allocator.free(result);

    const base_off: u64 = ctx.getTensorOffset(tensor) + @as(u64, @intCast(tensor.view_offs));
    const dst_bytes = std.mem.sliceAsBytes(result);

    // Use bufferRead which handles staging automatically for device-local memory
    buffer.bufferRead(buf, base_off, dst_bytes.ptr, @intCast(data_size)) catch |err| {
        std.debug.print("bufferRead failed: {}\n", .{err});
        return error.ReadFailed;
    };

    return result;
}

fn readTensorF16AsF32(tensor: *ggml.ggml_tensor_struct, ctx: *buffer_context.BufferContext) ![]f32 {
    const buf = ctx.getTensorBuffer(tensor) orelse return error.BufferNotFound;

    const num_elements = @as(usize, @intCast(tensor.dims[0] * tensor.dims[1] * tensor.dims[2] * tensor.dims[3]));
    const data_size = num_elements * @sizeOf(f16);

    const tmp = try std.testing.allocator.alloc(f16, num_elements);
    defer std.testing.allocator.free(tmp);

    const result = try std.testing.allocator.alloc(f32, num_elements);
    errdefer std.testing.allocator.free(result);

    const base_off: u64 = ctx.getTensorOffset(tensor) + @as(u64, @intCast(tensor.view_offs));
    buffer.bufferRead(buf, base_off, @ptrCast(tmp.ptr), @intCast(data_size)) catch |err| {
        std.debug.print("bufferRead failed: {}\n", .{err});
        return error.ReadFailed;
    };

    for (tmp, 0..) |v, i| {
        result[i] = @as(f32, v);
    }

    return result;
}

fn readTensorI32(tensor: *ggml.ggml_tensor_struct, ctx: *buffer_context.BufferContext) ![]i32 {
    const buf = ctx.getTensorBuffer(tensor) orelse return error.BufferNotFound;

    const num_elements = @as(usize, @intCast(tensor.dims[0] * tensor.dims[1] * tensor.dims[2] * tensor.dims[3]));
    const data_size = num_elements * @sizeOf(i32);

    const result = try std.testing.allocator.alloc(i32, num_elements);
    errdefer std.testing.allocator.free(result);

    const base_off: u64 = ctx.getTensorOffset(tensor) + @as(u64, @intCast(tensor.view_offs));
    const dst_bytes = std.mem.sliceAsBytes(result);

    buffer.bufferRead(buf, base_off, dst_bytes.ptr, @intCast(data_size)) catch |err| {
        std.debug.print("bufferRead failed: {}\n", .{err});
        return error.ReadFailed;
    };

    return result;
}

fn patchRuntimeOpParams(cgraph: *ggml.ggml_cgraph, n_past: i32, n_ctx: i32) void {
    const n_nodes: usize = @intCast(cgraph.graph.n_nodes);
    for (cgraph.graph.nodes[0..n_nodes]) |t| {
        switch (t.*.op) {
            .DIAG_MASK_INF, .DIAG_MASK_ZERO => {
                t.*.op_params[0] = @intCast(n_past);
            },
            .ROPE => {
                t.*.op_params[0] = @intCast(n_past);
                t.*.op_params[3] = @intCast(n_ctx);
            },
            else => {},
        }
    }
}

fn tensorBaseForGraphAlloc(tensor: *ggml.ggml_tensor_struct) *ggml.ggml_tensor_struct {
    var cur = tensor;
    while (cur.view_src) |src| {
        cur = src;
    }
    return cur;
}

fn ensureGraphTensorAllocated(
    seen: *std.AutoHashMap(*ggml.ggml_tensor_struct, void),
    buf_ctx: *buffer_context.BufferContext,
    tensor: *ggml.ggml_tensor_struct,
) !void {
    const base = tensorBaseForGraphAlloc(tensor);
    const entry = try seen.getOrPut(base);
    if (!entry.found_existing) {
        const should_upload_leaf = base.op == .NONE and base.view_src == null and base.data != null;
        if (should_upload_leaf) {
            _ = try buf_ctx.allocateAndUpload(base);
        } else {
            _ = try buf_ctx.allocateForTensor(base);
        }
    }

    _ = try buf_ctx.allocateForTensor(tensor);
}

fn allocateGraphBuffersForTest(
    allocator: std.mem.Allocator,
    buf_ctx: *buffer_context.BufferContext,
    cgraph: *const ggml.ggml_cgraph,
) !void {
    var seen = std.AutoHashMap(*ggml.ggml_tensor_struct, void).init(allocator);
    defer seen.deinit();

    const n_leafs: usize = @intCast(cgraph.graph.n_leafs);
    const n_nodes: usize = @intCast(cgraph.graph.n_nodes);

    for (cgraph.graph.leafs[0..n_leafs]) |tensor| {
        try ensureGraphTensorAllocated(&seen, buf_ctx, tensor);
    }

    for (cgraph.graph.nodes[0..n_nodes]) |tensor| {
        try ensureGraphTensorAllocated(&seen, buf_ctx, tensor);

        for (tensor.src) |maybe_src| {
            if (maybe_src) |src| {
                try ensureGraphTensorAllocated(&seen, buf_ctx, src);
            }
        }
    }
}

fn freeGraphBuffersForTest(allocator: std.mem.Allocator, cgraph: *const ggml.ggml_cgraph) void {
    var seen = std.AutoHashMap(*ggml.ggml_tensor_struct, void).init(allocator);
    defer seen.deinit();

    const n_leafs: usize = @intCast(cgraph.graph.n_leafs);
    const n_nodes: usize = @intCast(cgraph.graph.n_nodes);

    for (cgraph.graph.leafs[0..n_leafs]) |tensor| {
        const base = tensorBaseForGraphAlloc(tensor);
        if ((seen.getOrPut(base) catch continue).found_existing) continue;
        buffer_context.freeTensorBufferGlobal(base);
    }

    for (cgraph.graph.nodes[0..n_nodes]) |tensor| {
        const base = tensorBaseForGraphAlloc(tensor);
        if (!(seen.getOrPut(base) catch continue).found_existing) {
            buffer_context.freeTensorBufferGlobal(base);
        }

        for (tensor.src) |maybe_src| {
            if (maybe_src) |src| {
                const src_base = tensorBaseForGraphAlloc(src);
                if ((seen.getOrPut(src_base) catch continue).found_existing) continue;
                buffer_context.freeTensorBufferGlobal(src_base);
            }
        }
    }
}

fn readTensorF16OrF32AsF32(tensor: *ggml.ggml_tensor_struct, ctx: *buffer_context.BufferContext) ![]f32 {
    return switch (tensor.type_) {
        .F16 => readTensorF16AsF32(tensor, ctx),
        .F32 => readTensorF32(tensor, ctx),
        else => error.UnsupportedTensorType,
    };
}

fn setMatrixValue(matrix: []f32, rows: usize, row: usize, col: usize, value: f32) void {
    matrix[row + rows * col] = value;
}

fn projectVectorReference(
    allocator: std.mem.Allocator,
    matrix: []const f32,
    rows: usize,
    cols: usize,
    input: []const f32,
) ![]f32 {
    if (input.len != rows or matrix.len != rows * cols) {
        return error.TestUnexpectedResult;
    }

    const result = try allocator.alloc(f32, cols);
    errdefer allocator.free(result);

    for (0..cols) |col| {
        var acc: f32 = 0.0;
        for (0..rows) |row| {
            acc += matrix[row + rows * col] * input[row];
        }
        result[col] = acc;
    }

    return result;
}

fn rmsNormReference(
    allocator: std.mem.Allocator,
    values: []const f32,
    scale: ?[]const f32,
    eps: f32,
) ![]f32 {
    if (values.len == 0) return error.TestUnexpectedResult;
    if (scale) |weights| {
        if (weights.len != values.len) return error.TestUnexpectedResult;
    }

    const result = try allocator.alloc(f32, values.len);
    errdefer allocator.free(result);

    var sumsq: f32 = 0.0;
    for (values) |value| {
        sumsq += value * value;
    }

    const mean = sumsq / @as(f32, @floatFromInt(values.len));
    const inv_rms: f32 = 1.0 / @sqrt(mean + eps);

    for (values, 0..) |value, idx| {
        const weight = if (scale) |weights| weights[idx] else 1.0;
        result[idx] = value * inv_rms * weight;
    }

    return result;
}

fn siluReference(value: f32) f32 {
    return value / (1.0 + @exp(-value));
}

fn expectSliceApproxEq(label: []const u8, actual: []const f32, expected: []const f32, tol: f32) !void {
    if (actual.len != expected.len) return error.TestUnexpectedResult;

    var mismatch_index: ?usize = null;
    for (actual, expected, 0..) |got, want, idx| {
        if (@abs(got - want) > tol) {
            mismatch_index = idx;
            break;
        }
    }

    if (e2eVerbose() or mismatch_index != null) {
        std.debug.print("{s} expected={any}\n", .{ label, expected });
        std.debug.print("{s} actual={any}\n", .{ label, actual });
        if (mismatch_index) |idx| {
            std.debug.print(
                "{s} first mismatch at {}: expected={}, actual={}, tol={}\n",
                .{ label, idx, expected[idx], actual[idx], tol },
            );
        }
    }

    if (mismatch_index) |idx| {
        try std.testing.expectApproxEqAbs(expected[idx], actual[idx], tol);
    }
}

fn argmaxIndex(values: []const f32) !usize {
    if (values.len == 0) return error.TestUnexpectedResult;

    var best_idx: usize = 0;
    var best_val = values[0];
    for (values[1..], 1..) |value, idx| {
        if (value > best_val) {
            best_val = value;
            best_idx = idx;
        }
    }

    return best_idx;
}

fn expectArgmaxMatches(label: []const u8, actual: []const f32, expected: []const f32) !void {
    if (actual.len != expected.len) return error.TestUnexpectedResult;

    const expected_idx = try argmaxIndex(expected);
    const actual_idx = try argmaxIndex(actual);

    if (e2eVerbose() or actual_idx != expected_idx) {
        std.debug.print(
            "{s} expected argmax={} ({d:.6}) actual argmax={} ({d:.6})\n",
            .{ label, expected_idx, expected[expected_idx], actual_idx, actual[actual_idx] },
        );
    }

    try std.testing.expectEqual(expected_idx, actual_idx);
}

fn writeCacheRowsForHead(
    cache: []f32,
    head_dim: usize,
    n_head_kv: usize,
    head_idx: usize,
    values: []const f32,
    positions: []const i32,
) !void {
    if (head_idx >= n_head_kv) return error.TestUnexpectedResult;
    if (values.len != head_dim * positions.len) return error.TestUnexpectedResult;

    const row_stride = head_dim * n_head_kv;
    if (cache.len % row_stride != 0) return error.TestUnexpectedResult;
    const n_ctx = cache.len / row_stride;

    for (positions, 0..) |pos, token_idx| {
        if (pos < 0) return error.TestUnexpectedResult;
        const row: usize = @intCast(pos);
        if (row >= n_ctx) return error.TestUnexpectedResult;

        for (0..head_dim) |d| {
            cache[head_idx * head_dim + d + row_stride * row] = values[d + head_dim * token_idx];
        }
    }
}

fn extractCacheRowsForHead(
    allocator: std.mem.Allocator,
    cache: []const f32,
    head_dim: usize,
    n_head_kv: usize,
    head_idx: usize,
) ![]f32 {
    if (head_idx >= n_head_kv) return error.TestUnexpectedResult;

    const row_stride = head_dim * n_head_kv;
    if (cache.len % row_stride != 0) return error.TestUnexpectedResult;
    const n_ctx = cache.len / row_stride;

    const result = try allocator.alloc(f32, head_dim * n_ctx);
    errdefer allocator.free(result);

    for (0..n_ctx) |row| {
        for (0..head_dim) |d| {
            result[d + head_dim * row] = cache[head_idx * head_dim + d + row_stride * row];
        }
    }

    return result;
}

fn attentionReferenceSingleHead(
    allocator: std.mem.Allocator,
    q: []const f32,
    k_cache: []const f32,
    v_cache: []const f32,
    head_dim: usize,
    n_tokens: usize,
    n_ctx: usize,
    n_past: usize,
) ![]f32 {
    const result = try allocator.alloc(f32, head_dim * n_tokens);
    errdefer allocator.free(result);

    const scores = try allocator.alloc(f32, n_ctx);
    defer allocator.free(scores);

    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));

    for (0..n_tokens) |token_idx| {
        const max_allowed = @min(n_ctx, n_past + token_idx + 1);
        var max_score = -std.math.inf(f32);

        for (0..n_ctx) |kv_idx| {
            if (kv_idx >= max_allowed) {
                scores[kv_idx] = -std.math.inf(f32);
                continue;
            }

            var dot: f32 = 0.0;
            for (0..head_dim) |d| {
                dot += q[d + head_dim * token_idx] * k_cache[d + head_dim * kv_idx];
            }

            const score = dot * scale;
            scores[kv_idx] = score;
            if (score > max_score) max_score = score;
        }

        var sum_exp: f32 = 0.0;
        for (0..n_ctx) |kv_idx| {
            if (scores[kv_idx] == -std.math.inf(f32)) {
                scores[kv_idx] = 0.0;
                continue;
            }
            const weight = @exp(scores[kv_idx] - max_score);
            scores[kv_idx] = weight;
            sum_exp += weight;
        }

        for (0..head_dim) |d| {
            var acc: f32 = 0.0;
            for (0..n_ctx) |kv_idx| {
                const weight = if (sum_exp == 0.0) 0.0 else scores[kv_idx] / sum_exp;
                acc += v_cache[d + head_dim * kv_idx] * weight;
            }
            result[d + head_dim * token_idx] = acc;
        }
    }

    return result;
}

fn writeCacheRowsSingleHead(cache: []f32, head_dim: usize, values: []const f32, positions: []const i32) !void {
    const n_ctx = cache.len / head_dim;
    for (positions, 0..) |pos, token_idx| {
        if (pos < 0) return error.TestUnexpectedResult;
        const row: usize = @intCast(pos);
        if (row >= n_ctx) return error.TestUnexpectedResult;

        for (0..head_dim) |d| {
            cache[d + head_dim * row] = values[d + head_dim * token_idx];
        }
    }
}

fn roundTripSliceThroughF16(values: []f32) void {
    for (values) |*value| {
        value.* = @as(f32, @as(f16, @floatCast(value.*)));
    }
}

const NormedDecodeResult = struct {
    output: []f32,
    k_cache: []f32,
    v_cache: []f32,
};

const CacheSeed = struct {
    k_cache: []const f32,
    v_cache: []const f32,
};

const ReusableSingleHeadNormedDecodeHarness = struct {
    allocator: std.mem.Allocator,
    buf_ctx: *buffer_context.BufferContext,
    vk_backend: *backend_mod.VkBackendContext,
    ggml_ctx: *ggml.ggml_context,
    cgraph: ggml.ggml_cgraph,
    head_dim: usize,
    n_tokens: usize,
    n_ctx: i32,

    q_raw: *ggml.ggml_tensor_struct,
    k_raw: *ggml.ggml_tensor_struct,
    v_cur: *ggml.ggml_tensor_struct,
    q_scale: *ggml.ggml_tensor_struct,
    k_scale: *ggml.ggml_tensor_struct,
    idx: *ggml.ggml_tensor_struct,
    k_cache: *ggml.ggml_tensor_struct,
    v_cache: *ggml.ggml_tensor_struct,
    out: *ggml.ggml_tensor_struct,
    k_cache_upd_flat: *ggml.ggml_tensor_struct,
    v_cache_upd_flat: *ggml.ggml_tensor_struct,

    host_q_raw: []f32,
    host_k_raw: []f32,
    host_v: []f32,
    host_q_scale: []f32,
    host_k_scale: []f32,
    host_idx: []i32,
    host_k_cache: []f16,
    host_v_cache: []f16,

    fn init(
        allocator: std.mem.Allocator,
        buf_ctx: *buffer_context.BufferContext,
        vk_backend: *backend_mod.VkBackendContext,
        head_dim: usize,
        n_tokens: usize,
        n_ctx: i32,
        eps: f32,
        rope_mode: i32,
    ) !ReusableSingleHeadNormedDecodeHarness {
        const ggml_ctx = ggml.ggml_init(allocator, .{ .mem_size = 32 * 1024 * 1024, .no_alloc = false, .pool_allocator = null }) catch return error.SkipZigTest;
        errdefer ggml.ggml_free(ggml_ctx);

        const q_raw = ggml.ggml_new_tensor_3d(ggml_ctx, .F32, @intCast(head_dim), 1, @intCast(n_tokens));
        const k_raw = ggml.ggml_new_tensor_3d(ggml_ctx, .F32, @intCast(head_dim), 1, @intCast(n_tokens));
        const v_cur = ggml.ggml_new_tensor_3d(ggml_ctx, .F32, @intCast(head_dim), 1, @intCast(n_tokens));
        const q_scale = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, @intCast(head_dim));
        const k_scale = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, @intCast(head_dim));
        const idx = ggml.ggml_new_tensor_1d(ggml_ctx, .I32, @intCast(n_tokens));
        const k_cache = ggml.ggml_new_tensor_3d(ggml_ctx, .F16, @intCast(head_dim), n_ctx, 1);
        const v_cache = ggml.ggml_new_tensor_3d(ggml_ctx, .F16, @intCast(head_dim), n_ctx, 1);

        const host_q_raw = try allocator.alloc(f32, head_dim * n_tokens);
        errdefer allocator.free(host_q_raw);
        const host_k_raw = try allocator.alloc(f32, head_dim * n_tokens);
        errdefer allocator.free(host_k_raw);
        const host_v = try allocator.alloc(f32, head_dim * n_tokens);
        errdefer allocator.free(host_v);
        const host_q_scale = try allocator.alloc(f32, head_dim);
        errdefer allocator.free(host_q_scale);
        const host_k_scale = try allocator.alloc(f32, head_dim);
        errdefer allocator.free(host_k_scale);
        const host_idx = try allocator.alloc(i32, n_tokens);
        errdefer allocator.free(host_idx);
        const host_k_cache = try allocator.alloc(f16, head_dim * @as(usize, @intCast(n_ctx)));
        errdefer allocator.free(host_k_cache);
        const host_v_cache = try allocator.alloc(f16, head_dim * @as(usize, @intCast(n_ctx)));
        errdefer allocator.free(host_v_cache);

        @memset(host_q_raw, 0.0);
        @memset(host_k_raw, 0.0);
        @memset(host_v, 0.0);
        @memset(host_q_scale, 0.0);
        @memset(host_k_scale, 0.0);
        @memset(host_idx, 0);
        @memset(host_k_cache, @as(f16, 0.0));
        @memset(host_v_cache, @as(f16, 0.0));

        q_raw.data = @ptrCast(host_q_raw.ptr);
        k_raw.data = @ptrCast(host_k_raw.ptr);
        v_cur.data = @ptrCast(host_v.ptr);
        q_scale.data = @ptrCast(host_q_scale.ptr);
        k_scale.data = @ptrCast(host_k_scale.ptr);
        idx.data = @ptrCast(host_idx.ptr);
        k_cache.data = @ptrCast(host_k_cache.ptr);
        v_cache.data = @ptrCast(host_v_cache.ptr);

        const q_rms = try ggml_ctx.rms_norm(q_raw, eps);
        const q_scaled = ggml.ggml_mul(ggml_ctx, q_rms, q_scale);
        const q_rope = try ggml_ctx.rope_ext(q_scaled, idx, null, @intCast(head_dim), rope_mode, n_ctx, 10000.0, 1.0, 0.0, 1.0, 32.0, 1.0);
        const q = ggml.ggml_permute(ggml_ctx, q_rope, 0, 2, 1, 3);

        const k_rms = try ggml_ctx.rms_norm(k_raw, eps);
        const k_scaled = ggml.ggml_mul(ggml_ctx, k_rms, k_scale);
        const k_rope = try ggml_ctx.rope_ext(k_scaled, idx, null, @intCast(head_dim), rope_mode, n_ctx, 10000.0, 1.0, 0.0, 1.0, 32.0, 1.0);

        const k_upd_cont = ggml.ggml_cont(ggml_ctx, k_rope);
        const v_upd_cont = ggml.ggml_cont(ggml_ctx, v_cur);
        const k_upd_flat = ggml.ggml_view_2d(ggml_ctx, k_upd_cont, @intCast(head_dim), @intCast(n_tokens), k_upd_cont.*.strides[2], 0);
        const v_upd_flat = ggml.ggml_view_2d(ggml_ctx, v_upd_cont, @intCast(head_dim), @intCast(n_tokens), v_upd_cont.*.strides[2], 0);
        const k_cache_upd_flat = ggml.ggml_set_rows(ggml_ctx, k_cache, k_upd_flat, idx);
        const v_cache_upd_flat = ggml.ggml_set_rows(ggml_ctx, v_cache, v_upd_flat, idx);

        const type_size = @sizeOf(f16);
        const nb1 = head_dim * type_size;
        const nb2 = head_dim * type_size;
        const nb3 = k_cache.*.strides[2];

        const k_cache_view = ggml.ggml_view_4d(ggml_ctx, k_cache_upd_flat, @intCast(head_dim), 1, n_ctx, 1, nb1, nb2, nb3, 0);
        const v_cache_view = ggml.ggml_view_4d(ggml_ctx, v_cache_upd_flat, @intCast(head_dim), 1, n_ctx, 1, nb1, nb2, nb3, 0);
        const k_seq = ggml.ggml_permute(ggml_ctx, k_cache_view, 0, 2, 1, 3);
        const v_seq = ggml.ggml_permute(ggml_ctx, v_cache_view, 0, 2, 1, 3);

        const kq = ggml.ggml_mul_mat(ggml_ctx, k_seq, q);
        kq.mul_mat_set_prec(.F32);

        const scaled = ggml.ggml_scale(ggml_ctx, kq, 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim))));
        const masked = ggml.ggml_diag_mask_inf(ggml_ctx, scaled, 0);
        const probs = ggml.ggml_soft_max(ggml_ctx, masked);
        const v_perm = ggml.ggml_permute(ggml_ctx, v_seq, 1, 0, 2, 3);
        const kqv = ggml.ggml_mul_mat(ggml_ctx, v_perm, probs);
        const out_perm = ggml.ggml_permute(ggml_ctx, kqv, 0, 2, 1, 3);
        const out = ggml.ggml_cont_2d(ggml_ctx, out_perm, @intCast(head_dim), @intCast(n_tokens));

        var cgraph = try ggml.ggml_cgraph.init(allocator, 128);
        errdefer cgraph.deinit(allocator);
        try cgraph.build_forward_expand(out);
        try allocateGraphBuffersForTest(allocator, buf_ctx, &cgraph);
        errdefer freeGraphBuffersForTest(allocator, &cgraph);

        return .{
            .allocator = allocator,
            .buf_ctx = buf_ctx,
            .vk_backend = vk_backend,
            .ggml_ctx = ggml_ctx,
            .cgraph = cgraph,
            .head_dim = head_dim,
            .n_tokens = n_tokens,
            .n_ctx = n_ctx,
            .q_raw = q_raw,
            .k_raw = k_raw,
            .v_cur = v_cur,
            .q_scale = q_scale,
            .k_scale = k_scale,
            .idx = idx,
            .k_cache = k_cache,
            .v_cache = v_cache,
            .out = out,
            .k_cache_upd_flat = k_cache_upd_flat,
            .v_cache_upd_flat = v_cache_upd_flat,
            .host_q_raw = host_q_raw,
            .host_k_raw = host_k_raw,
            .host_v = host_v,
            .host_q_scale = host_q_scale,
            .host_k_scale = host_k_scale,
            .host_idx = host_idx,
            .host_k_cache = host_k_cache,
            .host_v_cache = host_v_cache,
        };
    }

    fn deinit(self: *ReusableSingleHeadNormedDecodeHarness) void {
        freeGraphBuffersForTest(self.allocator, &self.cgraph);
        self.cgraph.deinit(self.allocator);
        self.allocator.free(self.host_q_raw);
        self.allocator.free(self.host_k_raw);
        self.allocator.free(self.host_v);
        self.allocator.free(self.host_q_scale);
        self.allocator.free(self.host_k_scale);
        self.allocator.free(self.host_idx);
        self.allocator.free(self.host_k_cache);
        self.allocator.free(self.host_v_cache);
        ggml.ggml_free(self.ggml_ctx);
        self.* = undefined;
    }

    fn run(
        self: *ReusableSingleHeadNormedDecodeHarness,
        q_raw_values: []const f32,
        k_raw_values: []const f32,
        v_values: []const f32,
        q_scale_values: []const f32,
        k_scale_values: []const f32,
        positions: []const i32,
        cache_seed: ?CacheSeed,
        n_past: i32,
    ) !NormedDecodeResult {
        if (positions.len != self.n_tokens or
            q_raw_values.len != self.head_dim * self.n_tokens or
            k_raw_values.len != self.head_dim * self.n_tokens or
            v_values.len != self.head_dim * self.n_tokens or
            q_scale_values.len != self.head_dim or
            k_scale_values.len != self.head_dim)
        {
            return error.TestUnexpectedResult;
        }

        @memcpy(self.host_q_raw, q_raw_values);
        @memcpy(self.host_k_raw, k_raw_values);
        @memcpy(self.host_v, v_values);
        @memcpy(self.host_q_scale, q_scale_values);
        @memcpy(self.host_k_scale, k_scale_values);
        @memcpy(self.host_idx, positions);

        _ = try self.buf_ctx.allocateAndUpload(self.q_raw);
        _ = try self.buf_ctx.allocateAndUpload(self.k_raw);
        _ = try self.buf_ctx.allocateAndUpload(self.v_cur);
        _ = try self.buf_ctx.allocateAndUpload(self.q_scale);
        _ = try self.buf_ctx.allocateAndUpload(self.k_scale);
        _ = try self.buf_ctx.allocateAndUpload(self.idx);

        if (cache_seed) |seed| {
            if (seed.k_cache.len != self.host_k_cache.len or seed.v_cache.len != self.host_v_cache.len) {
                return error.TestUnexpectedResult;
            }
            for (seed.k_cache, 0..) |value, i| self.host_k_cache[i] = @as(f16, @floatCast(value));
            for (seed.v_cache, 0..) |value, i| self.host_v_cache[i] = @as(f16, @floatCast(value));
            _ = try self.buf_ctx.allocateAndUpload(self.k_cache);
            _ = try self.buf_ctx.allocateAndUpload(self.v_cache);
        }

        patchRuntimeOpParams(&self.cgraph, n_past, self.n_ctx);
        try backend_mod.backendGraphCompute(self.vk_backend, @ptrCast(&self.cgraph));

        const output = try readTensorF32(self.out, self.buf_ctx);
        errdefer self.allocator.free(output);
        const updated_k_cache = try readTensorF16AsF32(self.k_cache_upd_flat, self.buf_ctx);
        errdefer self.allocator.free(updated_k_cache);
        const updated_v_cache = try readTensorF16AsF32(self.v_cache_upd_flat, self.buf_ctx);
        errdefer self.allocator.free(updated_v_cache);

        return .{
            .output = output,
            .k_cache = updated_k_cache,
            .v_cache = updated_v_cache,
        };
    }
};

fn normMulRopeReferenceSingleHead(
    allocator: std.mem.Allocator,
    raw_values: []const f32,
    scale_values: []const f32,
    positions: []const i32,
    head_dim: usize,
    eps: f32,
    rope_mode: i32,
) ![]f32 {
    if (head_dim == 0 or positions.len == 0 or raw_values.len != head_dim * positions.len or scale_values.len != head_dim or (head_dim % 2) != 0) {
        return error.TestUnexpectedResult;
    }

    const result = try allocator.alloc(f32, raw_values.len);
    errdefer allocator.free(result);

    const head_dim_f: f32 = @floatFromInt(head_dim);
    const freq_base: f32 = 10000.0;

    for (0..positions.len) |token_idx| {
        const token_offset = token_idx * head_dim;
        var sumsq: f32 = 0.0;
        for (0..head_dim) |d| {
            const value = raw_values[token_offset + d];
            sumsq += value * value;
        }

        const inv_rms: f32 = 1.0 / @sqrt((sumsq / head_dim_f) + eps);
        for (0..head_dim) |d| {
            result[token_offset + d] = raw_values[token_offset + d] * inv_rms * scale_values[d];
        }

        const position_f: f32 = @floatFromInt(positions[token_idx]);
        switch (rope_mode) {
            0 => {
                var pair_idx: usize = 0;
                while (pair_idx < head_dim / 2) : (pair_idx += 1) {
                    const angle_scale = std.math.pow(f32, freq_base, -2.0 * @as(f32, @floatFromInt(pair_idx)) / head_dim_f);
                    const theta = position_f * angle_scale;
                    const cos_theta = @cos(theta);
                    const sin_theta = @sin(theta);
                    const x0 = result[token_offset + 2 * pair_idx + 0];
                    const x1 = result[token_offset + 2 * pair_idx + 1];
                    result[token_offset + 2 * pair_idx + 0] = x0 * cos_theta - x1 * sin_theta;
                    result[token_offset + 2 * pair_idx + 1] = x0 * sin_theta + x1 * cos_theta;
                }
            },
            2 => {
                const half = head_dim / 2;
                for (0..half) |pair_idx| {
                    const angle_scale = std.math.pow(f32, freq_base, -2.0 * @as(f32, @floatFromInt(pair_idx)) / head_dim_f);
                    const theta = position_f * angle_scale;
                    const cos_theta = @cos(theta);
                    const sin_theta = @sin(theta);
                    const x0 = result[token_offset + pair_idx];
                    const x1 = result[token_offset + pair_idx + half];
                    result[token_offset + pair_idx] = x0 * cos_theta - x1 * sin_theta;
                    result[token_offset + pair_idx + half] = x0 * sin_theta + x1 * cos_theta;
                }
            },
            else => return error.TestUnexpectedResult,
        }
    }

    return result;
}

fn runSingleHeadNormedRopeDecodeCase(
    allocator: std.mem.Allocator,
    buf_ctx: *buffer_context.BufferContext,
    vk_backend: *backend_mod.VkBackendContext,
    q_raw_values: []const f32,
    k_raw_values: []const f32,
    v_values: []const f32,
    q_scale_values: []const f32,
    k_scale_values: []const f32,
    positions: []const i32,
    initial_k_cache: []const f32,
    initial_v_cache: []const f32,
    n_past: i32,
    n_ctx: i32,
    eps: f32,
    rope_mode: i32,
) !NormedDecodeResult {
    const n_tokens = positions.len;
    if (n_tokens == 0) return error.TestUnexpectedResult;

    const head_dim = q_raw_values.len / n_tokens;
    if (head_dim == 0 or q_raw_values.len != head_dim * n_tokens or k_raw_values.len != head_dim * n_tokens or v_values.len != head_dim * n_tokens) {
        return error.TestUnexpectedResult;
    }
    if (q_scale_values.len != head_dim or k_scale_values.len != head_dim) {
        return error.TestUnexpectedResult;
    }
    if (initial_k_cache.len != head_dim * @as(usize, @intCast(n_ctx)) or initial_v_cache.len != head_dim * @as(usize, @intCast(n_ctx))) {
        return error.TestUnexpectedResult;
    }

    const ggml_ctx = ggml.ggml_init(allocator, .{ .mem_size = 32 * 1024 * 1024, .no_alloc = false, .pool_allocator = null }) catch return error.SkipZigTest;
    defer ggml.ggml_free(ggml_ctx);

    const q_raw = ggml.ggml_new_tensor_3d(ggml_ctx, .F32, @intCast(head_dim), 1, @intCast(n_tokens));
    const k_raw = ggml.ggml_new_tensor_3d(ggml_ctx, .F32, @intCast(head_dim), 1, @intCast(n_tokens));
    const v_cur = ggml.ggml_new_tensor_3d(ggml_ctx, .F32, @intCast(head_dim), 1, @intCast(n_tokens));
    const q_scale = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, @intCast(head_dim));
    const k_scale = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, @intCast(head_dim));
    const idx = ggml.ggml_new_tensor_1d(ggml_ctx, .I32, @intCast(n_tokens));
    const k_cache = ggml.ggml_new_tensor_3d(ggml_ctx, .F16, @intCast(head_dim), n_ctx, 1);
    const v_cache = ggml.ggml_new_tensor_3d(ggml_ctx, .F16, @intCast(head_dim), n_ctx, 1);

    const host_q_raw = try allocator.dupe(f32, q_raw_values);
    defer allocator.free(host_q_raw);
    const host_k_raw = try allocator.dupe(f32, k_raw_values);
    defer allocator.free(host_k_raw);
    const host_v = try allocator.dupe(f32, v_values);
    defer allocator.free(host_v);
    const host_q_scale = try allocator.dupe(f32, q_scale_values);
    defer allocator.free(host_q_scale);
    const host_k_scale = try allocator.dupe(f32, k_scale_values);
    defer allocator.free(host_k_scale);
    const host_idx = try allocator.dupe(i32, positions);
    defer allocator.free(host_idx);
    const host_k_cache = try allocator.alloc(f16, initial_k_cache.len);
    defer allocator.free(host_k_cache);
    const host_v_cache = try allocator.alloc(f16, initial_v_cache.len);
    defer allocator.free(host_v_cache);

    for (initial_k_cache, 0..) |value, i| {
        host_k_cache[i] = @as(f16, @floatCast(value));
    }
    for (initial_v_cache, 0..) |value, i| {
        host_v_cache[i] = @as(f16, @floatCast(value));
    }

    q_raw.data = @ptrCast(host_q_raw.ptr);
    k_raw.data = @ptrCast(host_k_raw.ptr);
    v_cur.data = @ptrCast(host_v.ptr);
    q_scale.data = @ptrCast(host_q_scale.ptr);
    k_scale.data = @ptrCast(host_k_scale.ptr);
    idx.data = @ptrCast(host_idx.ptr);
    k_cache.data = @ptrCast(host_k_cache.ptr);
    v_cache.data = @ptrCast(host_v_cache.ptr);

    const q_rms = try ggml_ctx.rms_norm(q_raw, eps);
    const q_scaled = ggml.ggml_mul(ggml_ctx, q_rms, q_scale);
    const q_rope = try ggml_ctx.rope_ext(q_scaled, idx, null, @intCast(head_dim), rope_mode, n_ctx, 10000.0, 1.0, 0.0, 1.0, 32.0, 1.0);
    const q = ggml.ggml_permute(ggml_ctx, q_rope, 0, 2, 1, 3);

    const k_rms = try ggml_ctx.rms_norm(k_raw, eps);
    const k_scaled = ggml.ggml_mul(ggml_ctx, k_rms, k_scale);
    const k_rope = try ggml_ctx.rope_ext(k_scaled, idx, null, @intCast(head_dim), rope_mode, n_ctx, 10000.0, 1.0, 0.0, 1.0, 32.0, 1.0);

    const k_upd_cont = ggml.ggml_cont(ggml_ctx, k_rope);
    const v_upd_cont = ggml.ggml_cont(ggml_ctx, v_cur);
    const k_upd_flat = ggml.ggml_view_2d(ggml_ctx, k_upd_cont, @intCast(head_dim), @intCast(n_tokens), k_upd_cont.*.strides[2], 0);
    const v_upd_flat = ggml.ggml_view_2d(ggml_ctx, v_upd_cont, @intCast(head_dim), @intCast(n_tokens), v_upd_cont.*.strides[2], 0);
    const k_cache_upd_flat = ggml.ggml_set_rows(ggml_ctx, k_cache, k_upd_flat, idx);
    const v_cache_upd_flat = ggml.ggml_set_rows(ggml_ctx, v_cache, v_upd_flat, idx);

    const type_size = @sizeOf(f16);
    const nb1 = head_dim * type_size;
    const nb2 = head_dim * type_size;
    const nb3 = k_cache.*.strides[2];

    const k_cache_view = ggml.ggml_view_4d(ggml_ctx, k_cache_upd_flat, @intCast(head_dim), 1, n_ctx, 1, nb1, nb2, nb3, 0);
    const v_cache_view = ggml.ggml_view_4d(ggml_ctx, v_cache_upd_flat, @intCast(head_dim), 1, n_ctx, 1, nb1, nb2, nb3, 0);
    const k_seq = ggml.ggml_permute(ggml_ctx, k_cache_view, 0, 2, 1, 3);
    const v_seq = ggml.ggml_permute(ggml_ctx, v_cache_view, 0, 2, 1, 3);

    const kq = ggml.ggml_mul_mat(ggml_ctx, k_seq, q);
    kq.mul_mat_set_prec(.F32);

    const scaled = ggml.ggml_scale(ggml_ctx, kq, 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim))));
    const masked = ggml.ggml_diag_mask_inf(ggml_ctx, scaled, 0);
    const probs = ggml.ggml_soft_max(ggml_ctx, masked);
    const v_perm = ggml.ggml_permute(ggml_ctx, v_seq, 1, 0, 2, 3);
    const kqv = ggml.ggml_mul_mat(ggml_ctx, v_perm, probs);
    const out_perm = ggml.ggml_permute(ggml_ctx, kqv, 0, 2, 1, 3);
    const out = ggml.ggml_cont_2d(ggml_ctx, out_perm, @intCast(head_dim), @intCast(n_tokens));

    _ = try buf_ctx.allocateAndUpload(q_raw);
    _ = try buf_ctx.allocateAndUpload(k_raw);
    _ = try buf_ctx.allocateAndUpload(v_cur);
    _ = try buf_ctx.allocateAndUpload(q_scale);
    _ = try buf_ctx.allocateAndUpload(k_scale);
    _ = try buf_ctx.allocateAndUpload(idx);
    _ = try buf_ctx.allocateAndUpload(k_cache);
    _ = try buf_ctx.allocateAndUpload(v_cache);

    _ = try buf_ctx.allocateForTensor(q_rms);
    _ = try buf_ctx.allocateForTensor(q_scaled);
    _ = try buf_ctx.allocateForTensor(q_rope);
    _ = try buf_ctx.allocateForTensor(q);
    _ = try buf_ctx.allocateForTensor(k_rms);
    _ = try buf_ctx.allocateForTensor(k_scaled);
    _ = try buf_ctx.allocateForTensor(k_rope);
    _ = try buf_ctx.allocateForTensor(k_upd_cont);
    _ = try buf_ctx.allocateForTensor(v_upd_cont);
    _ = try buf_ctx.getOrAllocate(k_upd_flat);
    _ = try buf_ctx.getOrAllocate(v_upd_flat);
    _ = try buf_ctx.allocateForTensor(k_cache_upd_flat);
    _ = try buf_ctx.allocateForTensor(v_cache_upd_flat);
    _ = try buf_ctx.getOrAllocate(k_cache_view);
    _ = try buf_ctx.getOrAllocate(v_cache_view);
    _ = try buf_ctx.allocateForTensor(k_seq);
    _ = try buf_ctx.allocateForTensor(v_seq);
    _ = try buf_ctx.allocateForTensor(kq);
    _ = try buf_ctx.allocateForTensor(scaled);
    _ = try buf_ctx.allocateForTensor(masked);
    _ = try buf_ctx.allocateForTensor(probs);
    _ = try buf_ctx.allocateForTensor(v_perm);
    _ = try buf_ctx.allocateForTensor(kqv);
    _ = try buf_ctx.allocateForTensor(out_perm);
    _ = try buf_ctx.allocateForTensor(out);

    var cgraph = try ggml.ggml_cgraph.init(allocator, 128);
    defer cgraph.deinit(allocator);
    try cgraph.build_forward_expand(out);
    patchRuntimeOpParams(&cgraph, n_past, n_ctx);

    try backend_mod.backendGraphCompute(vk_backend, @ptrCast(&cgraph));

    const output = try readTensorF32(out, buf_ctx);
    errdefer allocator.free(output);
    const updated_k_cache = try readTensorF16AsF32(k_cache_upd_flat, buf_ctx);
    errdefer allocator.free(updated_k_cache);
    const updated_v_cache = try readTensorF16AsF32(v_cache_upd_flat, buf_ctx);
    errdefer allocator.free(updated_v_cache);

    return .{
        .output = output,
        .k_cache = updated_k_cache,
        .v_cache = updated_v_cache,
    };
}

fn runMultiHeadNormedGqaDecodeCase(
    allocator: std.mem.Allocator,
    buf_ctx: *buffer_context.BufferContext,
    vk_backend: *backend_mod.VkBackendContext,
    q_raw_values: []const f32,
    k_raw_values: []const f32,
    v_values: []const f32,
    q_scale_values: []const f32,
    k_scale_values: []const f32,
    positions: []const i32,
    initial_k_cache: []const f32,
    initial_v_cache: []const f32,
    n_head: usize,
    n_head_kv: usize,
    n_past: i32,
    n_ctx: i32,
    eps: f32,
    rope_mode: i32,
) !NormedDecodeResult {
    const n_tokens = positions.len;
    if (n_tokens == 0 or n_head == 0 or n_head_kv == 0 or (n_head % n_head_kv) != 0) {
        return error.TestUnexpectedResult;
    }

    const q_embed = q_raw_values.len / n_tokens;
    const kv_embed = k_raw_values.len / n_tokens;
    if (q_embed == 0 or kv_embed == 0 or q_raw_values.len != q_embed * n_tokens or k_raw_values.len != kv_embed * n_tokens or v_values.len != kv_embed * n_tokens) {
        return error.TestUnexpectedResult;
    }
    if ((q_embed % n_head) != 0 or (kv_embed % n_head_kv) != 0) {
        return error.TestUnexpectedResult;
    }

    const head_dim = q_embed / n_head;
    if (head_dim == 0 or (head_dim % 2) != 0 or kv_embed / n_head_kv != head_dim) {
        return error.TestUnexpectedResult;
    }
    if (q_scale_values.len != head_dim or k_scale_values.len != head_dim) {
        return error.TestUnexpectedResult;
    }
    if (initial_k_cache.len != kv_embed * @as(usize, @intCast(n_ctx)) or initial_v_cache.len != kv_embed * @as(usize, @intCast(n_ctx))) {
        return error.TestUnexpectedResult;
    }

    const ggml_ctx = ggml.ggml_init(allocator, .{ .mem_size = 48 * 1024 * 1024, .no_alloc = false, .pool_allocator = null }) catch return error.SkipZigTest;
    defer ggml.ggml_free(ggml_ctx);

    const q_raw = ggml.ggml_new_tensor_3d(ggml_ctx, .F32, @intCast(head_dim), @intCast(n_head), @intCast(n_tokens));
    const k_raw = ggml.ggml_new_tensor_3d(ggml_ctx, .F32, @intCast(head_dim), @intCast(n_head_kv), @intCast(n_tokens));
    const v_cur = ggml.ggml_new_tensor_3d(ggml_ctx, .F32, @intCast(head_dim), @intCast(n_head_kv), @intCast(n_tokens));
    const q_scale = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, @intCast(head_dim));
    const k_scale = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, @intCast(head_dim));
    const idx = ggml.ggml_new_tensor_1d(ggml_ctx, .I32, @intCast(n_tokens));
    const k_cache = ggml.ggml_new_tensor_3d(ggml_ctx, .F16, @intCast(kv_embed), n_ctx, 1);
    const v_cache = ggml.ggml_new_tensor_3d(ggml_ctx, .F16, @intCast(kv_embed), n_ctx, 1);

    const host_q_raw = try allocator.dupe(f32, q_raw_values);
    defer allocator.free(host_q_raw);
    const host_k_raw = try allocator.dupe(f32, k_raw_values);
    defer allocator.free(host_k_raw);
    const host_v = try allocator.dupe(f32, v_values);
    defer allocator.free(host_v);
    const host_q_scale = try allocator.dupe(f32, q_scale_values);
    defer allocator.free(host_q_scale);
    const host_k_scale = try allocator.dupe(f32, k_scale_values);
    defer allocator.free(host_k_scale);
    const host_idx = try allocator.dupe(i32, positions);
    defer allocator.free(host_idx);
    const host_k_cache = try allocator.alloc(f16, initial_k_cache.len);
    defer allocator.free(host_k_cache);
    const host_v_cache = try allocator.alloc(f16, initial_v_cache.len);
    defer allocator.free(host_v_cache);

    for (initial_k_cache, 0..) |value, i| {
        host_k_cache[i] = @as(f16, @floatCast(value));
    }
    for (initial_v_cache, 0..) |value, i| {
        host_v_cache[i] = @as(f16, @floatCast(value));
    }

    q_raw.data = @ptrCast(host_q_raw.ptr);
    k_raw.data = @ptrCast(host_k_raw.ptr);
    v_cur.data = @ptrCast(host_v.ptr);
    q_scale.data = @ptrCast(host_q_scale.ptr);
    k_scale.data = @ptrCast(host_k_scale.ptr);
    idx.data = @ptrCast(host_idx.ptr);
    k_cache.data = @ptrCast(host_k_cache.ptr);
    v_cache.data = @ptrCast(host_v_cache.ptr);

    const q_rms = try ggml_ctx.rms_norm(q_raw, eps);
    const q_scaled = ggml.ggml_mul(ggml_ctx, q_rms, q_scale);
    const q_rope = try ggml_ctx.rope_ext(q_scaled, idx, null, @intCast(head_dim), rope_mode, n_ctx, 10000.0, 1.0, 0.0, 1.0, 32.0, 1.0);
    const q = ggml.ggml_permute(ggml_ctx, q_rope, 0, 2, 1, 3);

    const k_rms = try ggml_ctx.rms_norm(k_raw, eps);
    const k_scaled = ggml.ggml_mul(ggml_ctx, k_rms, k_scale);
    const k_rope = try ggml_ctx.rope_ext(k_scaled, idx, null, @intCast(head_dim), rope_mode, n_ctx, 10000.0, 1.0, 0.0, 1.0, 32.0, 1.0);

    const k_upd_cont = ggml.ggml_cont(ggml_ctx, k_rope);
    const v_upd_cont = ggml.ggml_cont(ggml_ctx, v_cur);
    const k_upd_flat = ggml.ggml_view_2d(ggml_ctx, k_upd_cont, @intCast(kv_embed), @intCast(n_tokens), k_upd_cont.*.strides[2], 0);
    const v_upd_flat = ggml.ggml_view_2d(ggml_ctx, v_upd_cont, @intCast(kv_embed), @intCast(n_tokens), v_upd_cont.*.strides[2], 0);
    const k_cache_upd_flat = ggml.ggml_set_rows(ggml_ctx, k_cache, k_upd_flat, idx);
    const v_cache_upd_flat = ggml.ggml_set_rows(ggml_ctx, v_cache, v_upd_flat, idx);

    const type_size = @sizeOf(f16);
    const nb1 = head_dim * type_size;
    const nb2 = kv_embed * type_size;
    const nb3 = k_cache.*.strides[2];

    const k_cache_view = ggml.ggml_view_4d(ggml_ctx, k_cache_upd_flat, @intCast(head_dim), @intCast(n_head_kv), n_ctx, 1, nb1, nb2, nb3, 0);
    const v_cache_view = ggml.ggml_view_4d(ggml_ctx, v_cache_upd_flat, @intCast(head_dim), @intCast(n_head_kv), n_ctx, 1, nb1, nb2, nb3, 0);
    const k_seq = ggml.ggml_permute(ggml_ctx, k_cache_view, 0, 2, 1, 3);
    const v_seq = ggml.ggml_permute(ggml_ctx, v_cache_view, 0, 2, 1, 3);

    const kq = ggml.ggml_mul_mat(ggml_ctx, k_seq, q);
    kq.mul_mat_set_prec(.F32);

    const scaled = ggml.ggml_scale(ggml_ctx, kq, 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim))));
    const masked = ggml.ggml_diag_mask_inf(ggml_ctx, scaled, 0);
    const probs = ggml.ggml_soft_max(ggml_ctx, masked);
    const v_perm = ggml.ggml_permute(ggml_ctx, v_seq, 1, 0, 2, 3);
    const kqv = ggml.ggml_mul_mat(ggml_ctx, v_perm, probs);
    const out_perm = ggml.ggml_permute(ggml_ctx, kqv, 0, 2, 1, 3);
    const out = ggml.ggml_cont_2d(ggml_ctx, out_perm, @intCast(q_embed), @intCast(n_tokens));

    var cgraph = try ggml.ggml_cgraph.init(allocator, 256);
    defer cgraph.deinit(allocator);
    defer freeGraphBuffersForTest(allocator, &cgraph);
    try cgraph.build_forward_expand(out);

    try allocateGraphBuffersForTest(allocator, buf_ctx, &cgraph);
    patchRuntimeOpParams(&cgraph, n_past, n_ctx);

    try backend_mod.backendGraphCompute(vk_backend, @ptrCast(&cgraph));

    const output = try readTensorF32(out, buf_ctx);
    errdefer allocator.free(output);
    const updated_k_cache = try readTensorF16AsF32(k_cache_upd_flat, buf_ctx);
    errdefer allocator.free(updated_k_cache);
    const updated_v_cache = try readTensorF16AsF32(v_cache_upd_flat, buf_ctx);
    errdefer allocator.free(updated_v_cache);

    return .{
        .output = output,
        .k_cache = updated_k_cache,
        .v_cache = updated_v_cache,
    };
}

fn multiHeadNormedGqaDecodeReference(
    allocator: std.mem.Allocator,
    q_raw_values: []const f32,
    k_raw_values: []const f32,
    v_values: []const f32,
    q_scale_values: []const f32,
    k_scale_values: []const f32,
    positions: []const i32,
    initial_k_cache: []const f32,
    initial_v_cache: []const f32,
    n_head: usize,
    n_head_kv: usize,
    n_past: usize,
    n_ctx: usize,
    eps: f32,
    rope_mode: i32,
) !NormedDecodeResult {
    const n_tokens = positions.len;
    if (n_tokens == 0 or n_head == 0 or n_head_kv == 0 or (n_head % n_head_kv) != 0) {
        return error.TestUnexpectedResult;
    }

    const q_embed = q_raw_values.len / n_tokens;
    const kv_embed = k_raw_values.len / n_tokens;
    if (q_embed == 0 or kv_embed == 0 or q_raw_values.len != q_embed * n_tokens or k_raw_values.len != kv_embed * n_tokens or v_values.len != kv_embed * n_tokens) {
        return error.TestUnexpectedResult;
    }
    if ((q_embed % n_head) != 0 or (kv_embed % n_head_kv) != 0) {
        return error.TestUnexpectedResult;
    }

    const head_dim = q_embed / n_head;
    if (head_dim == 0 or (head_dim % 2) != 0 or kv_embed / n_head_kv != head_dim) {
        return error.TestUnexpectedResult;
    }
    if (q_scale_values.len != head_dim or k_scale_values.len != head_dim) {
        return error.TestUnexpectedResult;
    }
    if (initial_k_cache.len != kv_embed * n_ctx or initial_v_cache.len != kv_embed * n_ctx) {
        return error.TestUnexpectedResult;
    }

    const gqa_ratio = n_head / n_head_kv;

    const expected_k_cache = try allocator.dupe(f32, initial_k_cache);
    errdefer allocator.free(expected_k_cache);
    const expected_v_cache = try allocator.dupe(f32, initial_v_cache);
    errdefer allocator.free(expected_v_cache);

    roundTripSliceThroughF16(expected_k_cache);
    roundTripSliceThroughF16(expected_v_cache);

    for (0..n_head_kv) |head_idx| {
        const k_head_raw = try allocator.alloc(f32, head_dim * n_tokens);
        defer allocator.free(k_head_raw);
        const v_head_raw = try allocator.alloc(f32, head_dim * n_tokens);
        defer allocator.free(v_head_raw);

        for (0..n_tokens) |token_idx| {
            for (0..head_dim) |d| {
                const src_idx = d + head_dim * head_idx + kv_embed * token_idx;
                const dst_idx = d + head_dim * token_idx;
                k_head_raw[dst_idx] = k_raw_values[src_idx];
                v_head_raw[dst_idx] = v_values[src_idx];
            }
        }

        const k_head = try normMulRopeReferenceSingleHead(
            allocator,
            k_head_raw,
            k_scale_values,
            positions,
            head_dim,
            eps,
            rope_mode,
        );
        defer allocator.free(k_head);

        const v_head = try allocator.dupe(f32, v_head_raw);
        defer allocator.free(v_head);

        roundTripSliceThroughF16(k_head);
        roundTripSliceThroughF16(v_head);

        try writeCacheRowsForHead(expected_k_cache, head_dim, n_head_kv, head_idx, k_head, positions);
        try writeCacheRowsForHead(expected_v_cache, head_dim, n_head_kv, head_idx, v_head, positions);
    }

    const expected_output = try allocator.alloc(f32, q_embed * n_tokens);
    errdefer allocator.free(expected_output);

    for (0..n_head) |head_idx| {
        const kv_head_idx = head_idx / gqa_ratio;
        const q_head_raw = try allocator.alloc(f32, head_dim * n_tokens);
        defer allocator.free(q_head_raw);

        for (0..n_tokens) |token_idx| {
            for (0..head_dim) |d| {
                const src_idx = d + head_dim * head_idx + q_embed * token_idx;
                const dst_idx = d + head_dim * token_idx;
                q_head_raw[dst_idx] = q_raw_values[src_idx];
            }
        }

        const q_head = try normMulRopeReferenceSingleHead(
            allocator,
            q_head_raw,
            q_scale_values,
            positions,
            head_dim,
            eps,
            rope_mode,
        );
        defer allocator.free(q_head);

        const k_cache_head = try extractCacheRowsForHead(allocator, expected_k_cache, head_dim, n_head_kv, kv_head_idx);
        defer allocator.free(k_cache_head);
        const v_cache_head = try extractCacheRowsForHead(allocator, expected_v_cache, head_dim, n_head_kv, kv_head_idx);
        defer allocator.free(v_cache_head);

        const head_out = try attentionReferenceSingleHead(
            allocator,
            q_head,
            k_cache_head,
            v_cache_head,
            head_dim,
            n_tokens,
            n_ctx,
            n_past,
        );
        defer allocator.free(head_out);

        for (0..n_tokens) |token_idx| {
            const src_off = head_dim * token_idx;
            const dst_off = head_dim * head_idx + q_embed * token_idx;
            @memcpy(expected_output[dst_off .. dst_off + head_dim], head_out[src_off .. src_off + head_dim]);
        }
    }

    return .{
        .output = expected_output,
        .k_cache = expected_k_cache,
        .v_cache = expected_v_cache,
    };
}

fn runSingleHeadCausalAttentionCase(
    allocator: std.mem.Allocator,
    buf_ctx: *buffer_context.BufferContext,
    vk_backend: *backend_mod.VkBackendContext,
    q_values: []const f32,
    k_values: []const f32,
    v_values: []const f32,
    positions: []const i32,
    initial_k_cache: []const f32,
    initial_v_cache: []const f32,
    n_past: i32,
    n_ctx: i32,
) ![]f32 {
    const n_tokens = positions.len;
    if (n_tokens == 0) return error.TestUnexpectedResult;

    const head_dim = q_values.len / n_tokens;
    if (head_dim == 0 or q_values.len != head_dim * n_tokens or k_values.len != head_dim * n_tokens or v_values.len != head_dim * n_tokens) {
        return error.TestUnexpectedResult;
    }
    if (initial_k_cache.len != head_dim * @as(usize, @intCast(n_ctx)) or initial_v_cache.len != head_dim * @as(usize, @intCast(n_ctx))) {
        return error.TestUnexpectedResult;
    }

    const ggml_ctx = ggml.ggml_init(allocator, .{ .mem_size = 32 * 1024 * 1024, .no_alloc = false, .pool_allocator = null }) catch return error.SkipZigTest;
    defer ggml.ggml_free(ggml_ctx);

    const q_cur = ggml.ggml_new_tensor_3d(ggml_ctx, .F32, @intCast(head_dim), 1, @intCast(n_tokens));
    const k_cur = ggml.ggml_new_tensor_3d(ggml_ctx, .F32, @intCast(head_dim), 1, @intCast(n_tokens));
    const v_cur = ggml.ggml_new_tensor_3d(ggml_ctx, .F32, @intCast(head_dim), 1, @intCast(n_tokens));
    const idx = ggml.ggml_new_tensor_1d(ggml_ctx, .I32, @intCast(n_tokens));
    const k_cache = ggml.ggml_new_tensor_3d(ggml_ctx, .F16, @intCast(head_dim), n_ctx, 1);
    const v_cache = ggml.ggml_new_tensor_3d(ggml_ctx, .F16, @intCast(head_dim), n_ctx, 1);

    const host_q = try allocator.dupe(f32, q_values);
    defer allocator.free(host_q);
    const host_k = try allocator.dupe(f32, k_values);
    defer allocator.free(host_k);
    const host_v = try allocator.dupe(f32, v_values);
    defer allocator.free(host_v);
    const host_idx = try allocator.dupe(i32, positions);
    defer allocator.free(host_idx);
    const host_k_cache = try allocator.alloc(f16, initial_k_cache.len);
    defer allocator.free(host_k_cache);
    const host_v_cache = try allocator.alloc(f16, initial_v_cache.len);
    defer allocator.free(host_v_cache);

    for (initial_k_cache, 0..) |value, i| {
        host_k_cache[i] = @as(f16, @floatCast(value));
    }
    for (initial_v_cache, 0..) |value, i| {
        host_v_cache[i] = @as(f16, @floatCast(value));
    }

    q_cur.data = @ptrCast(host_q.ptr);
    k_cur.data = @ptrCast(host_k.ptr);
    v_cur.data = @ptrCast(host_v.ptr);
    idx.data = @ptrCast(host_idx.ptr);
    k_cache.data = @ptrCast(host_k_cache.ptr);
    v_cache.data = @ptrCast(host_v_cache.ptr);

    const q = ggml.ggml_permute(ggml_ctx, q_cur, 0, 2, 1, 3);
    const k_upd_cont = ggml.ggml_cont(ggml_ctx, k_cur);
    const v_upd_cont = ggml.ggml_cont(ggml_ctx, v_cur);
    const k_upd_flat = ggml.ggml_view_2d(ggml_ctx, k_upd_cont, @intCast(head_dim), @intCast(n_tokens), k_upd_cont.*.strides[2], 0);
    const v_upd_flat = ggml.ggml_view_2d(ggml_ctx, v_upd_cont, @intCast(head_dim), @intCast(n_tokens), v_upd_cont.*.strides[2], 0);
    const k_cache_upd_flat = ggml.ggml_set_rows(ggml_ctx, k_cache, k_upd_flat, idx);
    const v_cache_upd_flat = ggml.ggml_set_rows(ggml_ctx, v_cache, v_upd_flat, idx);

    const type_size = @sizeOf(f16);
    const nb1 = head_dim * type_size;
    const nb2 = head_dim * type_size;
    const nb3 = k_cache.*.strides[2];

    const k_cache_view = ggml.ggml_view_4d(ggml_ctx, k_cache_upd_flat, @intCast(head_dim), 1, n_ctx, 1, nb1, nb2, nb3, 0);
    const v_cache_view = ggml.ggml_view_4d(ggml_ctx, v_cache_upd_flat, @intCast(head_dim), 1, n_ctx, 1, nb1, nb2, nb3, 0);
    const k_seq = ggml.ggml_permute(ggml_ctx, k_cache_view, 0, 2, 1, 3);
    const v_seq = ggml.ggml_permute(ggml_ctx, v_cache_view, 0, 2, 1, 3);

    const kq = ggml.ggml_mul_mat(ggml_ctx, k_seq, q);
    kq.mul_mat_set_prec(.F32);

    const scaled = ggml.ggml_scale(ggml_ctx, kq, 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim))));
    const masked = ggml.ggml_diag_mask_inf(ggml_ctx, scaled, 0);
    const probs = ggml.ggml_soft_max(ggml_ctx, masked);
    const v_perm = ggml.ggml_permute(ggml_ctx, v_seq, 1, 0, 2, 3);
    const kqv = ggml.ggml_mul_mat(ggml_ctx, v_perm, probs);
    const out_perm = ggml.ggml_permute(ggml_ctx, kqv, 0, 2, 1, 3);
    const out = ggml.ggml_cont_2d(ggml_ctx, out_perm, @intCast(head_dim), @intCast(n_tokens));

    _ = try buf_ctx.allocateAndUpload(q_cur);
    _ = try buf_ctx.allocateAndUpload(k_cur);
    _ = try buf_ctx.allocateAndUpload(v_cur);
    _ = try buf_ctx.allocateAndUpload(idx);
    _ = try buf_ctx.allocateAndUpload(k_cache);
    _ = try buf_ctx.allocateAndUpload(v_cache);

    _ = try buf_ctx.allocateForTensor(q);
    _ = try buf_ctx.allocateForTensor(k_upd_cont);
    _ = try buf_ctx.allocateForTensor(v_upd_cont);
    _ = try buf_ctx.getOrAllocate(k_upd_flat);
    _ = try buf_ctx.getOrAllocate(v_upd_flat);
    _ = try buf_ctx.allocateForTensor(k_cache_upd_flat);
    _ = try buf_ctx.allocateForTensor(v_cache_upd_flat);
    _ = try buf_ctx.getOrAllocate(k_cache_view);
    _ = try buf_ctx.getOrAllocate(v_cache_view);
    _ = try buf_ctx.allocateForTensor(k_seq);
    _ = try buf_ctx.allocateForTensor(v_seq);
    _ = try buf_ctx.allocateForTensor(kq);
    _ = try buf_ctx.allocateForTensor(scaled);
    _ = try buf_ctx.allocateForTensor(masked);
    _ = try buf_ctx.allocateForTensor(probs);
    _ = try buf_ctx.allocateForTensor(v_perm);
    _ = try buf_ctx.allocateForTensor(kqv);
    _ = try buf_ctx.allocateForTensor(out_perm);
    _ = try buf_ctx.allocateForTensor(out);

    var cgraph = try ggml.ggml_cgraph.init(allocator, 96);
    defer cgraph.deinit(allocator);
    try cgraph.build_forward_expand(out);
    patchRuntimeOpParams(&cgraph, n_past, n_ctx);

    try backend_mod.backendGraphCompute(vk_backend, @ptrCast(&cgraph));

    return try readTensorF32(out, buf_ctx);
}

fn runVendoredRopeCase(
    allocator: std.mem.Allocator,
    buf_ctx: *buffer_context.BufferContext,
    vk_backend: *backend_mod.VkBackendContext,
    mode: i32,
    position: i32,
) ![]f32 {
    const ggml_ctx = ggml.ggml_init(allocator, .{ .mem_size = 16 * 1024 * 1024, .no_alloc = false, .pool_allocator = null }) catch return error.SkipZigTest;
    defer ggml.ggml_free(ggml_ctx);

    const input = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, 4);
    const pos = ggml.ggml_new_tensor_1d(ggml_ctx, .I32, 1);

    const host_input = try allocator.alloc(f32, 4);
    defer allocator.free(host_input);
    const host_pos = try allocator.alloc(i32, 1);
    defer allocator.free(host_pos);

    host_input[0] = 1.0;
    host_input[1] = 0.0;
    host_input[2] = 0.0;
    host_input[3] = 1.0;
    host_pos[0] = position;

    input.data = @ptrCast(host_input.ptr);
    pos.data = @ptrCast(host_pos.ptr);

    const output = try ggml_ctx.rope_ext(input, pos, null, 4, mode, 16, 10000.0, 1.0, 0.0, 1.0, 32.0, 1.0);

    _ = try buf_ctx.allocateAndUpload(input);
    _ = try buf_ctx.allocateAndUpload(pos);
    _ = try buf_ctx.allocateForTensor(output);

    var cgraph = try ggml.ggml_cgraph.init(allocator, 16);
    defer cgraph.deinit(allocator);
    try cgraph.build_forward_expand(output);
    patchRuntimeOpParams(&cgraph, 0, 16);

    try backend_mod.backendGraphCompute(vk_backend, @ptrCast(&cgraph));

    return try readTensorF32(output, buf_ctx);
}

fn ropeExpectedForMode(mode: i32, position: i32) ![4]f32 {
    const theta0 = @as(f32, @floatFromInt(position));
    const theta1 = theta0 * 0.01;
    const cos0 = @cos(theta0);
    const sin0 = @sin(theta0);
    const cos1 = @cos(theta1);
    const sin1 = @sin(theta1);

    return switch (mode) {
        0 => .{ cos0, sin0, -sin1, cos1 },
        2 => .{ cos0, -sin1, sin0, cos1 },
        else => error.TestUnexpectedResult,
    };
}

test "e2e: backendGraphCompute executes fill + set_rows masking" {
    if (e2eVerbose()) {
        std.debug.print("\n=== E2E: backendGraphCompute FILL + SET_ROWS (Masking) ===\n", .{});
    }

    const allocator = std.testing.allocator;

    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    _ = backend_mod.getRegistry(allocator) catch return error.SkipZigTest;
    defer backend_mod.deinitRegistry();

    // This E2E covers ops that are not guaranteed to have pipelines wired up
    // yet. If the backend reports missing support, skip instead of failing the
    // whole lane.
    if (!backend_mod.deviceSupportsOp(0, .fill) or !backend_mod.deviceSupportsOp(0, .set_rows)) {
        return error.SkipZigTest;
    }

    if (buffer_context.getGlobalContext() == null) {
        const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
        buffer_context.initGlobalContext(allocator, dev) catch return error.SkipZigTest;
    }
    const buf_ctx = buffer_context.getGlobalContext() orelse return error.SkipZigTest;

    const ggml_ctx = ggml.ggml_init(allocator, .{ .mem_size = 16 * 1024 * 1024, .no_alloc = false, .pool_allocator = null }) catch return error.SkipZigTest;
    defer ggml.ggml_free(ggml_ctx);

    // a: [cols=4, rows=5]
    const a = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, 4, 5);
    const filled = ggml.ggml_fill(ggml_ctx, a, -1.0);

    // b: replacement rows [cols=4, rows=2]
    const b = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, 4, 2);
    const host_b = try allocator.alloc(f32, 4 * 2);
    defer allocator.free(host_b);
    // Row 0
    host_b[0] = 10;
    host_b[1] = 11;
    host_b[2] = 12;
    host_b[3] = 13;
    // Row 1
    host_b[4] = 20;
    host_b[5] = 21;
    host_b[6] = 22;
    host_b[7] = 23;
    b.data = @ptrCast(host_b.ptr);

    // c: row indices (I32) [nrows=2]
    const c = ggml.ggml_new_tensor_1d(ggml_ctx, .I32, 2);
    const host_c = try allocator.alloc(i32, 2);
    defer allocator.free(host_c);
    host_c[0] = 1;
    host_c[1] = 3;
    c.data = @ptrCast(host_c.ptr);

    const out = ggml.ggml_set_rows(ggml_ctx, filled, b, c);

    // Allocate/upload buffers for graph tensors.
    _ = try buf_ctx.allocateForTensor(a);
    _ = try buf_ctx.allocateForTensor(filled);
    _ = try buf_ctx.allocateAndUpload(b);
    _ = try buf_ctx.allocateAndUpload(c);
    _ = try buf_ctx.allocateForTensor(out);

    var cgraph = try ggml.ggml_cgraph.init(allocator, 32);
    defer cgraph.deinit(allocator);
    try cgraph.build_forward_expand(out);

    const vk_backend = backend_mod.backendVkInit(allocator, 0) catch return error.SkipZigTest;
    defer backend_mod.backendVkFree(allocator, vk_backend);
    try backend_mod.backendGraphCompute(vk_backend, @ptrCast(&cgraph));

    const result = try readTensorF32(out, buf_ctx);
    defer allocator.free(result);

    // Expected: start filled with -1, then set rows 1 and 3.
    // Layout: contiguous with dims[0]=cols.
    for (0..5) |row| {
        for (0..4) |col| {
            const idx: usize = row * 4 + col;
            const expected: f32 = switch (row) {
                1 => host_b[col],
                3 => host_b[4 + col],
                else => -1.0,
            };
            try std.testing.expectApproxEqAbs(expected, result[idx], 0.001);
        }
    }
}

test "e2e: backendGraphCompute SET_ROWS f16+i32 updates rows" {
    if (e2eVerbose()) {
        std.debug.print("\n=== E2E: backendGraphCompute SET_ROWS (F16 dst, I32 indices) ===\n", .{});
    }

    const allocator = std.testing.allocator;

    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    _ = backend_mod.getRegistry(allocator) catch return error.SkipZigTest;
    defer backend_mod.deinitRegistry();

    if (!backend_mod.deviceSupportsOp(0, .set_rows)) {
        return error.SkipZigTest;
    }

    if (buffer_context.getGlobalContext() == null) {
        const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
        buffer_context.initGlobalContext(allocator, dev) catch return error.SkipZigTest;
    }
    const buf_ctx = buffer_context.getGlobalContext() orelse return error.SkipZigTest;

    const ggml_ctx = ggml.ggml_init(allocator, .{ .mem_size = 16 * 1024 * 1024, .no_alloc = false, .pool_allocator = null }) catch return error.SkipZigTest;
    defer ggml.ggml_free(ggml_ctx);

    // Base tensor a: [cols=4, rows=5] (F16)
    const a = ggml.ggml_new_tensor_2d(ggml_ctx, .F16, 4, 5);
    const host_a = try allocator.alloc(f16, 4 * 5);
    defer allocator.free(host_a);
    for (host_a) |*v| v.* = @as(f16, -1.0);
    a.data = @ptrCast(host_a.ptr);

    // Rows tensor b: replacement rows [cols=4, rows=2] (F32)
    // ggml_set_rows asserts b is F32; dst type drives the Vulkan pipeline name.
    const b = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, 4, 2);
    const host_b = try allocator.alloc(f32, 4 * 2);
    defer allocator.free(host_b);
    host_b[0] = 10.0;
    host_b[1] = 11.0;
    host_b[2] = 12.0;
    host_b[3] = 13.0;
    host_b[4] = 20.0;
    host_b[5] = 21.0;
    host_b[6] = 22.0;
    host_b[7] = 23.0;
    b.data = @ptrCast(host_b.ptr);

    // Indices tensor c: row indices (I32) [nrows=2]
    const c = ggml.ggml_new_tensor_1d(ggml_ctx, .I32, 2);
    const host_c = try allocator.alloc(i32, 2);
    defer allocator.free(host_c);
    host_c[0] = 1;
    host_c[1] = 3;
    c.data = @ptrCast(host_c.ptr);

    const out = ggml.ggml_set_rows(ggml_ctx, a, b, c);

    _ = try buf_ctx.allocateAndUpload(a);
    _ = try buf_ctx.allocateAndUpload(b);
    _ = try buf_ctx.allocateAndUpload(c);
    _ = try buf_ctx.allocateForTensor(out);

    var cgraph = try ggml.ggml_cgraph.init(allocator, 32);
    defer cgraph.deinit(allocator);
    try cgraph.build_forward_expand(out);

    const vk_backend = backend_mod.backendVkInit(allocator, 0) catch return error.SkipZigTest;
    defer backend_mod.backendVkFree(allocator, vk_backend);
    try backend_mod.backendGraphCompute(vk_backend, @ptrCast(&cgraph));

    const result = try readTensorF16AsF32(out, buf_ctx);
    defer allocator.free(result);

    // Expected: start with -1, then set rows 1 and 3.
    for (0..5) |row| {
        for (0..4) |col| {
            const idx: usize = row * 4 + col;
            const expected: f32 = switch (row) {
                1 => host_b[col],
                3 => host_b[4 + col],
                else => -1.0,
            };
            try std.testing.expectApproxEqAbs(expected, result[idx], 0.001);
        }
    }
}

test "e2e: backendGraphCompute vendored diag_mask_inf + soft_max matches causal reference" {
    if (e2eVerbose()) {
        std.debug.print("\n=== E2E: backendGraphCompute vendored DIAG_MASK_INF + SOFT_MAX ===\n", .{});
    }

    const allocator = std.testing.allocator;

    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    _ = backend_mod.getRegistry(allocator) catch return error.SkipZigTest;
    defer backend_mod.deinitRegistry();

    if (!backend_mod.deviceSupportsOp(0, .diag_mask_inf) or !backend_mod.deviceSupportsOp(0, .soft_max)) {
        return error.SkipZigTest;
    }

    if (buffer_context.getGlobalContext() == null) {
        const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
        buffer_context.initGlobalContext(allocator, dev) catch return error.SkipZigTest;
    }
    const buf_ctx = buffer_context.getGlobalContext() orelse return error.SkipZigTest;

    const ggml_ctx = ggml.ggml_init(allocator, .{ .mem_size = 16 * 1024 * 1024, .no_alloc = false, .pool_allocator = null }) catch return error.SkipZigTest;
    defer ggml.ggml_free(ggml_ctx);

    const input = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, 4, 4);
    const host_input = try allocator.alloc(f32, 16);
    defer allocator.free(host_input);

    for (host_input) |*value| {
        value.* = 1.0;
    }
    input.data = @ptrCast(host_input.ptr);

    const masked = ggml.ggml_diag_mask_inf(ggml_ctx, input, 0);
    const output = ggml.ggml_soft_max(ggml_ctx, masked);

    _ = try buf_ctx.allocateAndUpload(input);
    _ = try buf_ctx.allocateForTensor(masked);
    _ = try buf_ctx.allocateForTensor(output);

    var cgraph = try ggml.ggml_cgraph.init(allocator, 32);
    defer cgraph.deinit(allocator);
    try cgraph.build_forward_expand(output);

    const vk_backend = backend_mod.backendVkInit(allocator, 0) catch return error.SkipZigTest;
    defer backend_mod.backendVkFree(allocator, vk_backend);

    const dev = vk_backend.device orelse return error.TestUnexpectedResult;
    _ = dev.getShader("diag_mask_inf_f32") orelse return error.TestUnexpectedResult;
    _ = dev.getShader("soft_max_f32") orelse return error.TestUnexpectedResult;

    const diag_pipeline = dev.pipeline_registry.pipelines.pipeline_diag_mask_inf_f32 orelse return error.TestUnexpectedResult;
    const softmax_pipeline = dev.pipeline_registry.pipelines.pipeline_soft_max_f32 orelse return error.TestUnexpectedResult;
    try std.testing.expect(diag_pipeline.initialized);
    try std.testing.expect(softmax_pipeline.initialized);
    try std.testing.expect(diag_pipeline.compiled.load(.acquire));
    try std.testing.expect(softmax_pipeline.compiled.load(.acquire));

    try backend_mod.backendGraphCompute(vk_backend, @ptrCast(&cgraph));

    const result = try readTensorF32(output, buf_ctx);
    defer allocator.free(result);

    const expected = [4][4]f32{
        .{ 1.0, 0.0, 0.0, 0.0 },
        .{ 0.5, 0.5, 0.0, 0.0 },
        .{ 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0 },
        .{ 0.25, 0.25, 0.25, 0.25 },
    };

    for (0..4) |row| {
        var row_sum: f32 = 0.0;
        for (0..4) |col| {
            const idx = row * 4 + col;
            row_sum += result[idx];
            try std.testing.expectApproxEqAbs(expected[row][col], result[idx], 0.005);
        }
        try std.testing.expectApproxEqAbs(@as(f32, 1.0), row_sum, 0.001);
    }
}

test "e2e: backendGraphCompute vendored rope_norm + rope_neox match reference" {
    if (e2eVerbose()) {
        std.debug.print("\n=== E2E: backendGraphCompute vendored ROPE variants ===\n", .{});
    }

    const allocator = std.testing.allocator;

    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    _ = backend_mod.getRegistry(allocator) catch return error.SkipZigTest;
    defer backend_mod.deinitRegistry();

    if (!backend_mod.deviceSupportsOp(0, .rope)) {
        return error.SkipZigTest;
    }

    if (buffer_context.getGlobalContext() == null) {
        const dev_for_ctx = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
        buffer_context.initGlobalContext(allocator, dev_for_ctx) catch return error.SkipZigTest;
    }
    const buf_ctx = buffer_context.getGlobalContext() orelse return error.SkipZigTest;

    const vk_backend = backend_mod.backendVkInit(allocator, 0) catch return error.SkipZigTest;
    defer backend_mod.backendVkFree(allocator, vk_backend);

    const dev = vk_backend.device orelse return error.TestUnexpectedResult;
    _ = dev.getShader("rope_norm_f32") orelse return error.TestUnexpectedResult;
    _ = dev.getShader("rope_neox_f32") orelse return error.TestUnexpectedResult;

    const rope_norm_pipeline = dev.pipeline_registry.pipelines.pipeline_rope_norm_f32 orelse return error.TestUnexpectedResult;
    const rope_neox_pipeline = dev.pipeline_registry.pipelines.pipeline_rope_neox_f32 orelse return error.TestUnexpectedResult;
    try std.testing.expect(rope_norm_pipeline.initialized);
    try std.testing.expect(rope_neox_pipeline.initialized);
    try std.testing.expect(rope_norm_pipeline.compiled.load(.acquire));
    try std.testing.expect(rope_neox_pipeline.compiled.load(.acquire));
    try std.testing.expect(dev.pipeline_registry.getPipelineForRope(0, .f32) == rope_norm_pipeline);
    try std.testing.expect(dev.pipeline_registry.getPipelineForRope(2, .f32) == rope_neox_pipeline);

    const position: i32 = 3;

    const normal_result = try runVendoredRopeCase(allocator, buf_ctx, vk_backend, 0, position);
    defer allocator.free(normal_result);

    const normal_expected = try ropeExpectedForMode(0, position);
    for (normal_result, normal_expected) |actual, expected| {
        try std.testing.expectApproxEqAbs(expected, actual, 0.005);
    }

    const neox_result = try runVendoredRopeCase(allocator, buf_ctx, vk_backend, 2, position);
    defer allocator.free(neox_result);

    const neox_expected = try ropeExpectedForMode(2, position);
    for (neox_result, neox_expected) |actual, expected| {
        try std.testing.expectApproxEqAbs(expected, actual, 0.005);
    }
}

test "e2e: backendGraphCompute causal attention prefill matches reference" {
    if (e2eVerbose()) {
        std.debug.print("\n=== E2E: backendGraphCompute causal attention prefill ===\n", .{});
    }

    const allocator = std.testing.allocator;

    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    _ = backend_mod.getRegistry(allocator) catch return error.SkipZigTest;
    defer backend_mod.deinitRegistry();

    if (!backend_mod.deviceSupportsOp(0, .mul_mat) or !backend_mod.deviceSupportsOp(0, .set_rows) or !backend_mod.deviceSupportsOp(0, .diag_mask_inf) or !backend_mod.deviceSupportsOp(0, .soft_max) or !backend_mod.deviceSupportsOp(0, .scale)) {
        return error.SkipZigTest;
    }

    if (buffer_context.getGlobalContext() == null) {
        const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
        buffer_context.initGlobalContext(allocator, dev) catch return error.SkipZigTest;
    }
    const buf_ctx = buffer_context.getGlobalContext() orelse return error.SkipZigTest;

    const vk_backend = backend_mod.backendVkInit(allocator, 0) catch return error.SkipZigTest;
    defer backend_mod.backendVkFree(allocator, vk_backend);

    const head_dim: usize = 4;
    const prefill_n_tokens: usize = 9;
    const prefill_n_ctx: i32 = 9;

    const q_patterns = [_][4]f32{
        .{ 1.0, 0.0, 0.5, -0.5 },
        .{ 0.25, 1.0, -0.25, 0.75 },
        .{ -0.5, 0.5, 0.75, 0.0 },
        .{ 0.75, -0.25, 0.25, 0.5 },
    };
    const k_patterns = [_][4]f32{
        .{ 0.25, -0.25, 0.75, 0.0 },
        .{ 1.0, 0.5, -0.5, 0.25 },
        .{ -0.5, 0.75, 0.5, -0.25 },
        .{ 0.5, 0.0, -0.5, 1.0 },
    };
    const v_patterns = [_][4]f32{
        .{ 0.5, 0.0, -0.25, 1.0 },
        .{ -0.25, 0.75, 0.5, -0.5 },
        .{ 0.75, -0.5, 0.25, 0.25 },
        .{ -0.25, 0.5, 0.75, 0.0 },
    };

    var prefill_positions: [prefill_n_tokens]i32 = undefined;
    var prefill_q: [head_dim * prefill_n_tokens]f32 = undefined;
    var prefill_k: [head_dim * prefill_n_tokens]f32 = undefined;
    var prefill_v: [head_dim * prefill_n_tokens]f32 = undefined;

    for (0..prefill_n_tokens) |token_idx| {
        prefill_positions[token_idx] = @intCast(token_idx);
        const q_pattern = q_patterns[token_idx % q_patterns.len];
        const k_pattern = k_patterns[token_idx % k_patterns.len];
        const v_pattern = v_patterns[token_idx % v_patterns.len];
        for (0..head_dim) |d| {
            prefill_q[d + head_dim * token_idx] = q_pattern[d];
            prefill_k[d + head_dim * token_idx] = k_pattern[d];
            prefill_v[d + head_dim * token_idx] = v_pattern[d];
        }
    }

    var empty_k_cache = @as([(head_dim * @as(usize, @intCast(prefill_n_ctx)))]f32, @splat(0.0));
    var empty_v_cache = @as([(head_dim * @as(usize, @intCast(prefill_n_ctx)))]f32, @splat(0.0));

    const prefill_result = try runSingleHeadCausalAttentionCase(
        allocator,
        buf_ctx,
        vk_backend,
        prefill_q[0..],
        prefill_k[0..],
        prefill_v[0..],
        prefill_positions[0..],
        empty_k_cache[0..],
        empty_v_cache[0..],
        0,
        prefill_n_ctx,
    );
    defer allocator.free(prefill_result);

    var prefill_k_cache_ref = @as([(head_dim * @as(usize, @intCast(prefill_n_ctx)))]f32, @splat(0.0));
    var prefill_v_cache_ref = @as([(head_dim * @as(usize, @intCast(prefill_n_ctx)))]f32, @splat(0.0));
    try writeCacheRowsSingleHead(prefill_k_cache_ref[0..], head_dim, prefill_k[0..], prefill_positions[0..]);
    try writeCacheRowsSingleHead(prefill_v_cache_ref[0..], head_dim, prefill_v[0..], prefill_positions[0..]);

    const prefill_expected = try attentionReferenceSingleHead(
        allocator,
        prefill_q[0..],
        prefill_k_cache_ref[0..],
        prefill_v_cache_ref[0..],
        head_dim,
        prefill_positions.len,
        @intCast(prefill_n_ctx),
        0,
    );
    defer allocator.free(prefill_expected);

    if (e2eVerbose()) {
        std.debug.print("prefill expected={any}\n", .{prefill_expected});
        std.debug.print("prefill actual={any}\n", .{prefill_result});
    }

    for (prefill_result, prefill_expected) |actual, expected| {
        try std.testing.expectApproxEqAbs(expected, actual, 0.01);
    }
}

test "e2e: backendGraphCompute causal attention decode matches reference" {
    if (e2eVerbose()) {
        std.debug.print("\n=== E2E: backendGraphCompute causal attention decode ===\n", .{});
    }

    const allocator = std.testing.allocator;

    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    _ = backend_mod.getRegistry(allocator) catch return error.SkipZigTest;
    defer backend_mod.deinitRegistry();

    if (!backend_mod.deviceSupportsOp(0, .mul_mat) or !backend_mod.deviceSupportsOp(0, .set_rows) or !backend_mod.deviceSupportsOp(0, .diag_mask_inf) or !backend_mod.deviceSupportsOp(0, .soft_max) or !backend_mod.deviceSupportsOp(0, .scale)) {
        return error.SkipZigTest;
    }

    if (buffer_context.getGlobalContext() == null) {
        const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
        buffer_context.initGlobalContext(allocator, dev) catch return error.SkipZigTest;
    }
    const buf_ctx = buffer_context.getGlobalContext() orelse return error.SkipZigTest;

    const vk_backend = backend_mod.backendVkInit(allocator, 0) catch return error.SkipZigTest;
    defer backend_mod.backendVkFree(allocator, vk_backend);

    const head_dim: usize = 8;
    const decode_n_tokens: usize = 1;
    const decode_n_past: usize = 5;
    const decode_n_ctx: i32 = 8;

    var decode_q: [head_dim * decode_n_tokens]f32 = undefined;
    var decode_k: [head_dim * decode_n_tokens]f32 = undefined;
    var decode_v: [head_dim * decode_n_tokens]f32 = undefined;

    for (0..head_dim) |d| {
        decode_q[d] = (@as(f32, @floatFromInt((d * 5 + 1) % 11)) * 0.11) - 0.45;
        decode_k[d] = (@as(f32, @floatFromInt((d * 3 + 2) % 13)) * 0.09) - 0.35;
        decode_v[d] = (@as(f32, @floatFromInt((d * 7 + 4) % 17)) * 0.07) - 0.5;
    }

    const decode_positions = [_]i32{@intCast(decode_n_past)};

    var initial_k_cache = @as([(head_dim * @as(usize, @intCast(decode_n_ctx)))]f32, @splat(0.0));
    var initial_v_cache = @as([(head_dim * @as(usize, @intCast(decode_n_ctx)))]f32, @splat(0.0));

    for (0..decode_n_past) |token_idx| {
        for (0..head_dim) |d| {
            initial_k_cache[d + head_dim * token_idx] = (@as(f32, @floatFromInt((token_idx * 3 + d * 2 + 1) % 19)) * 0.06) - 0.45;
            initial_v_cache[d + head_dim * token_idx] = (@as(f32, @floatFromInt((token_idx * 5 + d * 3 + 2) % 23)) * 0.05) - 0.4;
        }
    }

    const decode_result = try runSingleHeadCausalAttentionCase(
        allocator,
        buf_ctx,
        vk_backend,
        decode_q[0..],
        decode_k[0..],
        decode_v[0..],
        decode_positions[0..],
        initial_k_cache[0..],
        initial_v_cache[0..],
        @intCast(decode_n_past),
        decode_n_ctx,
    );
    defer allocator.free(decode_result);

    var expected_k_cache = initial_k_cache;
    var expected_v_cache = initial_v_cache;
    try writeCacheRowsSingleHead(expected_k_cache[0..], head_dim, decode_k[0..], decode_positions[0..]);
    try writeCacheRowsSingleHead(expected_v_cache[0..], head_dim, decode_v[0..], decode_positions[0..]);
    roundTripSliceThroughF16(expected_k_cache[0..]);
    roundTripSliceThroughF16(expected_v_cache[0..]);

    const decode_expected = try attentionReferenceSingleHead(
        allocator,
        decode_q[0..],
        expected_k_cache[0..],
        expected_v_cache[0..],
        head_dim,
        decode_n_tokens,
        @intCast(decode_n_ctx),
        decode_n_past,
    );
    defer allocator.free(decode_expected);

    const synthetic_vocab: usize = 10;
    var output_proj = @as([(head_dim * synthetic_vocab)]f32, @splat(0.0));
    for (0..synthetic_vocab) |col| {
        for (0..head_dim) |row| {
            const value = (@as(f32, @floatFromInt((col * 7 + row * 11 + 5) % 31)) * 0.04) - 0.52;
            setMatrixValue(output_proj[0..], head_dim, row, col, value);
        }
    }

    const expected_logits = try projectVectorReference(allocator, output_proj[0..], head_dim, synthetic_vocab, decode_expected);
    defer allocator.free(expected_logits);
    const actual_logits = try projectVectorReference(allocator, output_proj[0..], head_dim, synthetic_vocab, decode_result);
    defer allocator.free(actual_logits);

    if (e2eVerbose()) {
        std.debug.print("decode expected={any}\n", .{decode_expected});
        std.debug.print("decode actual={any}\n", .{decode_result});
    }

    for (decode_result, decode_expected) |actual, expected| {
        try std.testing.expectApproxEqAbs(expected, actual, 0.01);
    }
    try expectSliceApproxEq("causal decode projected logits", actual_logits, expected_logits, 0.04);
    try expectArgmaxMatches("causal decode synthetic next-token", actual_logits, expected_logits);
}

test "e2e: reusable single-token decode graph matches reference across runs" {
    const allocator = std.testing.allocator;

    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    _ = backend_mod.getRegistry(allocator) catch return error.SkipZigTest;
    defer backend_mod.deinitRegistry();

    if (!backend_mod.deviceSupportsOp(0, .rms_norm) or !backend_mod.deviceSupportsOp(0, .mul) or !backend_mod.deviceSupportsOp(0, .rope) or !backend_mod.deviceSupportsOp(0, .set_rows) or !backend_mod.deviceSupportsOp(0, .mul_mat) or !backend_mod.deviceSupportsOp(0, .diag_mask_inf) or !backend_mod.deviceSupportsOp(0, .soft_max) or !backend_mod.deviceSupportsOp(0, .scale)) {
        return error.SkipZigTest;
    }

    if (buffer_context.getGlobalContext() == null) {
        const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
        buffer_context.initGlobalContext(allocator, dev) catch return error.SkipZigTest;
    }
    const buf_ctx = buffer_context.getGlobalContext() orelse return error.SkipZigTest;

    const vk_backend = backend_mod.backendVkInit(allocator, 0) catch return error.SkipZigTest;
    defer backend_mod.backendVkFree(allocator, vk_backend);

    const head_dim: usize = 8;
    const n_ctx: i32 = 8;
    const eps: f32 = 1e-5;
    const rope_mode: i32 = 0;
    const vocab: usize = 9;

    var harness = try ReusableSingleHeadNormedDecodeHarness.init(allocator, buf_ctx, vk_backend, head_dim, 1, n_ctx, eps, rope_mode);
    defer harness.deinit();

    var q_scale = @as([head_dim]f32, @splat(0.0));
    var k_scale = @as([head_dim]f32, @splat(0.0));
    for (0..head_dim) |d| {
        q_scale[d] = 0.87 + @as(f32, @floatFromInt(d)) * 0.025;
        k_scale[d] = 1.09 - @as(f32, @floatFromInt(d)) * 0.03;
    }

    var output_proj = @as([(head_dim * vocab)]f32, @splat(0.0));
    for (0..vocab) |col| {
        for (0..head_dim) |row| {
            const value = (@as(f32, @floatFromInt((col * 9 + row * 5 + 1) % 31)) * 0.04) - 0.51;
            setMatrixValue(output_proj[0..], head_dim, row, col, value);
        }
    }

    var initial_k_cache = @as([(head_dim * @as(usize, @intCast(n_ctx)))]f32, @splat(0.0));
    var initial_v_cache = @as([(head_dim * @as(usize, @intCast(n_ctx)))]f32, @splat(0.0));
    for (0..2) |token_idx| {
        for (0..head_dim) |d| {
            initial_k_cache[d + head_dim * token_idx] = (@as(f32, @floatFromInt((token_idx * 5 + d * 3 + 2) % 23)) * 0.05) - 0.45;
            initial_v_cache[d + head_dim * token_idx] = (@as(f32, @floatFromInt((token_idx * 7 + d * 4 + 1) % 29)) * 0.04) - 0.38;
        }
    }

    const pos1 = [_]i32{2};
    var q_raw1 = @as([head_dim]f32, @splat(0.0));
    var k_raw1 = @as([head_dim]f32, @splat(0.0));
    var v_cur1 = @as([head_dim]f32, @splat(0.0));
    for (0..head_dim) |d| {
        q_raw1[d] = (@as(f32, @floatFromInt((d * 7 + 2) % 19)) * 0.07) - 0.47;
        k_raw1[d] = (@as(f32, @floatFromInt((d * 5 + 4) % 17)) * 0.08) - 0.43;
        v_cur1[d] = (@as(f32, @floatFromInt((d * 9 + 3) % 21)) * 0.06) - 0.41;
    }

    const q_expected1 = try normMulRopeReferenceSingleHead(allocator, q_raw1[0..], q_scale[0..], pos1[0..], head_dim, eps, rope_mode);
    defer allocator.free(q_expected1);
    const k_expected1 = try normMulRopeReferenceSingleHead(allocator, k_raw1[0..], k_scale[0..], pos1[0..], head_dim, eps, rope_mode);
    defer allocator.free(k_expected1);
    const v_expected1 = try allocator.dupe(f32, v_cur1[0..]);
    defer allocator.free(v_expected1);
    roundTripSliceThroughF16(k_expected1);
    roundTripSliceThroughF16(v_expected1);

    var expected_k_cache1 = initial_k_cache;
    var expected_v_cache1 = initial_v_cache;
    roundTripSliceThroughF16(expected_k_cache1[0..]);
    roundTripSliceThroughF16(expected_v_cache1[0..]);
    try writeCacheRowsSingleHead(expected_k_cache1[0..], head_dim, k_expected1, pos1[0..]);
    try writeCacheRowsSingleHead(expected_v_cache1[0..], head_dim, v_expected1, pos1[0..]);
    const expected_output1 = try attentionReferenceSingleHead(allocator, q_expected1, expected_k_cache1[0..], expected_v_cache1[0..], head_dim, 1, @intCast(n_ctx), 2);
    defer allocator.free(expected_output1);

    const actual1 = try harness.run(q_raw1[0..], k_raw1[0..], v_cur1[0..], q_scale[0..], k_scale[0..], pos1[0..], .{ .k_cache = initial_k_cache[0..], .v_cache = initial_v_cache[0..] }, 2);
    defer allocator.free(actual1.output);
    defer allocator.free(actual1.k_cache);
    defer allocator.free(actual1.v_cache);

    try expectSliceApproxEq("reused single-token output step1", actual1.output, expected_output1, 0.02);
    try expectSliceApproxEq("reused single-token k_cache step1", actual1.k_cache, expected_k_cache1[0..], 0.02);
    try expectSliceApproxEq("reused single-token v_cache step1", actual1.v_cache, expected_v_cache1[0..], 0.001);

    const expected_logits1 = try projectVectorReference(allocator, output_proj[0..], head_dim, vocab, expected_output1);
    defer allocator.free(expected_logits1);
    const actual_logits1 = try projectVectorReference(allocator, output_proj[0..], head_dim, vocab, actual1.output);
    defer allocator.free(actual_logits1);
    try expectSliceApproxEq("reused single-token projected logits step1", actual_logits1, expected_logits1, 0.04);
    try expectArgmaxMatches("reused single-token synthetic next-token step1", actual_logits1, expected_logits1);

    const pos2 = [_]i32{3};
    var q_raw2 = @as([head_dim]f32, @splat(0.0));
    var k_raw2 = @as([head_dim]f32, @splat(0.0));
    var v_cur2 = @as([head_dim]f32, @splat(0.0));
    for (0..head_dim) |d| {
        q_raw2[d] = (@as(f32, @floatFromInt((d * 11 + 1) % 23)) * 0.065) - 0.44;
        k_raw2[d] = (@as(f32, @floatFromInt((d * 3 + 6) % 19)) * 0.07) - 0.4;
        v_cur2[d] = (@as(f32, @floatFromInt((d * 13 + 5) % 27)) * 0.05) - 0.36;
    }

    const q_expected2 = try normMulRopeReferenceSingleHead(allocator, q_raw2[0..], q_scale[0..], pos2[0..], head_dim, eps, rope_mode);
    defer allocator.free(q_expected2);
    const k_expected2 = try normMulRopeReferenceSingleHead(allocator, k_raw2[0..], k_scale[0..], pos2[0..], head_dim, eps, rope_mode);
    defer allocator.free(k_expected2);
    const v_expected2 = try allocator.dupe(f32, v_cur2[0..]);
    defer allocator.free(v_expected2);
    roundTripSliceThroughF16(k_expected2);
    roundTripSliceThroughF16(v_expected2);

    var expected_k_cache2 = expected_k_cache1;
    var expected_v_cache2 = expected_v_cache1;
    try writeCacheRowsSingleHead(expected_k_cache2[0..], head_dim, k_expected2, pos2[0..]);
    try writeCacheRowsSingleHead(expected_v_cache2[0..], head_dim, v_expected2, pos2[0..]);
    const expected_output2 = try attentionReferenceSingleHead(allocator, q_expected2, expected_k_cache2[0..], expected_v_cache2[0..], head_dim, 1, @intCast(n_ctx), 3);
    defer allocator.free(expected_output2);

    const actual2 = try harness.run(q_raw2[0..], k_raw2[0..], v_cur2[0..], q_scale[0..], k_scale[0..], pos2[0..], null, 3);
    defer allocator.free(actual2.output);
    defer allocator.free(actual2.k_cache);
    defer allocator.free(actual2.v_cache);

    try expectSliceApproxEq("reused single-token output step2", actual2.output, expected_output2, 0.02);
    try expectSliceApproxEq("reused single-token k_cache step2", actual2.k_cache, expected_k_cache2[0..], 0.02);
    try expectSliceApproxEq("reused single-token v_cache step2", actual2.v_cache, expected_v_cache2[0..], 0.001);

    const expected_logits2 = try projectVectorReference(allocator, output_proj[0..], head_dim, vocab, expected_output2);
    defer allocator.free(expected_logits2);
    const actual_logits2 = try projectVectorReference(allocator, output_proj[0..], head_dim, vocab, actual2.output);
    defer allocator.free(actual_logits2);
    try expectSliceApproxEq("reused single-token projected logits step2", actual_logits2, expected_logits2, 0.04);
    try expectArgmaxMatches("reused single-token synthetic next-token step2", actual_logits2, expected_logits2);
}

test "e2e: reusable prefill graph matches reference across runs" {
    const allocator = std.testing.allocator;

    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    _ = backend_mod.getRegistry(allocator) catch return error.SkipZigTest;
    defer backend_mod.deinitRegistry();

    if (!backend_mod.deviceSupportsOp(0, .rms_norm) or !backend_mod.deviceSupportsOp(0, .mul) or !backend_mod.deviceSupportsOp(0, .rope) or !backend_mod.deviceSupportsOp(0, .set_rows) or !backend_mod.deviceSupportsOp(0, .mul_mat) or !backend_mod.deviceSupportsOp(0, .diag_mask_inf) or !backend_mod.deviceSupportsOp(0, .soft_max) or !backend_mod.deviceSupportsOp(0, .scale)) {
        return error.SkipZigTest;
    }

    if (buffer_context.getGlobalContext() == null) {
        const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
        buffer_context.initGlobalContext(allocator, dev) catch return error.SkipZigTest;
    }
    const buf_ctx = buffer_context.getGlobalContext() orelse return error.SkipZigTest;

    const vk_backend = backend_mod.backendVkInit(allocator, 0) catch return error.SkipZigTest;
    defer backend_mod.backendVkFree(allocator, vk_backend);

    const head_dim: usize = 8;
    const n_ctx: i32 = 8;
    const eps: f32 = 1e-5;
    const rope_mode: i32 = 2;
    const vocab: usize = 7;

    var harness = try ReusableSingleHeadNormedDecodeHarness.init(allocator, buf_ctx, vk_backend, head_dim, 2, n_ctx, eps, rope_mode);
    defer harness.deinit();

    var q_scale = @as([head_dim]f32, @splat(0.0));
    var k_scale = @as([head_dim]f32, @splat(0.0));
    for (0..head_dim) |d| {
        q_scale[d] = 0.83 + @as(f32, @floatFromInt(d)) * 0.035;
        k_scale[d] = 1.04 - @as(f32, @floatFromInt(d)) * 0.028;
    }

    var output_proj = @as([(head_dim * vocab)]f32, @splat(0.0));
    for (0..vocab) |col| {
        for (0..head_dim) |row| {
            const value = (@as(f32, @floatFromInt((col * 7 + row * 9 + 2) % 29)) * 0.05) - 0.58;
            setMatrixValue(output_proj[0..], head_dim, row, col, value);
        }
    }

    const zero_k_cache = @as([(head_dim * @as(usize, @intCast(n_ctx)))]f32, @splat(0.0));
    const zero_v_cache = @as([(head_dim * @as(usize, @intCast(n_ctx)))]f32, @splat(0.0));

    const pos1 = [_]i32{ 0, 1 };
    var q_raw1 = @as([(head_dim * 2)]f32, @splat(0.0));
    var k_raw1 = @as([(head_dim * 2)]f32, @splat(0.0));
    var v_cur1 = @as([(head_dim * 2)]f32, @splat(0.0));
    for (0..2) |token_idx| {
        for (0..head_dim) |d| {
            const idx_flat = d + head_dim * token_idx;
            q_raw1[idx_flat] = (@as(f32, @floatFromInt((token_idx * 13 + d * 5 + 1) % 23)) * 0.06) - 0.49;
            k_raw1[idx_flat] = (@as(f32, @floatFromInt((token_idx * 11 + d * 7 + 3) % 27)) * 0.055) - 0.45;
            v_cur1[idx_flat] = (@as(f32, @floatFromInt((token_idx * 17 + d * 3 + 4) % 31)) * 0.05) - 0.4;
        }
    }

    const q_expected1 = try normMulRopeReferenceSingleHead(allocator, q_raw1[0..], q_scale[0..], pos1[0..], head_dim, eps, rope_mode);
    defer allocator.free(q_expected1);
    const k_expected1 = try normMulRopeReferenceSingleHead(allocator, k_raw1[0..], k_scale[0..], pos1[0..], head_dim, eps, rope_mode);
    defer allocator.free(k_expected1);
    const v_expected1 = try allocator.dupe(f32, v_cur1[0..]);
    defer allocator.free(v_expected1);
    roundTripSliceThroughF16(k_expected1);
    roundTripSliceThroughF16(v_expected1);

    var expected_k_cache1 = zero_k_cache;
    var expected_v_cache1 = zero_v_cache;
    roundTripSliceThroughF16(expected_k_cache1[0..]);
    roundTripSliceThroughF16(expected_v_cache1[0..]);
    try writeCacheRowsSingleHead(expected_k_cache1[0..], head_dim, k_expected1, pos1[0..]);
    try writeCacheRowsSingleHead(expected_v_cache1[0..], head_dim, v_expected1, pos1[0..]);
    const expected_output1 = try attentionReferenceSingleHead(allocator, q_expected1, expected_k_cache1[0..], expected_v_cache1[0..], head_dim, 2, @intCast(n_ctx), 0);
    defer allocator.free(expected_output1);

    var actual1 = try harness.run(q_raw1[0..], k_raw1[0..], v_cur1[0..], q_scale[0..], k_scale[0..], pos1[0..], .{ .k_cache = zero_k_cache[0..], .v_cache = zero_v_cache[0..] }, 0);
    defer allocator.free(actual1.output);
    defer allocator.free(actual1.k_cache);
    defer allocator.free(actual1.v_cache);

    try expectSliceApproxEq("reused prefill output step1", actual1.output, expected_output1, 0.02);
    try expectSliceApproxEq("reused prefill k_cache step1", actual1.k_cache, expected_k_cache1[0..], 0.02);
    try expectSliceApproxEq("reused prefill v_cache step1", actual1.v_cache, expected_v_cache1[0..], 0.001);

    const last_expected1 = expected_output1[head_dim .. 2 * head_dim];
    const last_actual1 = actual1.output[head_dim .. 2 * head_dim];
    const expected_logits1 = try projectVectorReference(allocator, output_proj[0..], head_dim, vocab, last_expected1);
    defer allocator.free(expected_logits1);
    const actual_logits1 = try projectVectorReference(allocator, output_proj[0..], head_dim, vocab, last_actual1);
    defer allocator.free(actual_logits1);
    try expectSliceApproxEq("reused prefill projected logits step1", actual_logits1, expected_logits1, 0.04);
    try expectArgmaxMatches("reused prefill synthetic next-token step1", actual_logits1, expected_logits1);

    const pos2 = [_]i32{ 2, 3 };
    var q_raw2 = @as([(head_dim * 2)]f32, @splat(0.0));
    var k_raw2 = @as([(head_dim * 2)]f32, @splat(0.0));
    var v_cur2 = @as([(head_dim * 2)]f32, @splat(0.0));
    for (0..2) |token_idx| {
        for (0..head_dim) |d| {
            const idx_flat = d + head_dim * token_idx;
            q_raw2[idx_flat] = (@as(f32, @floatFromInt((token_idx * 19 + d * 4 + 5) % 31)) * 0.045) - 0.42;
            k_raw2[idx_flat] = (@as(f32, @floatFromInt((token_idx * 23 + d * 6 + 1) % 33)) * 0.04) - 0.39;
            v_cur2[idx_flat] = (@as(f32, @floatFromInt((token_idx * 29 + d * 5 + 2) % 35)) * 0.038) - 0.35;
        }
    }

    const q_expected2 = try normMulRopeReferenceSingleHead(allocator, q_raw2[0..], q_scale[0..], pos2[0..], head_dim, eps, rope_mode);
    defer allocator.free(q_expected2);
    const k_expected2 = try normMulRopeReferenceSingleHead(allocator, k_raw2[0..], k_scale[0..], pos2[0..], head_dim, eps, rope_mode);
    defer allocator.free(k_expected2);
    const v_expected2 = try allocator.dupe(f32, v_cur2[0..]);
    defer allocator.free(v_expected2);
    roundTripSliceThroughF16(k_expected2);
    roundTripSliceThroughF16(v_expected2);

    var expected_k_cache2 = expected_k_cache1;
    var expected_v_cache2 = expected_v_cache1;
    try writeCacheRowsSingleHead(expected_k_cache2[0..], head_dim, k_expected2, pos2[0..]);
    try writeCacheRowsSingleHead(expected_v_cache2[0..], head_dim, v_expected2, pos2[0..]);
    const expected_output2 = try attentionReferenceSingleHead(allocator, q_expected2, expected_k_cache2[0..], expected_v_cache2[0..], head_dim, 2, @intCast(n_ctx), 2);
    defer allocator.free(expected_output2);

    var actual2 = try harness.run(q_raw2[0..], k_raw2[0..], v_cur2[0..], q_scale[0..], k_scale[0..], pos2[0..], null, 2);
    defer allocator.free(actual2.output);
    defer allocator.free(actual2.k_cache);
    defer allocator.free(actual2.v_cache);

    try expectSliceApproxEq("reused prefill output step2", actual2.output, expected_output2, 0.02);
    try expectSliceApproxEq("reused prefill k_cache step2", actual2.k_cache, expected_k_cache2[0..], 0.02);
    try expectSliceApproxEq("reused prefill v_cache step2", actual2.v_cache, expected_v_cache2[0..], 0.001);

    const last_expected2 = expected_output2[head_dim .. 2 * head_dim];
    const last_actual2 = actual2.output[head_dim .. 2 * head_dim];
    const expected_logits2 = try projectVectorReference(allocator, output_proj[0..], head_dim, vocab, last_expected2);
    defer allocator.free(expected_logits2);
    const actual_logits2 = try projectVectorReference(allocator, output_proj[0..], head_dim, vocab, last_actual2);
    defer allocator.free(actual_logits2);
    try expectSliceApproxEq("reused prefill projected logits step2", actual_logits2, expected_logits2, 0.04);
    try expectArgmaxMatches("reused prefill synthetic next-token step2", actual_logits2, expected_logits2);
}

test "e2e: backendGraphCompute qwen3-style decode front-half matches reference" {
    if (e2eVerbose()) {
        std.debug.print("\n=== E2E: backendGraphCompute Qwen3-style decode front-half ===\n", .{});
    }

    const allocator = std.testing.allocator;

    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    _ = backend_mod.getRegistry(allocator) catch return error.SkipZigTest;
    defer backend_mod.deinitRegistry();

    if (!backend_mod.deviceSupportsOp(0, .rms_norm) or !backend_mod.deviceSupportsOp(0, .mul) or !backend_mod.deviceSupportsOp(0, .rope) or !backend_mod.deviceSupportsOp(0, .set_rows) or !backend_mod.deviceSupportsOp(0, .mul_mat) or !backend_mod.deviceSupportsOp(0, .diag_mask_inf) or !backend_mod.deviceSupportsOp(0, .soft_max) or !backend_mod.deviceSupportsOp(0, .scale)) {
        return error.SkipZigTest;
    }

    if (buffer_context.getGlobalContext() == null) {
        const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
        buffer_context.initGlobalContext(allocator, dev) catch return error.SkipZigTest;
    }
    const buf_ctx = buffer_context.getGlobalContext() orelse return error.SkipZigTest;

    const vk_backend = backend_mod.backendVkInit(allocator, 0) catch return error.SkipZigTest;
    defer backend_mod.backendVkFree(allocator, vk_backend);

    const head_dim: usize = 8;
    const decode_n_tokens: usize = 1;
    const decode_n_past: usize = 5;
    const decode_n_ctx: i32 = 8;
    const eps: f32 = 1e-5;
    const rope_mode: i32 = 0;

    var q_raw = @as([(head_dim * decode_n_tokens)]f32, @splat(0.0));
    var k_raw = @as([(head_dim * decode_n_tokens)]f32, @splat(0.0));
    var v_cur = @as([(head_dim * decode_n_tokens)]f32, @splat(0.0));
    var q_scale = @as([head_dim]f32, @splat(0.0));
    var k_scale = @as([head_dim]f32, @splat(0.0));

    for (0..head_dim) |d| {
        q_raw[d] = (@as(f32, @floatFromInt((d * 7 + 1) % 17)) * 0.08) - 0.55;
        k_raw[d] = (@as(f32, @floatFromInt((d * 5 + 3) % 19)) * 0.07) - 0.5;
        v_cur[d] = (@as(f32, @floatFromInt((d * 9 + 4) % 23)) * 0.06) - 0.45;
        q_scale[d] = 0.85 + @as(f32, @floatFromInt(d)) * 0.03;
        k_scale[d] = 1.05 - @as(f32, @floatFromInt(d)) * 0.025;
    }

    const positions = [_]i32{@intCast(decode_n_past)};

    var initial_k_cache = @as([(head_dim * @as(usize, @intCast(decode_n_ctx)))]f32, @splat(0.0));
    var initial_v_cache = @as([(head_dim * @as(usize, @intCast(decode_n_ctx)))]f32, @splat(0.0));
    for (0..@as(usize, @intCast(decode_n_ctx))) |row| {
        for (0..head_dim) |d| {
            initial_k_cache[d + head_dim * row] = (@as(f32, @floatFromInt((row * 5 + d * 3 + 2) % 29)) * 0.035) - 0.48;
            initial_v_cache[d + head_dim * row] = (@as(f32, @floatFromInt((row * 7 + d * 4 + 1) % 31)) * 0.03) - 0.4;
        }
    }

    const actual = try runSingleHeadNormedRopeDecodeCase(
        allocator,
        buf_ctx,
        vk_backend,
        q_raw[0..],
        k_raw[0..],
        v_cur[0..],
        q_scale[0..],
        k_scale[0..],
        positions[0..],
        initial_k_cache[0..],
        initial_v_cache[0..],
        @intCast(decode_n_past),
        decode_n_ctx,
        eps,
        rope_mode,
    );
    defer allocator.free(actual.output);
    defer allocator.free(actual.k_cache);
    defer allocator.free(actual.v_cache);

    const q_expected = try normMulRopeReferenceSingleHead(allocator, q_raw[0..], q_scale[0..], positions[0..], head_dim, eps, rope_mode);
    defer allocator.free(q_expected);
    const k_expected = try normMulRopeReferenceSingleHead(allocator, k_raw[0..], k_scale[0..], positions[0..], head_dim, eps, rope_mode);
    defer allocator.free(k_expected);
    const v_expected = try allocator.dupe(f32, v_cur[0..]);
    defer allocator.free(v_expected);

    roundTripSliceThroughF16(k_expected);
    roundTripSliceThroughF16(v_expected);

    var expected_k_cache = initial_k_cache;
    var expected_v_cache = initial_v_cache;
    roundTripSliceThroughF16(expected_k_cache[0..]);
    roundTripSliceThroughF16(expected_v_cache[0..]);
    try writeCacheRowsSingleHead(expected_k_cache[0..], head_dim, k_expected, positions[0..]);
    try writeCacheRowsSingleHead(expected_v_cache[0..], head_dim, v_expected, positions[0..]);

    const expected_output = try attentionReferenceSingleHead(
        allocator,
        q_expected,
        expected_k_cache[0..],
        expected_v_cache[0..],
        head_dim,
        decode_n_tokens,
        @intCast(decode_n_ctx),
        decode_n_past,
    );
    defer allocator.free(expected_output);

    const synthetic_vocab: usize = 9;
    var output_proj = @as([(head_dim * synthetic_vocab)]f32, @splat(0.0));
    for (0..synthetic_vocab) |col| {
        for (0..head_dim) |row| {
            const value = (@as(f32, @floatFromInt((col * 11 + row * 7 + 3) % 29)) * 0.045) - 0.55;
            setMatrixValue(output_proj[0..], head_dim, row, col, value);
        }
    }

    const expected_logits = try projectVectorReference(allocator, output_proj[0..], head_dim, synthetic_vocab, expected_output);
    defer allocator.free(expected_logits);
    const actual_logits = try projectVectorReference(allocator, output_proj[0..], head_dim, synthetic_vocab, actual.output);
    defer allocator.free(actual_logits);

    if (e2eVerbose()) {
        std.debug.print("front-half expected output={any}\n", .{expected_output});
        std.debug.print("front-half actual output={any}\n", .{actual.output});
    }

    for (actual.output, expected_output) |got, want| {
        try std.testing.expectApproxEqAbs(want, got, 0.02);
    }
    try expectSliceApproxEq("front-half projected logits", actual_logits, expected_logits, 0.04);
    try expectArgmaxMatches("front-half synthetic next-token", actual_logits, expected_logits);
    for (actual.k_cache, expected_k_cache[0..]) |got, want| {
        try std.testing.expectApproxEqAbs(want, got, 0.02);
    }
    for (actual.v_cache, expected_v_cache[0..]) |got, want| {
        try std.testing.expectApproxEqAbs(want, got, 0.001);
    }
}

test "e2e: backendGraphCompute generic multi-head GQA decode matches reference" {
    if (e2eVerbose()) {
        std.debug.print("\n=== E2E: backendGraphCompute generic multi-head GQA decode ===\n", .{});
    }

    const allocator = std.testing.allocator;

    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    _ = backend_mod.getRegistry(allocator) catch return error.SkipZigTest;
    defer backend_mod.deinitRegistry();

    if (!backend_mod.deviceSupportsOp(0, .rms_norm) or !backend_mod.deviceSupportsOp(0, .mul) or !backend_mod.deviceSupportsOp(0, .rope) or !backend_mod.deviceSupportsOp(0, .set_rows) or !backend_mod.deviceSupportsOp(0, .mul_mat) or !backend_mod.deviceSupportsOp(0, .diag_mask_inf) or !backend_mod.deviceSupportsOp(0, .soft_max) or !backend_mod.deviceSupportsOp(0, .scale)) {
        return error.SkipZigTest;
    }

    if (buffer_context.getGlobalContext() == null) {
        const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
        buffer_context.initGlobalContext(allocator, dev) catch return error.SkipZigTest;
    }
    const buf_ctx = buffer_context.getGlobalContext() orelse return error.SkipZigTest;

    const vk_backend = backend_mod.backendVkInit(allocator, 0) catch return error.SkipZigTest;
    defer backend_mod.backendVkFree(allocator, vk_backend);

    const head_dim: usize = 4;
    const n_head: usize = 4;
    const n_head_kv: usize = 2;
    const n_tokens: usize = 2;
    const n_past: usize = 2;
    const n_ctx: i32 = 6;
    const eps: f32 = 1e-5;
    const rope_mode: i32 = 0;
    const q_embed = head_dim * n_head;
    const kv_embed = head_dim * n_head_kv;
    var q_raw = @as([(q_embed * n_tokens)]f32, @splat(0.0));
    var k_raw = @as([(kv_embed * n_tokens)]f32, @splat(0.0));
    var v_cur = @as([(kv_embed * n_tokens)]f32, @splat(0.0));
    var q_scale = @as([head_dim]f32, @splat(0.0));
    var k_scale = @as([head_dim]f32, @splat(0.0));

    std.debug.assert((n_head % n_head_kv) == 0);

    for (0..n_tokens) |token_idx| {
        for (0..n_head) |head_idx| {
            for (0..head_dim) |d| {
                const idx_flat = d + head_dim * head_idx + q_embed * token_idx;
                q_raw[idx_flat] = (@as(f32, @floatFromInt((token_idx * 19 + head_idx * 7 + d * 5 + 3) % 23)) * 0.07) - 0.65;
            }
        }
        for (0..n_head_kv) |head_idx| {
            for (0..head_dim) |d| {
                const idx_flat = d + head_dim * head_idx + kv_embed * token_idx;
                k_raw[idx_flat] = (@as(f32, @floatFromInt((token_idx * 17 + head_idx * 11 + d * 3 + 5) % 29)) * 0.055) - 0.55;
                v_cur[idx_flat] = (@as(f32, @floatFromInt((token_idx * 13 + head_idx * 9 + d * 4 + 7) % 31)) * 0.05) - 0.48;
            }
        }
    }

    for (0..head_dim) |d| {
        q_scale[d] = 0.82 + @as(f32, @floatFromInt(d)) * 0.09;
        k_scale[d] = 1.11 - @as(f32, @floatFromInt(d)) * 0.07;
    }

    const positions = [_]i32{ @intCast(n_past), @intCast(n_past + 1) };

    var initial_k_cache = @as([(kv_embed * @as(usize, @intCast(n_ctx)))]f32, @splat(0.0));
    var initial_v_cache = @as([(kv_embed * @as(usize, @intCast(n_ctx)))]f32, @splat(0.0));
    for (0..@as(usize, @intCast(n_ctx))) |row| {
        for (0..n_head_kv) |head_idx| {
            for (0..head_dim) |d| {
                const idx_flat = d + head_dim * head_idx + kv_embed * row;
                initial_k_cache[idx_flat] = (@as(f32, @floatFromInt((row * 7 + head_idx * 5 + d * 3 + 2) % 37)) * 0.032) - 0.44;
                initial_v_cache[idx_flat] = (@as(f32, @floatFromInt((row * 9 + head_idx * 4 + d * 6 + 1) % 41)) * 0.028) - 0.36;
            }
        }
    }

    const actual = try runMultiHeadNormedGqaDecodeCase(
        allocator,
        buf_ctx,
        vk_backend,
        q_raw[0..],
        k_raw[0..],
        v_cur[0..],
        q_scale[0..],
        k_scale[0..],
        positions[0..],
        initial_k_cache[0..],
        initial_v_cache[0..],
        n_head,
        n_head_kv,
        @intCast(n_past),
        n_ctx,
        eps,
        rope_mode,
    );
    defer allocator.free(actual.output);
    defer allocator.free(actual.k_cache);
    defer allocator.free(actual.v_cache);

    const expected = try multiHeadNormedGqaDecodeReference(
        allocator,
        q_raw[0..],
        k_raw[0..],
        v_cur[0..],
        q_scale[0..],
        k_scale[0..],
        positions[0..],
        initial_k_cache[0..],
        initial_v_cache[0..],
        n_head,
        n_head_kv,
        n_past,
        @intCast(n_ctx),
        eps,
        rope_mode,
    );
    defer allocator.free(expected.output);
    defer allocator.free(expected.k_cache);
    defer allocator.free(expected.v_cache);

    const synthetic_vocab: usize = 13;
    var output_proj = @as([(q_embed * synthetic_vocab)]f32, @splat(0.0));
    for (0..synthetic_vocab) |col| {
        for (0..q_embed) |row| {
            const value = (@as(f32, @floatFromInt((col * 17 + row * 3 + 1) % 41)) * 0.03) - 0.46;
            setMatrixValue(output_proj[0..], q_embed, row, col, value);
        }
    }

    const last_token_off = q_embed * (n_tokens - 1);
    const expected_last_output = expected.output[last_token_off .. last_token_off + q_embed];
    const actual_last_output = actual.output[last_token_off .. last_token_off + q_embed];
    const expected_logits = try projectVectorReference(allocator, output_proj[0..], q_embed, synthetic_vocab, expected_last_output);
    defer allocator.free(expected_logits);
    const actual_logits = try projectVectorReference(allocator, output_proj[0..], q_embed, synthetic_vocab, actual_last_output);
    defer allocator.free(actual_logits);

    if (e2eVerbose()) {
        std.debug.print("gqa decode expected output={any}\n", .{expected.output});
        std.debug.print("gqa decode actual output={any}\n", .{actual.output});
    }

    try expectSliceApproxEq("gqa decode output", actual.output, expected.output, 0.03);
    try expectSliceApproxEq("gqa decode last-token projected logits", actual_logits, expected_logits, 0.04);
    try expectArgmaxMatches("gqa decode last-token synthetic next-token", actual_logits, expected_logits);
    try expectSliceApproxEq("gqa decode k_cache", actual.k_cache, expected.k_cache, 0.02);
    try expectSliceApproxEq("gqa decode v_cache", actual.v_cache, expected.v_cache, 0.001);
}

test "e2e: backendGraphCompute generic single-token GQA decode matches reference" {
    if (e2eVerbose()) {
        std.debug.print("\n=== E2E: backendGraphCompute generic single-token GQA decode ===\n", .{});
    }

    const allocator = std.testing.allocator;

    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    _ = backend_mod.getRegistry(allocator) catch return error.SkipZigTest;
    defer backend_mod.deinitRegistry();

    if (!backend_mod.deviceSupportsOp(0, .rms_norm) or !backend_mod.deviceSupportsOp(0, .mul) or !backend_mod.deviceSupportsOp(0, .rope) or !backend_mod.deviceSupportsOp(0, .set_rows) or !backend_mod.deviceSupportsOp(0, .mul_mat) or !backend_mod.deviceSupportsOp(0, .diag_mask_inf) or !backend_mod.deviceSupportsOp(0, .soft_max) or !backend_mod.deviceSupportsOp(0, .scale)) {
        return error.SkipZigTest;
    }

    if (buffer_context.getGlobalContext() == null) {
        const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
        buffer_context.initGlobalContext(allocator, dev) catch return error.SkipZigTest;
    }
    const buf_ctx = buffer_context.getGlobalContext() orelse return error.SkipZigTest;

    const vk_backend = backend_mod.backendVkInit(allocator, 0) catch return error.SkipZigTest;
    defer backend_mod.backendVkFree(allocator, vk_backend);

    const head_dim: usize = 4;
    const n_head: usize = 6;
    const n_head_kv: usize = 2;
    const n_tokens: usize = 1;
    const n_past: usize = 3;
    const n_ctx: i32 = 7;
    const eps: f32 = 1e-5;
    const rope_mode: i32 = 2;
    const q_embed = head_dim * n_head;
    const kv_embed = head_dim * n_head_kv;

    var q_raw = @as([(q_embed * n_tokens)]f32, @splat(0.0));
    var k_raw = @as([(kv_embed * n_tokens)]f32, @splat(0.0));
    var v_cur = @as([(kv_embed * n_tokens)]f32, @splat(0.0));
    var q_scale = @as([head_dim]f32, @splat(0.0));
    var k_scale = @as([head_dim]f32, @splat(0.0));

    std.debug.assert((n_head % n_head_kv) == 0);

    for (0..n_head) |head_idx| {
        for (0..head_dim) |d| {
            const idx_flat = d + head_dim * head_idx;
            q_raw[idx_flat] = (@as(f32, @floatFromInt((head_idx * 11 + d * 7 + 5) % 31)) * 0.06) - 0.58;
        }
    }
    for (0..n_head_kv) |head_idx| {
        for (0..head_dim) |d| {
            const idx_flat = d + head_dim * head_idx;
            k_raw[idx_flat] = (@as(f32, @floatFromInt((head_idx * 13 + d * 5 + 9) % 27)) * 0.065) - 0.52;
            v_cur[idx_flat] = (@as(f32, @floatFromInt((head_idx * 7 + d * 9 + 4) % 25)) * 0.055) - 0.46;
        }
    }

    for (0..head_dim) |d| {
        q_scale[d] = 0.91 + @as(f32, @floatFromInt(d)) * 0.05;
        k_scale[d] = 1.07 - @as(f32, @floatFromInt(d)) * 0.06;
    }

    const positions = [_]i32{@intCast(n_past)};

    var initial_k_cache = @as([(kv_embed * @as(usize, @intCast(n_ctx)))]f32, @splat(0.0));
    var initial_v_cache = @as([(kv_embed * @as(usize, @intCast(n_ctx)))]f32, @splat(0.0));
    for (0..@as(usize, @intCast(n_ctx))) |row| {
        for (0..n_head_kv) |head_idx| {
            for (0..head_dim) |d| {
                const idx_flat = d + head_dim * head_idx + kv_embed * row;
                initial_k_cache[idx_flat] = (@as(f32, @floatFromInt((row * 5 + head_idx * 7 + d * 4 + 3) % 39)) * 0.031) - 0.41;
                initial_v_cache[idx_flat] = (@as(f32, @floatFromInt((row * 8 + head_idx * 6 + d * 5 + 2) % 43)) * 0.027) - 0.34;
            }
        }
    }

    const actual = try runMultiHeadNormedGqaDecodeCase(
        allocator,
        buf_ctx,
        vk_backend,
        q_raw[0..],
        k_raw[0..],
        v_cur[0..],
        q_scale[0..],
        k_scale[0..],
        positions[0..],
        initial_k_cache[0..],
        initial_v_cache[0..],
        n_head,
        n_head_kv,
        @intCast(n_past),
        n_ctx,
        eps,
        rope_mode,
    );
    defer allocator.free(actual.output);
    defer allocator.free(actual.k_cache);
    defer allocator.free(actual.v_cache);

    const expected = try multiHeadNormedGqaDecodeReference(
        allocator,
        q_raw[0..],
        k_raw[0..],
        v_cur[0..],
        q_scale[0..],
        k_scale[0..],
        positions[0..],
        initial_k_cache[0..],
        initial_v_cache[0..],
        n_head,
        n_head_kv,
        n_past,
        @intCast(n_ctx),
        eps,
        rope_mode,
    );
    defer allocator.free(expected.output);
    defer allocator.free(expected.k_cache);
    defer allocator.free(expected.v_cache);

    const synthetic_vocab: usize = 11;
    var output_proj = @as([(q_embed * synthetic_vocab)]f32, @splat(0.0));
    for (0..synthetic_vocab) |col| {
        for (0..q_embed) |row| {
            const value = (@as(f32, @floatFromInt((col * 13 + row * 5 + 7) % 37)) * 0.035) - 0.5;
            setMatrixValue(output_proj[0..], q_embed, row, col, value);
        }
    }

    const expected_logits = try projectVectorReference(allocator, output_proj[0..], q_embed, synthetic_vocab, expected.output);
    defer allocator.free(expected_logits);
    const actual_logits = try projectVectorReference(allocator, output_proj[0..], q_embed, synthetic_vocab, actual.output);
    defer allocator.free(actual_logits);

    if (e2eVerbose()) {
        std.debug.print("single-token gqa expected output={any}\n", .{expected.output});
        std.debug.print("single-token gqa actual output={any}\n", .{actual.output});
    }

    try expectSliceApproxEq("single-token gqa output", actual.output, expected.output, 0.03);
    try expectSliceApproxEq("single-token gqa projected logits", actual_logits, expected_logits, 0.04);
    try expectArgmaxMatches("single-token gqa synthetic next-token", actual_logits, expected_logits);
    try expectSliceApproxEq("single-token gqa k_cache", actual.k_cache, expected.k_cache, 0.02);
    try expectSliceApproxEq("single-token gqa v_cache", actual.v_cache, expected.v_cache, 0.001);
}

test "e2e: backendGraphCompute repeated single-token GQA decode matches reference" {
    const allocator = std.testing.allocator;

    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    _ = backend_mod.getRegistry(allocator) catch return error.SkipZigTest;
    defer backend_mod.deinitRegistry();

    if (!backend_mod.deviceSupportsOp(0, .rms_norm) or !backend_mod.deviceSupportsOp(0, .mul) or !backend_mod.deviceSupportsOp(0, .rope) or !backend_mod.deviceSupportsOp(0, .set_rows) or !backend_mod.deviceSupportsOp(0, .mul_mat) or !backend_mod.deviceSupportsOp(0, .diag_mask_inf) or !backend_mod.deviceSupportsOp(0, .soft_max) or !backend_mod.deviceSupportsOp(0, .scale)) {
        return error.SkipZigTest;
    }

    if (buffer_context.getGlobalContext() == null) {
        const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
        buffer_context.initGlobalContext(allocator, dev) catch return error.SkipZigTest;
    }
    const buf_ctx = buffer_context.getGlobalContext() orelse return error.SkipZigTest;

    const vk_backend = backend_mod.backendVkInit(allocator, 0) catch return error.SkipZigTest;
    defer backend_mod.backendVkFree(allocator, vk_backend);

    const head_dim: usize = 4;
    const n_head: usize = 6;
    const n_head_kv: usize = 2;
    const n_tokens: usize = 1;
    const n_past: usize = 3;
    const n_ctx: i32 = 7;
    const eps: f32 = 1e-5;
    const rope_mode: i32 = 2;
    const q_embed = head_dim * n_head;
    const kv_embed = head_dim * n_head_kv;

    var q_raw = @as([(q_embed * n_tokens)]f32, @splat(0.0));
    var k_raw = @as([(kv_embed * n_tokens)]f32, @splat(0.0));
    var v_cur = @as([(kv_embed * n_tokens)]f32, @splat(0.0));
    var q_scale = @as([head_dim]f32, @splat(0.0));
    var k_scale = @as([head_dim]f32, @splat(0.0));

    std.debug.assert((n_head % n_head_kv) == 0);

    for (0..n_head) |head_idx| {
        for (0..head_dim) |d| {
            const idx_flat = d + head_dim * head_idx;
            q_raw[idx_flat] = (@as(f32, @floatFromInt((head_idx * 11 + d * 7 + 5) % 31)) * 0.06) - 0.58;
        }
    }
    for (0..n_head_kv) |head_idx| {
        for (0..head_dim) |d| {
            const idx_flat = d + head_dim * head_idx;
            k_raw[idx_flat] = (@as(f32, @floatFromInt((head_idx * 13 + d * 5 + 9) % 27)) * 0.065) - 0.52;
            v_cur[idx_flat] = (@as(f32, @floatFromInt((head_idx * 7 + d * 9 + 4) % 25)) * 0.055) - 0.46;
        }
    }

    for (0..head_dim) |d| {
        q_scale[d] = 0.91 + @as(f32, @floatFromInt(d)) * 0.05;
        k_scale[d] = 1.07 - @as(f32, @floatFromInt(d)) * 0.06;
    }

    const positions = [_]i32{@intCast(n_past)};

    var initial_k_cache = @as([(kv_embed * @as(usize, @intCast(n_ctx)))]f32, @splat(0.0));
    var initial_v_cache = @as([(kv_embed * @as(usize, @intCast(n_ctx)))]f32, @splat(0.0));
    for (0..@as(usize, @intCast(n_ctx))) |row| {
        for (0..n_head_kv) |head_idx| {
            for (0..head_dim) |d| {
                const idx_flat = d + head_dim * head_idx + kv_embed * row;
                initial_k_cache[idx_flat] = (@as(f32, @floatFromInt((row * 5 + head_idx * 7 + d * 4 + 3) % 39)) * 0.031) - 0.41;
                initial_v_cache[idx_flat] = (@as(f32, @floatFromInt((row * 8 + head_idx * 6 + d * 5 + 2) % 43)) * 0.027) - 0.34;
            }
        }
    }

    const expected = try multiHeadNormedGqaDecodeReference(
        allocator,
        q_raw[0..],
        k_raw[0..],
        v_cur[0..],
        q_scale[0..],
        k_scale[0..],
        positions[0..],
        initial_k_cache[0..],
        initial_v_cache[0..],
        n_head,
        n_head_kv,
        n_past,
        @intCast(n_ctx),
        eps,
        rope_mode,
    );
    defer allocator.free(expected.output);
    defer allocator.free(expected.k_cache);
    defer allocator.free(expected.v_cache);

    for (0..32) |_| {
        const actual = try runMultiHeadNormedGqaDecodeCase(
            allocator,
            buf_ctx,
            vk_backend,
            q_raw[0..],
            k_raw[0..],
            v_cur[0..],
            q_scale[0..],
            k_scale[0..],
            positions[0..],
            initial_k_cache[0..],
            initial_v_cache[0..],
            n_head,
            n_head_kv,
            @intCast(n_past),
            n_ctx,
            eps,
            rope_mode,
        );
        defer allocator.free(actual.output);
        defer allocator.free(actual.k_cache);
        defer allocator.free(actual.v_cache);

        try expectSliceApproxEq("repeated single-token gqa output", actual.output, expected.output, 0.03);
        try expectSliceApproxEq("repeated single-token gqa k_cache", actual.k_cache, expected.k_cache, 0.02);
        try expectSliceApproxEq("repeated single-token gqa v_cache", actual.v_cache, expected.v_cache, 0.001);
    }
}

test "e2e: generic grouped-head decode full block logits match reference" {
    if (e2eVerbose()) {
        std.debug.print("\n=== E2E: generic grouped-head decode full block logits ===\n", .{});
    }

    const allocator = std.testing.allocator;

    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    _ = backend_mod.getRegistry(allocator) catch return error.SkipZigTest;
    defer backend_mod.deinitRegistry();

    if (!backend_mod.deviceSupportsOp(0, .rms_norm) or !backend_mod.deviceSupportsOp(0, .mul) or !backend_mod.deviceSupportsOp(0, .rope) or !backend_mod.deviceSupportsOp(0, .set_rows) or !backend_mod.deviceSupportsOp(0, .mul_mat) or !backend_mod.deviceSupportsOp(0, .diag_mask_inf) or !backend_mod.deviceSupportsOp(0, .soft_max) or !backend_mod.deviceSupportsOp(0, .scale) or !backend_mod.deviceSupportsOp(0, .add)) {
        return error.SkipZigTest;
    }

    if (buffer_context.getGlobalContext() == null) {
        const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
        buffer_context.initGlobalContext(allocator, dev) catch return error.SkipZigTest;
    }
    const buf_ctx = buffer_context.getGlobalContext() orelse return error.SkipZigTest;

    const vk_backend = backend_mod.backendVkInit(allocator, 0) catch return error.SkipZigTest;
    defer backend_mod.backendVkFree(allocator, vk_backend);

    const n_embd: usize = 16;
    const head_dim: usize = 4;
    const n_head: usize = 4;
    const n_head_kv: usize = 2;
    const kv_embed: usize = head_dim * n_head_kv;
    const ff_dim: usize = 6;
    const vocab: usize = 7;
    const n_ctx: usize = 6;
    const n_past: usize = 2;
    const eps: f32 = 1e-5;
    const rope_mode: i32 = 2;

    std.debug.assert(n_embd == head_dim * n_head);
    std.debug.assert((n_head % n_head_kv) == 0);

    const positions = [_]i32{@intCast(n_past)};

    var token_embedding = @as([n_embd]f32, @splat(0.0));
    var attn_norm_scale = @as([n_embd]f32, @splat(0.0));
    var q_norm_scale = @as([head_dim]f32, @splat(0.0));
    var k_norm_scale = @as([head_dim]f32, @splat(0.0));
    var ffn_norm_scale = @as([n_embd]f32, @splat(0.0));
    var output_norm_scale = @as([n_embd]f32, @splat(0.0));

    for (0..n_embd) |idx_fill| {
        token_embedding[idx_fill] = (@as(f32, @floatFromInt((idx_fill * 7 + 3) % 29)) * 0.055) - 0.62;
        attn_norm_scale[idx_fill] = 0.82 + @as(f32, @floatFromInt((idx_fill * 5 + 1) % 9)) * 0.035;
        ffn_norm_scale[idx_fill] = 0.88 + @as(f32, @floatFromInt((idx_fill * 3 + 2) % 11)) * 0.028;
        output_norm_scale[idx_fill] = 0.91 + @as(f32, @floatFromInt((idx_fill * 4 + 5) % 13)) * 0.023;
    }
    for (0..head_dim) |idx_fill| {
        q_norm_scale[idx_fill] = 1.04 - @as(f32, @floatFromInt(idx_fill)) * 0.045;
        k_norm_scale[idx_fill] = 0.93 + @as(f32, @floatFromInt(idx_fill)) * 0.052;
    }

    var wq_data = @as([(n_embd * n_embd)]f32, @splat(0.0));
    var wk_data = @as([(n_embd * kv_embed)]f32, @splat(0.0));
    var wv_data = @as([(n_embd * kv_embed)]f32, @splat(0.0));
    var wo_data = @as([(n_embd * n_embd)]f32, @splat(0.0));
    var ffn_up_data = @as([(n_embd * ff_dim)]f32, @splat(0.0));
    var ffn_gate_data = @as([(n_embd * ff_dim)]f32, @splat(0.0));
    var ffn_down_data = @as([(ff_dim * n_embd)]f32, @splat(0.0));
    var output_data = @as([(n_embd * vocab)]f32, @splat(0.0));

    for (0..n_embd) |col| {
        for (0..n_embd) |row| {
            setMatrixValue(
                wq_data[0..],
                n_embd,
                row,
                col,
                (@as(f32, @floatFromInt((row * 9 + col * 7 + row * col * 3 + 5) % 37)) * 0.012) - 0.18,
            );
            setMatrixValue(
                wo_data[0..],
                n_embd,
                row,
                col,
                (@as(f32, @floatFromInt((row * 5 + col * 11 + row * col * 2 + 7) % 41)) * 0.011) - 0.16,
            );
        }
    }
    for (0..kv_embed) |col| {
        for (0..n_embd) |row| {
            setMatrixValue(
                wk_data[0..],
                n_embd,
                row,
                col,
                (@as(f32, @floatFromInt((row * 7 + col * 13 + row * col * 5 + 2) % 43)) * 0.013) - 0.2,
            );
            setMatrixValue(
                wv_data[0..],
                n_embd,
                row,
                col,
                (@as(f32, @floatFromInt((row * 11 + col * 3 + row * col * 7 + 4) % 47)) * 0.014) - 0.19,
            );
        }
    }
    for (0..ff_dim) |col| {
        for (0..n_embd) |row| {
            setMatrixValue(
                ffn_up_data[0..],
                n_embd,
                row,
                col,
                (@as(f32, @floatFromInt((row * 4 + col * 9 + row * col * 2 + 6) % 31)) * 0.018) - 0.22,
            );
            setMatrixValue(
                ffn_gate_data[0..],
                n_embd,
                row,
                col,
                (@as(f32, @floatFromInt((row * 6 + col * 5 + row * col * 4 + 1) % 29)) * 0.017) - 0.2,
            );
        }
    }
    for (0..n_embd) |col| {
        for (0..ff_dim) |row| {
            setMatrixValue(
                ffn_down_data[0..],
                ff_dim,
                row,
                col,
                (@as(f32, @floatFromInt((row * 8 + col * 3 + row * col * 5 + 8) % 35)) * 0.016) - 0.18,
            );
        }
    }
    for (0..vocab) |col| {
        for (0..n_embd) |row| {
            setMatrixValue(
                output_data[0..],
                n_embd,
                row,
                col,
                (@as(f32, @floatFromInt((row * 10 + col * 7 + row * col * 3 + 9) % 39)) * 0.015) - 0.17,
            );
        }
    }

    var initial_k_cache = @as([(kv_embed * n_ctx)]f32, @splat(0.0));
    var initial_v_cache = @as([(kv_embed * n_ctx)]f32, @splat(0.0));
    for (0..n_ctx) |row| {
        for (0..n_head_kv) |head_idx| {
            for (0..head_dim) |d| {
                const idx_flat = d + head_dim * head_idx + kv_embed * row;
                initial_k_cache[idx_flat] = (@as(f32, @floatFromInt((row * 6 + head_idx * 9 + d * 4 + 2) % 37)) * 0.029) - 0.38;
                initial_v_cache[idx_flat] = (@as(f32, @floatFromInt((row * 5 + head_idx * 7 + d * 6 + 3) % 41)) * 0.027) - 0.33;
            }
        }
    }

    var initial_k_cache_f16 = @as([(kv_embed * n_ctx)]f16, @splat(0.0));
    var initial_v_cache_f16 = @as([(kv_embed * n_ctx)]f16, @splat(0.0));
    for (initial_k_cache, 0..) |value, idx_fill| {
        initial_k_cache_f16[idx_fill] = @as(f16, @floatCast(value));
    }
    for (initial_v_cache, 0..) |value, idx_fill| {
        initial_v_cache_f16[idx_fill] = @as(f16, @floatCast(value));
    }

    const ggml_ctx = ggml.ggml_init(allocator, .{ .mem_size = 96 * 1024 * 1024, .no_alloc = false, .pool_allocator = null }) catch return error.SkipZigTest;
    defer ggml.ggml_free(ggml_ctx);

    const inpL = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, 1);
    const idx = ggml.ggml_new_tensor_1d(ggml_ctx, .I32, 1);
    const k_cache = ggml.ggml_new_tensor_3d(ggml_ctx, .F16, kv_embed, n_ctx, 1);
    const v_cache = ggml.ggml_new_tensor_3d(ggml_ctx, .F16, kv_embed, n_ctx, 1);
    const attn_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, n_embd);
    const wq = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, n_embd);
    const wk = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, kv_embed);
    const wv = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, kv_embed);
    const attn_q_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, head_dim);
    const attn_k_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, head_dim);
    const wo = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, n_embd);
    const ffn_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, n_embd);
    const ffn_up = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, ff_dim);
    const ffn_gate = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, ff_dim);
    const ffn_down = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, ff_dim, n_embd);
    const output_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, n_embd);
    const output = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, vocab);

    inpL.data = @ptrCast(@constCast(token_embedding[0..].ptr));
    idx.data = @ptrCast(@constCast(positions[0..].ptr));
    k_cache.data = @ptrCast(initial_k_cache_f16[0..].ptr);
    v_cache.data = @ptrCast(initial_v_cache_f16[0..].ptr);
    attn_norm.data = @ptrCast(@constCast(attn_norm_scale[0..].ptr));
    wq.data = @ptrCast(wq_data[0..].ptr);
    wk.data = @ptrCast(wk_data[0..].ptr);
    wv.data = @ptrCast(wv_data[0..].ptr);
    attn_q_norm.data = @ptrCast(@constCast(q_norm_scale[0..].ptr));
    attn_k_norm.data = @ptrCast(@constCast(k_norm_scale[0..].ptr));
    wo.data = @ptrCast(wo_data[0..].ptr);
    ffn_norm.data = @ptrCast(@constCast(ffn_norm_scale[0..].ptr));
    ffn_up.data = @ptrCast(ffn_up_data[0..].ptr);
    ffn_gate.data = @ptrCast(ffn_gate_data[0..].ptr);
    ffn_down.data = @ptrCast(ffn_down_data[0..].ptr);
    output_norm.data = @ptrCast(@constCast(output_norm_scale[0..].ptr));
    output.data = @ptrCast(output_data[0..].ptr);

    const attn_rms = try ggml_ctx.rms_norm(inpL, eps);
    const attn_normed = ggml.ggml_mul(ggml_ctx, attn_rms, attn_norm);

    var q_cur = ggml.ggml_mul_mat(ggml_ctx, wq, attn_normed);
    var k_cur = ggml.ggml_mul_mat(ggml_ctx, wk, attn_normed);
    const v_cur_raw = ggml.ggml_mul_mat(ggml_ctx, wv, attn_normed);

    q_cur = ggml.ggml_reshape_3d(ggml_ctx, q_cur, head_dim, n_head, 1);
    k_cur = ggml.ggml_reshape_3d(ggml_ctx, k_cur, head_dim, n_head_kv, 1);
    const v_cur = ggml.ggml_reshape_3d(ggml_ctx, v_cur_raw, head_dim, n_head_kv, 1);

    const q_rms = try ggml_ctx.rms_norm(q_cur, eps);
    const q_scaled = ggml.ggml_mul(ggml_ctx, q_rms, attn_q_norm);
    const q_rope = try ggml_ctx.rope_ext(q_scaled, idx, null, head_dim, rope_mode, n_ctx, 10000.0, 1.0, 0.0, 1.0, 32.0, 1.0);
    const q = ggml.ggml_permute(ggml_ctx, q_rope, 0, 2, 1, 3);

    const k_rms = try ggml_ctx.rms_norm(k_cur, eps);
    const k_scaled = ggml.ggml_mul(ggml_ctx, k_rms, attn_k_norm);
    const k_rope = try ggml_ctx.rope_ext(k_scaled, idx, null, head_dim, rope_mode, n_ctx, 10000.0, 1.0, 0.0, 1.0, 32.0, 1.0);

    const k_upd_cont = ggml.ggml_cont(ggml_ctx, k_rope);
    const v_upd_cont = ggml.ggml_cont(ggml_ctx, v_cur);
    const k_upd_flat = ggml.ggml_view_2d(ggml_ctx, k_upd_cont, kv_embed, 1, k_upd_cont.*.strides[2], 0);
    const v_upd_flat = ggml.ggml_view_2d(ggml_ctx, v_upd_cont, kv_embed, 1, v_upd_cont.*.strides[2], 0);
    const k_cache_upd_flat = ggml.ggml_set_rows(ggml_ctx, k_cache, k_upd_flat, idx);
    const v_cache_upd_flat = ggml.ggml_set_rows(ggml_ctx, v_cache, v_upd_flat, idx);

    const nb1 = head_dim * @sizeOf(f16);
    const nb2 = kv_embed * @sizeOf(f16);
    const nb3 = k_cache.*.strides[2];

    const k_cache_view = ggml.ggml_view_4d(ggml_ctx, k_cache_upd_flat, head_dim, n_head_kv, n_ctx, 1, nb1, nb2, nb3, 0);
    const v_cache_view = ggml.ggml_view_4d(ggml_ctx, v_cache_upd_flat, head_dim, n_head_kv, n_ctx, 1, nb1, nb2, nb3, 0);
    const k_seq = ggml.ggml_permute(ggml_ctx, k_cache_view, 0, 2, 1, 3);
    const v_seq = ggml.ggml_permute(ggml_ctx, v_cache_view, 0, 2, 1, 3);

    const kq = ggml.ggml_mul_mat(ggml_ctx, k_seq, q);
    kq.mul_mat_set_prec(.F32);
    const kq_scaled = ggml.ggml_scale(ggml_ctx, kq, 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim))));
    const masked = ggml.ggml_diag_mask_inf(ggml_ctx, kq_scaled, 0);
    const probs = ggml.ggml_soft_max(ggml_ctx, masked);
    const v_perm = ggml.ggml_permute(ggml_ctx, v_seq, 1, 0, 2, 3);
    const kqv = ggml.ggml_mul_mat(ggml_ctx, v_perm, probs);
    const out_perm = ggml.ggml_permute(ggml_ctx, kqv, 0, 2, 1, 3);
    const attn_out = ggml.ggml_cont_2d(ggml_ctx, out_perm, n_embd, 1);
    const attn_proj = ggml.ggml_mul_mat(ggml_ctx, wo, attn_out);

    const ffn_inp = ggml.ggml_add(ggml_ctx, attn_proj, inpL);
    const ffn_rms = try ggml_ctx.rms_norm(ffn_inp, eps);
    const ffn_normed = ggml.ggml_mul(ggml_ctx, ffn_rms, ffn_norm);
    const ffn_up_proj = ggml.ggml_mul_mat(ggml_ctx, ffn_up, ffn_normed);
    const ffn_gate_proj = ggml.ggml_mul_mat(ggml_ctx, ffn_gate, ffn_normed);
    const ffn_gate_act = try ggml_ctx.silu(ffn_gate_proj);
    const ffn_hidden = ggml.ggml_mul(ggml_ctx, ffn_up_proj, ffn_gate_act);
    const ffn_out = ggml.ggml_mul_mat(ggml_ctx, ffn_down, ffn_hidden);
    const layer_out = ggml.ggml_add(ggml_ctx, ffn_out, ffn_inp);
    const result_rms = try ggml_ctx.rms_norm(layer_out, eps);
    const result_norm = ggml.ggml_mul(ggml_ctx, result_rms, output_norm);
    const logits = ggml.ggml_mul_mat(ggml_ctx, output, result_norm);

    var cgraph = try ggml.ggml_cgraph.init(allocator, 512);
    defer cgraph.deinit(allocator);
    defer freeGraphBuffersForTest(allocator, &cgraph);
    try cgraph.build_forward_expand(logits);

    try allocateGraphBuffersForTest(allocator, buf_ctx, &cgraph);
    patchRuntimeOpParams(&cgraph, @intCast(n_past), @intCast(n_ctx));

    try backend_mod.backendGraphCompute(vk_backend, @ptrCast(&cgraph));

    const actual_attn_out = try readTensorF16OrF32AsF32(attn_out, buf_ctx);
    defer allocator.free(actual_attn_out);
    const actual_attn_proj = try readTensorF16OrF32AsF32(attn_proj, buf_ctx);
    defer allocator.free(actual_attn_proj);
    const actual_ffn_inp = try readTensorF16OrF32AsF32(ffn_inp, buf_ctx);
    defer allocator.free(actual_ffn_inp);
    const actual_ffn_out = try readTensorF16OrF32AsF32(ffn_out, buf_ctx);
    defer allocator.free(actual_ffn_out);
    const actual_result_norm = try readTensorF16OrF32AsF32(result_norm, buf_ctx);
    defer allocator.free(actual_result_norm);
    const actual_logits = try readTensorF16OrF32AsF32(logits, buf_ctx);
    defer allocator.free(actual_logits);
    const actual_k_cache = try readTensorF16AsF32(k_cache_upd_flat, buf_ctx);
    defer allocator.free(actual_k_cache);
    const actual_v_cache = try readTensorF16AsF32(v_cache_upd_flat, buf_ctx);
    defer allocator.free(actual_v_cache);

    const attn_normed_ref = try rmsNormReference(allocator, token_embedding[0..], attn_norm_scale[0..], eps);
    defer allocator.free(attn_normed_ref);
    const q_raw_ref = try projectVectorReference(allocator, wq_data[0..], n_embd, n_embd, attn_normed_ref);
    defer allocator.free(q_raw_ref);
    const k_raw_ref = try projectVectorReference(allocator, wk_data[0..], n_embd, kv_embed, attn_normed_ref);
    defer allocator.free(k_raw_ref);
    const v_raw_ref = try projectVectorReference(allocator, wv_data[0..], n_embd, kv_embed, attn_normed_ref);
    defer allocator.free(v_raw_ref);

    const expected_attn = try multiHeadNormedGqaDecodeReference(
        allocator,
        q_raw_ref,
        k_raw_ref,
        v_raw_ref,
        q_norm_scale[0..],
        k_norm_scale[0..],
        positions[0..],
        initial_k_cache[0..],
        initial_v_cache[0..],
        n_head,
        n_head_kv,
        n_past,
        n_ctx,
        eps,
        rope_mode,
    );
    defer allocator.free(expected_attn.output);
    defer allocator.free(expected_attn.k_cache);
    defer allocator.free(expected_attn.v_cache);

    const attn_proj_ref = try projectVectorReference(allocator, wo_data[0..], n_embd, n_embd, expected_attn.output);
    defer allocator.free(attn_proj_ref);

    var ffn_inp_ref = @as([n_embd]f32, @splat(0.0));
    for (0..n_embd) |idx_ref| {
        ffn_inp_ref[idx_ref] = token_embedding[idx_ref] + attn_proj_ref[idx_ref];
    }

    const ffn_normed_ref = try rmsNormReference(allocator, ffn_inp_ref[0..], ffn_norm_scale[0..], eps);
    defer allocator.free(ffn_normed_ref);
    const ffn_up_ref = try projectVectorReference(allocator, ffn_up_data[0..], n_embd, ff_dim, ffn_normed_ref);
    defer allocator.free(ffn_up_ref);
    const ffn_gate_ref = try projectVectorReference(allocator, ffn_gate_data[0..], n_embd, ff_dim, ffn_normed_ref);
    defer allocator.free(ffn_gate_ref);

    var ffn_gate_act_ref = @as([ff_dim]f32, @splat(0.0));
    var ffn_hidden_ref = @as([ff_dim]f32, @splat(0.0));
    for (0..ff_dim) |idx_ref| {
        ffn_gate_act_ref[idx_ref] = siluReference(ffn_gate_ref[idx_ref]);
        ffn_hidden_ref[idx_ref] = ffn_up_ref[idx_ref] * ffn_gate_act_ref[idx_ref];
    }

    const ffn_out_ref = try projectVectorReference(allocator, ffn_down_data[0..], ff_dim, n_embd, ffn_hidden_ref[0..]);
    defer allocator.free(ffn_out_ref);

    var layer_out_ref = @as([n_embd]f32, @splat(0.0));
    for (0..n_embd) |idx_ref| {
        layer_out_ref[idx_ref] = ffn_inp_ref[idx_ref] + ffn_out_ref[idx_ref];
    }

    const expected_embd = try rmsNormReference(allocator, layer_out_ref[0..], output_norm_scale[0..], eps);
    defer allocator.free(expected_embd);
    const expected_logits = try projectVectorReference(allocator, output_data[0..], n_embd, vocab, expected_embd);
    defer allocator.free(expected_logits);

    try expectSliceApproxEq("grouped full-block attn_out", actual_attn_out, expected_attn.output, 0.03);
    try expectSliceApproxEq("grouped full-block attn_proj", actual_attn_proj, attn_proj_ref, 0.03);
    try expectSliceApproxEq("grouped full-block ffn_inp", actual_ffn_inp, ffn_inp_ref[0..], 0.03);
    try expectSliceApproxEq("grouped full-block ffn_out", actual_ffn_out, ffn_out_ref, 0.03);
    try expectSliceApproxEq("grouped full-block result_norm", actual_result_norm, expected_embd, 0.03);
    try expectSliceApproxEq("grouped full-block logits", actual_logits, expected_logits, 0.04);
    try expectArgmaxMatches("grouped full-block next-token", actual_logits, expected_logits);
    try expectSliceApproxEq("grouped full-block k_cache", actual_k_cache, expected_attn.k_cache, 0.02);
    try expectSliceApproxEq("grouped full-block v_cache", actual_v_cache, expected_attn.v_cache, 0.001);
}

test "e2e: qwen3-style decode full block logits match reference" {
    if (e2eVerbose()) {
        std.debug.print("\n=== E2E: Qwen3-style decode full block logits match reference ===\n", .{});
    }

    const allocator = std.testing.allocator;

    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    _ = backend_mod.getRegistry(allocator) catch return error.SkipZigTest;
    defer backend_mod.deinitRegistry();

    if (!backend_mod.deviceSupportsOp(0, .rms_norm) or !backend_mod.deviceSupportsOp(0, .mul) or !backend_mod.deviceSupportsOp(0, .rope) or !backend_mod.deviceSupportsOp(0, .set_rows) or !backend_mod.deviceSupportsOp(0, .mul_mat) or !backend_mod.deviceSupportsOp(0, .diag_mask_inf) or !backend_mod.deviceSupportsOp(0, .soft_max) or !backend_mod.deviceSupportsOp(0, .scale) or !backend_mod.deviceSupportsOp(0, .add)) {
        return error.SkipZigTest;
    }

    if (buffer_context.getGlobalContext() == null) {
        const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
        buffer_context.initGlobalContext(allocator, dev) catch return error.SkipZigTest;
    }
    const buf_ctx = buffer_context.getGlobalContext() orelse return error.SkipZigTest;

    const vk_backend = backend_mod.backendVkInit(allocator, 0) catch return error.SkipZigTest;
    defer backend_mod.backendVkFree(allocator, vk_backend);

    const n_embd: usize = 8;
    const head_dim: usize = 4;
    const n_head: usize = 2;
    const ff_dim: usize = 4;
    const vocab: usize = 6;
    const n_ctx: usize = 4;
    const n_past: usize = 1;
    const eps: f32 = 1e-5;
    const rope_mode: i32 = 0;

    const positions = [_]i32{@intCast(n_past)};
    const token_embedding = [_]f32{ 0.8, -0.4, 0.2, 1.0, -0.3, 0.6, -0.7, 0.5 };
    const attn_norm_scale = [_]f32{ 1.0, 0.8, 1.1, 0.9, 0.95, 1.05, 0.85, 1.2 };
    const q_norm_scale = [_]f32{ 1.1, 0.9, 1.2, 0.8 };
    const k_norm_scale = [_]f32{ 0.7, 1.05, 0.95, 1.15 };
    const ffn_norm_scale = [_]f32{ 1.05, 0.95, 1.1, 0.9, 0.8, 1.2, 0.85, 1.15 };
    const output_norm_scale = [_]f32{ 0.9, 1.0, 1.1, 0.95, 1.05, 0.85, 1.15, 0.8 };

    var wq_data = @as([(n_embd * n_embd)]f32, @splat(0.0));
    setMatrixValue(wq_data[0..], n_embd, 0, 0, 1.0);
    setMatrixValue(wq_data[0..], n_embd, 1, 0, 0.2);
    setMatrixValue(wq_data[0..], n_embd, 0, 1, -0.1);
    setMatrixValue(wq_data[0..], n_embd, 1, 1, 0.9);
    setMatrixValue(wq_data[0..], n_embd, 2, 2, 1.1);
    setMatrixValue(wq_data[0..], n_embd, 3, 2, -0.05);
    setMatrixValue(wq_data[0..], n_embd, 2, 3, 0.15);
    setMatrixValue(wq_data[0..], n_embd, 3, 3, 0.85);
    setMatrixValue(wq_data[0..], n_embd, 4, 4, 0.95);
    setMatrixValue(wq_data[0..], n_embd, 5, 4, 0.1);
    setMatrixValue(wq_data[0..], n_embd, 4, 5, -0.2);
    setMatrixValue(wq_data[0..], n_embd, 5, 5, 0.8);
    setMatrixValue(wq_data[0..], n_embd, 6, 6, 1.05);
    setMatrixValue(wq_data[0..], n_embd, 7, 6, 0.12);
    setMatrixValue(wq_data[0..], n_embd, 6, 7, -0.08);
    setMatrixValue(wq_data[0..], n_embd, 7, 7, 0.9);

    var wk_data = @as([(n_embd * n_embd)]f32, @splat(0.0));
    setMatrixValue(wk_data[0..], n_embd, 0, 0, 0.85);
    setMatrixValue(wk_data[0..], n_embd, 1, 0, -0.15);
    setMatrixValue(wk_data[0..], n_embd, 0, 1, 0.05);
    setMatrixValue(wk_data[0..], n_embd, 1, 1, 1.0);
    setMatrixValue(wk_data[0..], n_embd, 2, 2, 0.9);
    setMatrixValue(wk_data[0..], n_embd, 3, 2, 0.2);
    setMatrixValue(wk_data[0..], n_embd, 2, 3, -0.1);
    setMatrixValue(wk_data[0..], n_embd, 3, 3, 0.75);
    setMatrixValue(wk_data[0..], n_embd, 4, 4, 0.8);
    setMatrixValue(wk_data[0..], n_embd, 5, 4, 0.18);
    setMatrixValue(wk_data[0..], n_embd, 4, 5, -0.12);
    setMatrixValue(wk_data[0..], n_embd, 5, 5, 0.92);
    setMatrixValue(wk_data[0..], n_embd, 6, 6, 0.88);
    setMatrixValue(wk_data[0..], n_embd, 7, 6, -0.22);
    setMatrixValue(wk_data[0..], n_embd, 6, 7, 0.14);
    setMatrixValue(wk_data[0..], n_embd, 7, 7, 0.83);

    var wv_data = @as([(n_embd * n_embd)]f32, @splat(0.0));
    setMatrixValue(wv_data[0..], n_embd, 0, 0, 0.7);
    setMatrixValue(wv_data[0..], n_embd, 1, 1, 1.1);
    setMatrixValue(wv_data[0..], n_embd, 2, 2, 0.6);
    setMatrixValue(wv_data[0..], n_embd, 3, 2, 0.2);
    setMatrixValue(wv_data[0..], n_embd, 2, 3, -0.15);
    setMatrixValue(wv_data[0..], n_embd, 3, 3, 0.95);
    setMatrixValue(wv_data[0..], n_embd, 4, 4, 0.9);
    setMatrixValue(wv_data[0..], n_embd, 5, 5, 0.75);
    setMatrixValue(wv_data[0..], n_embd, 6, 6, 1.0);
    setMatrixValue(wv_data[0..], n_embd, 7, 6, -0.1);
    setMatrixValue(wv_data[0..], n_embd, 6, 7, 0.25);
    setMatrixValue(wv_data[0..], n_embd, 7, 7, 0.8);

    var wo_data = @as([(n_embd * n_embd)]f32, @splat(0.0));
    setMatrixValue(wo_data[0..], n_embd, 0, 0, 1.0);
    setMatrixValue(wo_data[0..], n_embd, 4, 0, 0.25);
    setMatrixValue(wo_data[0..], n_embd, 1, 1, 0.8);
    setMatrixValue(wo_data[0..], n_embd, 5, 1, -0.2);
    setMatrixValue(wo_data[0..], n_embd, 2, 2, 1.1);
    setMatrixValue(wo_data[0..], n_embd, 6, 2, 0.15);
    setMatrixValue(wo_data[0..], n_embd, 3, 3, 0.9);
    setMatrixValue(wo_data[0..], n_embd, 7, 3, -0.1);
    setMatrixValue(wo_data[0..], n_embd, 0, 4, -0.3);
    setMatrixValue(wo_data[0..], n_embd, 4, 4, 0.7);
    setMatrixValue(wo_data[0..], n_embd, 1, 5, 0.2);
    setMatrixValue(wo_data[0..], n_embd, 5, 5, 1.0);
    setMatrixValue(wo_data[0..], n_embd, 2, 6, -0.25);
    setMatrixValue(wo_data[0..], n_embd, 6, 6, 0.85);
    setMatrixValue(wo_data[0..], n_embd, 3, 7, 0.4);
    setMatrixValue(wo_data[0..], n_embd, 7, 7, 0.75);

    var ffn_up_data = @as([(n_embd * ff_dim)]f32, @splat(0.0));
    setMatrixValue(ffn_up_data[0..], n_embd, 0, 0, 0.6);
    setMatrixValue(ffn_up_data[0..], n_embd, 4, 0, -0.2);
    setMatrixValue(ffn_up_data[0..], n_embd, 1, 1, 0.5);
    setMatrixValue(ffn_up_data[0..], n_embd, 5, 1, 0.1);
    setMatrixValue(ffn_up_data[0..], n_embd, 2, 2, -0.4);
    setMatrixValue(ffn_up_data[0..], n_embd, 6, 2, 0.3);
    setMatrixValue(ffn_up_data[0..], n_embd, 3, 3, 0.7);
    setMatrixValue(ffn_up_data[0..], n_embd, 7, 3, -0.15);

    var ffn_gate_data = @as([(n_embd * ff_dim)]f32, @splat(0.0));
    setMatrixValue(ffn_gate_data[0..], n_embd, 0, 0, 0.25);
    setMatrixValue(ffn_gate_data[0..], n_embd, 4, 0, 0.1);
    setMatrixValue(ffn_gate_data[0..], n_embd, 1, 1, -0.35);
    setMatrixValue(ffn_gate_data[0..], n_embd, 5, 1, 0.2);
    setMatrixValue(ffn_gate_data[0..], n_embd, 2, 2, 0.4);
    setMatrixValue(ffn_gate_data[0..], n_embd, 6, 2, -0.25);
    setMatrixValue(ffn_gate_data[0..], n_embd, 3, 3, 0.3);
    setMatrixValue(ffn_gate_data[0..], n_embd, 7, 3, 0.15);

    var ffn_down_data = @as([(ff_dim * n_embd)]f32, @splat(0.0));
    setMatrixValue(ffn_down_data[0..], ff_dim, 0, 0, 0.5);
    setMatrixValue(ffn_down_data[0..], ff_dim, 1, 0, -0.1);
    setMatrixValue(ffn_down_data[0..], ff_dim, 1, 1, 0.45);
    setMatrixValue(ffn_down_data[0..], ff_dim, 2, 2, 0.55);
    setMatrixValue(ffn_down_data[0..], ff_dim, 2, 3, 0.1);
    setMatrixValue(ffn_down_data[0..], ff_dim, 3, 3, 0.4);
    setMatrixValue(ffn_down_data[0..], ff_dim, 0, 4, -0.2);
    setMatrixValue(ffn_down_data[0..], ff_dim, 3, 4, 0.25);
    setMatrixValue(ffn_down_data[0..], ff_dim, 1, 5, 0.35);
    setMatrixValue(ffn_down_data[0..], ff_dim, 2, 5, -0.15);
    setMatrixValue(ffn_down_data[0..], ff_dim, 2, 6, 0.2);
    setMatrixValue(ffn_down_data[0..], ff_dim, 3, 6, 0.3);
    setMatrixValue(ffn_down_data[0..], ff_dim, 0, 7, 0.1);
    setMatrixValue(ffn_down_data[0..], ff_dim, 3, 7, -0.4);

    var output_data = @as([(n_embd * vocab)]f32, @splat(0.0));
    setMatrixValue(output_data[0..], n_embd, 0, 0, 1.0);
    setMatrixValue(output_data[0..], n_embd, 4, 0, 0.2);
    setMatrixValue(output_data[0..], n_embd, 1, 1, 0.85);
    setMatrixValue(output_data[0..], n_embd, 5, 1, -0.25);
    setMatrixValue(output_data[0..], n_embd, 2, 2, 0.9);
    setMatrixValue(output_data[0..], n_embd, 6, 2, 0.3);
    setMatrixValue(output_data[0..], n_embd, 3, 3, 1.1);
    setMatrixValue(output_data[0..], n_embd, 7, 3, -0.15);
    setMatrixValue(output_data[0..], n_embd, 0, 4, -0.2);
    setMatrixValue(output_data[0..], n_embd, 2, 4, 0.35);
    setMatrixValue(output_data[0..], n_embd, 4, 4, 0.5);
    setMatrixValue(output_data[0..], n_embd, 1, 5, 0.4);
    setMatrixValue(output_data[0..], n_embd, 3, 5, -0.3);
    setMatrixValue(output_data[0..], n_embd, 5, 5, 0.45);

    var initial_k_cache = @as([(n_embd * n_ctx)]f32, @splat(0.0));
    var initial_v_cache = @as([(n_embd * n_ctx)]f32, @splat(0.0));
    const head0_k = [_]f32{ 0.35, -0.25, 0.5, -0.15 };
    const head1_k = [_]f32{ -0.2, 0.45, 0.1, -0.35 };
    const head0_v = [_]f32{ 0.2, -0.1, 0.4, 0.3 };
    const head1_v = [_]f32{ -0.5, 0.25, -0.2, 0.15 };
    for (0..head_dim) |d| {
        initial_k_cache[d] = head0_k[d];
        initial_k_cache[head_dim + d] = head1_k[d];
        initial_v_cache[d] = head0_v[d];
        initial_v_cache[head_dim + d] = head1_v[d];
    }

    var initial_k_cache_f16 = @as([(n_embd * n_ctx)]f16, @splat(0.0));
    var initial_v_cache_f16 = @as([(n_embd * n_ctx)]f16, @splat(0.0));
    for (initial_k_cache, 0..) |value, idx| {
        initial_k_cache_f16[idx] = @as(f16, @floatCast(value));
    }
    for (initial_v_cache, 0..) |value, idx| {
        initial_v_cache_f16[idx] = @as(f16, @floatCast(value));
    }

    const ggml_ctx = ggml.ggml_init(allocator, .{ .mem_size = 64 * 1024 * 1024, .no_alloc = false, .pool_allocator = null }) catch return error.SkipZigTest;
    defer ggml.ggml_free(ggml_ctx);

    const inpL = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, 1);
    const idx = ggml.ggml_new_tensor_1d(ggml_ctx, .I32, 1);
    const k_cache = ggml.ggml_new_tensor_3d(ggml_ctx, .F16, n_embd, n_ctx, 1);
    const v_cache = ggml.ggml_new_tensor_3d(ggml_ctx, .F16, n_embd, n_ctx, 1);
    const attn_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, n_embd);
    const wq = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, n_embd);
    const wk = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, n_embd);
    const wv = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, n_embd);
    const attn_q_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, head_dim);
    const attn_k_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, head_dim);
    const wo = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, n_embd);
    const ffn_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, n_embd);
    const ffn_up = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, ff_dim);
    const ffn_gate = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, ff_dim);
    const ffn_down = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, ff_dim, n_embd);
    const output_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, n_embd);
    const output = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, vocab);

    inpL.data = @ptrCast(@constCast(token_embedding[0..].ptr));
    idx.data = @ptrCast(@constCast(positions[0..].ptr));
    k_cache.data = @ptrCast(initial_k_cache_f16[0..].ptr);
    v_cache.data = @ptrCast(initial_v_cache_f16[0..].ptr);
    attn_norm.data = @ptrCast(@constCast(attn_norm_scale[0..].ptr));
    wq.data = @ptrCast(wq_data[0..].ptr);
    wk.data = @ptrCast(wk_data[0..].ptr);
    wv.data = @ptrCast(wv_data[0..].ptr);
    attn_q_norm.data = @ptrCast(@constCast(q_norm_scale[0..].ptr));
    attn_k_norm.data = @ptrCast(@constCast(k_norm_scale[0..].ptr));
    wo.data = @ptrCast(wo_data[0..].ptr);
    ffn_norm.data = @ptrCast(@constCast(ffn_norm_scale[0..].ptr));
    ffn_up.data = @ptrCast(ffn_up_data[0..].ptr);
    ffn_gate.data = @ptrCast(ffn_gate_data[0..].ptr);
    ffn_down.data = @ptrCast(ffn_down_data[0..].ptr);
    output_norm.data = @ptrCast(@constCast(output_norm_scale[0..].ptr));
    output.data = @ptrCast(output_data[0..].ptr);

    const attn_rms = try ggml_ctx.rms_norm(inpL, eps);
    const attn_normed = ggml.ggml_mul(ggml_ctx, attn_rms, attn_norm);

    var q_cur = ggml.ggml_mul_mat(ggml_ctx, wq, attn_normed);
    var k_cur = ggml.ggml_mul_mat(ggml_ctx, wk, attn_normed);
    const v_cur_raw = ggml.ggml_mul_mat(ggml_ctx, wv, attn_normed);

    q_cur = ggml.ggml_reshape_3d(ggml_ctx, q_cur, head_dim, n_head, 1);
    k_cur = ggml.ggml_reshape_3d(ggml_ctx, k_cur, head_dim, n_head, 1);
    const v_cur = ggml.ggml_reshape_3d(ggml_ctx, v_cur_raw, head_dim, n_head, 1);

    const q_rms = try ggml_ctx.rms_norm(q_cur, eps);
    const q_scaled = ggml.ggml_mul(ggml_ctx, q_rms, attn_q_norm);
    const q_rope = try ggml_ctx.rope_ext(q_scaled, idx, null, head_dim, rope_mode, n_ctx, 10000.0, 1.0, 0.0, 1.0, 32.0, 1.0);
    const q = ggml.ggml_permute(ggml_ctx, q_rope, 0, 2, 1, 3);

    const k_rms = try ggml_ctx.rms_norm(k_cur, eps);
    const k_scaled = ggml.ggml_mul(ggml_ctx, k_rms, attn_k_norm);
    const k_rope = try ggml_ctx.rope_ext(k_scaled, idx, null, head_dim, rope_mode, n_ctx, 10000.0, 1.0, 0.0, 1.0, 32.0, 1.0);

    const k_upd_cont = ggml.ggml_cont(ggml_ctx, k_rope);
    const v_upd_cont = ggml.ggml_cont(ggml_ctx, v_cur);
    const k_upd_flat = ggml.ggml_view_2d(ggml_ctx, k_upd_cont, n_embd, 1, k_upd_cont.*.strides[2], 0);
    const v_upd_flat = ggml.ggml_view_2d(ggml_ctx, v_upd_cont, n_embd, 1, v_upd_cont.*.strides[2], 0);
    const k_cache_upd_flat = ggml.ggml_set_rows(ggml_ctx, k_cache, k_upd_flat, idx);
    const v_cache_upd_flat = ggml.ggml_set_rows(ggml_ctx, v_cache, v_upd_flat, idx);

    const nb1 = head_dim * @sizeOf(f16);
    const nb2 = n_embd * @sizeOf(f16);
    const nb3 = k_cache.*.strides[2];

    const k_cache_view = ggml.ggml_view_4d(ggml_ctx, k_cache_upd_flat, head_dim, n_head, n_ctx, 1, nb1, nb2, nb3, 0);
    const v_cache_view = ggml.ggml_view_4d(ggml_ctx, v_cache_upd_flat, head_dim, n_head, n_ctx, 1, nb1, nb2, nb3, 0);
    const k_seq = ggml.ggml_permute(ggml_ctx, k_cache_view, 0, 2, 1, 3);
    const v_seq = ggml.ggml_permute(ggml_ctx, v_cache_view, 0, 2, 1, 3);

    const kq = ggml.ggml_mul_mat(ggml_ctx, k_seq, q);
    kq.mul_mat_set_prec(.F32);
    const kq_scaled = ggml.ggml_scale(ggml_ctx, kq, 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim))));
    const masked = ggml.ggml_diag_mask_inf(ggml_ctx, kq_scaled, 0);
    const probs = ggml.ggml_soft_max(ggml_ctx, masked);
    const v_perm = ggml.ggml_permute(ggml_ctx, v_seq, 1, 0, 2, 3);
    const kqv = ggml.ggml_mul_mat(ggml_ctx, v_perm, probs);
    const out_perm = ggml.ggml_permute(ggml_ctx, kqv, 0, 2, 1, 3);
    const attn_out = ggml.ggml_cont_2d(ggml_ctx, out_perm, n_embd, 1);
    const attn_proj = ggml.ggml_mul_mat(ggml_ctx, wo, attn_out);

    const ffn_inp = ggml.ggml_add(ggml_ctx, attn_proj, inpL);
    const ffn_rms = try ggml_ctx.rms_norm(ffn_inp, eps);
    const ffn_normed = ggml.ggml_mul(ggml_ctx, ffn_rms, ffn_norm);
    const ffn_up_proj = ggml.ggml_mul_mat(ggml_ctx, ffn_up, ffn_normed);
    const ffn_gate_proj = ggml.ggml_mul_mat(ggml_ctx, ffn_gate, ffn_normed);
    const ffn_gate_act = try ggml_ctx.silu(ffn_gate_proj);
    const ffn_hidden = ggml.ggml_mul(ggml_ctx, ffn_up_proj, ffn_gate_act);
    const ffn_out = ggml.ggml_mul_mat(ggml_ctx, ffn_down, ffn_hidden);
    const layer_out = ggml.ggml_add(ggml_ctx, ffn_out, ffn_inp);
    const result_rms = try ggml_ctx.rms_norm(layer_out, eps);
    const result_norm = ggml.ggml_mul(ggml_ctx, result_rms, output_norm);
    const logits = ggml.ggml_mul_mat(ggml_ctx, output, result_norm);

    var cgraph = try ggml.ggml_cgraph.init(allocator, 512);
    defer cgraph.deinit(allocator);
    defer freeGraphBuffersForTest(allocator, &cgraph);
    try cgraph.build_forward_expand(logits);

    try allocateGraphBuffersForTest(allocator, buf_ctx, &cgraph);
    patchRuntimeOpParams(&cgraph, @intCast(n_past), @intCast(n_ctx));

    try backend_mod.backendGraphCompute(vk_backend, @ptrCast(&cgraph));

    const actual_k_upd_flat = try readTensorF16OrF32AsF32(k_upd_flat, buf_ctx);
    defer allocator.free(actual_k_upd_flat);
    const actual_v_upd_flat = try readTensorF16OrF32AsF32(v_upd_flat, buf_ctx);
    defer allocator.free(actual_v_upd_flat);
    const actual_q_rope = try readTensorF16OrF32AsF32(q_rope, buf_ctx);
    defer allocator.free(actual_q_rope);
    const actual_k_rope = try readTensorF16OrF32AsF32(k_rope, buf_ctx);
    defer allocator.free(actual_k_rope);
    const actual_kqv = try readTensorF16OrF32AsF32(kqv, buf_ctx);
    defer allocator.free(actual_kqv);
    const actual_attn_out = try readTensorF16OrF32AsF32(attn_out, buf_ctx);
    defer allocator.free(actual_attn_out);
    const actual_attn_proj = try readTensorF16OrF32AsF32(attn_proj, buf_ctx);
    defer allocator.free(actual_attn_proj);
    const actual_ffn_inp = try readTensorF16OrF32AsF32(ffn_inp, buf_ctx);
    defer allocator.free(actual_ffn_inp);
    const actual_ffn_rms = try readTensorF16OrF32AsF32(ffn_rms, buf_ctx);
    defer allocator.free(actual_ffn_rms);
    const actual_ffn_normed = try readTensorF16OrF32AsF32(ffn_normed, buf_ctx);
    defer allocator.free(actual_ffn_normed);
    const actual_ffn_up_proj = try readTensorF16OrF32AsF32(ffn_up_proj, buf_ctx);
    defer allocator.free(actual_ffn_up_proj);
    const actual_ffn_gate_proj = try readTensorF16OrF32AsF32(ffn_gate_proj, buf_ctx);
    defer allocator.free(actual_ffn_gate_proj);
    const actual_ffn_gate_act = try readTensorF16OrF32AsF32(ffn_gate_act, buf_ctx);
    defer allocator.free(actual_ffn_gate_act);
    const actual_ffn_hidden = try readTensorF16OrF32AsF32(ffn_hidden, buf_ctx);
    defer allocator.free(actual_ffn_hidden);
    const actual_ffn_out = try readTensorF16OrF32AsF32(ffn_out, buf_ctx);
    defer allocator.free(actual_ffn_out);
    const actual_layer_out = try readTensorF16OrF32AsF32(layer_out, buf_ctx);
    defer allocator.free(actual_layer_out);
    const actual_result_rms = try readTensorF16OrF32AsF32(result_rms, buf_ctx);
    defer allocator.free(actual_result_rms);
    const actual_embd = try readTensorF16OrF32AsF32(result_norm, buf_ctx);
    defer allocator.free(actual_embd);
    const actual_logits = try readTensorF16OrF32AsF32(logits, buf_ctx);
    defer allocator.free(actual_logits);
    const actual_k_cache = try readTensorF16AsF32(k_cache_upd_flat, buf_ctx);
    defer allocator.free(actual_k_cache);
    const actual_v_cache = try readTensorF16AsF32(v_cache_upd_flat, buf_ctx);
    defer allocator.free(actual_v_cache);

    const attn_normed_ref = try rmsNormReference(allocator, token_embedding[0..], attn_norm_scale[0..], eps);
    defer allocator.free(attn_normed_ref);
    const q_raw = try projectVectorReference(allocator, wq_data[0..], n_embd, n_embd, attn_normed_ref);
    defer allocator.free(q_raw);
    const k_raw = try projectVectorReference(allocator, wk_data[0..], n_embd, n_embd, attn_normed_ref);
    defer allocator.free(k_raw);
    const v_raw = try projectVectorReference(allocator, wv_data[0..], n_embd, n_embd, attn_normed_ref);
    defer allocator.free(v_raw);

    var expected_k_cache = initial_k_cache;
    var expected_v_cache = initial_v_cache;
    roundTripSliceThroughF16(expected_k_cache[0..]);
    roundTripSliceThroughF16(expected_v_cache[0..]);

    var attn_concat = @as([n_embd]f32, @splat(0.0));
    var expected_q_rope = @as([n_embd]f32, @splat(0.0));
    var expected_k_rope = @as([n_embd]f32, @splat(0.0));
    for (0..n_head) |head_idx| {
        const head_off = head_idx * head_dim;

        const q_head = try normMulRopeReferenceSingleHead(
            allocator,
            q_raw[head_off .. head_off + head_dim],
            q_norm_scale[0..],
            positions[0..],
            head_dim,
            eps,
            rope_mode,
        );
        defer allocator.free(q_head);
        @memcpy(expected_q_rope[head_off .. head_off + head_dim], q_head[0..head_dim]);

        const k_head = try normMulRopeReferenceSingleHead(
            allocator,
            k_raw[head_off .. head_off + head_dim],
            k_norm_scale[0..],
            positions[0..],
            head_dim,
            eps,
            rope_mode,
        );
        defer allocator.free(k_head);
        @memcpy(expected_k_rope[head_off .. head_off + head_dim], k_head[0..head_dim]);

        const v_head = try allocator.dupe(f32, v_raw[head_off .. head_off + head_dim]);
        defer allocator.free(v_head);

        roundTripSliceThroughF16(k_head);
        roundTripSliceThroughF16(v_head);

        try writeCacheRowsForHead(expected_k_cache[0..], head_dim, n_head, head_idx, k_head, positions[0..]);
        try writeCacheRowsForHead(expected_v_cache[0..], head_dim, n_head, head_idx, v_head, positions[0..]);

        const k_cache_head = try extractCacheRowsForHead(allocator, expected_k_cache[0..], head_dim, n_head, head_idx);
        defer allocator.free(k_cache_head);
        const v_cache_head = try extractCacheRowsForHead(allocator, expected_v_cache[0..], head_dim, n_head, head_idx);
        defer allocator.free(v_cache_head);

        const head_out = try attentionReferenceSingleHead(
            allocator,
            q_head,
            k_cache_head,
            v_cache_head,
            head_dim,
            1,
            n_ctx,
            n_past,
        );
        defer allocator.free(head_out);

        @memcpy(attn_concat[head_off .. head_off + head_dim], head_out[0..head_dim]);
    }

    const attn_proj_ref = try projectVectorReference(allocator, wo_data[0..], n_embd, n_embd, attn_concat[0..]);
    defer allocator.free(attn_proj_ref);

    var ffn_inp_ref = @as([n_embd]f32, @splat(0.0));
    for (0..n_embd) |idx_ref| {
        ffn_inp_ref[idx_ref] = token_embedding[idx_ref] + attn_proj_ref[idx_ref];
    }

    const ffn_rms_ref = try rmsNormReference(allocator, ffn_inp_ref[0..], null, eps);
    defer allocator.free(ffn_rms_ref);
    const ffn_normed_ref = try rmsNormReference(allocator, ffn_inp_ref[0..], ffn_norm_scale[0..], eps);
    defer allocator.free(ffn_normed_ref);
    const ffn_up_ref = try projectVectorReference(allocator, ffn_up_data[0..], n_embd, ff_dim, ffn_normed_ref);
    defer allocator.free(ffn_up_ref);
    const ffn_gate_ref = try projectVectorReference(allocator, ffn_gate_data[0..], n_embd, ff_dim, ffn_normed_ref);
    defer allocator.free(ffn_gate_ref);

    var ffn_gate_act_ref = @as([ff_dim]f32, @splat(0.0));
    var ffn_hidden_ref = @as([ff_dim]f32, @splat(0.0));
    for (0..ff_dim) |idx_ref| {
        ffn_gate_act_ref[idx_ref] = siluReference(ffn_gate_ref[idx_ref]);
        ffn_hidden_ref[idx_ref] = ffn_up_ref[idx_ref] * ffn_gate_act_ref[idx_ref];
    }

    const ffn_out_ref = try projectVectorReference(allocator, ffn_down_data[0..], ff_dim, n_embd, ffn_hidden_ref[0..]);
    defer allocator.free(ffn_out_ref);

    var layer_out_ref = @as([n_embd]f32, @splat(0.0));
    for (0..n_embd) |idx_ref| {
        layer_out_ref[idx_ref] = ffn_inp_ref[idx_ref] + ffn_out_ref[idx_ref];
    }

    const result_rms_ref = try rmsNormReference(allocator, layer_out_ref[0..], null, eps);
    defer allocator.free(result_rms_ref);
    const expected_embd = try rmsNormReference(allocator, layer_out_ref[0..], output_norm_scale[0..], eps);
    defer allocator.free(expected_embd);
    const expected_logits = try projectVectorReference(allocator, output_data[0..], n_embd, vocab, expected_embd);
    defer allocator.free(expected_logits);

    try expectSliceApproxEq("full-block q_rope", actual_q_rope, expected_q_rope[0..], 0.02);
    try expectSliceApproxEq("full-block k_rope", actual_k_rope, expected_k_rope[0..], 0.02);
    try expectSliceApproxEq("full-block k_upd_flat", actual_k_upd_flat, expected_k_rope[0..], 0.02);
    try expectSliceApproxEq("full-block v_upd_flat", actual_v_upd_flat, v_raw, 0.02);
    try expectSliceApproxEq("full-block k_cache", actual_k_cache, expected_k_cache[0..], 0.02);
    try expectSliceApproxEq("full-block v_cache", actual_v_cache, expected_v_cache[0..], 0.001);
    try expectSliceApproxEq("full-block kqv", actual_kqv, attn_concat[0..], 0.02);
    try expectSliceApproxEq("full-block attn_out", actual_attn_out, attn_concat[0..], 0.02);
    try expectSliceApproxEq("full-block attn_proj", actual_attn_proj, attn_proj_ref, 0.02);
    try expectSliceApproxEq("full-block ffn_inp", actual_ffn_inp, ffn_inp_ref[0..], 0.02);
    try expectSliceApproxEq("full-block ffn_rms", actual_ffn_rms, ffn_rms_ref, 0.02);
    try expectSliceApproxEq("full-block ffn_normed", actual_ffn_normed, ffn_normed_ref, 0.02);
    try expectSliceApproxEq("full-block ffn_up_proj", actual_ffn_up_proj, ffn_up_ref, 0.02);
    try expectSliceApproxEq("full-block ffn_gate_proj", actual_ffn_gate_proj, ffn_gate_ref, 0.02);
    try expectSliceApproxEq("full-block ffn_gate_act", actual_ffn_gate_act, ffn_gate_act_ref[0..], 0.02);
    try expectSliceApproxEq("full-block ffn_hidden", actual_ffn_hidden, ffn_hidden_ref[0..], 0.02);
    try expectSliceApproxEq("full-block ffn_out", actual_ffn_out, ffn_out_ref, 0.02);
    try expectSliceApproxEq("full-block layer_out", actual_layer_out, layer_out_ref[0..], 0.02);
    try expectSliceApproxEq("full-block result_rms", actual_result_rms, result_rms_ref, 0.02);
    try expectSliceApproxEq("full-block result_norm", actual_embd, expected_embd, 0.02);
    try expectSliceApproxEq("full-block logits", actual_logits, expected_logits, 0.03);
    try expectArgmaxMatches("qwen3 full-block next-token", actual_logits, expected_logits);
}

test "e2e: backendGraphCompute MUL_MAT uses p021 f16->f32 mat-vec correctly" {
    if (e2eVerbose()) {
        std.debug.print("\n=== E2E: backendGraphCompute MUL_MAT p021 (F16 A, F32 B, F32 D) ===\n", .{});
    }

    const allocator = std.testing.allocator;

    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    _ = backend_mod.getRegistry(allocator) catch return error.SkipZigTest;
    defer backend_mod.deinitRegistry();

    if (!backend_mod.deviceSupportsOp(0, .mul_mat)) {
        return error.SkipZigTest;
    }

    if (buffer_context.getGlobalContext() == null) {
        const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
        buffer_context.initGlobalContext(allocator, dev) catch return error.SkipZigTest;
    }
    const buf_ctx = buffer_context.getGlobalContext() orelse return error.SkipZigTest;

    const ggml_ctx = ggml.ggml_init(allocator, .{ .mem_size = 64 * 1024 * 1024, .no_alloc = false, .pool_allocator = null }) catch return error.SkipZigTest;
    defer ggml.ggml_free(ggml_ctx);

    // Shape mimics attention p021 path:
    // - A_cur: [K, ch_x, M]
    // - A:     permute(A_cur, 0,2,1,3) -> [K, M, ch_x]
    // - B_cur: [K, ch_y, 1]
    // - B:     permute(B_cur, 0,2,1,3) -> [K, 1, ch_y]
    // - D:     A^T * B -> [M, 1, ch_y]
    const K: i64 = 128;
    const M: i64 = 64;
    const ch_x: i64 = 2;
    const ch_y: i64 = 2;

    const a_cur = ggml.ggml_new_tensor_3d(ggml_ctx, .F16, K, ch_x, M);
    const b_cur = ggml.ggml_new_tensor_3d(ggml_ctx, .F32, K, ch_y, 1);

    const host_a = try allocator.alloc(f16, @intCast(K * ch_x * M));
    defer allocator.free(host_a);
    const host_b = try allocator.alloc(f32, @intCast(K * ch_y));
    defer allocator.free(host_b);

    // Fill A with deterministic non-trivial values.
    // Indexing for a_cur: [k + K*cx + K*ch_x*m]
    for (0..@as(usize, @intCast(M))) |m| {
        for (0..@as(usize, @intCast(ch_x))) |cx| {
            for (0..@as(usize, @intCast(K))) |k| {
                const idx: usize = k + @as(usize, @intCast(K)) * cx + @as(usize, @intCast(K * ch_x)) * m;
                const v: f32 = (@as(f32, @floatFromInt((k % 17) + 1)) * 0.01) +
                    (@as(f32, @floatFromInt(cx)) * 0.1) +
                    (@as(f32, @floatFromInt(m % 7)) * 0.001);
                host_a[idx] = @as(f16, @floatCast(v));
            }
        }
    }

    // Fill B with deterministic values.
    // Indexing for b_cur: [k + K*cy]
    for (0..@as(usize, @intCast(ch_y))) |cy| {
        for (0..@as(usize, @intCast(K))) |k| {
            const idx: usize = k + @as(usize, @intCast(K)) * cy;
            host_b[idx] = (@as(f32, @floatFromInt((k % 13) + 1)) * 0.02) + (@as(f32, @floatFromInt(cy)) * 0.05);
        }
    }

    a_cur.data = @ptrCast(host_a.ptr);
    b_cur.data = @ptrCast(host_b.ptr);

    const a = ggml.ggml_permute(ggml_ctx, a_cur, 0, 2, 1, 3);
    const b = ggml.ggml_permute(ggml_ctx, b_cur, 0, 2, 1, 3);

    const out = ggml.ggml_mul_mat(ggml_ctx, a, b);
    out.mul_mat_set_prec(.F32);

    _ = try buf_ctx.allocateAndUpload(a_cur);
    _ = try buf_ctx.allocateAndUpload(b_cur);
    _ = try buf_ctx.allocateForTensor(a);
    _ = try buf_ctx.allocateForTensor(b);
    _ = try buf_ctx.allocateForTensor(out);

    var cgraph = try ggml.ggml_cgraph.init(allocator, 64);
    defer cgraph.deinit(allocator);
    try cgraph.build_forward_expand(out);

    // Force p021 selection for this test run.
    // If the fastpath is not selected, the result should still be correct; but this
    // helps keep coverage on the intended kernel.
    _ = setenv("GGML_CHECK_P021", "1", 1);
    defer _ = unsetenv("GGML_CHECK_P021");

    const vk_backend = backend_mod.backendVkInit(allocator, 0) catch return error.SkipZigTest;
    defer backend_mod.backendVkFree(allocator, vk_backend);
    try backend_mod.backendGraphCompute(vk_backend, @ptrCast(&cgraph));

    const result = try readTensorF32(out, buf_ctx);
    defer allocator.free(result);

    // CPU reference: out[m, 0, cy] = sum_k A[k, m, cx] * B[k, 0, cy]
    // where cx = cy (gqa=1 in this test).
    const K_usize: usize = @intCast(K);
    const M_usize: usize = @intCast(M);
    const chx_usize: usize = @intCast(ch_x);
    const chy_usize: usize = @intCast(ch_y);
    std.debug.assert(chx_usize == chy_usize);

    for (0..chy_usize) |cy| {
        const cx: usize = cy;
        for (0..M_usize) |m| {
            var acc: f32 = 0;
            for (0..K_usize) |k| {
                const a_idx: usize = k + K_usize * cx + (K_usize * chx_usize) * m;
                const b_idx: usize = k + K_usize * cy;
                acc += @as(f32, host_a[a_idx]) * host_b[b_idx];
            }

            // ggml output is laid out with ne0=M, ne1=1, ne2=ch_y.
            const out_idx: usize = m + M_usize * 0 + (M_usize * 1) * cy;
            try std.testing.expectApproxEqAbs(acc, result[out_idx], 1e-2);
        }
    }
}

test "e2e: backendGraphCompute MUL_MAT_ID single-expert route matches reference" {
    if (e2eVerbose()) {
        std.debug.print("\n=== E2E: backendGraphCompute MUL_MAT_ID single-expert route ===\n", .{});
    }

    const allocator = std.testing.allocator;

    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    _ = backend_mod.getRegistry(allocator) catch return error.SkipZigTest;
    defer backend_mod.deinitRegistry();

    if (!backend_mod.deviceSupportsOp(0, .mul_mat_id)) {
        return error.SkipZigTest;
    }

    if (buffer_context.getGlobalContext() == null) {
        const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
        buffer_context.initGlobalContext(allocator, dev) catch return error.SkipZigTest;
    }
    const buf_ctx = buffer_context.getGlobalContext() orelse return error.SkipZigTest;

    const ggml_ctx = ggml.ggml_init(allocator, .{ .mem_size = 16 * 1024 * 1024, .no_alloc = false, .pool_allocator = null }) catch return error.SkipZigTest;
    defer ggml.ggml_free(ggml_ctx);

    const K: i64 = 4;
    const M: i64 = 3;
    const N: i64 = 2;
    const expert_count: i64 = 2;
    const expert_slots: i64 = 1;

    const weights = ggml.ggml_new_tensor_3d(ggml_ctx, .F32, K, M, expert_count);
    const input = ggml.ggml_new_tensor_3d(ggml_ctx, .F32, K, N, expert_slots);
    const ids = ggml.ggml_new_tensor_2d(ggml_ctx, .I32, N, expert_slots);
    const out = ggml.ggml_mul_mat_id(ggml_ctx, weights, input, ids);

    const host_weights = try allocator.alloc(f32, @intCast(K * M * expert_count));
    defer allocator.free(host_weights);
    const host_input = try allocator.alloc(f32, @intCast(K * N * expert_slots));
    defer allocator.free(host_input);
    const host_ids = try allocator.alloc(i32, @intCast(N * expert_slots));
    defer allocator.free(host_ids);

    for (0..@as(usize, @intCast(expert_count))) |expert| {
        for (0..@as(usize, @intCast(M))) |m| {
            for (0..@as(usize, @intCast(K))) |k| {
                const idx: usize = k + @as(usize, @intCast(K)) * m + @as(usize, @intCast(K * M)) * expert;
                host_weights[idx] = (@as(f32, @floatFromInt(expert + 1)) * 0.5) +
                    (@as(f32, @floatFromInt(m + 1)) * 0.25) +
                    (@as(f32, @floatFromInt(k + 1)) * 0.125);
            }
        }
    }

    for (0..@as(usize, @intCast(N))) |token| {
        for (0..@as(usize, @intCast(K))) |k| {
            const idx: usize = k + @as(usize, @intCast(K)) * token;
            host_input[idx] = (@as(f32, @floatFromInt(token + 1)) * 0.75) + (@as(f32, @floatFromInt(k + 1)) * 0.2);
        }
    }

    host_ids[0] = 0;
    host_ids[1] = 1;

    weights.data = @ptrCast(host_weights.ptr);
    input.data = @ptrCast(host_input.ptr);
    ids.data = @ptrCast(host_ids.ptr);

    _ = try buf_ctx.allocateAndUpload(weights);
    _ = try buf_ctx.allocateAndUpload(input);
    _ = try buf_ctx.allocateAndUpload(ids);
    _ = try buf_ctx.allocateForTensor(out);

    var cgraph = try ggml.ggml_cgraph.init(allocator, 32);
    defer cgraph.deinit(allocator);
    try cgraph.build_forward_expand(out);

    const vk_backend = backend_mod.backendVkInit(allocator, 0) catch return error.SkipZigTest;
    defer backend_mod.backendVkFree(allocator, vk_backend);
    try backend_mod.backendGraphCompute(vk_backend, @ptrCast(&cgraph));

    const result = try readTensorF32(out, buf_ctx);
    defer allocator.free(result);

    const K_usize: usize = @intCast(K);
    const M_usize: usize = @intCast(M);
    const N_usize: usize = @intCast(N);

    for (0..N_usize) |token| {
        const expert: usize = @intCast(host_ids[token]);
        for (0..M_usize) |m| {
            var expected: f32 = 0;
            for (0..K_usize) |k| {
                const w_idx: usize = k + K_usize * m + (K_usize * M_usize) * expert;
                const x_idx: usize = k + K_usize * token;
                expected += host_weights[w_idx] * host_input[x_idx];
            }

            const out_idx: usize = m + M_usize * token;
            try std.testing.expectApproxEqAbs(expected, result[out_idx], 1e-3);
        }
    }
}

test "e2e: backendGraphCompute reclaims MUL_MAT_ID scratch across repeated graphs" {
    const allocator = std.testing.allocator;

    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    _ = backend_mod.getRegistry(allocator) catch return error.SkipZigTest;
    defer backend_mod.deinitRegistry();

    if (!backend_mod.deviceSupportsOp(0, .mul_mat_id)) {
        return error.SkipZigTest;
    }

    if (buffer_context.getGlobalContext() == null) {
        const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
        buffer_context.initGlobalContext(allocator, dev) catch return error.SkipZigTest;
    }
    const buf_ctx = buffer_context.getGlobalContext() orelse return error.SkipZigTest;

    const ggml_ctx = ggml.ggml_init(allocator, .{ .mem_size = 16 * 1024 * 1024, .no_alloc = false, .pool_allocator = null }) catch return error.SkipZigTest;
    defer ggml.ggml_free(ggml_ctx);

    const K: i64 = 64;
    const M: i64 = 64;
    const N: i64 = 1;
    const expert_count: i64 = 8;
    const expert_slots: i64 = 1;

    const weights = ggml.ggml_new_tensor_3d(ggml_ctx, .F32, K, M, expert_count);
    const input = ggml.ggml_new_tensor_3d(ggml_ctx, .F32, K, N, expert_slots);
    const ids = ggml.ggml_new_tensor_2d(ggml_ctx, .I32, N, expert_slots);
    const out = ggml.ggml_mul_mat_id(ggml_ctx, weights, input, ids);

    const host_weights = try allocator.alloc(f32, @intCast(K * M * expert_count));
    defer allocator.free(host_weights);
    const host_input = try allocator.alloc(f32, @intCast(K * N * expert_slots));
    defer allocator.free(host_input);
    const host_ids = try allocator.alloc(i32, @intCast(N * expert_slots));
    defer allocator.free(host_ids);

    for (0..host_weights.len) |i| {
        host_weights[i] = @as(f32, @floatFromInt((i % 17) + 1)) * 0.0625;
    }
    for (0..host_input.len) |i| {
        host_input[i] = @as(f32, @floatFromInt((i % 11) + 1)) * 0.125;
    }
    host_ids[0] = 3;

    weights.data = @ptrCast(host_weights.ptr);
    input.data = @ptrCast(host_input.ptr);
    ids.data = @ptrCast(host_ids.ptr);

    _ = try buf_ctx.allocateAndUpload(weights);
    _ = try buf_ctx.allocateAndUpload(input);
    _ = try buf_ctx.allocateAndUpload(ids);
    _ = try buf_ctx.allocateForTensor(out);

    var cgraph = try ggml.ggml_cgraph.init(allocator, 32);
    defer cgraph.deinit(allocator);
    try cgraph.build_forward_expand(out);

    const vk_backend = backend_mod.backendVkInit(allocator, 0) catch return error.SkipZigTest;
    defer backend_mod.backendVkFree(allocator, vk_backend);

    for (0..32) |_| {
        try backend_mod.backendGraphCompute(vk_backend, @ptrCast(&cgraph));
    }

    const result = try readTensorF32(out, buf_ctx);
    defer allocator.free(result);
    try std.testing.expect(std.math.isFinite(result[0]));
}

test "e2e: backendGraphCompute routed MoE slice matches reference" {
    if (e2eVerbose()) {
        std.debug.print("\n=== E2E: backendGraphCompute routed MoE slice ===\n", .{});
    }

    const allocator = std.testing.allocator;

    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    _ = backend_mod.getRegistry(allocator) catch return error.SkipZigTest;
    defer backend_mod.deinitRegistry();

    if (!backend_mod.deviceSupportsOp(0, .mul_mat_id) or !backend_mod.deviceSupportsOp(0, .soft_max) or !backend_mod.deviceSupportsOp(0, .top_k) or !backend_mod.deviceSupportsOp(0, .get_rows) or !backend_mod.deviceSupportsOp(0, .sum_rows) or !backend_mod.deviceSupportsOp(0, .div) or !backend_mod.deviceSupportsOp(0, .mul) or !backend_mod.deviceSupportsOp(0, .add) or !backend_mod.deviceSupportsOp(0, .clamp)) {
        return error.SkipZigTest;
    }

    if (buffer_context.getGlobalContext() == null) {
        const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
        buffer_context.initGlobalContext(allocator, dev) catch return error.SkipZigTest;
    }
    const buf_ctx = buffer_context.getGlobalContext() orelse return error.SkipZigTest;

    const ggml_ctx = ggml.ggml_init(allocator, .{ .mem_size = 16 * 1024 * 1024, .no_alloc = false, .pool_allocator = null }) catch return error.SkipZigTest;
    defer ggml.ggml_free(ggml_ctx);

    const K: i64 = 4;
    const M: i64 = 3;
    const N: i64 = 2;
    const expert_count: i64 = 4;
    const expert_used: i64 = 2;
    const vocab: usize = 5;

    const expert_weights = ggml.ggml_new_tensor_3d(ggml_ctx, .F32, K, M, expert_count);
    const input = ggml.ggml_new_tensor_3d(ggml_ctx, .F32, K, 1, N);
    const router_logits = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, expert_count, N);

    const probs = ggml.ggml_soft_max(ggml_ctx, router_logits);
    const selected = try ggml_ctx.argsort_top_k(probs, @intCast(expert_used));
    const probs_3d = ggml.ggml_reshape_3d(ggml_ctx, probs, 1, expert_count, N);
    var weights = ggml.ggml_get_rows(ggml_ctx, probs_3d, selected);
    var weights_2d = ggml.ggml_reshape_2d(ggml_ctx, weights, expert_used, N);
    var weights_sum = try ggml_ctx.sum_rows(weights_2d);
    weights_sum = try ggml_ctx.clamp(weights_sum, 6.103515625e-5, std.math.inf(f32));
    weights_2d = ggml.ggml_div(ggml_ctx, weights_2d, weights_sum);
    weights = ggml.ggml_reshape_3d(ggml_ctx, weights_2d, 1, expert_used, N);

    const experts = ggml.ggml_mul_mat_id(ggml_ctx, expert_weights, input, selected);
    const weighted = ggml.ggml_mul(ggml_ctx, experts, weights);

    var moe_out: *ggml.ggml_tensor_struct = undefined;
    for (0..@as(usize, @intCast(expert_used))) |slot| {
        const view = ggml.ggml_view_2d(ggml_ctx, weighted, M, N, weighted.*.strides[2], slot * weighted.*.strides[1]);
        moe_out = if (slot == 0) view else ggml.ggml_add(ggml_ctx, moe_out, view);
    }

    const host_expert_weights = try allocator.alloc(f32, @intCast(K * M * expert_count));
    defer allocator.free(host_expert_weights);
    const host_input = try allocator.alloc(f32, @intCast(K * N));
    defer allocator.free(host_input);
    const host_router_logits = try allocator.alloc(f32, @intCast(expert_count * N));
    defer allocator.free(host_router_logits);

    for (0..@as(usize, @intCast(expert_count))) |expert| {
        for (0..@as(usize, @intCast(M))) |m| {
            for (0..@as(usize, @intCast(K))) |k| {
                const idx_flat = k + @as(usize, @intCast(K)) * m + @as(usize, @intCast(K * M)) * expert;
                host_expert_weights[idx_flat] = (@as(f32, @floatFromInt(expert + 1)) * 0.4) + (@as(f32, @floatFromInt(m + 2)) * 0.17) - (@as(f32, @floatFromInt(k + 1)) * 0.06);
            }
        }
    }

    for (0..@as(usize, @intCast(N))) |token| {
        for (0..@as(usize, @intCast(K))) |k| {
            const idx_flat = k + @as(usize, @intCast(K)) * token;
            host_input[idx_flat] = (@as(f32, @floatFromInt(token + 1)) * 0.55) + (@as(f32, @floatFromInt(k + 1)) * 0.22) - 0.3;
        }
    }

    host_router_logits[0] = 1.6;
    host_router_logits[1] = 0.2;
    host_router_logits[2] = 2.4;
    host_router_logits[3] = -0.7;
    host_router_logits[4] = -0.1;
    host_router_logits[5] = 2.8;
    host_router_logits[6] = 0.9;
    host_router_logits[7] = 1.7;

    expert_weights.data = @ptrCast(host_expert_weights.ptr);
    input.data = @ptrCast(host_input.ptr);
    router_logits.data = @ptrCast(host_router_logits.ptr);

    var cgraph = try ggml.ggml_cgraph.init(allocator, 64);
    defer cgraph.deinit(allocator);
    defer freeGraphBuffersForTest(allocator, &cgraph);
    try cgraph.build_forward_expand(moe_out);

    try allocateGraphBuffersForTest(allocator, buf_ctx, &cgraph);

    const vk_backend = backend_mod.backendVkInit(allocator, 0) catch return error.SkipZigTest;
    defer backend_mod.backendVkFree(allocator, vk_backend);
    try backend_mod.backendGraphCompute(vk_backend, @ptrCast(&cgraph));

    const result = try readTensorF32(moe_out, buf_ctx);
    defer allocator.free(result);

    var expected = @as([@as(usize, @intCast(M * N))]f32, @splat(0.0));
    const K_usize: usize = @intCast(K);
    const M_usize: usize = @intCast(M);
    const N_usize: usize = @intCast(N);
    const expert_count_usize: usize = @intCast(expert_count);
    const expert_used_usize: usize = @intCast(expert_used);

    var proj = @as([(M_usize * vocab)]f32, @splat(0.0));
    for (0..vocab) |col| {
        for (0..M_usize) |row| {
            const value = (@as(f32, @floatFromInt((col * 5 + row * 7 + 3) % 23)) * 0.06) - 0.4;
            setMatrixValue(proj[0..], M_usize, row, col, value);
        }
    }

    for (0..N_usize) |token| {
        var probs_ref = @as([@as(usize, @intCast(expert_count))]f32, @splat(0.0));
        var max_logit = -std.math.inf(f32);
        for (0..expert_count_usize) |expert| {
            const logit = host_router_logits[expert + expert_count_usize * token];
            if (logit > max_logit) max_logit = logit;
        }

        var sum_exp: f32 = 0.0;
        for (0..expert_count_usize) |expert| {
            const value = @exp(host_router_logits[expert + expert_count_usize * token] - max_logit);
            probs_ref[expert] = value;
            sum_exp += value;
        }
        for (0..expert_count_usize) |expert| {
            probs_ref[expert] /= sum_exp;
        }

        var top_idx = @as([@as(usize, @intCast(expert_used))]usize, @splat(0));
        var top_weight = @as([@as(usize, @intCast(expert_used))]f32, @splat(0.0));
        for (0..expert_count_usize) |expert| {
            const prob = probs_ref[expert];
            var insert_at = expert_used_usize;
            for (0..expert_used_usize) |slot| {
                if (prob > top_weight[slot]) {
                    insert_at = slot;
                    break;
                }
            }
            if (insert_at < expert_used_usize) {
                var shift = expert_used_usize - 1;
                while (shift > insert_at) : (shift -= 1) {
                    top_weight[shift] = top_weight[shift - 1];
                    top_idx[shift] = top_idx[shift - 1];
                }
                top_weight[insert_at] = prob;
                top_idx[insert_at] = expert;
            }
        }

        var weight_sum: f32 = 0.0;
        for (top_weight) |w| weight_sum += w;
        for (0..expert_used_usize) |slot| {
            top_weight[slot] /= weight_sum;
        }

        for (0..M_usize) |m| {
            var acc: f32 = 0.0;
            for (0..expert_used_usize) |slot| {
                const expert = top_idx[slot];
                var expert_acc: f32 = 0.0;
                for (0..K_usize) |k| {
                    const w_idx: usize = k + K_usize * m + (K_usize * M_usize) * expert;
                    const x_idx: usize = k + K_usize * token;
                    expert_acc += host_expert_weights[w_idx] * host_input[x_idx];
                }
                acc += top_weight[slot] * expert_acc;
            }
            expected[m + M_usize * token] = acc;
        }
    }

    if (e2eVerbose()) {
        const actual_probs = try readTensorF32(probs, buf_ctx);
        defer allocator.free(actual_probs);
        const actual_selected = try readTensorI32(selected, buf_ctx);
        defer allocator.free(actual_selected);
        const actual_weights = try readTensorF32(weights, buf_ctx);
        defer allocator.free(actual_weights);
        const actual_experts = try readTensorF32(experts, buf_ctx);
        defer allocator.free(actual_experts);
        const actual_weighted = try readTensorF32(weighted, buf_ctx);
        defer allocator.free(actual_weighted);

        std.debug.print("routed moe probs actual={any}\n", .{actual_probs});
        std.debug.print("routed moe selected actual={any}\n", .{actual_selected});
        std.debug.print("routed moe weights actual={any}\n", .{actual_weights});
        std.debug.print("routed moe experts actual={any}\n", .{actual_experts});
        std.debug.print("routed moe weighted actual={any}\n", .{actual_weighted});
        std.debug.print("routed moe output expected={any}\n", .{expected});
        std.debug.print("routed moe output actual={any}\n", .{result});
    }

    try expectSliceApproxEq("routed moe output", result, expected[0..], 0.02);

    for (0..N_usize) |token| {
        const expected_col = expected[token * M_usize ..][0..M_usize];
        const actual_col = result[token * M_usize ..][0..M_usize];
        const expected_logits = try projectVectorReference(allocator, proj[0..], M_usize, vocab, expected_col);
        defer allocator.free(expected_logits);
        const actual_logits = try projectVectorReference(allocator, proj[0..], M_usize, vocab, actual_col);
        defer allocator.free(actual_logits);
        try expectSliceApproxEq("routed moe projected logits", actual_logits, expected_logits, 0.04);
        try expectArgmaxMatches("routed moe synthetic next-token", actual_logits, expected_logits);
    }
}

test "e2e: backendGraphCompute ARGSORT large path matches reference" {
    const allocator = std.testing.allocator;

    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    _ = backend_mod.getRegistry(allocator) catch return error.SkipZigTest;
    defer backend_mod.deinitRegistry();

    const picked = try findDeviceAndContext(allocator, {}, struct {
        fn ok(dev: *const device_mod.VkDevice, _: void) bool {
            return backend_mod.deviceSupportsOp(dev.idx, .argsort) and dev.vulkan_memory_model;
        }
    }.ok);
    const dev = picked.dev;
    const buf_ctx = picked.buf_ctx;

    const ggml_ctx = ggml.ggml_init(allocator, .{ .mem_size = 16 * 1024 * 1024, .no_alloc = false, .pool_allocator = null }) catch return error.SkipZigTest;
    defer ggml.ggml_free(ggml_ctx);

    const ncols: i64 = (@as(i64, 1) << @intCast(dev.max_workgroup_size_log2)) + 257;
    const nrows: i64 = 2;
    const src = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, ncols, nrows);
    const dst = ggml.ggml_argsort(ggml_ctx, src, .DESC);

    const total: usize = @intCast(ncols * nrows);
    const ncols_usize: usize = @intCast(ncols);
    const nrows_usize: usize = @intCast(nrows);

    const host_src = try allocator.alloc(f32, total);
    defer allocator.free(host_src);
    for (0..nrows_usize) |row| {
        for (0..ncols_usize) |col| {
            const idx = col + ncols_usize * row;
            host_src[idx] = @as(f32, @floatFromInt((row + 1) * 1_000_003 - col * 17 - ((col * col) % 13)));
        }
    }
    src.data = @ptrCast(host_src.ptr);

    var cgraph = try ggml.ggml_cgraph.init(allocator, 16);
    defer cgraph.deinit(allocator);
    defer freeGraphBuffersForTest(allocator, &cgraph);
    try cgraph.build_forward_expand(dst);

    try allocateGraphBuffersForTest(allocator, buf_ctx, &cgraph);

    const vk_backend = backend_mod.backendVkInit(allocator, picked.idx) catch return error.SkipZigTest;
    defer backend_mod.backendVkFree(allocator, vk_backend);
    try backend_mod.backendGraphCompute(vk_backend, @ptrCast(&cgraph));

    const result = try readTensorI32(dst, buf_ctx);
    defer allocator.free(result);

    const expected = try allocator.alloc(i32, total);
    defer allocator.free(expected);
    const indices = try allocator.alloc(usize, ncols_usize);
    defer allocator.free(indices);

    const SortCtx = struct {
        values: []const f32,

        fn lessThan(ctx: @This(), lhs: usize, rhs: usize) bool {
            return ctx.values[lhs] > ctx.values[rhs];
        }
    };

    for (0..nrows_usize) |row| {
        for (0..ncols_usize) |col| {
            indices[col] = col;
        }

        const row_values = host_src[row * ncols_usize ..][0..ncols_usize];
        std.sort.heap(usize, indices, SortCtx{ .values = row_values }, SortCtx.lessThan);

        for (0..ncols_usize) |rank| {
            expected[row * ncols_usize + rank] = @intCast(indices[rank]);
        }
    }

    try std.testing.expectEqualSlices(i32, expected, result);
}

test "e2e: backendGraphCompute GET_ROWS q4_k dequantizes correctly (synthetic block)" {
    if (e2eVerbose()) {
        std.debug.print("\n=== E2E: backendGraphCompute GET_ROWS Q4_K dequant ===\n", .{});
    }

    const allocator = std.testing.allocator;

    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    _ = backend_mod.getRegistry(allocator) catch return error.SkipZigTest;
    defer backend_mod.deinitRegistry();

    if (!backend_mod.deviceSupportsOp(0, .get_rows)) {
        return error.SkipZigTest;
    }

    if (buffer_context.getGlobalContext() == null) {
        const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
        buffer_context.initGlobalContext(allocator, dev) catch return error.SkipZigTest;
    }
    const buf_ctx = buffer_context.getGlobalContext() orelse return error.SkipZigTest;

    const ggml_ctx = ggml.ggml_init(allocator, .{ .mem_size = 16 * 1024 * 1024, .no_alloc = false, .pool_allocator = null }) catch return error.SkipZigTest;
    defer ggml.ggml_free(ggml_ctx);

    // One Q4_K block covers 256 elements.
    const n_embd: i64 = 256;
    const n_vocab: i64 = 1;

    const a = ggml.ggml_new_tensor_2d(ggml_ctx, .Q4_K, n_embd, n_vocab);
    const idx = ggml.ggml_new_tensor_1d(ggml_ctx, .I32, 1);

    const row_bytes: usize = a.*.strides[1];
    const host_a = try allocator.alloc(u8, row_bytes);
    defer allocator.free(host_a);
    @memset(host_a, 0);

    const host_idx = try allocator.alloc(i32, 1);
    defer allocator.free(host_idx);
    host_idx[0] = 0;

    // block_q4_K layout (vendor/llama.cpp/ggml/src/ggml-common.h: block_q4_K)
    const Q4KBlock = extern struct {
        d: f16,
        dmin: f16,
        scales: [12]u8,
        qs: [128]u8,
    };

    // Construct a block where dequant reduces to: out = q (no offset), for the first 32 values.
    // - d = 1.0
    // - dmin = 0.0
    // - sc = 1, m = 0 (via scales bits)
    // - qs bytes encode nibbles 0..15 repeating.
    var blk: Q4KBlock = .{
        .d = @as(f16, 1.0),
        .dmin = @as(f16, 0.0),
        .scales = @as([12]u8, @splat(0)),
        .qs = @as([128]u8, @splat(0)),
    };
    blk.scales[0] = 1; // scale0 low 6 bits => sc=1
    // scale4 low 6 bits => mbyte=0 (already 0)

    // Q4_K layout (as implemented in shader):
    // qs[0..31] low nibbles -> values 0..31
    // qs[32..63] low nibbles -> values 32..63
    // qs[0..31] high nibbles -> values 64..95
    // qs[32..63] high nibbles -> values 96..127

    // We only test 0..31, so we populate the low nibbles of the first 32 bytes.
    for (0..32) |i| {
        const val: u8 = @intCast(i % 16);
        blk.qs[i] = val; // Set low nibble, high nibble 0
    }

    // Copy block bytes into the row.
    const blk_bytes = std.mem.asBytes(&blk);
    std.debug.assert(blk_bytes.len <= host_a.len);
    @memcpy(host_a[0..blk_bytes.len], blk_bytes);

    a.data = @ptrCast(host_a.ptr);
    idx.data = @ptrCast(host_idx.ptr);

    const out = ggml.ggml_get_rows(ggml_ctx, a, idx);

    _ = try buf_ctx.allocateAndUpload(a);
    _ = try buf_ctx.allocateAndUpload(idx);
    _ = try buf_ctx.allocateForTensor(out);

    var cgraph = try ggml.ggml_cgraph.init(allocator, 32);
    defer cgraph.deinit(allocator);
    try cgraph.build_forward_expand(out);

    const vk_backend = backend_mod.backendVkInit(allocator, 0) catch return error.SkipZigTest;
    defer backend_mod.backendVkFree(allocator, vk_backend);
    try backend_mod.backendGraphCompute(vk_backend, @ptrCast(&cgraph));

    const result = try readTensorF32(out, buf_ctx);
    defer allocator.free(result);

    // Validate first 32 elements: should match q nibble values.
    for (0..32) |i| {
        const expected: f32 = @floatFromInt(i % 16);
        try std.testing.expectApproxEqAbs(expected, result[i], 1e-3);
    }
}

test "e2e: backendGraphCompute GET_ROWS q6_k dequantizes correctly (synthetic block)" {
    const allocator = std.testing.allocator;
    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    _ = backend_mod.getRegistry(allocator) catch return error.SkipZigTest;
    defer backend_mod.deinitRegistry();

    if (buffer_context.getGlobalContext() == null) {
        const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
        buffer_context.initGlobalContext(allocator, dev) catch return error.SkipZigTest;
    }
    const buf_ctx = buffer_context.getGlobalContext() orelse return error.SkipZigTest;
    const ggml_ctx = try ggml.ggml_init(allocator, .{ .mem_size = 1024 * 1024, .pool_allocator = null, .no_alloc = false });
    defer ggml.ggml_free(ggml_ctx);

    // Create Q6_K tensor (1 row, 256 elements = 1 block)
    const a = ggml.ggml_new_tensor_1d(ggml_ctx, .Q6_K, 256);
    const idx = ggml.ggml_new_tensor_1d(ggml_ctx, .I32, 1);

    const host_a = try allocator.alloc(u8, a.nbytes());
    defer allocator.free(host_a);
    const host_idx = try allocator.alloc(i32, 1);
    defer allocator.free(host_idx);
    host_idx[0] = 0;

    // block_q6_K layout
    const Q6KBlock = extern struct {
        ql: [128]u8,
        qh: [64]u8,
        scales: [16]i8,
        d: f16,
    };

    var blk: Q6KBlock = .{
        .ql = @as([128]u8, @splat(0)),
        .qh = @as([64]u8, @splat(0)),
        .scales = @as([16]i8, @splat(1)), // scales=1
        .d = @as(f16, 1.0),
    };

    // We want value 0.5.
    // value = d * scale * (q - 32)
    // Let d = 0.5.
    // Let scale = 1.
    // We need q - 32 = 1 => q = 33.
    // 33 in binary is 100001.
    // Lower 4 bits: 0001 (1).
    // Upper 2 bits: 10 (2).

    // ql bytes:
    // Each byte stores two values (low 4 bits).
    // val 0 low: 1. val 1 low: 1.
    // byte = 1 | (1 << 4) = 0x11.
    for (0..128) |i| {
        blk.ql[i] = 0x11;
    }

    // qh bytes:
    // Each byte stores four values (high 2 bits).
    // val 0 high: 2. val 1 high: 2. val 2 high: 2. val 3 high: 2.
    // byte = 2 | (2 << 2) | (2 << 4) | (2 << 6)
    //      = 2 | 8 | 32 | 128
    //      = 0x02 | 0x08 | 0x20 | 0x80 = 0xAA.
    for (0..64) |i| {
        blk.qh[i] = 0xAA;
    }

    // scales: 16 bytes.
    // Each byte stores scales for 16 values?
    // struct block_q6_K { ... int8_t scales[QUANT_K_Q6_K/16]; ... }
    // 256 / 16 = 16 scales.
    // So each scale covers 16 values.
    // We want scale = 1.
    for (0..16) |i| {
        blk.scales[i] = 1;
    }

    // d: f16
    // We want d = 0.5.
    blk.d = @as(f16, 0.5);

    const blk_bytes = std.mem.asBytes(&blk);
    @memcpy(host_a[0..blk_bytes.len], blk_bytes);

    a.data = @ptrCast(host_a.ptr);
    idx.data = @ptrCast(host_idx.ptr);

    const out = ggml.ggml_get_rows(ggml_ctx, a, idx);

    _ = try buf_ctx.allocateAndUpload(a);
    _ = try buf_ctx.allocateAndUpload(idx);
    _ = try buf_ctx.allocateForTensor(out);

    var cgraph = try ggml.ggml_cgraph.init(allocator, 32);
    defer cgraph.deinit(allocator);
    try cgraph.build_forward_expand(out);

    const vk_backend = backend_mod.backendVkInit(allocator, 0) catch return error.SkipZigTest;
    defer backend_mod.backendVkFree(allocator, vk_backend);
    try backend_mod.backendGraphCompute(vk_backend, @ptrCast(&cgraph));

    const result = try readTensorF32(out, buf_ctx);
    defer allocator.free(result);

    // Validate
    // We expect 0.5 because:
    // q=33, q-32=1.
    // d=0.5. scale=1.
    // value = 1 * 1 * 0.5 = 0.5.
    for (0..256) |i| {
        const expected: f32 = 0.5;
        const actual = result[i];
        if (i == 0) {
            std.debug.print("Q6_K result[0]: {d} (expected {d})\n", .{ actual, expected });
        }
        if (@abs(actual - expected) > 0.001) {
            std.debug.print("Q6_K test failure at index {}: expected {d}, got {d}\n", .{ i, expected, actual });
            return error.TestExpectedApproxEqAbs;
        }
    }
}

test "e2e: GPU vector addition with verification" {
    if (e2eVerbose()) {
        std.debug.print("\n=== E2E: GPU Vector Addition Test ===\n", .{});
    }

    const allocator = std.testing.allocator;

    // Initialize Vulkan instance
    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    _ = backend_mod.getRegistry(allocator) catch return error.SkipZigTest;
    defer backend_mod.deinitRegistry();

    if (buffer_context.getGlobalContext() == null) {
        const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
        buffer_context.initGlobalContext(allocator, dev) catch return error.SkipZigTest;
    }

    const buf_ctx = buffer_context.getGlobalContext() orelse return error.SkipZigTest;

    const ggml_ctx = ggml.ggml_init(allocator, .{ .mem_size = 8 * 1024 * 1024, .no_alloc = false, .pool_allocator = null }) catch return error.SkipZigTest;
    defer ggml.ggml_free(ggml_ctx);

    if (e2eVerbose()) std.debug.print("Initialized Vulkan backend\n", .{});

    // Create test tensors (16 elements)
    const tensor_a = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, 16);
    const tensor_b = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, 16);
    const tensor_c = ggml.ggml_add(ggml_ctx, tensor_a, tensor_b);

    // Fill input tensors
    const host_a = try allocator.alloc(f32, 16);
    defer allocator.free(host_a);
    const host_b = try allocator.alloc(f32, 16);
    defer allocator.free(host_b);

    for (host_a, 0..) |*val, i| {
        val.* = @as(f32, @floatFromInt(i + 1)); // [1, 2, 3, ..., 16]
    }
    for (host_b, 0..) |*val, i| {
        val.* = @as(f32, @floatFromInt(i * 10)); // [0, 10, 20, ..., 150]
    }

    tensor_a.data = @ptrCast(host_a.ptr);
    tensor_b.data = @ptrCast(host_b.ptr);

    if (e2eVerbose()) {
        std.debug.print("Created tensors (16 elements each)\n", .{});
        std.debug.print("  a = [{d:.0}, {d:.0}, {d:.0}, ..., {d:.0}]\n", .{ host_a[0], host_a[1], host_a[2], host_a[15] });
        std.debug.print("  b = [{d:.0}, {d:.0}, {d:.0}, ..., {d:.0}]\n", .{ host_b[0], host_b[1], host_b[2], host_b[15] });
    }

    // Upload to GPU
    _ = try buf_ctx.allocateAndUpload(tensor_a);
    _ = try buf_ctx.allocateAndUpload(tensor_b);
    _ = try buf_ctx.allocateForTensor(tensor_c);

    if (e2eVerbose()) std.debug.print("Uploaded data to GPU\n", .{});

    var cgraph = try ggml.ggml_cgraph.init(allocator, 8);
    defer cgraph.deinit(allocator);
    try cgraph.build_forward_expand(tensor_c);

    const vk_backend = backend_mod.backendVkInit(allocator, 0) catch return error.SkipZigTest;
    defer backend_mod.backendVkFree(allocator, vk_backend);

    try backend_mod.backendGraphCompute(vk_backend, @ptrCast(&cgraph));

    if (e2eVerbose()) std.debug.print("Executed ADD shader on GPU\n", .{});

    // Read back results
    const result = try readTensorF32(tensor_c, buf_ctx);
    defer allocator.free(result);

    if (e2eVerbose()) {
        std.debug.print("Downloaded results from GPU\n", .{});
        std.debug.print("  c = [{d:.0}, {d:.0}, {d:.0}, ..., {d:.0}]\n", .{ result[0], result[1], result[2], result[15] });
    }

    // Verify all results
    for (result, 0..) |val, i| {
        const expected = host_a[i] + host_b[i];
        try std.testing.expectApproxEqAbs(expected, val, 0.001);
    }

    if (e2eVerbose()) {
        std.debug.print("All results verified correct.\n", .{});
        std.debug.print("E2E GPU execution test PASSED\n", .{});
    }
}

test "e2e: mul_mat_vec f16xf32 produces correct output" {
    if (e2eVerbose()) {
        std.debug.print("\n=== E2E: MUL_MAT (F16 weights x F32 vec) ===\n", .{});
    }

    const allocator = std.testing.allocator;

    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    _ = backend_mod.getRegistry(allocator) catch return error.SkipZigTest;
    defer backend_mod.deinitRegistry();

    if (!backend_mod.deviceSupportsOp(0, .mul_mat)) {
        return error.SkipZigTest;
    }

    if (buffer_context.getGlobalContext() == null) {
        const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
        buffer_context.initGlobalContext(allocator, dev) catch return error.SkipZigTest;
    }
    const buf_ctx = buffer_context.getGlobalContext() orelse return error.SkipZigTest;

    const ggml_ctx = ggml.ggml_init(allocator, .{ .mem_size = 16 * 1024 * 1024, .no_alloc = false, .pool_allocator = null }) catch return error.SkipZigTest;
    defer ggml.ggml_free(ggml_ctx);

    // Shape: W[K, M] * x[K, 1] = y[M, 1]
    const K: usize = 32;
    const M: usize = 16;

    const w = ggml.ggml_new_tensor_2d(ggml_ctx, .F16, @intCast(K), @intCast(M));
    const x = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, @intCast(K), 1);
    const y = ggml.ggml_mul_mat(ggml_ctx, w, x);

    // Host data.
    const host_w = try allocator.alloc(f16, K * M);
    defer allocator.free(host_w);
    const host_x = try allocator.alloc(f32, K);
    defer allocator.free(host_x);

    for (0..K) |k| {
        host_x[k] = @as(f32, @floatFromInt(k)) * 0.01;
    }
    // Fill W with a simple deterministic pattern.
    // Layout is contiguous with dims[0]=K (k is fastest).
    for (0..M) |m| {
        for (0..K) |k| {
            const idx: usize = m * K + k;
            const v: f32 = (@as(f32, @floatFromInt(m)) * 0.1) + (@as(f32, @floatFromInt(k)) * 0.001);
            host_w[idx] = @floatCast(v);
        }
    }

    w.data = @ptrCast(host_w.ptr);
    x.data = @ptrCast(host_x.ptr);

    // Allocate/upload buffers.
    _ = try buf_ctx.allocateAndUpload(w);
    _ = try buf_ctx.allocateAndUpload(x);
    _ = try buf_ctx.allocateForTensor(y);

    var cgraph = try ggml.ggml_cgraph.init(allocator, 32);
    defer cgraph.deinit(allocator);
    try cgraph.build_forward_expand(y);

    const vk_backend = backend_mod.backendVkInit(allocator, 0) catch return error.SkipZigTest;
    defer backend_mod.backendVkFree(allocator, vk_backend);
    try backend_mod.backendGraphCompute(vk_backend, @ptrCast(&cgraph));

    const got = try readTensorF32(y, buf_ctx);
    defer allocator.free(got);

    // CPU reference.
    for (0..M) |m| {
        var acc: f32 = 0;
        for (0..K) |k| {
            const w_idx: usize = m * K + k;
            acc += @as(f32, host_w[w_idx]) * host_x[k];
        }
        try std.testing.expectApproxEqAbs(acc, got[m], 1e-2);
    }
}

test "e2e: mul_mat_vec q4_kxf32 produces correct output" {
    if (e2eVerbose()) {
        std.debug.print("\n=== E2E: MUL_MAT (Q4_K weights x F32 vec) ===\n", .{});
    }

    const allocator = std.testing.allocator;

    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    _ = backend_mod.getRegistry(allocator) catch return error.SkipZigTest;
    defer backend_mod.deinitRegistry();

    if (!backend_mod.deviceSupportsOp(0, .mul_mat)) {
        return error.SkipZigTest;
    }

    if (buffer_context.getGlobalContext() == null) {
        const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
        buffer_context.initGlobalContext(allocator, dev) catch return error.SkipZigTest;
    }
    const buf_ctx = buffer_context.getGlobalContext() orelse return error.SkipZigTest;

    const ggml_ctx = ggml.ggml_init(allocator, .{ .mem_size = 16 * 1024 * 1024, .no_alloc = false, .pool_allocator = null }) catch return error.SkipZigTest;
    defer ggml.ggml_free(ggml_ctx);

    // Q4_K block requires K multiple of 256.
    const K: usize = 256;
    const M: usize = 8;

    // W[K, M] is quantized, x[K, 1] is f32, y[M, 1] is f32.
    const w = ggml.ggml_new_tensor_2d(ggml_ctx, .Q4_K, @intCast(K), @intCast(M));
    const x = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, @intCast(K), 1);
    const y = ggml.ggml_mul_mat(ggml_ctx, w, x);

    const row_bytes: usize = ggml.ggml_type.row_size(.Q4_K, @intCast(K));
    try std.testing.expectEqual(@as(usize, 144), row_bytes);

    const host_w = try allocator.alloc(u8, row_bytes * M);
    defer allocator.free(host_w);
    const host_x = try allocator.alloc(f32, K);
    defer allocator.free(host_x);

    for (0..K) |k| {
        host_x[k] = @as(f32, @floatFromInt(k)) * 0.001;
    }

    const BlockQ4K = ggml.BlockQ4_K;

    // Fill each row with a single q4_k super-block:
    // - d=1.0, dmin=0.0
    // - scales encode sc=1, m=0 for all 32-element groups
    // - qs encode 4-bit values v(k,m) = (k + m) & 0xF (so rows differ)
    for (0..M) |m| {
        const row = host_w[m * row_bytes ..][0..row_bytes];
        @memset(row, 0);
        var blk: *BlockQ4K = @ptrCast(@alignCast(row.ptr));

        blk.d = @as(f16, 1.0);
        blk.dmin = @as(f16, 0.0);

        // Encode sc=1 for j=0..7, m=0 for j=0..7.
        // For j < 4: d = scales[j] & 63, m = scales[j+4] & 63.
        blk.scales[0] = 1;
        blk.scales[1] = 1;
        blk.scales[2] = 1;
        blk.scales[3] = 1;
        blk.scales[4] = 0;
        blk.scales[5] = 0;
        blk.scales[6] = 0;
        blk.scales[7] = 0;
        // For j >= 4: d/m are reconstructed from scales[8..11] and high bits of scales[0..7].
        // Keep high bits zero, and set low nibble to 1.
        blk.scales[8] = 0x01;
        blk.scales[9] = 0x01;
        blk.scales[10] = 0x01;
        blk.scales[11] = 0x01;

        // qs packs 2x 4-bit values per byte: low nibble is element, high nibble is element+32 within each 64-chunk.
        for (0..4) |chunk64| {
            for (0..32) |l| {
                const k0: usize = chunk64 * 64 + l;
                const k1: usize = chunk64 * 64 + l + 32;
                const low: u8 = @intCast((k0 + m) & 0xF);
                const high: u8 = @intCast((k1 + m) & 0xF);
                blk.qs[chunk64 * 32 + l] = low | (high << 4);
            }
        }
    }

    w.data = @ptrCast(host_w.ptr);
    x.data = @ptrCast(host_x.ptr);

    _ = try buf_ctx.allocateAndUpload(w);
    _ = try buf_ctx.allocateAndUpload(x);
    _ = try buf_ctx.allocateForTensor(y);

    var cgraph = try ggml.ggml_cgraph.init(allocator, 32);
    defer cgraph.deinit(allocator);
    try cgraph.build_forward_expand(y);

    const vk_backend = backend_mod.backendVkInit(allocator, 0) catch return error.SkipZigTest;
    defer backend_mod.backendVkFree(allocator, vk_backend);
    try backend_mod.backendGraphCompute(vk_backend, @ptrCast(&cgraph));

    const got = try readTensorF32(y, buf_ctx);
    defer allocator.free(got);

    // CPU reference: because we set d=1, dmin=0, sc=1, m=0, dequant is simply v(k,m) in [0..15].
    for (0..M) |m| {
        var acc: f32 = 0;
        for (0..K) |k| {
            const wv: f32 = @floatFromInt((k + m) & 0xF);
            acc += wv * host_x[k];
        }
        try std.testing.expectApproxEqAbs(acc, got[m], 1e-1);
    }
}

test "e2e: mul_mat_vec nc f16xf32 produces correct output" {
    if (e2eVerbose()) {
        std.debug.print("\n=== E2E: MUL_MAT (NC F16 x F32 vec) ===\n", .{});
    }

    const allocator = std.testing.allocator;

    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    _ = backend_mod.getRegistry(allocator) catch return error.SkipZigTest;
    defer backend_mod.deinitRegistry();

    if (!backend_mod.deviceSupportsOp(0, .mul_mat)) {
        return error.SkipZigTest;
    }

    if (buffer_context.getGlobalContext() == null) {
        const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
        buffer_context.initGlobalContext(allocator, dev) catch return error.SkipZigTest;
    }
    const buf_ctx = buffer_context.getGlobalContext() orelse return error.SkipZigTest;

    const ggml_ctx = ggml.ggml_init(allocator, .{ .mem_size = 16 * 1024 * 1024, .no_alloc = false, .pool_allocator = null }) catch return error.SkipZigTest;
    defer ggml.ggml_free(ggml_ctx);

    const K: usize = 64;
    const M: usize = 24;
    const ch_x: usize = 2;
    const ch_y: usize = 4;
    try std.testing.expectEqual(@as(usize, 0), ch_y % ch_x);
    const gqa_ratio: usize = ch_y / ch_x;

    const base0 = ggml.ggml_new_tensor_4d(ggml_ctx, .F16, @intCast(K), @intCast(ch_x), @intCast(M), 1);
    const s0 = ggml.ggml_permute(ggml_ctx, base0, 0, 2, 1, 3);
    const s1 = ggml.ggml_new_tensor_4d(ggml_ctx, .F32, @intCast(K), 1, @intCast(ch_y), 1);
    const y = ggml.ggml_mul_mat(ggml_ctx, s0, s1);
    y.mul_mat_set_prec(.F32);

    try std.testing.expectEqual(@as(i64, @intCast(M)), y.*.dims[0]);
    try std.testing.expectEqual(@as(i64, 1), y.*.dims[1]);
    try std.testing.expectEqual(@as(i64, @intCast(ch_y)), y.*.dims[2]);
    try std.testing.expectEqual(@as(i64, 1), y.*.dims[3]);

    const host0 = try allocator.alloc(f16, K * ch_x * M);
    defer allocator.free(host0);
    const host1 = try allocator.alloc(f32, K * ch_y);
    defer allocator.free(host1);

    for (0..M) |m| {
        for (0..ch_x) |cx| {
            for (0..K) |k| {
                const idx: usize = k + K * (cx + ch_x * m);
                const value: f32 = (@as(f32, @floatFromInt((m % 7) + 1)) * 0.03) +
                    (@as(f32, @floatFromInt(cx)) * 0.2) +
                    (@as(f32, @floatFromInt((k % 19) + 1)) * 0.004);
                host0[idx] = @as(f16, @floatCast(value));
            }
        }
    }

    for (0..ch_y) |cy| {
        for (0..K) |k| {
            const idx: usize = k + K * cy;
            host1[idx] = (@as(f32, @floatFromInt((cy % 3) + 1)) * 0.05) +
                (@as(f32, @floatFromInt((k % 23) + 1)) * 0.006);
        }
    }

    base0.data = @ptrCast(host0.ptr);
    s1.data = @ptrCast(host1.ptr);

    _ = try buf_ctx.allocateAndUpload(base0);
    _ = try buf_ctx.allocateAndUpload(s1);
    _ = try buf_ctx.allocateForTensor(s0);
    _ = try buf_ctx.allocateForTensor(y);

    var cgraph = try ggml.ggml_cgraph.init(allocator, 32);
    defer cgraph.deinit(allocator);
    try cgraph.build_forward_expand(y);

    const vk_backend = backend_mod.backendVkInit(allocator, 0) catch return error.SkipZigTest;
    defer backend_mod.backendVkFree(allocator, vk_backend);
    try backend_mod.backendGraphCompute(vk_backend, @ptrCast(&cgraph));

    const got = try readTensorF32(y, buf_ctx);
    defer allocator.free(got);

    for (0..ch_y) |cy| {
        const cx: usize = cy / gqa_ratio;
        for (0..M) |m| {
            var acc: f32 = 0;
            for (0..K) |k| {
                const a_idx: usize = k + K * (cx + ch_x * m);
                const b_idx: usize = k + K * cy;
                acc += @as(f32, host0[a_idx]) * host1[b_idx];
            }

            const out_idx: usize = m + M * cy;
            try std.testing.expectApproxEqAbs(acc, got[out_idx], 1e-2);
        }
    }
}

test "e2e: mul_mat_vec decode-style view f16xf32 produces correct output" {
    if (e2eVerbose()) {
        std.debug.print("\n=== E2E: MUL_MAT (decode-style view F16 x F32 vec) ===\n", .{});
    }

    const allocator = std.testing.allocator;

    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    _ = backend_mod.getRegistry(allocator) catch return error.SkipZigTest;
    defer backend_mod.deinitRegistry();

    if (!backend_mod.deviceSupportsOp(0, .mul_mat)) {
        return error.SkipZigTest;
    }

    if (buffer_context.getGlobalContext() == null) {
        const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
        buffer_context.initGlobalContext(allocator, dev) catch return error.SkipZigTest;
    }
    const buf_ctx = buffer_context.getGlobalContext() orelse return error.SkipZigTest;

    const ggml_ctx = ggml.ggml_init(allocator, .{ .mem_size = 16 * 1024 * 1024, .no_alloc = false, .pool_allocator = null }) catch return error.SkipZigTest;
    defer ggml.ggml_free(ggml_ctx);

    const head_dim: usize = 8;
    const n_ctx: usize = 8;

    const v_cache = ggml.ggml_new_tensor_3d(ggml_ctx, .F16, @intCast(head_dim), @intCast(n_ctx), 1);
    const probs = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, @intCast(n_ctx), 1);

    const nb1 = head_dim * @sizeOf(f16);
    const nb2 = nb1;
    const nb3 = v_cache.*.strides[2];

    const v_cache_view = ggml.ggml_view_4d(ggml_ctx, v_cache, @intCast(head_dim), 1, @intCast(n_ctx), 1, nb1, nb2, nb3, 0);
    const v_seq = ggml.ggml_permute(ggml_ctx, v_cache_view, 0, 2, 1, 3);
    const v_perm = ggml.ggml_permute(ggml_ctx, v_seq, 1, 0, 2, 3);
    const out = ggml.ggml_mul_mat(ggml_ctx, v_perm, probs);
    out.mul_mat_set_prec(.F32);

    const host_v = try allocator.alloc(f16, head_dim * n_ctx);
    defer allocator.free(host_v);
    const host_probs = try allocator.alloc(f32, n_ctx);
    defer allocator.free(host_probs);

    const weights = [_]f32{ 0.18251509, 0.18936767, 0.16589805, 0.17282498, 0.1325445, 0.15684974, 0.0, 0.0 };

    for (0..n_ctx) |token_idx| {
        host_probs[token_idx] = weights[token_idx];
        for (0..head_dim) |d| {
            const idx: usize = d + head_dim * token_idx;
            const value: f32 = (@as(f32, @floatFromInt((token_idx * 5 + d * 3 + 2) % 23)) * 0.05) - 0.4;
            host_v[idx] = @as(f16, @floatCast(value));
        }
    }

    v_cache.data = @ptrCast(host_v.ptr);
    probs.data = @ptrCast(host_probs.ptr);

    _ = try buf_ctx.allocateAndUpload(v_cache);
    _ = try buf_ctx.allocateAndUpload(probs);
    _ = try buf_ctx.getOrAllocate(v_cache_view);
    _ = try buf_ctx.allocateForTensor(v_seq);
    _ = try buf_ctx.allocateForTensor(v_perm);
    _ = try buf_ctx.allocateForTensor(out);

    var cgraph = try ggml.ggml_cgraph.init(allocator, 24);
    defer cgraph.deinit(allocator);
    try cgraph.build_forward_expand(out);

    const vk_backend = backend_mod.backendVkInit(allocator, 0) catch return error.SkipZigTest;
    defer backend_mod.backendVkFree(allocator, vk_backend);
    try backend_mod.backendGraphCompute(vk_backend, @ptrCast(&cgraph));

    const got = try readTensorF32(out, buf_ctx);
    defer allocator.free(got);

    for (0..head_dim) |d| {
        var acc: f32 = 0;
        for (0..n_ctx) |token_idx| {
            acc += @as(f32, host_v[d + head_dim * token_idx]) * host_probs[token_idx];
        }
        try std.testing.expectApproxEqAbs(acc, got[d], 1e-2);
    }
}

test "e2e: mul_mat_vec decode-style view repeated uploads stay correct" {
    const allocator = std.testing.allocator;

    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    _ = backend_mod.getRegistry(allocator) catch return error.SkipZigTest;
    defer backend_mod.deinitRegistry();

    if (!backend_mod.deviceSupportsOp(0, .mul_mat)) {
        return error.SkipZigTest;
    }

    if (buffer_context.getGlobalContext() == null) {
        const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
        buffer_context.initGlobalContext(allocator, dev) catch return error.SkipZigTest;
    }
    const buf_ctx = buffer_context.getGlobalContext() orelse return error.SkipZigTest;

    const ggml_ctx = ggml.ggml_init(allocator, .{ .mem_size = 16 * 1024 * 1024, .no_alloc = false, .pool_allocator = null }) catch return error.SkipZigTest;
    defer ggml.ggml_free(ggml_ctx);

    const head_dim: usize = 8;
    const n_ctx: usize = 8;

    const v_cache = ggml.ggml_new_tensor_3d(ggml_ctx, .F16, @intCast(head_dim), @intCast(n_ctx), 1);
    const probs = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, @intCast(n_ctx), 1);

    const nb1 = head_dim * @sizeOf(f16);
    const nb2 = nb1;
    const nb3 = v_cache.*.strides[2];

    const v_cache_view = ggml.ggml_view_4d(ggml_ctx, v_cache, @intCast(head_dim), 1, @intCast(n_ctx), 1, nb1, nb2, nb3, 0);
    const v_seq = ggml.ggml_permute(ggml_ctx, v_cache_view, 0, 2, 1, 3);
    const v_perm = ggml.ggml_permute(ggml_ctx, v_seq, 1, 0, 2, 3);
    const out = ggml.ggml_mul_mat(ggml_ctx, v_perm, probs);
    out.mul_mat_set_prec(.F32);

    const host_v = try allocator.alloc(f16, head_dim * n_ctx);
    defer allocator.free(host_v);
    const host_probs = try allocator.alloc(f32, n_ctx);
    defer allocator.free(host_probs);

    v_cache.data = @ptrCast(host_v.ptr);
    probs.data = @ptrCast(host_probs.ptr);

    _ = try buf_ctx.allocateAndUpload(v_cache);
    _ = try buf_ctx.allocateAndUpload(probs);
    _ = try buf_ctx.getOrAllocate(v_cache_view);
    _ = try buf_ctx.allocateForTensor(v_seq);
    _ = try buf_ctx.allocateForTensor(v_perm);
    _ = try buf_ctx.allocateForTensor(out);

    var cgraph = try ggml.ggml_cgraph.init(allocator, 24);
    defer cgraph.deinit(allocator);
    try cgraph.build_forward_expand(out);

    const vk_backend = backend_mod.backendVkInit(allocator, 0) catch return error.SkipZigTest;
    defer backend_mod.backendVkFree(allocator, vk_backend);

    for (0..32) |iter| {
        var norm: f32 = 0;
        for (0..n_ctx) |token_idx| {
            const raw = @as(f32, @floatFromInt((iter * 7 + token_idx * 5 + 3) % 19)) + 1.0;
            host_probs[token_idx] = raw;
            norm += raw;

            for (0..head_dim) |d| {
                const idx: usize = d + head_dim * token_idx;
                const value: f32 = (@as(f32, @floatFromInt((iter * 11 + token_idx * 5 + d * 3 + 2) % 29)) * 0.04) - 0.5;
                host_v[idx] = @as(f16, @floatCast(value));
            }
        }

        for (host_probs) |*value| {
            value.* /= norm;
        }

        _ = try buf_ctx.allocateAndUpload(v_cache);
        _ = try buf_ctx.allocateAndUpload(probs);
        try backend_mod.backendGraphCompute(vk_backend, @ptrCast(&cgraph));

        const got = try readTensorF32(out, buf_ctx);
        defer allocator.free(got);

        for (0..head_dim) |d| {
            var acc: f32 = 0;
            for (0..n_ctx) |token_idx| {
                acc += @as(f32, host_v[d + head_dim * token_idx]) * host_probs[token_idx];
            }
            try std.testing.expectApproxEqAbs(acc, got[d], 1e-2);
        }
    }
}

test "e2e: mul_mat_vec p021 f16xf32 produces correct output" {
    if (e2eVerbose()) {
        std.debug.print("\n=== E2E: MUL_MAT (P021 F16 x F32 vec) ===\n", .{});
    }

    const allocator = std.testing.allocator;

    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    _ = backend_mod.getRegistry(allocator) catch return error.SkipZigTest;
    defer backend_mod.deinitRegistry();

    if (!backend_mod.deviceSupportsOp(0, .mul_mat)) {
        return error.SkipZigTest;
    }

    if (buffer_context.getGlobalContext() == null) {
        const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
        buffer_context.initGlobalContext(allocator, dev) catch return error.SkipZigTest;
    }
    const buf_ctx = buffer_context.getGlobalContext() orelse return error.SkipZigTest;

    const ggml_ctx = ggml.ggml_init(allocator, .{ .mem_size = 16 * 1024 * 1024, .no_alloc = false, .pool_allocator = null }) catch return error.SkipZigTest;
    defer ggml.ggml_free(ggml_ctx);

    // This test is crafted to satisfy `shouldUseP021()`:
    // - s0: F16, permuted 0,2,1,3, dims (K, M, ch_x, 1)
    // - s1: F32, permuted 0,2,1,3, dims (K, 1, ch_y, 1)
    // - ch_y % ch_x == 0 (GQA ratio)
    const K: usize = 64;
    const M: usize = 128;
    const ch_x: usize = 2;
    const ch_y: usize = 4;
    try std.testing.expectEqual(@as(usize, 0), ch_y % ch_x);
    const gqa_ratio: usize = ch_y / ch_x;

    // Base layouts are contiguous and then permuted (view-only) in the graph.
    const base0 = ggml.ggml_new_tensor_4d(ggml_ctx, .F16, @intCast(K), @intCast(ch_x), @intCast(M), 1);
    const base1 = ggml.ggml_new_tensor_4d(ggml_ctx, .F32, @intCast(K), @intCast(ch_y), 1, 1);

    const s0 = ggml.ggml_permute(ggml_ctx, base0, 0, 2, 1, 3); // (K, M, ch_x, 1)
    const s1 = ggml.ggml_permute(ggml_ctx, base1, 0, 2, 1, 3); // (K, 1, ch_y, 1)

    const y = ggml.ggml_mul_mat(ggml_ctx, s0, s1);

    // Expected output layout: (M, 1, ch_y, 1)
    try std.testing.expectEqual(@as(i64, @intCast(M)), y.*.dims[0]);
    try std.testing.expectEqual(@as(i64, 1), y.*.dims[1]);
    try std.testing.expectEqual(@as(i64, @intCast(ch_y)), y.*.dims[2]);
    try std.testing.expectEqual(@as(i64, 1), y.*.dims[3]);

    const host0 = try allocator.alloc(f16, K * ch_x * M);
    defer allocator.free(host0);
    const host1 = try allocator.alloc(f32, K * ch_y);
    defer allocator.free(host1);

    // Fill base0 in its original layout: (K, ch_x, M)
    // Index: k + K * (cx + ch_x * m)
    for (0..M) |m| {
        for (0..ch_x) |cx| {
            for (0..K) |k| {
                const idx: usize = k + K * (cx + ch_x * m);
                const v: f32 = (@as(f32, @floatFromInt(m)) * 0.01) + (@as(f32, @floatFromInt(cx)) * 0.1) + (@as(f32, @floatFromInt(k)) * 0.001);
                host0[idx] = @as(f16, @floatCast(v));
            }
        }
    }

    // Fill base1 in its original layout: (K, ch_y)
    for (0..ch_y) |cy| {
        for (0..K) |k| {
            const idx: usize = k + K * cy;
            host1[idx] = (@as(f32, @floatFromInt(cy)) * 0.05) + (@as(f32, @floatFromInt(k)) * 0.002);
        }
    }

    base0.data = @ptrCast(host0.ptr);
    base1.data = @ptrCast(host1.ptr);

    _ = try buf_ctx.allocateAndUpload(base0);
    _ = try buf_ctx.allocateAndUpload(base1);
    _ = try buf_ctx.allocateForTensor(y);

    var cgraph = try ggml.ggml_cgraph.init(allocator, 64);
    defer cgraph.deinit(allocator);
    try cgraph.build_forward_expand(y);

    const vk_backend = backend_mod.backendVkInit(allocator, 0) catch return error.SkipZigTest;
    defer backend_mod.backendVkFree(allocator, vk_backend);
    try backend_mod.backendGraphCompute(vk_backend, @ptrCast(&cgraph));

    const got = try readTensorF32(y, buf_ctx);
    defer allocator.free(got);

    // CPU reference with GQA mapping: query head cy uses kv head cx = cy / gqa_ratio.
    // y dims: (M, 1, ch_y, 1) -> linear index = m + M * cy.
    for (0..ch_y) |cy| {
        const cx: usize = cy / gqa_ratio;
        for (0..M) |m| {
            var acc: f32 = 0;
            for (0..K) |k| {
                const w_idx: usize = k + K * (cx + ch_x * m);
                const x_idx: usize = k + K * cy;
                const wv: f32 = @as(f32, host0[w_idx]);
                acc += wv * host1[x_idx];
            }
            const out_idx: usize = m + M * cy;
            try std.testing.expectApproxEqAbs(acc, got[out_idx], 2e-2);
        }
    }
}

test "e2e: mul_mat_vec q4_0xf32 produces correct output" {
    if (e2eVerbose()) {
        std.debug.print("\n=== E2E: MUL_MAT (Q4_0 weights x F32 vec) ===\n", .{});
    }

    const allocator = std.testing.allocator;

    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    _ = backend_mod.getRegistry(allocator) catch return error.SkipZigTest;
    defer backend_mod.deinitRegistry();

    if (!backend_mod.deviceSupportsOp(0, .mul_mat)) {
        return error.SkipZigTest;
    }

    if (buffer_context.getGlobalContext() == null) {
        const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
        buffer_context.initGlobalContext(allocator, dev) catch return error.SkipZigTest;
    }
    const buf_ctx = buffer_context.getGlobalContext() orelse return error.SkipZigTest;

    const ggml_ctx = ggml.ggml_init(allocator, .{ .mem_size = 16 * 1024 * 1024, .no_alloc = false, .pool_allocator = null }) catch return error.SkipZigTest;
    defer ggml.ggml_free(ggml_ctx);

    // Q4_0 block requires K multiple of 32.
    const K: usize = 256;
    const M: usize = 8;

    const w = ggml.ggml_new_tensor_2d(ggml_ctx, .Q4_0, @intCast(K), @intCast(M));
    const x = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, @intCast(K), 1);
    const y = ggml.ggml_mul_mat(ggml_ctx, w, x);

    const row_bytes: usize = ggml.ggml_type.row_size(.Q4_0, @intCast(K));
    try std.testing.expectEqual(@as(usize, 144), row_bytes);

    const host_w = try allocator.alloc(u8, row_bytes * M);
    defer allocator.free(host_w);
    const host_x = try allocator.alloc(f32, K);
    defer allocator.free(host_x);

    for (0..K) |k| {
        host_x[k] = @as(f32, @floatFromInt(k)) * 0.001;
    }

    const BlockQ40 = ggml.BlockQ4_0;

    // Fill each row as contiguous q4_0 blocks:
    // - d=1.0
    // - nibble value n in [0..15] dequants to (n - 8) * d
    for (0..M) |m| {
        const row = host_w[m * row_bytes ..][0..row_bytes];
        @memset(row, 0);

        const blocks_per_row: usize = K / 32;
        try std.testing.expectEqual(@as(usize, 8), blocks_per_row);

        for (0..blocks_per_row) |b| {
            const blk_bytes = row[b * @sizeOf(BlockQ40) ..][0..@sizeOf(BlockQ40)];
            var blk: *BlockQ40 = @ptrCast(@alignCast(blk_bytes.ptr));
            blk.d = @as(f16, 1.0);

            const base_k: usize = b * 32;
            for (0..16) |j| {
                const k0: usize = base_k + j;
                const k1: usize = base_k + j + 16;

                const n0: u8 = @intCast((k0 + m) & 0xF);
                const n1: u8 = @intCast((k1 + m) & 0xF);
                blk.qs[j] = n0 | (n1 << 4);
            }
        }
    }

    w.data = @ptrCast(host_w.ptr);
    x.data = @ptrCast(host_x.ptr);

    _ = try buf_ctx.allocateAndUpload(w);
    _ = try buf_ctx.allocateAndUpload(x);
    _ = try buf_ctx.allocateForTensor(y);

    var cgraph = try ggml.ggml_cgraph.init(allocator, 32);
    defer cgraph.deinit(allocator);
    try cgraph.build_forward_expand(y);

    const vk_backend = backend_mod.backendVkInit(allocator, 0) catch return error.SkipZigTest;
    defer backend_mod.backendVkFree(allocator, vk_backend);
    try backend_mod.backendGraphCompute(vk_backend, @ptrCast(&cgraph));

    const got = try readTensorF32(y, buf_ctx);
    defer allocator.free(got);

    // CPU reference: wv(k,m) = ((k+m)&0xF) - 8, with d=1.
    for (0..M) |m| {
        var acc: f32 = 0;
        for (0..K) |k| {
            const wv: f32 = @as(f32, @floatFromInt(((k + m) & 0xF))) - 8.0;
            acc += wv * host_x[k];
        }
        try std.testing.expectApproxEqAbs(acc, got[m], 1e-1);
    }
}

test "e2e: mul_mat_vec q6_kxf32 produces correct output" {
    if (e2eVerbose()) {
        std.debug.print("\n=== E2E: MUL_MAT (Q6_K weights x F32 vec) ===\n", .{});
    }

    const allocator = std.testing.allocator;

    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    _ = backend_mod.getRegistry(allocator) catch return error.SkipZigTest;
    defer backend_mod.deinitRegistry();

    if (!backend_mod.deviceSupportsOp(0, .mul_mat)) {
        return error.SkipZigTest;
    }

    if (buffer_context.getGlobalContext() == null) {
        const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
        buffer_context.initGlobalContext(allocator, dev) catch return error.SkipZigTest;
    }
    const buf_ctx = buffer_context.getGlobalContext() orelse return error.SkipZigTest;

    const ggml_ctx = ggml.ggml_init(allocator, .{ .mem_size = 16 * 1024 * 1024, .no_alloc = false, .pool_allocator = null }) catch return error.SkipZigTest;
    defer ggml.ggml_free(ggml_ctx);

    const K: usize = 256;
    const M: usize = 8;

    const w = ggml.ggml_new_tensor_2d(ggml_ctx, .Q6_K, @intCast(K), @intCast(M));
    const x = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, @intCast(K), 1);
    const y = ggml.ggml_mul_mat(ggml_ctx, w, x);

    const row_bytes: usize = ggml.ggml_type.row_size(.Q6_K, @intCast(K));
    try std.testing.expectEqual(@as(usize, 210), row_bytes);

    const host_w = try allocator.alloc(u8, row_bytes * M);
    defer allocator.free(host_w);
    const host_x = try allocator.alloc(f32, K);
    defer allocator.free(host_x);

    for (0..K) |k| {
        host_x[k] = @as(f32, @floatFromInt(k)) * 0.001;
    }

    const BlockQ6K = ggml.BlockQ6_K;

    // Build a single q6_k super-block per row with:
    // - d = 1.0
    // - scales all 1
    // - encoded q values produce dequant weights wv(k,m) = ((k + m) & 0xF)
    //   (because raw = 32 + wv, and dequant subtracts 32)
    for (0..M) |m| {
        const row = host_w[m * row_bytes ..][0..row_bytes];
        @memset(row, 0);
        var blk: *BlockQ6K = @ptrCast(@alignCast(row.ptr));

        blk.d = @as(f16, 1.0);
        for (&blk.scales) |*s| s.* = 1;

        // Two 128-element chunks. For each l, we pack four 6-bit values into ql/qh.
        for (0..2) |chunk128| {
            const base_k: usize = chunk128 * 128;
            for (0..32) |l| {
                const k1: usize = base_k + l;
                const k2: usize = base_k + l + 32;
                const k3: usize = base_k + l + 64;
                const k4: usize = base_k + l + 96;

                const q1_raw: u8 = 32 + @as(u8, @intCast((k1 + m) & 0xF));
                const q2_raw: u8 = 32 + @as(u8, @intCast((k2 + m) & 0xF));
                const q3_raw: u8 = 32 + @as(u8, @intCast((k3 + m) & 0xF));
                const q4_raw: u8 = 32 + @as(u8, @intCast((k4 + m) & 0xF));

                const qh_byte: u8 = ((q1_raw >> 4) & 0x3) |
                    (((q2_raw >> 4) & 0x3) << 2) |
                    (((q3_raw >> 4) & 0x3) << 4) |
                    (((q4_raw >> 4) & 0x3) << 6);

                blk.qh[chunk128 * 32 + l] = qh_byte;
                blk.ql[chunk128 * 64 + l] = (q1_raw & 0xF) | ((q3_raw & 0xF) << 4);
                blk.ql[chunk128 * 64 + 32 + l] = (q2_raw & 0xF) | ((q4_raw & 0xF) << 4);
            }
        }
    }

    w.data = @ptrCast(host_w.ptr);
    x.data = @ptrCast(host_x.ptr);

    _ = try buf_ctx.allocateAndUpload(w);
    _ = try buf_ctx.allocateAndUpload(x);
    _ = try buf_ctx.allocateForTensor(y);

    var cgraph = try ggml.ggml_cgraph.init(allocator, 32);
    defer cgraph.deinit(allocator);
    try cgraph.build_forward_expand(y);

    const vk_backend = backend_mod.backendVkInit(allocator, 0) catch return error.SkipZigTest;
    defer backend_mod.backendVkFree(allocator, vk_backend);
    try backend_mod.backendGraphCompute(vk_backend, @ptrCast(&cgraph));

    const got = try readTensorF32(y, buf_ctx);
    defer allocator.free(got);

    for (0..M) |m| {
        var acc: f32 = 0;
        for (0..K) |k| {
            const wv: f32 = @floatFromInt((k + m) & 0xF);
            acc += wv * host_x[k];
        }
        try std.testing.expectApproxEqAbs(acc, got[m], 1e-1);
    }
}

test "e2e: mul_mat_vec q6_kxf32 repeated uploads stay correct" {
    const allocator = std.testing.allocator;

    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    _ = backend_mod.getRegistry(allocator) catch return error.SkipZigTest;
    defer backend_mod.deinitRegistry();

    if (!backend_mod.deviceSupportsOp(0, .mul_mat)) {
        return error.SkipZigTest;
    }

    if (buffer_context.getGlobalContext() == null) {
        const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
        buffer_context.initGlobalContext(allocator, dev) catch return error.SkipZigTest;
    }
    const buf_ctx = buffer_context.getGlobalContext() orelse return error.SkipZigTest;

    const ggml_ctx = ggml.ggml_init(allocator, .{ .mem_size = 16 * 1024 * 1024, .no_alloc = false, .pool_allocator = null }) catch return error.SkipZigTest;
    defer ggml.ggml_free(ggml_ctx);

    const K: usize = 256;
    const M: usize = 8;

    const w = ggml.ggml_new_tensor_2d(ggml_ctx, .Q6_K, @intCast(K), @intCast(M));
    const x = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, @intCast(K), 1);
    const y = ggml.ggml_mul_mat(ggml_ctx, w, x);

    const row_bytes: usize = ggml.ggml_type.row_size(.Q6_K, @intCast(K));
    try std.testing.expectEqual(@as(usize, 210), row_bytes);

    const host_w = try allocator.alloc(u8, row_bytes * M);
    defer allocator.free(host_w);
    const host_x = try allocator.alloc(f32, K);
    defer allocator.free(host_x);

    const BlockQ6K = ggml.BlockQ6_K;

    for (0..M) |m| {
        const row = host_w[m * row_bytes ..][0..row_bytes];
        @memset(row, 0);
        var blk: *BlockQ6K = @ptrCast(@alignCast(row.ptr));

        blk.d = @as(f16, 1.0);
        for (&blk.scales) |*s| s.* = 1;

        for (0..2) |chunk128| {
            const base_k: usize = chunk128 * 128;
            for (0..32) |l| {
                const k1: usize = base_k + l;
                const k2: usize = base_k + l + 32;
                const k3: usize = base_k + l + 64;
                const k4: usize = base_k + l + 96;

                const q1_raw: u8 = 32 + @as(u8, @intCast((k1 + m) & 0xF));
                const q2_raw: u8 = 32 + @as(u8, @intCast((k2 + m) & 0xF));
                const q3_raw: u8 = 32 + @as(u8, @intCast((k3 + m) & 0xF));
                const q4_raw: u8 = 32 + @as(u8, @intCast((k4 + m) & 0xF));

                const qh_byte: u8 = ((q1_raw >> 4) & 0x3) |
                    (((q2_raw >> 4) & 0x3) << 2) |
                    (((q3_raw >> 4) & 0x3) << 4) |
                    (((q4_raw >> 4) & 0x3) << 6);

                blk.qh[chunk128 * 32 + l] = qh_byte;
                blk.ql[chunk128 * 64 + l] = (q1_raw & 0xF) | ((q3_raw & 0xF) << 4);
                blk.ql[chunk128 * 64 + 32 + l] = (q2_raw & 0xF) | ((q4_raw & 0xF) << 4);
            }
        }
    }

    w.data = @ptrCast(host_w.ptr);
    x.data = @ptrCast(host_x.ptr);

    _ = try buf_ctx.allocateAndUpload(w);
    _ = try buf_ctx.allocateAndUpload(x);
    _ = try buf_ctx.allocateForTensor(y);

    var cgraph = try ggml.ggml_cgraph.init(allocator, 32);
    defer cgraph.deinit(allocator);
    try cgraph.build_forward_expand(y);

    const vk_backend = backend_mod.backendVkInit(allocator, 0) catch return error.SkipZigTest;
    defer backend_mod.backendVkFree(allocator, vk_backend);

    for (0..32) |iter| {
        for (0..K) |k| {
            const base: f32 = @as(f32, @floatFromInt((k * 7 + iter * 11 + 3) % 29));
            host_x[k] = (base - 14.0) * 0.015;
        }

        _ = try buf_ctx.allocateAndUpload(x);
        try backend_mod.backendGraphCompute(vk_backend, @ptrCast(&cgraph));

        const got = try readTensorF32(y, buf_ctx);
        defer allocator.free(got);

        for (0..M) |m| {
            var acc: f32 = 0;
            for (0..K) |k| {
                const wv: f32 = @floatFromInt((k + m) & 0xF);
                acc += wv * host_x[k];
            }
            try std.testing.expectApproxEqAbs(acc, got[m], 1e-1);
        }
    }
}

test "e2e: mul_mat_mat q6_kxf32 produces correct output" {
    if (e2eVerbose()) {
        std.debug.print("\n=== E2E: MUL_MAT (Q6_K weights x F32 mat) ===\n", .{});
    }

    const allocator = std.testing.allocator;

    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    _ = backend_mod.getRegistry(allocator) catch return error.SkipZigTest;
    defer backend_mod.deinitRegistry();

    if (!backend_mod.deviceSupportsOp(0, .mul_mat)) {
        return error.SkipZigTest;
    }

    if (buffer_context.getGlobalContext() == null) {
        const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
        buffer_context.initGlobalContext(allocator, dev) catch return error.SkipZigTest;
    }
    const buf_ctx = buffer_context.getGlobalContext() orelse return error.SkipZigTest;

    const ggml_ctx = ggml.ggml_init(allocator, .{ .mem_size = 32 * 1024 * 1024, .no_alloc = false, .pool_allocator = null }) catch return error.SkipZigTest;
    defer ggml.ggml_free(ggml_ctx);

    const K: usize = 256;
    const M: usize = 8;
    const N: usize = 33;

    const w = ggml.ggml_new_tensor_2d(ggml_ctx, .Q6_K, @intCast(K), @intCast(M));
    const x = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, @intCast(K), @intCast(N));
    const y = ggml.ggml_mul_mat(ggml_ctx, w, x);

    const row_bytes: usize = ggml.ggml_type.row_size(.Q6_K, @intCast(K));
    try std.testing.expectEqual(@as(usize, 210), row_bytes);

    const host_w = try allocator.alloc(u8, row_bytes * M);
    defer allocator.free(host_w);
    const host_x = try allocator.alloc(f32, K * N);
    defer allocator.free(host_x);

    // x[k, n] in ggml's row-major (contiguous) tensor memory for 2d is k-fastest.
    for (0..N) |n| {
        for (0..K) |k| {
            host_x[n * K + k] = @as(f32, @floatFromInt(k)) * 0.001 + @as(f32, @floatFromInt(n)) * 0.01;
        }
    }

    const BlockQ6K = ggml.BlockQ6_K;

    for (0..M) |m| {
        const row = host_w[m * row_bytes ..][0..row_bytes];
        @memset(row, 0);
        var blk: *BlockQ6K = @ptrCast(@alignCast(row.ptr));

        blk.d = @as(f16, 1.0);
        for (&blk.scales) |*s| s.* = 1;

        for (0..2) |chunk128| {
            const base_k: usize = chunk128 * 128;
            for (0..32) |l| {
                const k1: usize = base_k + l;
                const k2: usize = base_k + l + 32;
                const k3: usize = base_k + l + 64;
                const k4: usize = base_k + l + 96;

                const q1_raw: u8 = 32 + @as(u8, @intCast((k1 + m) & 0xF));
                const q2_raw: u8 = 32 + @as(u8, @intCast((k2 + m) & 0xF));
                const q3_raw: u8 = 32 + @as(u8, @intCast((k3 + m) & 0xF));
                const q4_raw: u8 = 32 + @as(u8, @intCast((k4 + m) & 0xF));

                const qh_byte: u8 = ((q1_raw >> 4) & 0x3) |
                    (((q2_raw >> 4) & 0x3) << 2) |
                    (((q3_raw >> 4) & 0x3) << 4) |
                    (((q4_raw >> 4) & 0x3) << 6);

                blk.qh[chunk128 * 32 + l] = qh_byte;
                blk.ql[chunk128 * 64 + l] = (q1_raw & 0xF) | ((q3_raw & 0xF) << 4);
                blk.ql[chunk128 * 64 + 32 + l] = (q2_raw & 0xF) | ((q4_raw & 0xF) << 4);
            }
        }
    }

    w.data = @ptrCast(host_w.ptr);
    x.data = @ptrCast(host_x.ptr);

    _ = try buf_ctx.allocateAndUpload(w);
    _ = try buf_ctx.allocateAndUpload(x);
    _ = try buf_ctx.allocateForTensor(y);

    var cgraph = try ggml.ggml_cgraph.init(allocator, 128);
    defer cgraph.deinit(allocator);
    try cgraph.build_forward_expand(y);

    const vk_backend = backend_mod.backendVkInit(allocator, 0) catch return error.SkipZigTest;
    defer backend_mod.backendVkFree(allocator, vk_backend);
    try backend_mod.backendGraphCompute(vk_backend, @ptrCast(&cgraph));

    const got = try readTensorF32(y, buf_ctx);
    defer allocator.free(got);

    // y is [M, N] with m-fastest for 2d output.
    for (0..N) |n| {
        for (0..M) |m| {
            var acc: f32 = 0;
            for (0..K) |k| {
                const wv: f32 = @floatFromInt((k + m) & 0xF);
                const xv: f32 = host_x[n * K + k];
                acc += wv * xv;
            }
            const idx: usize = n * M + m;
            try std.testing.expectApproxEqAbs(acc, got[idx], 2e-1);
        }
    }
}

test "e2e: backendGraphCompute executes add graph" {
    if (e2eVerbose()) {
        std.debug.print("\n=== E2E: backendGraphCompute ADD Graph Test ===\n", .{});
    }

    const allocator = std.testing.allocator;

    // Initialize Vulkan instance
    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    _ = backend_mod.getRegistry(allocator) catch return error.SkipZigTest;
    defer backend_mod.deinitRegistry();

    if (buffer_context.getGlobalContext() == null) {
        const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
        buffer_context.initGlobalContext(allocator, dev) catch return error.SkipZigTest;
    }
    const buf_ctx = buffer_context.getGlobalContext() orelse return error.SkipZigTest;

    // Create a ggml context with a backing arena. ggml tensor creation requires
    // allocatable storage; `mem_size=0` with `no_alloc=true` will produce tensors
    // with null `.data` and crash during construction.
    const ggml_ctx = ggml.ggml_init(allocator, .{ .mem_size = 16 * 1024 * 1024, .no_alloc = false, .pool_allocator = null }) catch return error.SkipZigTest;
    defer ggml.ggml_free(ggml_ctx);

    const a = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, 16);
    const b = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, 16);
    const out = ggml.ggml_add(ggml_ctx, a, b);

    // Fill inputs
    const host_a = try allocator.alloc(f32, 16);
    defer allocator.free(host_a);
    const host_b = try allocator.alloc(f32, 16);
    defer allocator.free(host_b);

    for (host_a, 0..) |*val, i| val.* = @as(f32, @floatFromInt(i));
    for (host_b, 0..) |*val, i| val.* = @as(f32, @floatFromInt(i * 2));
    a.data = @ptrCast(host_a.ptr);
    b.data = @ptrCast(host_b.ptr);

    // Upload/allocate buffers for graph tensors
    _ = try buf_ctx.allocateAndUpload(a);
    _ = try buf_ctx.allocateAndUpload(b);
    _ = try buf_ctx.allocateForTensor(out);

    // Build graph
    var cgraph = try ggml.ggml_cgraph.init(allocator, 32);
    defer cgraph.deinit(allocator);
    try cgraph.build_forward_expand(out);

    // Run through the actual backend graph path
    const vk_backend = backend_mod.backendVkInit(allocator, 0) catch return error.SkipZigTest;
    defer backend_mod.backendVkFree(allocator, vk_backend);

    try backend_mod.backendGraphCompute(vk_backend, @ptrCast(&cgraph));

    // Read back and verify
    const result = try readTensorF32(out, buf_ctx);
    defer allocator.free(result);

    for (result, 0..) |val, i| {
        const expected = host_a[i] + host_b[i];
        try std.testing.expectApproxEqAbs(expected, val, 0.001);
    }
}

test "e2e: backendGraphCompute GET_ROWS handles misaligned index views" {
    if (e2eVerbose()) {
        std.debug.print("\n=== E2E: backendGraphCompute GET_ROWS Misaligned Index View ===\n", .{});
    }

    const allocator = std.testing.allocator;

    // This test is specifically about descriptor offset/view handling. Keep it
    // single-device to avoid cross-device migrations affecting the buffers.
    _ = setenv("GGML_E2E_TRUE_MULTI_DEVICE", "0", 1);
    defer _ = unsetenv("GGML_E2E_TRUE_MULTI_DEVICE");

    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    _ = backend_mod.getRegistry(allocator) catch return error.SkipZigTest;
    defer backend_mod.deinitRegistry();

    if (buffer_context.getGlobalContext() == null) {
        const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
        buffer_context.initGlobalContext(allocator, dev) catch return error.SkipZigTest;
    }
    const buf_ctx = buffer_context.getGlobalContext() orelse return error.SkipZigTest;

    const ggml_ctx = ggml.ggml_init(allocator, .{ .mem_size = 16 * 1024 * 1024, .no_alloc = false, .pool_allocator = null }) catch return error.SkipZigTest;
    defer ggml.ggml_free(ggml_ctx);

    // Embedding table: [cols=4, rows=8]
    const a = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, 4, 8);
    const host_a = try allocator.alloc(f32, 4 * 8);
    defer allocator.free(host_a);
    for (0..8) |r| {
        for (0..4) |c| {
            host_a[r * 4 + c] = @as(f32, @floatFromInt(r * 10 + c));
        }
    }
    a.data = @ptrCast(host_a.ptr);

    // Index base tensor: length 8, but we take a view at a misaligned offset
    // (4 bytes). This exercises the GET_ROWS scratch-copy path.
    const idx_base = ggml.ggml_new_tensor_1d(ggml_ctx, .I32, 8);
    const host_idx = try allocator.alloc(i32, 8);
    defer allocator.free(host_idx);
    @memset(host_idx, 0);
    host_idx[1] = 2; // select row 2 (but stored at offset 4 bytes)
    idx_base.data = @ptrCast(host_idx.ptr);

    const idx_view = ggml.ggml_view_1d(ggml_ctx, idx_base, 1, 4);
    const out = ggml.ggml_get_rows(ggml_ctx, a, idx_view);

    _ = try buf_ctx.allocateAndUpload(a);
    _ = try buf_ctx.allocateAndUpload(idx_base);
    _ = try buf_ctx.getOrAllocate(idx_view);
    _ = try buf_ctx.allocateForTensor(out);

    var cgraph = try ggml.ggml_cgraph.init(allocator, 32);
    defer cgraph.deinit(allocator);
    try cgraph.build_forward_expand(out);

    const vk_backend = backend_mod.backendVkInit(allocator, 0) catch return error.SkipZigTest;
    defer backend_mod.backendVkFree(allocator, vk_backend);
    try backend_mod.backendGraphCompute(vk_backend, @ptrCast(&cgraph));

    const got = try readTensorF32(out, buf_ctx);
    defer allocator.free(got);

    // CPU reference: out is the selected row (row 2).
    for (0..4) |c| {
        const expected = @as(f32, @floatFromInt(2 * 10 + c));
        try std.testing.expectApproxEqAbs(expected, got[c], 0.001);
    }
}

test "e2e: backendGraphCompute executes add graph on two devices" {
    if (e2eVerbose()) {
        std.debug.print("\n=== E2E: backendGraphCompute ADD Graph (Multi-Device) ===\n", .{});
    }

    const allocator = std.testing.allocator;

    // Initialize Vulkan instance
    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    _ = backend_mod.getRegistry(allocator) catch return error.SkipZigTest;
    defer backend_mod.deinitRegistry();

    const device_count = instance.getDeviceCount();
    if (device_count < 2) {
        return error.SkipZigTest;
    }

    // Run the same small ADD graph on device 0 and device 1.
    // This validates that the backend can execute real work on both iGPU and dGPU
    // within a single process (no workload splitting yet).
    for (0..2) |device_idx| {
        const dev = device_init.getDevice(allocator, device_idx) catch return error.SkipZigTest;
        buffer_context.initGlobalContext(allocator, dev) catch return error.SkipZigTest;
        if (!buffer_context.setActiveDevice(device_idx)) return error.SkipZigTest;

        const buf_ctx = buffer_context.getGlobalContext() orelse return error.SkipZigTest;

        const ggml_ctx = ggml.ggml_init(allocator, .{ .mem_size = 16 * 1024 * 1024, .no_alloc = false, .pool_allocator = null }) catch return error.SkipZigTest;
        defer ggml.ggml_free(ggml_ctx);

        const a = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, 16);
        const b = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, 16);
        const out = ggml.ggml_add(ggml_ctx, a, b);

        const host_a = try allocator.alloc(f32, 16);
        defer allocator.free(host_a);
        const host_b = try allocator.alloc(f32, 16);
        defer allocator.free(host_b);

        for (host_a, 0..) |*val, i| val.* = @as(f32, @floatFromInt(i));
        for (host_b, 0..) |*val, i| val.* = @as(f32, @floatFromInt(i * 2));
        a.data = @ptrCast(host_a.ptr);
        b.data = @ptrCast(host_b.ptr);

        _ = try buf_ctx.allocateForTensorLocal(a);
        _ = try buf_ctx.allocateForTensorLocal(b);
        _ = try buf_ctx.allocateForTensorLocal(out);
        _ = try buf_ctx.allocateAndUpload(a);
        _ = try buf_ctx.allocateAndUpload(b);

        var cgraph = try ggml.ggml_cgraph.init(allocator, 32);
        defer cgraph.deinit(allocator);
        try cgraph.build_forward_expand(out);

        const vk_backend = backend_mod.backendVkInit(allocator, device_idx) catch return error.SkipZigTest;
        defer backend_mod.backendVkFree(allocator, vk_backend);

        try backend_mod.backendGraphCompute(vk_backend, @ptrCast(&cgraph));

        const result = try readTensorF32(out, buf_ctx);
        defer allocator.free(result);

        for (result, 0..) |val, i| {
            const expected = host_a[i] + host_b[i];
            try std.testing.expectApproxEqAbs(expected, val, 0.001);
        }
    }
}

test "e2e: backendGraphCompute migrates cross-device inputs (true multi-device)" {
    if (e2eVerbose()) {
        std.debug.print("\n=== E2E: backendGraphCompute Cross-Device Input Migration ===\n", .{});
    }

    const allocator = std.testing.allocator;

    // Initialize Vulkan instance
    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    _ = backend_mod.getRegistry(allocator) catch return error.SkipZigTest;
    defer backend_mod.deinitRegistry();

    const device_count = instance.getDeviceCount();
    if (device_count < 2) {
        return error.SkipZigTest;
    }

    // Default-on (when 2+ devices are visible) so E2E runs cover the true multi-device path.
    // Opt-out via `GGML_E2E_TRUE_MULTI_DEVICE=0`.
    if (!env.getBoolValue("GGML_E2E_TRUE_MULTI_DEVICE", true)) return error.SkipZigTest;

    // Create both device contexts.
    const dev0 = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
    const dev1 = device_init.getDevice(allocator, 1) catch return error.SkipZigTest;
    buffer_context.initGlobalContext(allocator, dev0) catch return error.SkipZigTest;
    buffer_context.initGlobalContext(allocator, dev1) catch return error.SkipZigTest;

    const ggml_ctx = ggml.ggml_init(allocator, .{ .mem_size = 16 * 1024 * 1024, .no_alloc = false, .pool_allocator = null }) catch return error.SkipZigTest;
    defer ggml.ggml_free(ggml_ctx);

    const a = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, 16);
    const b = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, 16);
    const out = ggml.ggml_add(ggml_ctx, a, b);

    const host_a = try allocator.alloc(f32, 16);
    defer allocator.free(host_a);
    const host_b = try allocator.alloc(f32, 16);
    defer allocator.free(host_b);

    for (host_a, 0..) |*val, i| val.* = @as(f32, @floatFromInt(i));
    for (host_b, 0..) |*val, i| val.* = @as(f32, @floatFromInt(i * 2));
    a.data = @ptrCast(host_a.ptr);
    b.data = @ptrCast(host_b.ptr);

    // Allocate `a` on device 0, `b` on device 1, and `out` on device 0.
    if (!buffer_context.setActiveDevice(0)) return error.SkipZigTest;
    const buf_ctx0 = buffer_context.getGlobalContext() orelse return error.SkipZigTest;
    _ = try buf_ctx0.allocateForTensorLocal(a);
    _ = try buf_ctx0.allocateAndUpload(a);

    if (!buffer_context.setActiveDevice(1)) return error.SkipZigTest;
    const buf_ctx1 = buffer_context.getGlobalContext() orelse return error.SkipZigTest;
    _ = try buf_ctx1.allocateForTensorLocal(b);
    _ = try buf_ctx1.allocateAndUpload(b);

    // Sanity: verify `b` is actually present on device 1.
    {
        const b_dev1 = try readTensorF32(b, buf_ctx1);
        defer allocator.free(b_dev1);
        for (b_dev1, 0..) |val, i| {
            try std.testing.expectApproxEqAbs(host_b[i], val, 0.001);
        }
    }

    if (!buffer_context.setActiveDevice(0)) return error.SkipZigTest;
    _ = try buf_ctx0.allocateForTensorLocal(out);

    // Ensure the initial ownership is device 1 so the backend must migrate.
    try std.testing.expectEqual(@as(?usize, 1), buffer_context.getTensorDeviceIdx(b));

    var cgraph = try ggml.ggml_cgraph.init(allocator, 32);
    defer cgraph.deinit(allocator);
    try cgraph.build_forward_expand(out);

    // Execute the graph with a backend context bound to device 0.
    // The backend should migrate `b` from device 1 to device 0 for this node.
    const vk_backend0 = backend_mod.backendVkInit(allocator, 0) catch return error.SkipZigTest;
    defer backend_mod.backendVkFree(allocator, vk_backend0);

    try backend_mod.backendGraphCompute(vk_backend0, @ptrCast(&cgraph));

    // After compute, `b` must be readable on device 0 for this node.
    // Note: ownership may remain on the original upload device (device 1) since
    // `b` is read-only input for this graph.
    {
        const b_dev0 = try readTensorF32(b, buf_ctx0);
        defer allocator.free(b_dev0);
        for (b_dev0, 0..) |val, i| {
            try std.testing.expectApproxEqAbs(host_b[i], val, 0.001);
        }
    }

    const result = try readTensorF32(out, buf_ctx0);
    defer allocator.free(result);

    for (result, 0..) |val, i| {
        const expected = host_a[i] + host_b[i];
        try std.testing.expectApproxEqAbs(expected, val, 0.001);
    }
}

test "e2e: backendGraphCompute executes chained add graph" {
    if (e2eVerbose()) {
        std.debug.print("\n=== E2E: backendGraphCompute Chained ADD Graph Test ===\n", .{});
    }

    const allocator = std.testing.allocator;

    // Initialize Vulkan instance
    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    _ = backend_mod.getRegistry(allocator) catch return error.SkipZigTest;
    defer backend_mod.deinitRegistry();

    if (buffer_context.getGlobalContext() == null) {
        const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
        buffer_context.initGlobalContext(allocator, dev) catch return error.SkipZigTest;
    }
    const buf_ctx = buffer_context.getGlobalContext() orelse return error.SkipZigTest;

    const ggml_ctx = ggml.ggml_init(allocator, .{ .mem_size = 16 * 1024 * 1024, .no_alloc = false, .pool_allocator = null }) catch return error.SkipZigTest;
    defer ggml.ggml_free(ggml_ctx);

    const a = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, 16);
    const b = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, 16);
    const c = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, 16);
    const t1 = ggml.ggml_add(ggml_ctx, a, b);
    const out = ggml.ggml_add(ggml_ctx, t1, c);

    const host_a = try allocator.alloc(f32, 16);
    defer allocator.free(host_a);
    const host_b = try allocator.alloc(f32, 16);
    defer allocator.free(host_b);
    const host_c = try allocator.alloc(f32, 16);
    defer allocator.free(host_c);

    for (host_a, 0..) |*val, i| val.* = @as(f32, @floatFromInt(i));
    for (host_b, 0..) |*val, i| val.* = @as(f32, @floatFromInt(i * 2));
    for (host_c, 0..) |*val, i| val.* = @as(f32, @floatFromInt(i * 3));
    a.data = @ptrCast(host_a.ptr);
    b.data = @ptrCast(host_b.ptr);
    c.data = @ptrCast(host_c.ptr);

    _ = try buf_ctx.allocateAndUpload(a);
    _ = try buf_ctx.allocateAndUpload(b);
    _ = try buf_ctx.allocateAndUpload(c);

    // Allocate buffers for all computed tensors in the graph.
    _ = try buf_ctx.allocateForTensor(t1);
    _ = try buf_ctx.allocateForTensor(out);

    var cgraph = try ggml.ggml_cgraph.init(allocator, 64);
    defer cgraph.deinit(allocator);
    try cgraph.build_forward_expand(out);

    const vk_backend = backend_mod.backendVkInit(allocator, 0) catch return error.SkipZigTest;
    defer backend_mod.backendVkFree(allocator, vk_backend);

    try backend_mod.backendGraphCompute(vk_backend, @ptrCast(&cgraph));

    const result = try readTensorF32(out, buf_ctx);
    defer allocator.free(result);

    for (result, 0..) |val, i| {
        const expected = host_a[i] + host_b[i] + host_c[i];
        try std.testing.expectApproxEqAbs(expected, val, 0.001);
    }
}

test "e2e: backendGraphCompute executes rms_norm+mul graph" {
    if (e2eVerbose()) {
        std.debug.print("\n=== E2E: backendGraphCompute RMS_NORM+MUL Graph Test ===\n", .{});
    }

    const allocator = std.testing.allocator;

    // Initialize Vulkan instance
    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    _ = backend_mod.getRegistry(allocator) catch return error.SkipZigTest;
    defer backend_mod.deinitRegistry();

    if (buffer_context.getGlobalContext() == null) {
        const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
        buffer_context.initGlobalContext(allocator, dev) catch return error.SkipZigTest;
    }
    const buf_ctx = buffer_context.getGlobalContext() orelse return error.SkipZigTest;

    const ggml_ctx = ggml.ggml_init(allocator, .{ .mem_size = 16 * 1024 * 1024, .no_alloc = false, .pool_allocator = null }) catch return error.SkipZigTest;
    defer ggml.ggml_free(ggml_ctx);

    const x = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, 16);
    const scale = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, 16);

    // Match current Vulkan fused path (push constant hard-coded epsilon).
    const eps: f32 = 1e-5;
    const rms = try ggml_ctx.rms_norm(x, eps);
    const out = ggml.ggml_mul(ggml_ctx, rms, scale);

    const host_x = try allocator.alloc(f32, 16);
    defer allocator.free(host_x);
    const host_scale = try allocator.alloc(f32, 16);
    defer allocator.free(host_scale);

    for (host_x, 0..) |*val, i| val.* = @as(f32, @floatFromInt(i + 1));
    for (host_scale, 0..) |*val, i| val.* = 0.5 + @as(f32, @floatFromInt(i)) * 0.01;
    x.data = @ptrCast(host_x.ptr);
    scale.data = @ptrCast(host_scale.ptr);

    _ = try buf_ctx.allocateAndUpload(x);
    _ = try buf_ctx.allocateAndUpload(scale);
    _ = try buf_ctx.allocateForTensor(rms);
    _ = try buf_ctx.allocateForTensor(out);

    // Sanity-check that buffers don't alias (would explain input corruption).
    {
        const x_buf = buf_ctx.getTensorBuffer(x) orelse return error.BufferNotFound;
        const scale_buf = buf_ctx.getTensorBuffer(scale) orelse return error.BufferNotFound;
        const out_buf = buf_ctx.getTensorBuffer(out) orelse return error.BufferNotFound;
        try std.testing.expect(x_buf.buffer != out_buf.buffer);
        try std.testing.expect(scale_buf.buffer != out_buf.buffer);
    }

    // Sanity-check uploads before dispatch.
    {
        const x_uploaded = try readTensorF32(x, buf_ctx);
        defer allocator.free(x_uploaded);
        const scale_uploaded = try readTensorF32(scale, buf_ctx);
        defer allocator.free(scale_uploaded);

        for (x_uploaded, 0..) |val, idx| {
            try std.testing.expectApproxEqAbs(host_x[idx], val, 0.0);
        }
        for (scale_uploaded, 0..) |val, idx| {
            try std.testing.expectApproxEqAbs(host_scale[idx], val, 0.0);
        }
    }

    var cgraph = try ggml.ggml_cgraph.init(allocator, 64);
    defer cgraph.deinit(allocator);
    try cgraph.build_forward_expand(out);

    const vk_backend = backend_mod.backendVkInit(allocator, 0) catch return error.SkipZigTest;
    defer backend_mod.backendVkFree(allocator, vk_backend);

    try backend_mod.backendGraphCompute(vk_backend, @ptrCast(&cgraph));

    // Sanity-check that the input wasn't overwritten by a bad descriptor binding.
    {
        const x_after = try readTensorF32(x, buf_ctx);
        defer allocator.free(x_after);
        for (x_after, 0..) |val, idx| {
            try std.testing.expectApproxEqAbs(host_x[idx], val, 0.0);
        }
    }

    const result = try readTensorF32(out, buf_ctx);
    defer allocator.free(result);

    // CPU reference: out = (x / sqrt(mean(x^2) + eps)) * scale
    var sumsq: f32 = 0;
    for (host_x) |v| sumsq += v * v;
    const mean: f32 = sumsq / @as(f32, @floatFromInt(host_x.len));
    const inv: f32 = 1.0 / @sqrt(mean + eps);

    for (result, 0..) |val, i| {
        const expected = host_x[i] * inv * host_scale[i];
        try std.testing.expectApproxEqAbs(expected, val, 0.01);
    }
}

test "E2E: scale_f32 covers elements beyond 256 and 512" {
    const allocator = std.testing.allocator;
    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    _ = backend_mod.getRegistry(allocator) catch return error.SkipZigTest;
    defer backend_mod.deinitRegistry();

    if (buffer_context.getGlobalContext() == null) {
        const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
        buffer_context.initGlobalContext(allocator, dev) catch return error.SkipZigTest;
    }
    const buf_ctx = buffer_context.getGlobalContext() orelse return error.SkipZigTest;

    const ggml_ctx = ggml.ggml_init(allocator, .{ .mem_size = 4 * 1024 * 1024, .no_alloc = false, .pool_allocator = null }) catch return error.SkipZigTest;
    defer ggml.ggml_free(ggml_ctx);

    const n: usize = 1024;
    const x = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, @intCast(n));
    const out = ggml.ggml_scale(ggml_ctx, x, 0.5);

    const host_x = try allocator.alloc(f32, n);
    defer allocator.free(host_x);
    for (host_x, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i + 1));
    x.data = @ptrCast(host_x.ptr);

    _ = try buf_ctx.allocateAndUpload(x);
    _ = try buf_ctx.allocateForTensor(out);

    var cgraph = try ggml.ggml_cgraph.init(allocator, 16);
    defer cgraph.deinit(allocator);
    try cgraph.build_forward_expand(out);

    const vk_backend = backend_mod.backendVkInit(allocator, 0) catch return error.SkipZigTest;
    defer backend_mod.backendVkFree(allocator, vk_backend);

    try backend_mod.backendGraphCompute(vk_backend, @ptrCast(&cgraph));

    const result = try readTensorF32(out, buf_ctx);
    defer allocator.free(result);
    for (result, 0..) |val, i| {
        try std.testing.expectApproxEqAbs(host_x[i] * 0.5, val, 1e-5);
    }
}

test "E2E: relu_f32 and get_rows_f32 cover full rows beyond 512" {
    const allocator = std.testing.allocator;
    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    _ = backend_mod.getRegistry(allocator) catch return error.SkipZigTest;
    defer backend_mod.deinitRegistry();

    if (buffer_context.getGlobalContext() == null) {
        const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
        buffer_context.initGlobalContext(allocator, dev) catch return error.SkipZigTest;
    }
    const buf_ctx = buffer_context.getGlobalContext() orelse return error.SkipZigTest;

    const ggml_ctx = ggml.ggml_init(allocator, .{ .mem_size = 4 * 1024 * 1024, .no_alloc = false, .pool_allocator = null }) catch return error.SkipZigTest;
    defer ggml.ggml_free(ggml_ctx);

    const cols: usize = 2048;
    const rows: usize = 2;
    const table = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, @intCast(cols), @intCast(rows));
    const idx = ggml.ggml_new_tensor_1d(ggml_ctx, .I32, 1);
    const row = ggml.ggml_get_rows(ggml_ctx, table, idx);
    const out = ggml.ggml_relu(ggml_ctx, row);

    const host_table = try allocator.alloc(f32, cols * rows);
    defer allocator.free(host_table);
    for (0..rows) |r| {
        for (0..cols) |c| {
            const signed: f32 = @as(f32, @floatFromInt(c)) - 1024.0;
            host_table[r * cols + c] = if (r == 1) signed else -signed;
        }
    }
    const host_idx = [_]i32{1};
    table.data = @ptrCast(host_table.ptr);
    idx.data = @ptrCast(@constCast(&host_idx));

    _ = try buf_ctx.allocateAndUpload(table);
    _ = try buf_ctx.allocateAndUpload(idx);
    _ = try buf_ctx.allocateForTensor(row);
    _ = try buf_ctx.allocateForTensor(out);

    var cgraph = try ggml.ggml_cgraph.init(allocator, 16);
    defer cgraph.deinit(allocator);
    try cgraph.build_forward_expand(out);

    const vk_backend = backend_mod.backendVkInit(allocator, 0) catch return error.SkipZigTest;
    defer backend_mod.backendVkFree(allocator, vk_backend);

    try backend_mod.backendGraphCompute(vk_backend, @ptrCast(&cgraph));

    const result = try readTensorF32(out, buf_ctx);
    defer allocator.free(result);
    for (result, 0..) |val, c| {
        const expected = @max(host_table[cols + c], 0.0);
        try std.testing.expectApproxEqAbs(expected, val, 1e-5);
    }
}

test "E2E: Q4_0 matvec K=1024 matches CPU across shared Q8_1 input" {
    const allocator = std.testing.allocator;
    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    _ = backend_mod.getRegistry(allocator) catch return error.SkipZigTest;
    defer backend_mod.deinitRegistry();

    if (buffer_context.getGlobalContext() == null) {
        const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
        buffer_context.initGlobalContext(allocator, dev) catch return error.SkipZigTest;
    }
    const buf_ctx = buffer_context.getGlobalContext() orelse return error.SkipZigTest;

    const ggml_ctx = ggml.ggml_init(allocator, .{ .mem_size = 16 * 1024 * 1024, .no_alloc = false, .pool_allocator = null }) catch return error.SkipZigTest;
    defer ggml.ggml_free(ggml_ctx);

    const K: usize = 1024;
    const M: usize = 8;
    const w0 = ggml.ggml_new_tensor_2d(ggml_ctx, .Q4_0, @intCast(K), @intCast(M));
    const w1 = ggml.ggml_new_tensor_2d(ggml_ctx, .Q4_0, @intCast(K), @intCast(M));
    const x = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, @intCast(K), 1);
    const y0 = ggml.ggml_mul_mat(ggml_ctx, w0, x);
    const y1 = ggml.ggml_mul_mat(ggml_ctx, w1, x);
    const out = ggml.ggml_add(ggml_ctx, y0, y1);

    const row_bytes: usize = ggml.ggml_type.row_size(.Q4_0, @intCast(K));
    const host_w0 = try allocator.alloc(u8, row_bytes * M);
    defer allocator.free(host_w0);
    const host_w1 = try allocator.alloc(u8, row_bytes * M);
    defer allocator.free(host_w1);
    const host_x = try allocator.alloc(f32, K);
    defer allocator.free(host_x);

    for (0..K) |k| {
        host_x[k] = @as(f32, @floatFromInt(@as(i32, @intCast(k % 29)) - 14)) * 0.05;
    }

    const BlockQ40 = ggml.BlockQ4_0;
    const blocks_per_row: usize = K / 32;
    for (0..M) |m| {
        for ([_][]u8{ host_w0, host_w1 }, [_]usize{ 0, 5 }) |hw, shift| {
            const row = hw[m * row_bytes ..][0..row_bytes];
            for (0..blocks_per_row) |b| {
                const blk_bytes = row[b * @sizeOf(BlockQ40) ..][0..@sizeOf(BlockQ40)];
                var blk: *BlockQ40 = @ptrCast(@alignCast(blk_bytes.ptr));
                blk.d = 0.5;
                for (0..16) |j| {
                    const k0 = b * 32 + j;
                    const k1 = b * 32 + j + 16;
                    const n0: u8 = @intCast((k0 + m + shift) & 0xF);
                    const n1: u8 = @intCast((k1 + m + shift) & 0xF);
                    blk.qs[j] = n0 | (n1 << 4);
                }
            }
        }
    }

    w0.data = @ptrCast(host_w0.ptr);
    w1.data = @ptrCast(host_w1.ptr);
    x.data = @ptrCast(host_x.ptr);

    _ = try buf_ctx.allocateAndUpload(w0);
    _ = try buf_ctx.allocateAndUpload(w1);
    _ = try buf_ctx.allocateAndUpload(x);
    _ = try buf_ctx.allocateForTensor(y0);
    _ = try buf_ctx.allocateForTensor(y1);
    _ = try buf_ctx.allocateForTensor(out);

    var cgraph = try ggml.ggml_cgraph.init(allocator, 32);
    defer cgraph.deinit(allocator);
    try cgraph.build_forward_expand(out);

    const vk_backend = backend_mod.backendVkInit(allocator, 0) catch return error.SkipZigTest;
    defer backend_mod.backendVkFree(allocator, vk_backend);

    try backend_mod.backendGraphCompute(vk_backend, @ptrCast(&cgraph));

    const result = try readTensorF32(out, buf_ctx);
    defer allocator.free(result);
    for (0..M) |m| {
        var expected: f32 = 0.0;
        for (0..K) |k| {
            const v0: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((k + m) & 0xF)) - 8)) * 0.5;
            const v1: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((k + m + 5) & 0xF)) - 8)) * 0.5;
            expected += (v0 + v1) * host_x[k];
        }
        try std.testing.expectApproxEqAbs(expected, result[m], 0.5);
    }
}

fn hasCachedPipelinePrefix(map: anytype, prefix: []const u8) bool {
    var it = map.valueIterator();
    while (it.next()) |p| {
        if (std.mem.startsWith(u8, p.*.name, prefix)) return true;
    }
    return false;
}

const MmvqProbe = struct {
    src0_type: ops.GgmlType,
    m: u32,
    n: u32,
    k: u32,
};

fn deviceProfileSupportsMmvq(dev: *const device_mod.VkDevice, probe: MmvqProbe) bool {
    if (!dev.supportsMmvqIntegerDot() or !dev.kernel.mmvq_types.has(probe.src0_type)) return false;
    const shape_types = if (probe.n == 1) dev.kernel.mmvq_n1_types else dev.kernel.mmvq_batch_types;
    if (!shape_types.has(probe.src0_type)) return false;
    const blk = probe.src0_type.blockSize();
    if (blk == 0 or probe.k == 0 or probe.k % blk != 0 or probe.k % ops.GgmlType.q8_1.blockSize() != 0) return false;
    if (!ops.supportsQ8_1MatVecSrcType(probe.src0_type)) return false;
    if (dev.kernel.mmvq_max_m) |max_m| {
        if (probe.m > max_m) return false;
    }
    if (dev.kernel.mmvq_max_k) |max_k| {
        if (probe.k > max_k) return false;
    }
    if (dev.kernel.mmvq_batch_override and probe.n > 1) return true;
    if (probe.n < (dev.kernel.mmvq_min_n orelse 0)) return false;
    if (probe.m < (dev.kernel.mmvq_min_m orelse 0)) return false;
    if (dev.kernel.mmvq_always_types.has(probe.src0_type)) return true;
    if (probe.k < (dev.kernel.mmvq_min_k orelse 0)) return false;
    if (dev.kernel.mmvq_max_k) |max_k| {
        if (probe.k > max_k) return false;
    }
    return true;
}

fn findDeviceAndContext(
    allocator: std.mem.Allocator,
    ctx_arg: anytype,
    comptime predicate: fn (*const device_mod.VkDevice, @TypeOf(ctx_arg)) bool,
) !struct { idx: usize, dev: *device_mod.VkDevice, buf_ctx: *buffer_context.BufferContext } {
    const count = instance.getDeviceCount();
    for (0..count) |idx| {
        const dev = device_init.getDevice(allocator, idx) catch continue;
        if (!predicate(dev, ctx_arg)) continue;
        if (buffer_context.getContextForDevice(idx) == null) {
            buffer_context.initGlobalContext(allocator, dev) catch continue;
        }
        if (!buffer_context.setActiveDevice(idx)) continue;
        const buf_ctx = buffer_context.getContextForDevice(idx) orelse continue;
        return .{ .idx = idx, .dev = dev, .buf_ctx = buf_ctx };
    }
    return error.SkipZigTest;
}

fn findDevice(
    allocator: std.mem.Allocator,
    ctx_arg: anytype,
    comptime predicate: fn (*const device_mod.VkDevice, @TypeOf(ctx_arg)) bool,
) !struct { idx: usize, dev: *device_mod.VkDevice } {
    const count = instance.getDeviceCount();
    for (0..count) |idx| {
        const dev = device_init.getDevice(allocator, idx) catch continue;
        if (predicate(dev, ctx_arg)) return .{ .idx = idx, .dev = dev };
    }
    return error.SkipZigTest;
}

test "E2E: Q6_K matvec K=2048 exercises profile-enabled MMVQ and matches CPU" {
    const allocator = std.testing.allocator;
    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    _ = backend_mod.getRegistry(allocator) catch return error.SkipZigTest;
    defer backend_mod.deinitRegistry();

    const K: usize = 2048;
    const M: usize = 4;
    const picked = try findDeviceAndContext(
        allocator,
        MmvqProbe{ .src0_type = .q6_k, .m = @intCast(M), .n = 1, .k = @intCast(K) },
        deviceProfileSupportsMmvq,
    );
    const buf_ctx = picked.buf_ctx;

    const ggml_ctx = ggml.ggml_init(allocator, .{ .mem_size = 16 * 1024 * 1024, .no_alloc = false, .pool_allocator = null }) catch return error.SkipZigTest;
    defer ggml.ggml_free(ggml_ctx);

    const w = ggml.ggml_new_tensor_2d(ggml_ctx, .Q6_K, @intCast(K), @intCast(M));
    const x = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, @intCast(K), 1);
    const y = ggml.ggml_mul_mat(ggml_ctx, w, x);

    const row_bytes: usize = ggml.ggml_type.row_size(.Q6_K, @intCast(K));
    const host_w = try allocator.alloc(u8, row_bytes * M);
    defer allocator.free(host_w);
    const host_x = try allocator.alloc(f32, K);
    defer allocator.free(host_x);
    for (0..K) |k| {
        host_x[k] = @as(f32, @floatFromInt(@as(i32, @intCast(k % 17)) - 8)) * 0.01;
    }

    const BlockQ6K = ggml.BlockQ6_K;
    const blocks_per_row: usize = K / 256;
    for (0..M) |m| {
        const row = host_w[m * row_bytes ..][0..row_bytes];
        @memset(row, 0);
        for (0..blocks_per_row) |b| {
            var blk: *BlockQ6K = @ptrCast(@alignCast(row[b * @sizeOf(BlockQ6K) ..].ptr));
            blk.d = @as(f16, 1.0);
            for (&blk.scales) |*s| s.* = 1;
            for (0..2) |chunk128| {
                const base_k: usize = b * 256 + chunk128 * 128;
                for (0..32) |l| {
                    const q1_raw: u8 = 32 + @as(u8, @intCast((base_k + l + m) & 0xF));
                    const q2_raw: u8 = 32 + @as(u8, @intCast((base_k + l + 32 + m) & 0xF));
                    const q3_raw: u8 = 32 + @as(u8, @intCast((base_k + l + 64 + m) & 0xF));
                    const q4_raw: u8 = 32 + @as(u8, @intCast((base_k + l + 96 + m) & 0xF));
                    blk.qh[chunk128 * 32 + l] = ((q1_raw >> 4) & 0x3) |
                        (((q2_raw >> 4) & 0x3) << 2) |
                        (((q3_raw >> 4) & 0x3) << 4) |
                        (((q4_raw >> 4) & 0x3) << 6);
                    blk.ql[chunk128 * 64 + l] = (q1_raw & 0xF) | ((q3_raw & 0xF) << 4);
                    blk.ql[chunk128 * 64 + 32 + l] = (q2_raw & 0xF) | ((q4_raw & 0xF) << 4);
                }
            }
        }
    }

    w.data = @ptrCast(host_w.ptr);
    x.data = @ptrCast(host_x.ptr);
    _ = try buf_ctx.allocateAndUpload(w);
    _ = try buf_ctx.allocateAndUpload(x);
    _ = try buf_ctx.allocateForTensor(y);

    var cgraph = try ggml.ggml_cgraph.init(allocator, 16);
    defer cgraph.deinit(allocator);
    try cgraph.build_forward_expand(y);

    const vk_backend = backend_mod.backendVkInit(allocator, picked.idx) catch return error.SkipZigTest;
    defer backend_mod.backendVkFree(allocator, vk_backend);

    try backend_mod.backendGraphCompute(vk_backend, @ptrCast(&cgraph));

    try std.testing.expect(picked.dev.pipeline_registry_initialized);
    try std.testing.expect(hasCachedPipelinePrefix(
        &picked.dev.pipeline_registry.dynamic_pipelines.mul_mat_vec,
        "mul_mat_vec_q6_k_q8_1_f32",
    ));

    const result = try readTensorF32(y, buf_ctx);
    defer allocator.free(result);
    for (0..M) |m| {
        var expected: f32 = 0.0;
        for (0..K) |k| {
            expected += @as(f32, @floatFromInt((k + m) & 0xF)) * host_x[k];
        }
        try std.testing.expectApproxEqAbs(expected, result[m], 0.25);
    }
}

test "E2E: MXFP4 matvec K=2048 exercises MMVQ and matches CPU" {
    const allocator = std.testing.allocator;
    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    _ = backend_mod.getRegistry(allocator) catch return error.SkipZigTest;
    defer backend_mod.deinitRegistry();

    const K: usize = 2048;
    const M: usize = 4;
    const picked = try findDeviceAndContext(
        allocator,
        MmvqProbe{ .src0_type = .mxfp4, .m = @intCast(M), .n = 1, .k = @intCast(K) },
        deviceProfileSupportsMmvq,
    );
    const buf_ctx = picked.buf_ctx;

    const ggml_ctx = ggml.ggml_init(allocator, .{ .mem_size = 16 * 1024 * 1024, .no_alloc = false, .pool_allocator = null }) catch return error.SkipZigTest;
    defer ggml.ggml_free(ggml_ctx);

    const w = ggml.ggml_new_tensor_2d(ggml_ctx, .MXFP4, @intCast(K), @intCast(M));
    const x = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, @intCast(K), 1);
    const y = ggml.ggml_mul_mat(ggml_ctx, w, x);

    const row_bytes: usize = ggml.ggml_type.row_size(.MXFP4, @intCast(K));
    const host_w = try allocator.alloc(u8, row_bytes * M);
    defer allocator.free(host_w);
    const host_x = try allocator.alloc(f32, K);
    defer allocator.free(host_x);
    for (0..K) |k| {
        host_x[k] = @as(f32, @floatFromInt(@as(i32, @intCast(k % 15)) - 7)) * 0.05;
    }

    const kvalues_mxfp4 = [_]f32{ 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 };
    const blocks_per_row: usize = K / 32;
    for (0..M) |m| {
        const row = host_w[m * row_bytes ..][0..row_bytes];
        for (0..blocks_per_row) |b| {
            const blk = row[b * 17 ..][0..17];
            blk[0] = 127; // e8m0_to_fp32(127) == 1.0
            for (0..16) |j| {
                const n0: u8 = @intCast((b * 32 + j + m) & 0xF);
                const n1: u8 = @intCast((b * 32 + j + 16 + m) & 0xF);
                blk[1 + j] = n0 | (n1 << 4);
            }
        }
    }

    w.data = @ptrCast(host_w.ptr);
    x.data = @ptrCast(host_x.ptr);
    _ = try buf_ctx.allocateAndUpload(w);
    _ = try buf_ctx.allocateAndUpload(x);
    _ = try buf_ctx.allocateForTensor(y);

    var cgraph = try ggml.ggml_cgraph.init(allocator, 16);
    defer cgraph.deinit(allocator);
    try cgraph.build_forward_expand(y);

    const vk_backend = backend_mod.backendVkInit(allocator, picked.idx) catch return error.SkipZigTest;
    defer backend_mod.backendVkFree(allocator, vk_backend);

    try backend_mod.backendGraphCompute(vk_backend, @ptrCast(&cgraph));

    try std.testing.expect(picked.dev.pipeline_registry_initialized);
    try std.testing.expect(hasCachedPipelinePrefix(
        &picked.dev.pipeline_registry.dynamic_pipelines.mul_mat_vec,
        "mul_mat_vec_mxfp4_q8_1_f32",
    ));

    const result = try readTensorF32(y, buf_ctx);
    defer allocator.free(result);
    for (0..M) |m| {
        var expected: f32 = 0.0;
        for (0..K) |k| {
            const n: usize = (k + m) & 0xF;
            expected += 0.5 * kvalues_mxfp4[n] * host_x[k];
        }
        try std.testing.expectApproxEqAbs(expected, result[m], 0.5);
    }
}

test "E2E: MXFP4 mul_mat_vec_id K=2048 exercises MMVQ and matches CPU" {
    const allocator = std.testing.allocator;
    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    _ = backend_mod.getRegistry(allocator) catch return error.SkipZigTest;
    defer backend_mod.deinitRegistry();

    const K: usize = 2048;
    const M: usize = 4;
    const N: usize = 2;
    const expert_count: usize = 2;
    const expert_slots: usize = 1;
    const picked = try findDeviceAndContext(
        allocator,
        MmvqProbe{ .src0_type = .mxfp4, .m = @intCast(M), .n = @intCast(N), .k = @intCast(K) },
        deviceProfileSupportsMmvq,
    );
    const buf_ctx = picked.buf_ctx;

    const ggml_ctx = ggml.ggml_init(allocator, .{ .mem_size = 16 * 1024 * 1024, .no_alloc = false, .pool_allocator = null }) catch return error.SkipZigTest;
    defer ggml.ggml_free(ggml_ctx);

    const w = ggml.ggml_new_tensor_3d(ggml_ctx, .MXFP4, @intCast(K), @intCast(M), @intCast(expert_count));
    const x = ggml.ggml_new_tensor_3d(ggml_ctx, .F32, @intCast(K), @intCast(N), @intCast(expert_slots));
    const ids = ggml.ggml_new_tensor_2d(ggml_ctx, .I32, @intCast(N), @intCast(expert_slots));
    const y = ggml.ggml_mul_mat_id(ggml_ctx, w, x, ids);
    defer buf_ctx.freeTensorBuffer(y);
    defer buf_ctx.freeTensorBuffer(ids);
    defer buf_ctx.freeTensorBuffer(x);
    defer buf_ctx.freeTensorBuffer(w);

    const row_bytes: usize = ggml.ggml_type.row_size(.MXFP4, @intCast(K));
    const host_w = try allocator.alloc(u8, row_bytes * M * expert_count);
    defer allocator.free(host_w);
    const host_x = try allocator.alloc(f32, K * N);
    defer allocator.free(host_x);
    const host_ids = [_]i32{ 1, 0 };

    const kvalues_mxfp4 = [_]f32{ 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 };
    const blocks_per_row: usize = K / 32;
    for (0..expert_count) |expert| {
        for (0..M) |m| {
            const row = host_w[(expert * M + m) * row_bytes ..][0..row_bytes];
            for (0..blocks_per_row) |b| {
                const blk = row[b * 17 ..][0..17];
                blk[0] = 127; // e8m0_to_fp32(127) == 1.0
                for (0..16) |j| {
                    const n0: u8 = @intCast((b * 32 + j + m + expert * 3) & 0xF);
                    const n1: u8 = @intCast((b * 32 + j + 16 + m + expert * 3) & 0xF);
                    blk[1 + j] = n0 | (n1 << 4);
                }
            }
        }
    }
    for (0..N) |slot| {
        for (0..K) |k| {
            host_x[slot * K + k] = @as(f32, @floatFromInt(@as(i32, @intCast((k + slot * 5) % 15)) - 7)) * 0.05;
        }
    }

    w.data = @ptrCast(host_w.ptr);
    x.data = @ptrCast(host_x.ptr);
    ids.data = @ptrCast(@constCast(&host_ids).ptr);
    _ = try buf_ctx.allocateAndUpload(w);
    _ = try buf_ctx.allocateAndUpload(x);
    _ = try buf_ctx.allocateAndUpload(ids);
    _ = try buf_ctx.allocateForTensor(y);

    var cgraph = try ggml.ggml_cgraph.init(allocator, 32);
    defer cgraph.deinit(allocator);
    try cgraph.build_forward_expand(y);

    const vk_backend = backend_mod.backendVkInit(allocator, picked.idx) catch return error.SkipZigTest;
    defer backend_mod.backendVkFree(allocator, vk_backend);

    try backend_mod.backendGraphCompute(vk_backend, @ptrCast(&cgraph));

    try std.testing.expect(picked.dev.pipeline_registry_initialized);
    try std.testing.expect(hasCachedPipelinePrefix(
        &picked.dev.pipeline_registry.dynamic_pipelines.mul_mat_vec_id,
        "mul_mat_vec_id_mxfp4_q8_1_f32",
    ));

    const result = try readTensorF32(y, buf_ctx);
    defer allocator.free(result);
    for (0..N) |slot| {
        const expert: usize = @intCast(host_ids[slot]);
        for (0..M) |m| {
            var expected: f32 = 0.0;
            for (0..K) |k| {
                const n: usize = (k + m + expert * 3) & 0xF;
                expected += 0.5 * kvalues_mxfp4[n] * host_x[slot * K + k];
            }
            try std.testing.expectApproxEqAbs(expected, result[slot * M + m], 0.5);
        }
    }
}

test "E2E: suballocator packs small buffers into shared slab and frees cleanly" {
    const allocator = std.testing.allocator;
    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    const picked = try findDevice(allocator, {}, struct {
        fn ok(dev: *const device_mod.VkDevice, _: void) bool {
            return !dev.disable_suballocation;
        }
    }.ok);
    const dev = picked.dev;

    const count: usize = 32;
    var bufs: [count]*buffer.VkBuffer = undefined;
    var created: usize = 0;
    defer {
        for (bufs[0..created]) |b| {
            buffer.destroyBuffer(allocator, b);
        }
    }

    for (0..count) |i| {
        bufs[i] = buffer.createBufferDevice(allocator, dev, 4096) catch return error.SkipZigTest;
        created += 1;
        try std.testing.expect(bufs[i].suballoc_slab_id != 0);
    }

    // Multiple buffers share the same VkDeviceMemory handle with non-overlapping offsets.
    const first_mem = bufs[0].device_memory;
    var shared_count: usize = 0;
    for (bufs[1..]) |b| {
        if (b.device_memory == first_mem) {
            shared_count += 1;
            try std.testing.expect(b.memory_offset >= bufs[0].alloc_size or bufs[0].memory_offset >= b.alloc_size);
        }
    }
    try std.testing.expect(shared_count > 0);

    // Explicitly destroy all buffers and confirm empty slab is released back to the driver.
    for (bufs[0..created]) |b| {
        buffer.destroyBuffer(allocator, b);
    }
    created = 0;
    try std.testing.expectEqual(@as(usize, 0), dev.suballocator.slabs.items.len);
}

test "E2E: F32 matmul split_k K=4096 matches CPU" {
    const allocator = std.testing.allocator;
    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    _ = backend_mod.getRegistry(allocator) catch return error.SkipZigTest;
    defer backend_mod.deinitRegistry();

    const picked = try findDeviceAndContext(allocator, {}, struct {
        fn ok(dev: *const device_mod.VkDevice, _: void) bool {
            return !dev.disable_split_k;
        }
    }.ok);
    const buf_ctx = picked.buf_ctx;

    const ggml_ctx = ggml.ggml_init(allocator, .{ .mem_size = 16 * 1024 * 1024, .no_alloc = false, .pool_allocator = null }) catch return error.SkipZigTest;
    defer ggml.ggml_free(ggml_ctx);

    // Exercise both vec4 (M=64, N=32) and scalar-tail (M=65, N=17, ne%4==1) split_k reduce paths.
    const shapes = [_]struct { m: usize, n: usize }{
        .{ .m = 64, .n = 32 },
        .{ .m = 65, .n = 17 },
    };
    const K: usize = 4096;

    const vk_backend = backend_mod.backendVkInit(allocator, picked.idx) catch return error.SkipZigTest;
    defer backend_mod.backendVkFree(allocator, vk_backend);
    try std.testing.expect(buf_ctx.device.pipeline_registry_initialized);
    try std.testing.expect(buf_ctx.device.pipeline_registry.getPipelineForMulMatSplitKReduce() != null);

    for (shapes) |shape| {
        const M = shape.m;
        const N = shape.n;
        const w = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, @intCast(K), @intCast(M));
        const x = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, @intCast(K), @intCast(N));
        const y = ggml.ggml_mul_mat(ggml_ctx, w, x);
        defer buf_ctx.freeTensorBuffer(y);
        defer buf_ctx.freeTensorBuffer(x);
        defer buf_ctx.freeTensorBuffer(w);

        const host_w = try allocator.alloc(f32, K * M);
        defer allocator.free(host_w);
        const host_x = try allocator.alloc(f32, K * N);
        defer allocator.free(host_x);
        for (0..M) |m| {
            for (0..K) |k| {
                host_w[m * K + k] = @as(f32, @floatFromInt(@as(i32, @intCast((k + m * 3) % 13)) - 6)) * 0.02;
            }
        }
        for (0..N) |n| {
            for (0..K) |k| {
                host_x[n * K + k] = @as(f32, @floatFromInt(@as(i32, @intCast((k + n * 5) % 11)) - 5)) * 0.02;
            }
        }

        w.data = @ptrCast(host_w.ptr);
        x.data = @ptrCast(host_x.ptr);
        _ = try buf_ctx.allocateAndUpload(w);
        _ = try buf_ctx.allocateAndUpload(x);
        _ = try buf_ctx.allocateForTensor(y);

        var cgraph = try ggml.ggml_cgraph.init(allocator, 16);
        defer cgraph.deinit(allocator);
        try cgraph.build_forward_expand(y);

        try backend_mod.backendGraphCompute(vk_backend, @ptrCast(&cgraph));

        const result = try readTensorF32(y, buf_ctx);
        defer allocator.free(result);
        for (0..N) |n| {
            for (0..M) |m| {
                var expected: f32 = 0.0;
                for (0..K) |k| {
                    expected += host_w[m * K + k] * host_x[n * K + k];
                }
                try std.testing.expectApproxEqAbs(expected, result[n * M + m], 1e-2);
            }
        }
    }
}
