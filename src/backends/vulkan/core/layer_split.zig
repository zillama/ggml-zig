const std = @import("std");

// Ported conceptually from vendor/llama.cpp/src/llama-model.cpp: `llama_model::load_tensors` layer assignment
// Note: vendor uses proportional splits (by free memory) for distributing GPU layers.
// This module implements a simpler v1 policy: contiguous layer ranges assigned in device priority order,
// using a fit-first strategy given per-layer memory cost estimates.

pub const LayerSplitRange = struct {
    /// Visible device index (after applying GGML_VK_VISIBLE_DEVICES filtering and ordering).
    device_idx: usize,

    /// Inclusive start layer index (0-based, repeating layers only).
    layer_start: u32,

    /// Exclusive end layer index (0-based).
    layer_end: u32,
};

pub const LayerSplitPlan = struct {
    /// Contiguous repeating-layer ranges per device, in assignment order.
    /// Ownership: the caller owns this slice.
    ranges: []LayerSplitRange,

    /// Number of repeating layers (typically hparams.n_layer).
    n_layers: u32,

    pub fn deinit(self: *LayerSplitPlan, allocator: std.mem.Allocator) void {
        allocator.free(self.ranges);
        self.* = undefined;
    }
};

pub const FixedSplitSpec = union(enum) {
    /// Explicit per-device layer counts; sum must equal n_layers.
    /// Ownership: the caller owns this slice.
    counts: []u32,

    /// Per-device weights that are normalized to produce layer counts.
    /// Ownership: the caller owns this slice.
    weights: []f32,

    pub fn deinit(self: *FixedSplitSpec, allocator: std.mem.Allocator) void {
        switch (self.*) {
            .counts => |v| allocator.free(v),
            .weights => |v| allocator.free(v),
        }
        self.* = undefined;
    }
};

pub const ParseError = error{
    EmptySpec,
    TooManyDevices,
    InvalidToken,
    NegativeValue,
    ZeroDevices,
    OutOfMemory,
};

/// Parse a fixed split spec string.
///
/// Format:
/// - Integers: "12,8,12" => per-device layer counts
/// - Floats:   "1,2,1" or "0.5,0.5" => per-device weights (normalized)
///
/// The number of entries must be <= n_devices; missing devices get 0.
pub fn parseFixedSplitSpec(allocator: std.mem.Allocator, spec: []const u8, n_devices: usize) ParseError!FixedSplitSpec {
    if (n_devices == 0) return error.ZeroDevices;

    const trimmed = std.mem.trim(u8, spec, " \t\r\n");
    if (trimmed.len == 0) return error.EmptySpec;

    var tokens = std.ArrayList([]const u8).empty;
    defer tokens.deinit(allocator);

    var it = std.mem.splitScalar(u8, trimmed, ',');
    while (it.next()) |raw| {
        const t = std.mem.trim(u8, raw, " \t\r\n");
        if (t.len == 0) continue;
        try tokens.append(allocator, t);
    }

    if (tokens.items.len == 0) return error.EmptySpec;
    if (tokens.items.len > n_devices) return error.TooManyDevices;

    const any_float = blk: {
        for (tokens.items) |t| {
            if (std.mem.indexOfScalar(u8, t, '.') != null) break :blk true;
            if (std.mem.indexOfScalar(u8, t, 'e') != null) break :blk true;
            if (std.mem.indexOfScalar(u8, t, 'E') != null) break :blk true;
        }
        break :blk false;
    };

    if (!any_float) {
        const counts = try allocator.alloc(u32, n_devices);
        @memset(counts, 0);
        errdefer allocator.free(counts);

        for (tokens.items, 0..) |t, i| {
            const v_i64 = std.fmt.parseInt(i64, t, 10) catch return error.InvalidToken;
            if (v_i64 < 0) return error.NegativeValue;
            counts[i] = @intCast(v_i64);
        }

        return FixedSplitSpec{ .counts = counts };
    }

    const weights = try allocator.alloc(f32, n_devices);
    @memset(weights, 0);
    errdefer allocator.free(weights);

    for (tokens.items, 0..) |t, i| {
        const v_f64 = std.fmt.parseFloat(f64, t) catch return error.InvalidToken;
        if (v_f64 < 0) return error.NegativeValue;
        weights[i] = @floatCast(v_f64);
    }

    return FixedSplitSpec{ .weights = weights };
}

pub const PlanError = error{
    ZeroLayers,
    NoDevices,
    FixedSplitSumMismatch,
    FitFirstCannotPlaceAllLayers,
    OutOfMemory,
};

/// Parse a repeating-layer index from a tensor name.
///
/// Supports common llama.cpp-style patterns:
/// - "blk.<n>." (e.g. "blk.12.attn_q.weight")
/// - "layers.<n>." (e.g. "layers.12.attn.q.weight")
///
/// Returns null when no layer index is found.
pub fn parseLayerIndexFromTensorName(name: []const u8) ?u32 {
    var start: usize = 0;
    while (start < name.len) : (start += 1) {
        switch (name[start]) {
            ' ', '\t', '\r', '\n', 0 => {},
            else => break,
        }
    }
    const rest_all = name[start..];
    if (rest_all.len < 6) return null;

    const after_prefix = if (rest_all[0] == 'b' and std.mem.startsWith(u8, rest_all, "blk."))
        rest_all[4..]
    else if (rest_all[0] == 'l' and std.mem.startsWith(u8, rest_all, "layers."))
        rest_all[7..]
    else
        return null;

    var idx: usize = 0;
    var value: u32 = 0;
    while (idx < after_prefix.len) : (idx += 1) {
        const c = after_prefix[idx];
        if (c == '.') {
            return if (idx == 0) null else value;
        }
        if (c < '0' or c > '9') return null;
        value = std.math.mul(u32, value, 10) catch return null;
        value = std.math.add(u32, value, @as(u32, c - '0')) catch return null;
    }
    return null;
}

/// Given explicit per-device layer counts, return which device owns a specific layer index.
///
/// This is intentionally usable even when the total number of layers is unknown at parse time.
/// Returns null when `layer_idx` falls outside the total range implied by `counts`.
pub fn deviceForLayerFromCounts(counts: []const u32, layer_idx: u32) ?usize {
    var cur: u32 = 0;
    for (counts, 0..) |c, dev_idx| {
        const next = cur + c;
        if (layer_idx >= cur and layer_idx < next) return dev_idx;
        cur = next;
    }
    return null;
}

fn appendRange(
    allocator: std.mem.Allocator,
    ranges: *std.ArrayList(LayerSplitRange),
    device_idx: usize,
    start: u32,
    end: u32,
) !void {
    if (end <= start) return;
    try ranges.append(allocator, .{ .device_idx = device_idx, .layer_start = start, .layer_end = end });
}

/// Compute a split plan using an explicit per-device layer count spec.
pub fn planFromCounts(
    allocator: std.mem.Allocator,
    n_layers: u32,
    counts: []const u32,
) PlanError!LayerSplitPlan {
    if (n_layers == 0) return error.ZeroLayers;
    if (counts.len == 0) return error.NoDevices;

    var sum: u32 = 0;
    for (counts) |c| sum +|= c;
    if (sum != n_layers) return error.FixedSplitSumMismatch;

    var ranges = std.ArrayList(LayerSplitRange).empty;
    errdefer ranges.deinit(allocator);

    var cur: u32 = 0;
    for (counts, 0..) |c, dev_idx| {
        const next = cur + c;
        try appendRange(allocator, &ranges, dev_idx, cur, next);
        cur = next;
    }

    return LayerSplitPlan{ .ranges = try ranges.toOwnedSlice(allocator), .n_layers = n_layers };
}

/// Compute a split plan using per-device weights (normalized to n_layers).
///
/// Rounding strategy:
/// - Compute floor allocations
/// - Distribute remaining layers to devices with largest fractional parts
pub fn planFromWeights(
    allocator: std.mem.Allocator,
    n_layers: u32,
    weights: []const f32,
) PlanError!LayerSplitPlan {
    if (n_layers == 0) return error.ZeroLayers;
    if (weights.len == 0) return error.NoDevices;

    var sum: f64 = 0;
    for (weights) |w| sum += @as(f64, w);
    if (sum <= 0) return error.FixedSplitSumMismatch;

    const n_devs = weights.len;

    // Stack-backed temp arrays — bounded by max_stack_devs, no dynamic allocation.
    const max_stack_devs = 64;
    if (n_devs > max_stack_devs) return error.OutOfMemory;
    var counts_buf: [max_stack_devs]u32 = undefined;
    var fracs_buf: [max_stack_devs]f64 = undefined;
    const counts = counts_buf[0..n_devs];
    const fracs = fracs_buf[0..n_devs];

    var used: u32 = 0;
    for (weights, 0..) |w, i| {
        const exact = (@as(f64, w) / sum) * @as(f64, @floatFromInt(n_layers));
        const flo = @floor(exact);
        const c: u32 = @intFromFloat(flo);
        counts[i] = c;
        used +|= c;
        fracs[i] = exact - flo;
    }

    var remaining: u32 = n_layers - used;
    while (remaining > 0) : (remaining -= 1) {
        var best_i: usize = 0;
        var best_f: f64 = -1;
        for (fracs, 0..) |f, i| {
            if (f > best_f) {
                best_f = f;
                best_i = i;
            }
        }
        counts[best_i] +|= 1;
        fracs[best_i] = 0;
    }

    return try planFromCounts(allocator, n_layers, counts);
}

/// Compute a split plan using per-device weights, but emit contiguous ranges in an explicit
/// device priority order.
///
/// `weights` is indexed by *visible device index*.
/// `order` is a permutation of visible device indices, highest priority first.
pub fn planFromWeightsWithOrder(
    allocator: std.mem.Allocator,
    n_layers: u32,
    order: []const usize,
    weights: []const f64,
) PlanError!LayerSplitPlan {
    if (n_layers == 0) return error.ZeroLayers;
    if (order.len == 0) return error.NoDevices;
    if (weights.len == 0) return error.NoDevices;

    var sum: f64 = 0;
    for (order) |dev_idx| {
        if (dev_idx >= weights.len) continue;
        const w = weights[dev_idx];
        if (w > 0) sum += w;
    }
    if (sum <= 0) return error.FixedSplitSumMismatch;

    const n_devs = weights.len;

    // Stack-backed temp arrays — bounded by max_stack_devs, no dynamic allocation.
    const max_stack_devs = 64;
    if (n_devs > max_stack_devs) return error.OutOfMemory;
    var counts_buf: [max_stack_devs]u32 = undefined;
    var fracs_buf: [max_stack_devs]f64 = undefined;
    const counts = counts_buf[0..n_devs];
    @memset(counts, 0);
    const fracs = fracs_buf[0..n_devs];
    @memset(fracs, 0);

    var used: u32 = 0;
    for (order) |dev_idx| {
        if (dev_idx >= n_devs) continue;
        const w = weights[dev_idx];
        if (w <= 0) continue;

        const exact = (w / sum) * @as(f64, @floatFromInt(n_layers));
        const flo = @floor(exact);
        const c: u32 = @intFromFloat(flo);
        counts[dev_idx] = c;
        used +|= c;
        fracs[dev_idx] = exact - flo;
    }

    var remaining: u32 = n_layers - used;
    while (remaining > 0) : (remaining -= 1) {
        var best_dev: ?usize = null;
        var best_frac: f64 = -1;
        for (order) |dev_idx| {
            if (dev_idx >= n_devs) continue;
            const f = fracs[dev_idx];
            if (f > best_frac) {
                best_frac = f;
                best_dev = dev_idx;
            }
        }
        const dev_idx = best_dev orelse order[0];
        counts[dev_idx] +|= 1;
        fracs[dev_idx] = 0;
    }

    var ranges = std.ArrayList(LayerSplitRange).empty;
    errdefer ranges.deinit(allocator);

    var cur: u32 = 0;
    for (order) |dev_idx| {
        if (dev_idx >= n_devs) continue;
        const c = counts[dev_idx];
        const next = cur + c;
        try appendRange(allocator, &ranges, dev_idx, cur, next);
        cur = next;
        if (cur >= n_layers) break;
    }

    if (cur != n_layers) return error.FitFirstCannotPlaceAllLayers;

    const owned = try ranges.toOwnedSlice(allocator);
    return LayerSplitPlan{ .ranges = owned, .n_layers = n_layers };
}

/// Fit-first plan: assign layers in device priority order, giving each device up to
/// `floor((free_bytes - reserve_bytes) / per_layer_bytes)` layers.
///
/// This planner is intentionally simple and does not attempt to model KV cache or activations.
pub fn planFitFirstByVram(
    allocator: std.mem.Allocator,
    n_layers: u32,
    free_bytes_per_device: []const usize,
    reserve_bytes: usize,
    per_layer_bytes: usize,
) PlanError!LayerSplitPlan {
    if (n_layers == 0) return error.ZeroLayers;
    if (free_bytes_per_device.len == 0) return error.NoDevices;
    if (per_layer_bytes == 0) return error.FitFirstCannotPlaceAllLayers;

    var ranges = std.ArrayList(LayerSplitRange).empty;
    errdefer ranges.deinit(allocator);

    var cur: u32 = 0;
    for (free_bytes_per_device, 0..) |free_bytes, dev_idx| {
        if (cur >= n_layers) break;

        const usable = if (free_bytes > reserve_bytes) free_bytes - reserve_bytes else 0;
        const cap_layers_usize = usable / per_layer_bytes;
        if (cap_layers_usize == 0) continue;

        const cap_layers_u32: u32 = if (cap_layers_usize > std.math.maxInt(u32)) std.math.maxInt(u32) else @intCast(cap_layers_usize);
        const remaining: u32 = n_layers - cur;
        const take: u32 = if (cap_layers_u32 < remaining) cap_layers_u32 else remaining;

        const next = cur + take;
        try appendRange(allocator, &ranges, dev_idx, cur, next);
        cur = next;
    }

    if (cur != n_layers) return error.FitFirstCannotPlaceAllLayers;

    return LayerSplitPlan{ .ranges = try ranges.toOwnedSlice(allocator), .n_layers = n_layers };
}

// ============================================================================
// Tests
// ============================================================================

test "parseLayerIndexFromTensorName basic" {
    // blk.N. pattern
    try std.testing.expectEqual(@as(?u32, 12), parseLayerIndexFromTensorName("blk.12.attn_q.weight"));
    try std.testing.expectEqual(@as(?u32, 0), parseLayerIndexFromTensorName("blk.0.ffn_up.weight"));
    try std.testing.expectEqual(@as(?u32, 127), parseLayerIndexFromTensorName("blk.127.output_norm.weight"));

    // layers.N. pattern
    try std.testing.expectEqual(@as(?u32, 5), parseLayerIndexFromTensorName("layers.5.attention.q_proj.weight"));

    // Invalid patterns
    try std.testing.expectEqual(@as(?u32, null), parseLayerIndexFromTensorName("token_embd.weight"));
    try std.testing.expectEqual(@as(?u32, null), parseLayerIndexFromTensorName("output.weight"));
    try std.testing.expectEqual(@as(?u32, null), parseLayerIndexFromTensorName(""));
    try std.testing.expectEqual(@as(?u32, null), parseLayerIndexFromTensorName("blk..weight"));
    try std.testing.expectEqual(@as(?u32, null), parseLayerIndexFromTensorName("blk.abc.weight"));
    try std.testing.expectEqual(@as(?u32, 0), parseLayerIndexFromTensorName("  \t\x00blk.0."));
    try std.testing.expectEqual(@as(?u32, null), parseLayerIndexFromTensorName("blk.12"));
    try std.testing.expectEqual(@as(?u32, null), parseLayerIndexFromTensorName("blk.99999999999999.weight"));
    try std.testing.expectEqual(@as(?u32, null), parseLayerIndexFromTensorName("blk.12\x00.weight"));
}

test "deviceForLayerFromCounts basic" {
    const counts = [_]u32{ 12, 8, 12 };

    // Device 0: layers 0-11
    try std.testing.expectEqual(@as(?usize, 0), deviceForLayerFromCounts(&counts, 0));
    try std.testing.expectEqual(@as(?usize, 0), deviceForLayerFromCounts(&counts, 11));

    // Device 1: layers 12-19
    try std.testing.expectEqual(@as(?usize, 1), deviceForLayerFromCounts(&counts, 12));
    try std.testing.expectEqual(@as(?usize, 1), deviceForLayerFromCounts(&counts, 19));

    // Device 2: layers 20-31
    try std.testing.expectEqual(@as(?usize, 2), deviceForLayerFromCounts(&counts, 20));
    try std.testing.expectEqual(@as(?usize, 2), deviceForLayerFromCounts(&counts, 31));

    // Out of range
    try std.testing.expectEqual(@as(?usize, null), deviceForLayerFromCounts(&counts, 32));
}

test "parseFixedSplitSpec integer counts" {
    const allocator = std.testing.allocator;

    var spec = try parseFixedSplitSpec(allocator, "12,8,12", 4);
    defer spec.deinit(allocator);

    try std.testing.expect(spec == .counts);
    try std.testing.expectEqual(@as(usize, 4), spec.counts.len);
    try std.testing.expectEqual(@as(u32, 12), spec.counts[0]);
    try std.testing.expectEqual(@as(u32, 8), spec.counts[1]);
    try std.testing.expectEqual(@as(u32, 12), spec.counts[2]);
    try std.testing.expectEqual(@as(u32, 0), spec.counts[3]); // Unspecified gets 0
}

test "parseFixedSplitSpec float weights" {
    const allocator = std.testing.allocator;

    var spec = try parseFixedSplitSpec(allocator, "1.5,2.0,0.5", 3);
    defer spec.deinit(allocator);

    try std.testing.expect(spec == .weights);
    try std.testing.expectEqual(@as(usize, 3), spec.weights.len);
    try std.testing.expectApproxEqAbs(@as(f32, 1.5), spec.weights[0], 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), spec.weights[1], 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), spec.weights[2], 0.001);
}

test "planFromCounts basic" {
    const allocator = std.testing.allocator;

    var plan = try planFromCounts(allocator, 32, &[_]u32{ 12, 8, 12 });
    defer plan.deinit(allocator);

    try std.testing.expectEqual(@as(u32, 32), plan.n_layers);
    try std.testing.expectEqual(@as(usize, 3), plan.ranges.len);

    try std.testing.expectEqual(@as(usize, 0), plan.ranges[0].device_idx);
    try std.testing.expectEqual(@as(u32, 0), plan.ranges[0].layer_start);
    try std.testing.expectEqual(@as(u32, 12), plan.ranges[0].layer_end);

    try std.testing.expectEqual(@as(usize, 1), plan.ranges[1].device_idx);
    try std.testing.expectEqual(@as(u32, 12), plan.ranges[1].layer_start);
    try std.testing.expectEqual(@as(u32, 20), plan.ranges[1].layer_end);

    try std.testing.expectEqual(@as(usize, 2), plan.ranges[2].device_idx);
    try std.testing.expectEqual(@as(u32, 20), plan.ranges[2].layer_start);
    try std.testing.expectEqual(@as(u32, 32), plan.ranges[2].layer_end);
}

test "planFromWeights basic" {
    const allocator = std.testing.allocator;

    // Equal weights should produce equal splits
    var plan = try planFromWeights(allocator, 30, &[_]f32{ 1.0, 1.0, 1.0 });
    defer plan.deinit(allocator);

    try std.testing.expectEqual(@as(u32, 30), plan.n_layers);
    try std.testing.expectEqual(@as(usize, 3), plan.ranges.len);

    // Each device gets 10 layers
    try std.testing.expectEqual(@as(u32, 10), plan.ranges[0].layer_end - plan.ranges[0].layer_start);
    try std.testing.expectEqual(@as(u32, 10), plan.ranges[1].layer_end - plan.ranges[1].layer_start);
    try std.testing.expectEqual(@as(u32, 10), plan.ranges[2].layer_end - plan.ranges[2].layer_start);
}

test "planFitFirstByVram basic" {
    const allocator = std.testing.allocator;

    // Device 0: 4GB free, Device 1: 8GB free
    // Per layer: 500MB, Reserve: 1GB
    // Device 0 can fit: (4GB - 1GB) / 500MB = 6 layers
    // Device 1 can fit: (8GB - 1GB) / 500MB = 14 layers
    const free_bytes = [_]usize{
        4 * 1024 * 1024 * 1024, // 4GB
        8 * 1024 * 1024 * 1024, // 8GB
    };
    const per_layer = 500 * 1024 * 1024; // 500MB
    const reserve = 1024 * 1024 * 1024; // 1GB

    var plan = try planFitFirstByVram(allocator, 16, &free_bytes, reserve, per_layer);
    defer plan.deinit(allocator);

    try std.testing.expectEqual(@as(u32, 16), plan.n_layers);
    // Device 0 gets first 6 layers, Device 1 gets remaining 10
    try std.testing.expectEqual(@as(usize, 2), plan.ranges.len);
    try std.testing.expectEqual(@as(u32, 6), plan.ranges[0].layer_end);
    try std.testing.expectEqual(@as(u32, 16), plan.ranges[1].layer_end);
}

test "planFromWeightsWithOrder respects order" {
    const allocator = std.testing.allocator;

    const order = [_]usize{ 1, 0 };
    const weights = [_]f64{ 1.0, 1.0 };

    var plan = try planFromWeightsWithOrder(allocator, 10, &order, &weights);
    defer plan.deinit(allocator);

    try std.testing.expectEqual(@as(usize, 2), plan.ranges.len);
    try std.testing.expectEqual(@as(usize, 1), plan.ranges[0].device_idx);
    try std.testing.expectEqual(@as(u32, 0), plan.ranges[0].layer_start);
    try std.testing.expectEqual(@as(u32, 5), plan.ranges[0].layer_end);
    try std.testing.expectEqual(@as(usize, 0), plan.ranges[1].device_idx);
    try std.testing.expectEqual(@as(u32, 5), plan.ranges[1].layer_start);
    try std.testing.expectEqual(@as(u32, 10), plan.ranges[1].layer_end);
}
