const std = @import("std");

const layer_split = @import("../../memory/layer_split.zig");

test "layer_split: parseFixedSplitSpec integer counts" {
    const allocator = std.testing.allocator;

    var spec = try layer_split.parseFixedSplitSpec(allocator, "  12, 8 ", 3);
    defer spec.deinit(allocator);

    switch (spec) {
        .counts => |counts| {
            try std.testing.expectEqual(@as(u32, 12), counts[0]);
            try std.testing.expectEqual(@as(u32, 8), counts[1]);
            try std.testing.expectEqual(@as(u32, 0), counts[2]);
        },
        else => return error.TestUnexpectedResult,
    }
}

test "layer_split: parseFixedSplitSpec float weights" {
    const allocator = std.testing.allocator;

    var spec = try layer_split.parseFixedSplitSpec(allocator, "0.5,0.25,0.25", 3);
    defer spec.deinit(allocator);

    switch (spec) {
        .weights => |weights| {
            try std.testing.expectApproxEqAbs(@as(f32, 0.5), weights[0], 1e-6);
            try std.testing.expectApproxEqAbs(@as(f32, 0.25), weights[1], 1e-6);
            try std.testing.expectApproxEqAbs(@as(f32, 0.25), weights[2], 1e-6);
        },
        else => return error.TestUnexpectedResult,
    }
}

test "layer_split: planFromCounts enforces sum" {
    const allocator = std.testing.allocator;

    const counts = [_]u32{ 2, 2 };
    try std.testing.expectError(
        error.FixedSplitSumMismatch,
        layer_split.planFromCounts(allocator, 5, &counts),
    );
}

test "layer_split: planFromCounts produces contiguous ranges" {
    const allocator = std.testing.allocator;

    const counts = [_]u32{ 2, 0, 3 };
    var plan = try layer_split.planFromCounts(allocator, 5, &counts);
    defer plan.deinit(allocator);

    try std.testing.expectEqual(@as(u32, 5), plan.n_layers);
    try std.testing.expectEqual(@as(usize, 2), plan.ranges.len);

    try std.testing.expectEqual(@as(usize, 0), plan.ranges[0].device_idx);
    try std.testing.expectEqual(@as(u32, 0), plan.ranges[0].layer_start);
    try std.testing.expectEqual(@as(u32, 2), plan.ranges[0].layer_end);

    try std.testing.expectEqual(@as(usize, 2), plan.ranges[1].device_idx);
    try std.testing.expectEqual(@as(u32, 2), plan.ranges[1].layer_start);
    try std.testing.expectEqual(@as(u32, 5), plan.ranges[1].layer_end);
}

test "layer_split: planFromWeights rounds and sums correctly" {
    const allocator = std.testing.allocator;

    const weights = [_]f32{ 1.0, 2.0 };
    var plan = try layer_split.planFromWeights(allocator, 6, &weights);
    defer plan.deinit(allocator);

    try std.testing.expectEqual(@as(usize, 2), plan.ranges.len);
    try std.testing.expectEqual(@as(usize, 0), plan.ranges[0].device_idx);
    try std.testing.expectEqual(@as(u32, 0), plan.ranges[0].layer_start);
    try std.testing.expectEqual(@as(u32, 2), plan.ranges[0].layer_end);

    try std.testing.expectEqual(@as(usize, 1), plan.ranges[1].device_idx);
    try std.testing.expectEqual(@as(u32, 2), plan.ranges[1].layer_start);
    try std.testing.expectEqual(@as(u32, 6), plan.ranges[1].layer_end);
}

test "layer_split: planFitFirstByVram assigns in priority order" {
    const allocator = std.testing.allocator;

    const free = [_]usize{
        100 * 1024 * 1024, // dev0
        300 * 1024 * 1024, // dev1
    };

    // Each layer costs 64 MiB, reserve 0.
    // dev0 fits 1, dev1 fits 4 => but only 4 layers total.
    var plan = try layer_split.planFitFirstByVram(allocator, 4, &free, 0, 64 * 1024 * 1024);
    defer plan.deinit(allocator);

    try std.testing.expectEqual(@as(usize, 2), plan.ranges.len);
    try std.testing.expectEqual(@as(usize, 0), plan.ranges[0].device_idx);
    try std.testing.expectEqual(@as(u32, 0), plan.ranges[0].layer_start);
    try std.testing.expectEqual(@as(u32, 1), plan.ranges[0].layer_end);

    try std.testing.expectEqual(@as(usize, 1), plan.ranges[1].device_idx);
    try std.testing.expectEqual(@as(u32, 1), plan.ranges[1].layer_start);
    try std.testing.expectEqual(@as(u32, 4), plan.ranges[1].layer_end);
}

test "layer_split: parseLayerIndexFromTensorName supports blk and layers" {
    try std.testing.expectEqual(@as(?u32, 12), layer_split.parseLayerIndexFromTensorName("blk.12.attn_q.weight"));
    try std.testing.expectEqual(@as(?u32, 3), layer_split.parseLayerIndexFromTensorName("layers.3.ffn.up"));
    try std.testing.expectEqual(@as(?u32, null), layer_split.parseLayerIndexFromTensorName("tok_embd.weight"));
}

test "layer_split: deviceForLayerFromCounts maps layers" {
    const counts = [_]u32{ 2, 0, 3 };
    try std.testing.expectEqual(@as(?usize, 0), layer_split.deviceForLayerFromCounts(&counts, 0));
    try std.testing.expectEqual(@as(?usize, 0), layer_split.deviceForLayerFromCounts(&counts, 1));
    try std.testing.expectEqual(@as(?usize, 2), layer_split.deviceForLayerFromCounts(&counts, 2));
    try std.testing.expectEqual(@as(?usize, 2), layer_split.deviceForLayerFromCounts(&counts, 4));
    try std.testing.expectEqual(@as(?usize, null), layer_split.deviceForLayerFromCounts(&counts, 5));
}
