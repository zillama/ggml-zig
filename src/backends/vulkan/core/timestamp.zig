const std = @import("std");
const vk_mod = @import("vk.zig");
const vk = vk_mod.vk;

pub const TimestampQuery = struct {
    query_pool: vk.QueryPool,
    query_count: u32,

    pub fn init(vkd: vk.DeviceWrapper, device: vk.Device, query_count: u32) !TimestampQuery {
        if (query_count == 0) return error.InvalidQueryCount;

        const info = vk.QueryPoolCreateInfo{
            .query_type = .timestamp,
            .query_count = query_count,
            .pipeline_statistics = .{},
        };

        const pool = try vkd.createQueryPool(device, &info, null);
        return .{ .query_pool = pool, .query_count = query_count };
    }

    pub fn deinit(self: *TimestampQuery, vkd: vk.DeviceWrapper, device: vk.Device) void {
        if (self.query_pool != .null_handle) {
            vkd.destroyQueryPool(device, self.query_pool, null);
            self.query_pool = .null_handle;
        }
    }

    pub fn cmdResetAll(self: *const TimestampQuery, vkd: vk.DeviceWrapper, cmd: vk.CommandBuffer) void {
        vkd.cmdResetQueryPool(cmd, self.query_pool, 0, self.query_count);
    }

    pub fn cmdWrite(self: *const TimestampQuery, vkd: vk.DeviceWrapper, cmd: vk.CommandBuffer, stage: vk.PipelineStageFlags, query: u32) void {
        vkd.cmdWriteTimestamp(cmd, stage, self.query_pool, query);
    }

    pub fn readU64Pair(
        self: *const TimestampQuery,
        vkd: vk.DeviceWrapper,
        device: vk.Device,
        first_query: u32,
    ) !struct { start: u64, end: u64 } {
        if (first_query + 1 >= self.query_count) return error.QueryOutOfRange;

        var data: [2]u64 = .{ 0, 0 };
        const flags = vk.QueryResultFlags{ .@"64_bit" = true, .wait_bit = true };

        _ = try vkd.getQueryPoolResults(
            device,
            self.query_pool,
            first_query,
            2,
            @sizeOf(@TypeOf(data)),
            &data,
            @sizeOf(u64),
            flags,
        );

        return .{ .start = data[0], .end = data[1] };
    }

    pub fn ticksToNs(timestamp_period: f32, ticks: u64) u64 {
        // timestampPeriod is in nanoseconds per tick (per Vulkan spec).
        const ns_f64: f64 = @as(f64, @floatCast(timestamp_period)) * @as(f64, @floatFromInt(ticks));
        if (ns_f64 <= 0) return 0;
        if (ns_f64 >= @as(f64, @floatFromInt(std.math.maxInt(u64)))) return std.math.maxInt(u64);
        return @intFromFloat(ns_f64);
    }

    pub fn deltaNs(timestamp_period: f32, start: u64, end: u64) u64 {
        if (end <= start) return 0;
        return ticksToNs(timestamp_period, end - start);
    }
};

// ============================================================================
// Tests
// ============================================================================

test "ticksToNs basic" {
    // 1.0 ns/tick period
    try std.testing.expectEqual(@as(u64, 1000), TimestampQuery.ticksToNs(1.0, 1000));
    try std.testing.expectEqual(@as(u64, 0), TimestampQuery.ticksToNs(1.0, 0));

    // 83.333 ns/tick period (12 MHz timestamp frequency, typical for some GPUs)
    try std.testing.expectEqual(@as(u64, 83333), TimestampQuery.ticksToNs(83.333, 1000));

    // Very small period
    try std.testing.expectEqual(@as(u64, 1), TimestampQuery.ticksToNs(0.001, 1000));
}

test "deltaNs basic" {
    // Normal case: end > start
    try std.testing.expectEqual(@as(u64, 500), TimestampQuery.deltaNs(1.0, 100, 600));

    // Edge case: end == start
    try std.testing.expectEqual(@as(u64, 0), TimestampQuery.deltaNs(1.0, 100, 100));

    // Edge case: end < start (wrap-around, returns 0)
    try std.testing.expectEqual(@as(u64, 0), TimestampQuery.deltaNs(1.0, 600, 100));
}

test "ticksToNs overflow handling" {
    // Very large tick count should saturate to maxInt
    const huge_ticks: u64 = std.math.maxInt(u64);
    const result = TimestampQuery.ticksToNs(1.0, huge_ticks);
    try std.testing.expectEqual(std.math.maxInt(u64), result);
}
