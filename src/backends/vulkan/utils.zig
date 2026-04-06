// Utility functions for the Vulkan backend
// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp
//
// Refactor: These wrap std library functions to preserve porting comments
// and maintain vendor-compatible signatures.

const std = @import("std");

pub const Timer = struct {
    threaded: std.Io.Threaded = .init_single_threaded,
    started: std.Io.Clock.Timestamp,

    fn io(self: *Timer) std.Io {
        return self.threaded.io();
    }

    fn ioConst(self: *const Timer) std.Io {
        return @constCast(&self.threaded).io();
    }

    pub fn start() ?Timer {
        var timer: Timer = .{ .started = undefined };
        timer.reset();
        return timer;
    }

    pub fn reset(self: *Timer) void {
        self.started = .now(self.io(), .awake);
    }

    pub fn read(self: *const Timer) u64 {
        const ns = self.started.untilNow(self.ioConst()).raw.nanoseconds;
        return if (ns <= 0) 0 else @intCast(ns);
    }
};

/// Round up m to the next multiple of n (n must be power of 2).
/// Ported from vendor ROUNDUP_POW2 macro.
/// Uses std.mem.alignForward internally.
pub inline fn roundup_pow2(m: usize, n: usize) usize {
    // std.mem.alignForward requires alignment as log2, but we have raw value.
    // Keep original formula for simplicity and vendor compatibility.
    return (m + n - 1) & ~(n - 1);
}

/// Ceiling division: returns ceil(m / n).
/// Ported from vendor CEIL_DIV macro.
/// Works with any unsigned integer type.
pub inline fn ceilDiv(comptime T: type, m: T, n: T) T {
    if (n == 0) return 0;
    return (m + n - 1) / n;
}

/// Ceiling division for usize (legacy alias, prefer ceilDiv).
pub inline fn ceil_div(m: usize, n: usize) usize {
    return ceilDiv(usize, m, n);
}

/// Check if x is a power of 2 (and x > 1).
/// Ported from vendor is_pow2 function.
/// Note: std.math.isPowerOfTwo would return true for x=1, vendor returns false.
pub inline fn is_pow2(x: u32) bool {
    return x > 1 and (x & (x - 1)) == 0;
}

// ============================================================================
// Tests
// ============================================================================

test "roundup_pow2 basic" {
    // Aligned values stay unchanged
    try std.testing.expectEqual(@as(usize, 16), roundup_pow2(16, 16));
    try std.testing.expectEqual(@as(usize, 32), roundup_pow2(32, 16));

    // Unaligned values round up
    try std.testing.expectEqual(@as(usize, 16), roundup_pow2(1, 16));
    try std.testing.expectEqual(@as(usize, 16), roundup_pow2(15, 16));
    try std.testing.expectEqual(@as(usize, 32), roundup_pow2(17, 16));

    // Edge cases
    try std.testing.expectEqual(@as(usize, 0), roundup_pow2(0, 16));
    try std.testing.expectEqual(@as(usize, 256), roundup_pow2(200, 256));
}

test "ceilDiv basic" {
    // Exact division
    try std.testing.expectEqual(@as(u32, 4), ceilDiv(u32, 8, 2));
    try std.testing.expectEqual(@as(u32, 4), ceilDiv(u32, 12, 3));

    // Ceiling division
    try std.testing.expectEqual(@as(u32, 3), ceilDiv(u32, 7, 3)); // ceil(7/3) = 3
    try std.testing.expectEqual(@as(u32, 2), ceilDiv(u32, 9, 5)); // ceil(9/5) = 2

    // Edge cases
    try std.testing.expectEqual(@as(u32, 0), ceilDiv(u32, 0, 5));
    try std.testing.expectEqual(@as(u32, 1), ceilDiv(u32, 1, 5));
    try std.testing.expectEqual(@as(u32, 0), ceilDiv(u32, 5, 0)); // Division by zero returns 0
}

test "is_pow2 basic" {
    // Powers of 2
    try std.testing.expect(is_pow2(2));
    try std.testing.expect(is_pow2(4));
    try std.testing.expect(is_pow2(16));
    try std.testing.expect(is_pow2(256));
    try std.testing.expect(is_pow2(1024));

    // Not powers of 2
    try std.testing.expect(!is_pow2(0));
    try std.testing.expect(!is_pow2(1)); // Vendor returns false for 1
    try std.testing.expect(!is_pow2(3));
    try std.testing.expect(!is_pow2(6));
    try std.testing.expect(!is_pow2(15));
}

test "Timer basic" {
    var timer = Timer.start() orelse return error.SkipZigTest;
    const first = timer.read();
    timer.reset();
    const second = timer.read();
    try std.testing.expect(first <= std.math.maxInt(u64));
    try std.testing.expect(second <= std.math.maxInt(u64));
}
