// Opt-in CPU-side staging memcpy/memset autotuning.
//
// Goal: pick sensible defaults for parallel staging operations based on
// host memory bandwidth and available CPU cores.
//
// This is best-effort, fast, and must never fail Vulkan initialization.

const std = @import("std");
const utils = @import("../utils.zig");

pub const StagingTune = struct {
    enable_memcpy_parallel: bool = false,
    enable_memset_parallel: bool = false,
    min_bytes: usize = 8 * 1024 * 1024,
    max_threads: usize = 1,

    /// Approx 1-thread memcpy bandwidth used for decision-making (bytes/sec).
    cpu_memcpy_bw_1t_Bps: f64 = 0,

    /// Approx chosen-thread memcpy bandwidth used for decision-making (bytes/sec).
    cpu_memcpy_bw_best_Bps: f64 = 0,
};

pub fn autotune(allocator: std.mem.Allocator) ?StagingTune {
    // Keep this very cheap: small number of sizes and repeats.
    // If anything goes wrong, just skip.
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();

    const a = arena.allocator();

    const cpu_count = std.Thread.getCpuCount() catch 1;
    const max_threads_cap: usize = @min(@as(usize, 8), @max(@as(usize, 1), cpu_count));

    // If we effectively only have one CPU, parallelization won't help.
    if (max_threads_cap <= 1) {
        return .{ .enable_memcpy_parallel = false, .enable_memset_parallel = false, .min_bytes = 8 * 1024 * 1024, .max_threads = 1 };
    }

    const max_size: usize = 32 * 1024 * 1024;
    const src = a.alloc(u8, max_size) catch return null;
    const dst = a.alloc(u8, max_size) catch return null;

    // Touch pages.
    @memset(src, 0xA5);
    @memset(dst, 0);

    const thread_options: []const usize = if (max_threads_cap >= 8)
        &[_]usize{ 1, 2, 4, 8 }
    else if (max_threads_cap >= 4)
        &[_]usize{ 1, 2, 4 }
    else
        &[_]usize{ 1, 2 };

    const size_options = [_]usize{
        1 * 1024 * 1024,
        2 * 1024 * 1024,
        4 * 1024 * 1024,
        8 * 1024 * 1024,
        16 * 1024 * 1024,
        32 * 1024 * 1024,
    };

    // Measure memcpy throughput and pick:
    // - max_threads = smallest t achieving >= 90% of best throughput
    // - min_bytes = smallest size where best-parallel beats 1-thread by >= 7%
    var best_overall_bw: f64 = 0;
    var best_overall_threads: usize = 1;

    const repeats: usize = 3;

    var bw_1t_at_size_8mib: f64 = 0;
    var best_parallel_bw_at_size_8mib: f64 = 0;

    for (thread_options) |threads| {
        // Evaluate on 8 MiB as a representative size to choose max_threads.
        const bw = memcpyBandwidth(a, src, dst, 8 * 1024 * 1024, threads, repeats) orelse continue;
        if (threads == 1) bw_1t_at_size_8mib = bw;
        if (threads > 1 and bw > best_parallel_bw_at_size_8mib) best_parallel_bw_at_size_8mib = bw;

        if (bw > best_overall_bw) {
            best_overall_bw = bw;
            best_overall_threads = threads;
        }
    }

    // Find smallest thread count that achieves near-best.
    var chosen_threads: usize = 1;
    const target_bw: f64 = best_overall_bw * 0.90;
    for (thread_options) |threads| {
        const bw = memcpyBandwidth(a, src, dst, 8 * 1024 * 1024, threads, repeats) orelse continue;
        if (bw >= target_bw) {
            chosen_threads = threads;
            break;
        }
    }

    const chosen_bw_at_8mib: f64 = memcpyBandwidth(a, src, dst, 8 * 1024 * 1024, chosen_threads, repeats) orelse 0;

    // Determine crossover size for enabling parallel.
    var chosen_min_bytes: usize = 8 * 1024 * 1024;
    var found_crossover = false;
    for (size_options) |size| {
        const bw_1t = memcpyBandwidth(a, src, dst, size, 1, repeats) orelse continue;
        const bw_best = memcpyBandwidth(a, src, dst, size, chosen_threads, repeats) orelse continue;

        // Parallel benefit threshold; keep it modest to avoid regressions.
        if (bw_best >= bw_1t * 1.07) {
            chosen_min_bytes = size;
            found_crossover = true;
            break;
        }
    }

    // If we never found a reliable crossover, don't enable parallel by default.
    if (!found_crossover or chosen_threads <= 1) {
        return .{ .enable_memcpy_parallel = false, .enable_memset_parallel = false, .min_bytes = 8 * 1024 * 1024, .max_threads = 1, .cpu_memcpy_bw_1t_Bps = bw_1t_at_size_8mib, .cpu_memcpy_bw_best_Bps = chosen_bw_at_8mib };
    }

    // For memset, the threading behavior is usually similar enough; reuse.
    // If memcpy parallel doesn't beat single-thread at 8MiB, be conservative.
    const enable_parallel = (best_parallel_bw_at_size_8mib > 0 and bw_1t_at_size_8mib > 0 and best_parallel_bw_at_size_8mib >= bw_1t_at_size_8mib * 1.05);

    return .{
        .enable_memcpy_parallel = enable_parallel,
        .enable_memset_parallel = enable_parallel,
        .min_bytes = chosen_min_bytes,
        .max_threads = chosen_threads,
        .cpu_memcpy_bw_1t_Bps = bw_1t_at_size_8mib,
        .cpu_memcpy_bw_best_Bps = chosen_bw_at_8mib,
    };
}

fn memcpyBandwidth(
    allocator: std.mem.Allocator,
    src: []const u8,
    dst: []u8,
    size: usize,
    threads: usize,
    repeats: usize,
) ?f64 {
    _ = allocator;

    if (size == 0 or size > src.len or size > dst.len or repeats == 0) return null;
    if (threads == 0) return null;

    // Simple warmup.
    @memcpy(dst[0..size], src[0..size]);

    var timer = utils.Timer.start() orelse return null;
    var total_ns: u64 = 0;

    var r: usize = 0;
    while (r < repeats) : (r += 1) {
        timer.reset();
        if (threads <= 1) {
            @memcpy(dst[0..size], src[0..size]);
        } else {
            const chunk = (size + threads - 1) / threads;

            const Worker = struct {
                src_ptr: [*]const u8,
                dst_ptr: [*]u8,
                start: usize,
                end: usize,

                pub fn run(self: *@This()) void {
                    if (self.end <= self.start) return;
                    const n = self.end - self.start;
                    const src_slice = self.src_ptr[self.start .. self.start + n];
                    const dst_slice = self.dst_ptr[self.start .. self.start + n];
                    @memcpy(dst_slice, src_slice);
                }
            };

            var workers: [8]Worker = undefined;
            var ths: [8]std.Thread = undefined;
            var spawned: [8]bool = @splat(false);

            var i: usize = 0;
            while (i < threads) : (i += 1) {
                const s = i * chunk;
                if (s >= size) break;
                const e = @min(size, s + chunk);
                workers[i] = .{ .src_ptr = src.ptr, .dst_ptr = dst.ptr, .start = s, .end = e };
                const th = std.Thread.spawn(.{}, Worker.run, .{&workers[i]}) catch |err| {
                    std.log.debug("staging autotune thread spawn failed ({s}); running inline", .{@errorName(err)});
                    workers[i].run();
                    continue;
                };
                ths[i] = th;
                spawned[i] = true;
            }

            for (spawned, 0..) |did_spawn, idx| {
                if (!did_spawn) continue;
                ths[idx].join();
            }
        }
        const dt_ns: u64 = timer.read();
        if (dt_ns == 0) return null;
        total_ns +|= dt_ns;

        // Prevent optimization.
        std.mem.doNotOptimizeAway(dst[size - 1]);
    }

    const ns_per: f64 = @as(f64, @floatFromInt(total_ns)) / @as(f64, @floatFromInt(repeats));
    const sec: f64 = ns_per / 1e9;
    if (sec <= 0) return null;

    const bytes: f64 = @floatFromInt(size);
    return bytes / sec;
}

// ============================================================================
// Tests
// ============================================================================

test "StagingTune struct defaults" {
    const tune = StagingTune{};
    try std.testing.expect(!tune.enable_memcpy_parallel);
    try std.testing.expect(!tune.enable_memset_parallel);
    try std.testing.expectEqual(@as(usize, 8 * 1024 * 1024), tune.min_bytes);
    try std.testing.expectEqual(@as(usize, 1), tune.max_threads);
    try std.testing.expectEqual(@as(f64, 0), tune.cpu_memcpy_bw_1t_Bps);
    try std.testing.expectEqual(@as(f64, 0), tune.cpu_memcpy_bw_best_Bps);
}

test "memcpyBandwidth single thread" {
    const allocator = std.testing.allocator;

    const size = 1024 * 1024; // 1 MB
    const src = try allocator.alloc(u8, size);
    defer allocator.free(src);
    const dst = try allocator.alloc(u8, size);
    defer allocator.free(dst);

    @memset(src, 0xAB);
    @memset(dst, 0);

    const bw = memcpyBandwidth(allocator, src, dst, size, 1, 1);
    // Should return some positive bandwidth
    try std.testing.expect(bw != null);
    try std.testing.expect(bw.? > 0);

    // Verify copy actually happened
    try std.testing.expectEqual(@as(u8, 0xAB), dst[0]);
    try std.testing.expectEqual(@as(u8, 0xAB), dst[size - 1]);
}

test "memcpyBandwidth edge cases" {
    const allocator = std.testing.allocator;

    const src = try allocator.alloc(u8, 1024);
    defer allocator.free(src);
    const dst = try allocator.alloc(u8, 1024);
    defer allocator.free(dst);

    // Zero size
    try std.testing.expectEqual(@as(?f64, null), memcpyBandwidth(allocator, src, dst, 0, 1, 1));

    // Zero threads
    try std.testing.expectEqual(@as(?f64, null), memcpyBandwidth(allocator, src, dst, 1024, 0, 1));

    // Zero repeats
    try std.testing.expectEqual(@as(?f64, null), memcpyBandwidth(allocator, src, dst, 1024, 1, 0));

    // Size larger than buffer
    try std.testing.expectEqual(@as(?f64, null), memcpyBandwidth(allocator, src, dst, 2048, 1, 1));
}
