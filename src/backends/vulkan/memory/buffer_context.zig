// Buffer Context - Tensor to VkBuffer Mapping
//
// Manages the mapping between GGML tensors and Vulkan buffers.
// This is the integration layer that connects GGML's tensor abstraction
// with the Vulkan backend's buffer management.

const std = @import("std");
const builtin = @import("builtin");
const ggml = @import("../../../ggml.zig");
const utils = @import("../utils.zig");
const buffer = @import("buffer.zig");
const device_mod = @import("../device/device.zig");
const device_init = @import("../device/device_init.zig");
const queue_mod = @import("../device/queue.zig");
const instance = @import("../device/instance.zig");
const memory = @import("memory.zig");
const env = @import("../env.zig");
const vk_mod = @import("../core/vk.zig");
const vk = vk_mod.vk;
const layer_split = @import("../core/layer_split.zig");
const autotune_gpu_mem = @import("../core/autotune_gpu_mem.zig");
const device_bench = @import("../core/device_bench.zig");

fn retainDeferredDestroyFallback(head: *?*buffer.VkBuffer, buf: *buffer.VkBuffer) void {
    buf.deferred_destroy_next = head.*;
    head.* = buf;
}

fn appendLayerTensor(
    layer_tensors: *std.AutoHashMap(u32, std.ArrayList(*ggml.ggml_tensor_struct)),
    allocator: std.mem.Allocator,
    layer_idx: u32,
    tensor: *ggml.ggml_tensor_struct,
) BufferContextError!void {
    const gop = layer_tensors.getOrPut(layer_idx) catch return BufferContextError.OutOfMemory;
    if (!gop.found_existing) gop.value_ptr.* = .empty;
    gop.value_ptr.append(allocator, tensor) catch {
        if (!gop.found_existing) _ = layer_tensors.remove(layer_idx);
        return BufferContextError.OutOfMemory;
    };
}

fn removeDeferredZero(
    deferred_zero: *std.ArrayList(*ggml.ggml_tensor_struct),
    tensor: *ggml.ggml_tensor_struct,
) void {
    var idx: usize = 0;
    while (idx < deferred_zero.items.len) {
        if (deferred_zero.items[idx] == tensor) {
            _ = deferred_zero.swapRemove(idx);
        } else {
            idx += 1;
        }
    }
}

/// Names of tensors whose device buffer holds persistent state that must survive
/// across decode steps (attention KV caches and the recurrent/GDN/PLE caches).
///
/// Two rules depend on this:
/// - cross-device migration never evicts the source copy (the contents may exist
///   only on the GPU, so dropping it would lose the state entirely);
/// - a freshly allocated destination that is about to be filled by a migration
///   must not also be queued for deferred zeroing, otherwise the flush at the
///   next device-segment switch wipes the contents that were just copied over.
fn isPersistentCacheName(name: []const u8) bool {
    const suffixes = .{ ".k_cache", ".v_cache", ".r_cache", ".s_cache", ".ple_cache", ".index_k_cache" };
    inline for (suffixes) |suffix| {
        if (std.mem.endsWith(u8, name, suffix)) return true;
    }
    return false;
}

// C library declarations for environment variable manipulation in tests
extern fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern fn unsetenv(name: [*:0]const u8) c_int;

fn getDeviceMemory(dev_idx: usize, free: *u64, total: *u64) void {
    // Kept local to avoid import cycles (backend.zig depends on buffer_context.zig).
    free.* = 0;
    total.* = 0;

    if (!instance.isInitialized() or dev_idx >= instance.getDeviceCount()) {
        return;
    }

    const inst = instance.getInstance() orelse return;
    const vki = inst.vki orelse return;
    const phys = instance.getPhysicalDevice(dev_idx) orelse return;

    // The auto-split planner runs before all logical devices are necessarily initialized
    // (e.g. when the second GPU is only brought up after the first allocation fallback).
    // Query physical-device memory properties directly via the Vulkan instance, instead
    // of relying on `device_mod.getDevice(dev_idx)` being available.
    const maybe_dev = device_mod.getDevice(dev_idx);
    const membudget_supported = if (maybe_dev) |dev| dev.memory_budget_supported else blk: {
        if (dev_idx < inst.device_supports_membudget.items.len) break :blk inst.device_supports_membudget.items[dev_idx];
        break :blk false;
    };

    // Prefer VK_EXT_memory_budget if available (cached in device_init).
    if (membudget_supported) {
        // Query fresh budgets/usages each time; cached values from device init become stale
        // once allocations begin, and would make autosplit/reserve calculations ineffective.
        var mem_props2: vk.PhysicalDeviceMemoryProperties2 = std.mem.zeroes(vk.PhysicalDeviceMemoryProperties2);
        mem_props2.s_type = .physical_device_memory_properties_2;
        var membudget_props: vk.PhysicalDeviceMemoryBudgetPropertiesEXT = std.mem.zeroes(vk.PhysicalDeviceMemoryBudgetPropertiesEXT);
        membudget_props.s_type = .physical_device_memory_budget_properties_ext;
        membudget_props.p_next = null;
        mem_props2.p_next = &membudget_props;

        if (vki.dispatch.vkGetPhysicalDeviceMemoryProperties2) |f| {
            f(phys, &mem_props2);
        } else if (vki.dispatch.vkGetPhysicalDeviceMemoryProperties2KHR) |f| {
            f(phys, &mem_props2);
        } else {
            return;
        }

        const mem_props = mem_props2.memory_properties;
        const heap_count: usize = @as(usize, mem_props.memory_heap_count);
        var i: usize = 0;
        while (i < heap_count and i < membudget_props.heap_budget.len) : (i += 1) {
            const heap = mem_props.memory_heaps[i];
            if (!heap.flags.device_local) continue;

            const b = membudget_props.heap_budget[i];
            const u = membudget_props.heap_usage[i];
            total.* += b;
            if (b > u) free.* += (b - u);
        }
        return;
    }

    const mem_props = vki.getPhysicalDeviceMemoryProperties(phys);

    for (mem_props.memory_heaps[0..mem_props.memory_heap_count]) |heap| {
        if (heap.flags.device_local) {
            total.* += heap.size;
            // Without VK_EXT_memory_budget, assume all is free.
            free.* += heap.size;
        }
    }
}

const LayerAutoOrder = enum { bench, visible, vram };

fn autoLayerSplitEnabled() bool {
    // Default-on: match llama.cpp "auto tensor split" behavior when multiple devices are present.
    return env.config().layer_auto_split;
}

const AutoSplitPolicy = enum { fit, vram, bench };

fn parseAutoSplitPolicy() AutoSplitPolicy {
    // Default: budget-weighted fit policy; later allocation/headroom checks can move the tail
    // when real per-layer sizes differ from the initial free-memory estimate.
    const raw = env.config().layer_auto_split_policy orelse return .fit;
    if (std.ascii.eqlIgnoreCase(raw, "fit")) return .fit;
    if (std.ascii.eqlIgnoreCase(raw, "vram")) return .vram;
    if (std.ascii.eqlIgnoreCase(raw, "bench")) return .bench;
    return .fit;
}

fn parseLayerAutoOrder() LayerAutoOrder {
    const cfg = env.config();
    const raw = cfg.layer_auto_order orelse {
        // If the user explicitly provided an ordered visible-device list, default
        // to respecting it for layer placement.
        if (cfg.visible_devices != null) return .visible;
        return .bench;
    };
    if (std.ascii.eqlIgnoreCase(raw, "visible")) return .visible;
    if (std.ascii.eqlIgnoreCase(raw, "vram")) return .vram;
    if (std.ascii.eqlIgnoreCase(raw, "bench")) return .bench;
    // Back-compat alias: treat the old "discrete" value as "bench".
    if (std.ascii.eqlIgnoreCase(raw, "discrete")) return .bench;
    if (std.ascii.eqlIgnoreCase(raw, "discrete-first")) return .bench;
    return .bench;
}

fn pickDeviceOrderByVisible(allocator: std.mem.Allocator) ?[]usize {
    if (!instance.isInitialized()) return null;
    const n = instance.getDeviceCount();
    if (n == 0) return null;
    const order = allocator.alloc(usize, n) catch return null;
    for (order, 0..) |*dst, i| dst.* = i;
    return order;
}

fn pickDeviceOrderByVram(allocator: std.mem.Allocator) ?[]usize {
    if (!instance.isInitialized()) return null;
    const n = instance.getDeviceCount();
    if (n == 0) return null;

    const order = allocator.alloc(usize, n) catch return null;
    errdefer allocator.free(order);
    const totals = allocator.alloc(u64, n) catch {
        allocator.free(order);
        return null;
    };
    defer allocator.free(totals);

    for (order, 0..) |*dst, i| dst.* = i;
    for (totals, 0..) |*dst, i| {
        var free: u64 = 0;
        var total: u64 = 0;
        getDeviceMemory(i, &free, &total);
        dst.* = total;
    }

    const Ctx = struct {
        totals: []const u64,
        fn lessThan(ctx: @This(), a: usize, b: usize) bool {
            // Descending totals: "larger total" sorts first.
            return ctx.totals[a] > ctx.totals[b];
        }
    };

    std.sort.heap(usize, order, Ctx{ .totals = totals }, Ctx.lessThan);
    return order;
}

fn estimatedFreeDeviceBytes(dev_idx: usize) u64 {
    var free: u64 = 0;
    var total: u64 = 0;
    getDeviceMemory(dev_idx, &free, &total);

    if (device_mod.getDevice(dev_idx)) |dev| {
        const allocation_count = if (getContextByDeviceIdx(dev_idx)) |ctx| ctx.getStats().buffer_count else 0;
        const max_allocations: usize = @intCast(dev.properties.limits.max_memory_allocation_count);
        if (max_allocations != 0 and allocation_count >= max_allocations) return 0;
    }

    const inst = instance.getInstance() orelse return free;
    const budget_supported = if (device_mod.getDevice(dev_idx)) |dev|
        dev.memory_budget_supported
    else if (dev_idx < inst.device_supports_membudget.items.len)
        inst.device_supports_membudget.items[dev_idx]
    else
        false;
    if (budget_supported) return free;

    // Without VK_EXT_memory_budget, Vulkan only reports the heap size. Account
    // for buffers owned by this process so repeated graph allocations don't all
    // choose the same apparently-empty device.
    if (getContextByDeviceIdx(dev_idx)) |ctx| {
        const used = ctx.getStats().total_allocated;
        return if (free > used) free - used else 0;
    }
    return free;
}

fn sortDeviceOrderByFreeBytes(order: []usize, free_bytes: []const u64, skip_mask: []const bool) void {
    const Ctx = struct {
        free_bytes: []const u64,
        skip_mask: []const bool,
        fn lessThan(ctx: @This(), a: usize, b: usize) bool {
            const a_skipped = a < ctx.skip_mask.len and ctx.skip_mask[a];
            const b_skipped = b < ctx.skip_mask.len and ctx.skip_mask[b];
            if (a_skipped != b_skipped) return !a_skipped;
            if (ctx.free_bytes[a] != ctx.free_bytes[b]) return ctx.free_bytes[a] > ctx.free_bytes[b];
            return a < b;
        }
    };
    std.sort.heap(usize, order, Ctx{ .free_bytes = free_bytes, .skip_mask = skip_mask }, Ctx.lessThan);
}

fn pickDeviceOrderByAvailableMemory(allocator: std.mem.Allocator, tensor: *ggml.ggml_tensor_struct) ?[]usize {
    if (!instance.isInitialized()) return null;
    const n_devices = instance.getDeviceCount();
    if (n_devices == 0 or n_devices > instance.GGML_VK_MAX_DEVICES) return null;

    const order = allocator.alloc(usize, n_devices) catch return null;
    var free_bytes_buf: [instance.GGML_VK_MAX_DEVICES]u64 = undefined;
    const free_bytes = free_bytes_buf[0..n_devices];
    const skip_mask = snapshotDeviceSkipMask();

    for (0..n_devices) |dev_idx| {
        order[dev_idx] = dev_idx;
        free_bytes[dev_idx] = estimatedFreeDeviceBytes(dev_idx);
    }
    sortDeviceOrderByFreeBytes(order, free_bytes, &skip_mask);

    // Keep an operation with the device that already owns its first input when
    // that device can fit the output. Fall back to the largest free heap when it
    // cannot; the multi-device executor will copy any cross-device inputs.
    if (tensor.op != .NONE) {
        if (tensor.src[0]) |src| {
            if (getTensorDeviceIdx(src)) |owner_idx| {
                const required = std.mem.alignForward(u64, @as(u64, @intCast(tensor.nbytes())), 16);
                if (owner_idx < n_devices and owner_idx < skip_mask.len and !skip_mask[owner_idx] and free_bytes[owner_idx] >= required) {
                    for (order, 0..) |candidate, pos| {
                        if (candidate == owner_idx) {
                            var insert_pos = pos;
                            while (insert_pos > 0) : (insert_pos -= 1) {
                                order[insert_pos] = order[insert_pos - 1];
                            }
                            order[0] = owner_idx;
                            break;
                        }
                    }
                }
            }
        }
    }

    return order;
}

fn copyCachedBenchOrder(allocator: std.mem.Allocator) ?[]usize {
    std.Io.Threaded.mutexLockUncancelable(&global_mutex);
    defer std.Io.Threaded.mutexUnlock(&global_mutex);

    if (global_contexts) |*contexts| {
        if (!contexts.bench_order_ready) return null;
        if (contexts.bench_order.items.len == 0) return null;
        return allocator.dupe(usize, contexts.bench_order.items) catch null;
    }
    return null;
}

fn cacheBenchOrder(order: []const usize) void {
    std.Io.Threaded.mutexLockUncancelable(&global_mutex);
    defer std.Io.Threaded.mutexUnlock(&global_mutex);

    if (global_contexts) |*contexts| {
        contexts.bench_order.deinit(contexts.allocator);
        contexts.bench_order = .empty;
        contexts.bench_order.appendSlice(contexts.allocator, order) catch {
            contexts.bench_order_ready = false;
            return;
        };
        contexts.bench_order_ready = true;
    }
}

fn cacheBenchScore(device_idx: usize, score: u64) void {
    std.Io.Threaded.mutexLockUncancelable(&global_mutex);
    defer std.Io.Threaded.mutexUnlock(&global_mutex);

    if (global_contexts) |*contexts| {
        contexts.bench_score_ns.put(device_idx, score) catch {};
    }
}

fn tryMarkBenchLogged() bool {
    std.Io.Threaded.mutexLockUncancelable(&global_mutex);
    defer std.Io.Threaded.mutexUnlock(&global_mutex);
    if (global_contexts) |*contexts| {
        if (contexts.bench_logged) return false;
        contexts.bench_logged = true;
        return true;
    }
    return false;
}

fn warnOnceIfNonActiveAllocation(target_idx: usize, tensor_name: []const u8) void {
    var active_idx: ?usize = null;
    var should_warn = false;

    std.Io.Threaded.mutexLockUncancelable(&global_mutex);
    if (global_contexts) |*contexts| {
        active_idx = contexts.active_device_idx;
        if (!contexts.non_active_alloc_warned) {
            if (active_idx != null and active_idx.? != target_idx) {
                contexts.non_active_alloc_warned = true;
                should_warn = true;
            }
        }
    }
    std.Io.Threaded.mutexUnlock(&global_mutex);

    if (should_warn) {
        // This is expected when using layer splits: allocations during model load may
        // occur on a different device than the current "active" backend context.
        //
        // Graph execution can still succeed (it may switch devices and/or migrate
        // tensors host-staged), but this can increase migration overhead.
        std.log.info(
            "multi-GPU layer placement allocated tensor '{s}' on device {} while active device is {}; this may increase cross-device migration overhead",
            .{ tensor_name, target_idx, active_idx.? },
        );
    }
}

fn pickDeviceOrderByBench(allocator: std.mem.Allocator) ?[]usize {
    if (copyCachedBenchOrder(allocator)) |cached| return cached;

    if (!instance.isInitialized()) return null;
    const n = instance.getDeviceCount();
    if (n == 0) return null;

    const order = allocator.alloc(usize, n) catch return null;
    errdefer allocator.free(order);

    const totals = allocator.alloc(u64, n) catch {
        allocator.free(order);
        return null;
    };
    defer allocator.free(totals);

    const scores = allocator.alloc(u64, n) catch {
        allocator.free(order);
        return null;
    };
    defer allocator.free(scores);

    const avg_ns = allocator.alloc(u64, n) catch {
        allocator.free(order);
        return null;
    };
    defer allocator.free(avg_ns);

    for (order, 0..) |*dst, i| dst.* = i;
    for (totals, 0..) |*dst, i| {
        var free: u64 = 0;
        var total: u64 = 0;
        getDeviceMemory(i, &free, &total);
        dst.* = total;
    }

    // Best-effort: temporarily switch active device so any command buffers / pools
    // are tied to the right logical device context.
    const prev_active: ?usize = blk: {
        std.Io.Threaded.mutexLockUncancelable(&global_mutex);
        defer std.Io.Threaded.mutexUnlock(&global_mutex);
        if (global_contexts) |*contexts| break :blk contexts.active_device_idx;
        break :blk null;
    };
    defer if (prev_active) |idx| {
        _ = setActiveDevice(idx);
    };

    for (scores, 0..) |*dst, i| {
        avg_ns[i] = 0;

        // Make sure the device context exists.
        _ = ensureGlobalContextForDevice(allocator, i) orelse {
            dst.* = 0;
            continue;
        };
        _ = setActiveDevice(i);

        const dev = device_mod.getDevice(i) orelse {
            dst.* = 0;
            continue;
        };

        // Primary: compute-based benchmark (matmul dispatch timing).
        const bench_result = device_bench.benchDeviceMatmul(dev, allocator) catch |err| {
            if (err == error.DeviceLost) {
                noteDeviceDisabled(i, err);
                dst.* = 0;
                continue;
            }
            return null;
        };
        if (bench_result) |res| {
            dst.* = res.score;
            avg_ns[i] = res.avg_ns;
            cacheBenchScore(i, res.score);
            continue;
        }

        // Fallback: GPU-side transfer microbench.
        // Higher bandwidth => "faster".
        const memory_tune = autotune_gpu_mem.autotune(dev, allocator) catch |err| {
            if (err == error.DeviceLost) {
                noteDeviceDisabled(i, err);
                dst.* = 0;
                continue;
            }
            return null;
        };
        if (memory_tune) |tune| {
            const bw = @max(tune.device_copy_bw_Bps, @max(tune.upload_bw_Bps, tune.readback_bw_Bps));
            const score: u64 = if (bw > 0) @intFromFloat(bw) else 0;
            dst.* = score;
            cacheBenchScore(i, score);
        } else {
            dst.* = 0;
        }
    }

    const Ctx = struct {
        totals: []const u64,
        scores: []const u64,
        fn lessThan(ctx: @This(), a: usize, b: usize) bool {
            // Descending score, then descending VRAM.
            if (ctx.scores[a] != ctx.scores[b]) return ctx.scores[a] > ctx.scores[b];
            if (ctx.totals[a] != ctx.totals[b]) return ctx.totals[a] > ctx.totals[b];
            return a < b; // stable fallback (visible order)
        }
    };

    std.sort.heap(usize, order, Ctx{ .totals = totals, .scores = scores }, Ctx.lessThan);

    if (tryMarkBenchLogged()) {
        std.log.info("multi-GPU layer placement device bench results (higher score is better):", .{});
        for (order) |dev_idx| {
            const dev = device_mod.getDevice(dev_idx);
            const name = if (dev) |d| d.getName() else "<unknown>";
            std.log.info(
                "  device {} '{s}': score={} avg_ns={} vram_total={}",
                .{ dev_idx, name, scores[dev_idx], avg_ns[dev_idx], totals[dev_idx] },
            );
        }
        std.log.info("multi-GPU layer placement bench order: {any}", .{order});
    }

    // Cache (best-effort) using the global allocator.
    cacheBenchOrder(order);
    return order;
}

fn pickDeviceOrder(allocator: std.mem.Allocator) ?[]usize {
    return switch (parseLayerAutoOrder()) {
        .visible => pickDeviceOrderByVisible(allocator),
        .vram => pickDeviceOrderByVram(allocator),
        .bench => pickDeviceOrderByBench(allocator),
    };
}

fn pickPreferredDeviceIdxAvoiding(allocator: std.mem.Allocator) ?usize {
    const order = pickDeviceOrder(allocator) orelse return null;
    defer allocator.free(order);
    if (order.len == 0) return null;

    const mask = snapshotDeviceSkipMask();
    for (order) |idx| {
        if (idx < mask.len and mask[idx]) continue;
        return idx;
    }
    return null;
}

fn nextAllowedDeviceIdxAfter(order: []const usize, current: usize, skip_mask: []const bool) ?usize {
    if (order.len < 2) return null;
    const current_pos = std.mem.indexOfScalar(usize, order, current) orelse return null;

    // Search cyclically, but never return the current or a skipped device.
    var offset: usize = 1;
    while (offset < order.len) : (offset += 1) {
        const idx = order[(current_pos + offset) % order.len];
        if (idx < skip_mask.len and skip_mask[idx]) continue;
        return idx;
    }
    return null;
}

fn nextUnattemptedAllowedDeviceIdxAfter(
    order: []const usize,
    current: usize,
    skip_mask: []const bool,
    attempted_mask: []const bool,
) ?usize {
    if (order.len < 2) return null;
    const current_pos = std.mem.indexOfScalar(usize, order, current) orelse return null;

    var offset: usize = 1;
    while (offset < order.len) : (offset += 1) {
        const idx = order[(current_pos + offset) % order.len];
        if (idx < skip_mask.len and skip_mask[idx]) continue;
        if (idx < attempted_mask.len and attempted_mask[idx]) continue;
        return idx;
    }
    return null;
}

fn pickNextUnattemptedDeviceIdxAvoiding(
    allocator: std.mem.Allocator,
    current: usize,
    attempted_mask: []const bool,
) ?usize {
    const order = pickDeviceOrder(allocator) orelse return null;
    defer allocator.free(order);

    const skip_mask = snapshotDeviceSkipMask();
    return nextUnattemptedAllowedDeviceIdxAfter(order, current, &skip_mask, attempted_mask);
}

fn pickNextDeviceIdxAvoiding(allocator: std.mem.Allocator, current: usize) ?usize {
    const order = pickDeviceOrder(allocator) orelse return null;
    defer allocator.free(order);

    const mask = snapshotDeviceSkipMask();

    return nextAllowedDeviceIdxAfter(order, current, &mask);
}

fn isLayerDeviceSkippedLocked(contexts: *const GlobalContexts, device_idx: usize) bool {
    if (device_idx >= contexts.auto_layer_avoid.len) return true;
    return contexts.auto_layer_avoid[device_idx] or contexts.device_disabled[device_idx];
}

fn pickBestFallbackDeviceIdx(allocator: std.mem.Allocator, avoid: usize) ?usize {
    const order = pickDeviceOrder(allocator) orelse return null;
    defer allocator.free(order);

    const mask = snapshotDeviceSkipMask();
    for (order) |idx| {
        if (idx == avoid) continue;
        if (idx < mask.len and mask[idx]) continue;
        return idx;
    }
    return null;
}

fn snapshotAutoLayerAvoidMask() [instance.GGML_VK_MAX_DEVICES]bool {
    var mask: [instance.GGML_VK_MAX_DEVICES]bool = @as([instance.GGML_VK_MAX_DEVICES]bool, @splat(false));
    std.Io.Threaded.mutexLockUncancelable(&global_mutex);
    if (global_contexts) |*contexts| {
        mask = contexts.auto_layer_avoid;
    }
    std.Io.Threaded.mutexUnlock(&global_mutex);
    return mask;
}

fn snapshotDeviceDisabledMask() [instance.GGML_VK_MAX_DEVICES]bool {
    var mask: [instance.GGML_VK_MAX_DEVICES]bool = @as([instance.GGML_VK_MAX_DEVICES]bool, @splat(false));
    std.Io.Threaded.mutexLockUncancelable(&global_mutex);
    if (global_contexts) |*contexts| {
        mask = contexts.device_disabled;
    }
    std.Io.Threaded.mutexUnlock(&global_mutex);
    return mask;
}

fn snapshotDeviceSkipMask() [instance.GGML_VK_MAX_DEVICES]bool {
    var mask = snapshotAutoLayerAvoidMask();
    const disabled = snapshotDeviceDisabledMask();
    for (0..mask.len) |i| {
        mask[i] = mask[i] or disabled[i];
    }
    return mask;
}

fn noteDeviceDisabled(device_idx: usize, err: anyerror) void {
    if (device_idx >= instance.GGML_VK_MAX_DEVICES) return;

    var should_log = false;
    std.Io.Threaded.mutexLockUncancelable(&global_mutex);
    if (global_contexts) |*contexts| {
        contexts.device_disabled[device_idx] = true;
        if (!contexts.device_disabled_logged[device_idx]) {
            contexts.device_disabled_logged[device_idx] = true;
            should_log = true;
        }

        // Force recompute of auto plans so disabled devices are excluded.
        if (contexts.auto_split_plan) |*plan| {
            plan.deinit(contexts.allocator);
        }
        contexts.auto_split_plan = null;
        contexts.auto_split_n_devices = 0;

        invalidateWeightsSplitCache(contexts);
    }
    std.Io.Threaded.mutexUnlock(&global_mutex);

    if (should_log) {
        std.log.warn("vk device {}: device setup/health probe failed ({}); disabling it for layer placement", .{ device_idx, err });
    }
}

const AutoLayerAvoidReason = enum {
    insufficient_headroom,
    allocation_failed,
    non_device_local_spill,
};

fn noteAutoLayerAvoidDevice(
    allocator: std.mem.Allocator,
    avoid_idx: usize,
    reason: AutoLayerAvoidReason,
) void {
    if (avoid_idx >= instance.GGML_VK_MAX_DEVICES) return;

    // A failed allocation is authoritative for any device. Headroom and spill
    // heuristics remain limited to discrete GPUs because UMA device-local heaps
    // often map to host memory.
    if (reason != .allocation_failed) {
        if (device_mod.getDevice(avoid_idx)) |dev| {
            if (dev.uma or dev.properties.device_type != .discrete_gpu) return;
        }
    }

    var should_log = false;
    std.Io.Threaded.mutexLockUncancelable(&global_mutex);
    if (global_contexts) |*contexts| {
        contexts.auto_layer_avoid[avoid_idx] = true;
        if (!contexts.auto_layer_avoid_logged[avoid_idx]) {
            contexts.auto_layer_avoid_logged[avoid_idx] = true;
            should_log = true;
        }

        // Force a recompute of the auto-split plan so it can exclude this device.
        if (contexts.auto_split_plan) |*plan| {
            plan.deinit(contexts.allocator);
        }
        contexts.auto_split_plan = null;
        contexts.auto_split_n_devices = 0;
    }
    std.Io.Threaded.mutexUnlock(&global_mutex);

    if (!should_log) return;

    const reason_text = switch (reason) {
        .insufficient_headroom => "does not have the required allocation headroom",
        .allocation_failed => "failed a Vulkan buffer allocation",
        .non_device_local_spill => "is spilling allocations into non-device-local memory",
    };

    // Best-effort: suggest the next preferred device after excluding avoided ones.
    const order = pickDeviceOrder(allocator) orelse {
        std.log.warn(
            "vk layer placement: device {} {s}; avoiding it for newly assigned layers",
            .{ avoid_idx, reason_text },
        );
        return;
    };
    defer allocator.free(order);

    const mask = snapshotAutoLayerAvoidMask();
    for (order) |idx| {
        if (idx == avoid_idx) continue;
        if (idx < mask.len and mask[idx]) continue;
        std.log.warn(
            "vk layer placement: device {} {s}; avoiding it for newly assigned layers (next preferred device {})",
            .{ avoid_idx, reason_text, idx },
        );
        return;
    }

    std.log.warn(
        "vk layer placement: device {} {s}; avoiding it for newly assigned layers (no other eligible device)",
        .{ avoid_idx, reason_text },
    );
}

// Graph execution currently uses `tensor.buffer != null` as the indicator that a
// tensor is backed by a GPU buffer. We don't yet have a fully-fledged
// ggml_backend_buffer implementation on the Zig side, so we use a shared
// non-null tag pointer.
var global_backend_buffer_tag: ggml.ggml_backend_buffer_struct = .{};

pub const BufferContextError = error{
    TensorNotFound,
    BufferAlreadyExists,
    AllocationFailed,
    DeviceLost,
    InvalidTensor,
    OutOfMemory,
    TransferFailed,
};

fn mapBufferUploadError(err: anyerror) BufferContextError {
    return switch (err) {
        error.DeviceLost => BufferContextError.DeviceLost,
        error.OutOfMemory, error.OutOfHostMemory => BufferContextError.OutOfMemory,
        error.AllocationFailed, error.OutOfDeviceMemory => BufferContextError.AllocationFailed,
        error.TransferFailed => BufferContextError.TransferFailed,
        else => blk: {
            std.log.warn("vk buffer upload error mapped to TransferFailed: {s}", .{@errorName(err)});
            break :blk BufferContextError.TransferFailed;
        },
    };
}

// Refactor: multi-device execution helpers for ggml's Vulkan backend.
// No direct vendor equivalent; used to support cross-device tensor migration.
pub const MultiDeviceError = error{
    TensorNotFound,
    AllocationFailed,
    OutOfMemory,
    DeviceLost,
    InvalidTensor,
    TransferFailed,
};

fn mapBufferTransferError(err: anyerror) MultiDeviceError {
    return switch (err) {
        error.DeviceLost => MultiDeviceError.DeviceLost,
        error.OutOfMemory, error.OutOfHostMemory => MultiDeviceError.OutOfMemory,
        error.AllocationFailed, error.OutOfDeviceMemory => MultiDeviceError.AllocationFailed,
        error.TransferFailed => MultiDeviceError.TransferFailed,
        else => blk: {
            std.log.warn("vk buffer transfer error mapped to TransferFailed: {s}", .{@errorName(err)});
            break :blk MultiDeviceError.TransferFailed;
        },
    };
}

fn isBestEffortLayerMigrationError(err: MultiDeviceError) bool {
    return switch (err) {
        error.AllocationFailed, error.TensorNotFound, error.InvalidTensor => true,
        else => false,
    };
}

fn mapBufferContextAllocationError(err: anyerror) MultiDeviceError {
    return switch (err) {
        error.InvalidTensor => MultiDeviceError.InvalidTensor,
        error.DeviceLost => MultiDeviceError.DeviceLost,
        error.OutOfMemory => MultiDeviceError.OutOfMemory,
        error.TransferFailed => MultiDeviceError.TransferFailed,
        error.AllocationFailed => MultiDeviceError.AllocationFailed,
        else => blk: {
            std.log.warn("vk buffer context allocation error mapped to AllocationFailed: {s}", .{@errorName(err)});
            break :blk MultiDeviceError.AllocationFailed;
        },
    };
}

/// Best-effort batched upload of host-backed tensors to their assigned device buffers.
///
/// This is primarily used during model/graph buffer allocation to reduce the number of
/// transfer queue submissions when uploading many weight tensors.
///
/// Refactor: no vendor equivalent.
pub fn uploadHostTensorsBatch(
    allocator: std.mem.Allocator,
    tensors: []const *ggml.ggml_tensor_struct,
) !void {
    if (tensors.len == 0) return;

    const scratch = getGlobalBatchTransferScratch(allocator);
    std.Io.Threaded.mutexLockUncancelable(&scratch.mutex);
    defer std.Io.Threaded.mutexUnlock(&scratch.mutex);

    try scratch.beginUpload(tensors.len);

    for (tensors) |t| {
        if (t.data == null) continue;
        const dev_idx = getTensorDeviceIdx(t) orelse continue;
        if (dev_idx >= instance.GGML_VK_MAX_DEVICES) continue;
        try scratch.upload_groups[dev_idx].append(scratch.allocator, t);
    }

    for (0..instance.GGML_VK_MAX_DEVICES) |dev_idx| {
        const list = &scratch.upload_groups[dev_idx];
        if (list.items.len == 0) continue;

        // Ensure the buffer context exists so we can resolve offsets/buffers.
        const ctx = ensureGlobalContextForDevice(allocator, dev_idx) orelse continue;

        try scratch.beginUploadRegions(list.items.len);

        for (list.items) |t| {
            if (t.data == null) continue;
            if (BufferContext.isCacheableHostUpload(t) and ctx.wasParamUploaded(t)) continue;
            const dst_buf = ctx.getTensorBuffer(t) orelse continue;

            const size: u64 = @as(u64, @intCast(t.nbytes()));
            if (size == 0) continue;
            const base: u64 = ctx.getTensorOffset(t) + @as(u64, @intCast(t.view_offs));
            const src_ptr: [*]const u8 = @ptrCast(t.data.?);

            scratch.write_regions.appendAssumeCapacity(.{
                .dst = dst_buf,
                .dst_offset = base,
                .src = src_ptr,
                .size = size,
            });
            scratch.write_tensors.appendAssumeCapacity(t);

            if (BufferContext.isCacheableHostUpload(t)) {
                scratch.uploaded_params.appendAssumeCapacity(t);
            }
        }

        if (scratch.write_regions.items.len == 0) continue;

        // Model-load optimization: pipeline staging submits so we don't serialize every
        // batch on a single staging buffer + fence.
        const log_times = env.config().log_load_times;
        var timer = if (log_times) utils.Timer.start() else null;
        const res = try buffer.bufferWriteManySyncPipelined(scratch.write_regions.items);
        for (scratch.uploaded_params.items) |t| ctx.markParamUploaded(t);
        if (timer) |*t| {
            const ns = t.read();
            const ms: f64 = @as(f64, @floatFromInt(ns)) / 1_000_000.0;
            const gib: f64 = @as(f64, @floatFromInt(res.bytes)) / (1024.0 * 1024.0 * 1024.0);
            const gib_s: f64 = if (ns == 0) 0 else gib / (@as(f64, @floatFromInt(ns)) / 1_000_000_000.0);
            std.log.info(
                "vk load: upload device_idx={} tensors={} bytes={} ({d:.2} GiB) submits={} time_ms={d:.2} bw={d:.2} GiB/s",
                .{ dev_idx, scratch.write_regions.items.len, res.bytes, gib, res.submits, ms, gib_s },
            );
        }
    }
}

/// Ensures a set of tensors exist on `device_idx`, batching any host->device uploads.
///
/// For tensors without a host pointer, falls back to per-tensor host-staged migration.
///
/// Refactor: helper for ggml multi-device scheduling (no vendor equivalent).
pub const RuntimeInputKey = struct {
    device_idx: usize,
    tensor: *ggml.ggml_tensor_struct,
};

pub const RuntimeInputSet = std.AutoHashMap(RuntimeInputKey, void);

pub const DeferredMigrationEntry = struct {
    base: *ggml.ggml_tensor_struct,
    src_dev_idx: usize,
    region: buffer.HostStagedCopyRegion,
};

pub const DeferredMigrationBatch = struct {
    dst_device_idx: usize = 0,
    entries: std.ArrayList(DeferredMigrationEntry) = .empty,

    pub fn clearRetainingCapacity(self: *DeferredMigrationBatch) void {
        self.entries.clearRetainingCapacity();
    }

    pub fn deinit(self: *DeferredMigrationBatch, allocator: std.mem.Allocator) void {
        self.entries.deinit(allocator);
    }

    pub fn isEmpty(self: *const DeferredMigrationBatch) bool {
        return self.entries.items.len == 0;
    }

    pub fn containsBase(self: *const DeferredMigrationBatch, base: *const ggml.ggml_tensor_struct) bool {
        for (self.entries.items) |entry| {
            if (entry.base == base) return true;
        }
        return false;
    }
};

pub fn ensureTensorsOnDeviceBatch(
    allocator: std.mem.Allocator,
    tensors: []const *ggml.ggml_tensor_struct,
    device_idx: usize,
    runtime_uploaded: ?*RuntimeInputSet,
) MultiDeviceError!bool {
    return ensureTensorsOnDeviceBatchImpl(allocator, allocator, tensors, device_idx, runtime_uploaded, null);
}

/// Allocate destination buffers and run host uploads immediately, while
/// deferring cross-device migration copies into `deferred` so the caller can
/// record consumer command buffers while producer devices are still executing.
pub fn ensureTensorsOnDeviceBatchDeferred(
    allocator: std.mem.Allocator,
    deferred_alloc: std.mem.Allocator,
    tensors: []const *ggml.ggml_tensor_struct,
    device_idx: usize,
    runtime_uploaded: ?*RuntimeInputSet,
    deferred: *DeferredMigrationBatch,
) MultiDeviceError!bool {
    return ensureTensorsOnDeviceBatchImpl(allocator, deferred_alloc, tensors, device_idx, runtime_uploaded, deferred);
}

fn ensureTensorsOnDeviceBatchImpl(
    allocator: std.mem.Allocator,
    deferred_alloc: std.mem.Allocator,
    tensors: []const *ggml.ggml_tensor_struct,
    device_idx: usize,
    runtime_uploaded: ?*RuntimeInputSet,
    deferred_opt: ?*DeferredMigrationBatch,
) MultiDeviceError!bool {
    if (tensors.len == 0) return false;
    const target_ctx = ensureGlobalContextForDevice(allocator, device_idx) orelse return MultiDeviceError.AllocationFailed;

    const scratch = getGlobalBatchTransferScratch(allocator);
    std.Io.Threaded.mutexLockUncancelable(&scratch.mutex);
    defer std.Io.Threaded.mutexUnlock(&scratch.mutex);

    scratch.beginEnsure(tensors.len) catch return MultiDeviceError.OutOfMemory;
    var did_gpu_dst_transfer = false;
    var has_any_migration = false;

    // First pass: allocate destinations and collect host-backed uploads.
    for (tensors) |t| {
        const base = tensorBaseGlobal(t);

        const src_idx = getTensorDeviceIdx(base);
        const already_on_target = (src_idx != null and src_idx.? == device_idx and target_ctx.hasTensorBuffer(base));

        // Runtime-updated host inputs (e.g. token/pos tensors) must be uploaded once per
        // device per graph build, even if they already have a buffer on this device.
        // Without per-graph dedup, every node referencing inp_pos/inp_tokens triggers a
        // redundant synchronous staging upload.
        const is_runtime_host_input = blk: {
            if (base.data == null) break :blk false;
            const flags: i32 = base.flags;
            if ((flags & @backingInt(ggml.ggml_tensor_flag.INPUT)) != 0) break :blk true;
            // Some callers don't mark all runtime scalars as INPUT; treat I32 host data as dynamic.
            if (base.type_ == .I32) break :blk true;
            break :blk false;
        };
        const upload_key = RuntimeInputKey{ .device_idx = device_idx, .tensor = base };
        const already_uploaded_runtime = if (runtime_uploaded) |set|
            is_runtime_host_input and set.contains(upload_key) and target_ctx.hasTensorBuffer(base)
        else
            false;
        if ((already_on_target and !is_runtime_host_input) or already_uploaded_runtime) {
            markTensorBackendBuffer(t);
            continue;
        }

        if (base.data != null) {
            const dst_buf = target_ctx.getTensorBuffer(base) orelse
                (target_ctx.allocateForTensorImpl(base) catch |err| return mapBufferContextAllocationError(err));
            markTensorBackendBuffer(t);

            const size: u64 = @as(u64, @intCast(base.nbytes()));
            if (size == 0) continue;
            const base_off: u64 = target_ctx.getTensorOffset(base) + @as(u64, @intCast(base.view_offs));
            const src_ptr: [*]const u8 = @ptrCast(base.data.?);

            scratch.write_regions.append(scratch.allocator, .{
                .dst = dst_buf,
                .dst_offset = base_off,
                .src = src_ptr,
                .size = size,
            }) catch return MultiDeviceError.OutOfMemory;
            scratch.write_tensors.append(scratch.allocator, t) catch return MultiDeviceError.OutOfMemory;
            continue;
        }

        // No host pointer: batch device-local and mixed host-visible migrations by source device.
        if (src_idx != null and src_idx.? != device_idx) {
            const src_ctx = getContextByDeviceIdx(src_idx.?) orelse return MultiDeviceError.TensorNotFound;
            const src_buf = src_ctx.getTensorBuffer(base) orelse return MultiDeviceError.TensorNotFound;

            const dst_buf = target_ctx.getTensorBuffer(base) orelse
                (target_ctx.allocateForTensorImpl(base) catch |err| return mapBufferContextAllocationError(err));
            markTensorBackendBuffer(t);

            // The destination has no host pointer, so `allocateForTensorImpl` queued it for
            // deferred zeroing. Cancel that: the migration copy below fills it, and a later
            // flush (device-segment switch) would otherwise wipe the contents we just copied.
            removeDeferredZero(&target_ctx.deferred_zero, base);

            const size: u64 = @as(u64, @intCast(base.nbytes()));
            if (size == 0) {
                try recordTensorOwnerGlobal(base, device_idx);
                continue;
            }

            const src_base: u64 = src_ctx.getTensorOffset(base) + @as(u64, @intCast(base.view_offs));
            const dst_base: u64 = target_ctx.getTensorOffset(base) + @as(u64, @intCast(base.view_offs));

            if (src_idx.? >= instance.GGML_VK_MAX_DEVICES) {
                if (try ensureTensorOnDeviceWithTransferFlag(allocator, base, device_idx)) {
                    did_gpu_dst_transfer = true;
                }
                continue;
            }

            const copy_region = buffer.HostStagedCopyRegion{
                .src = src_buf,
                .src_offset = src_base,
                .dst = dst_buf,
                .dst_offset = dst_base,
                .size = size,
            };
            if (deferred_opt) |deferred| {
                deferred.dst_device_idx = device_idx;
                deferred.entries.append(deferred_alloc, .{
                    .base = base,
                    .src_dev_idx = src_idx.?,
                    .region = copy_region,
                }) catch return MultiDeviceError.OutOfMemory;
                continue;
            }

            const src_hv = src_buf.isHostVisible();
            const dst_hv = dst_buf.isHostVisible();
            if (src_hv and dst_hv) {
                // Both sides mapped (e.g. UMA->host-visible): pure CPU memcpy, 0 GPU submits.
                const env_cfg = env.config();
                const track_time = env_cfg.log_device_switch or env_cfg.multi_device_stats;
                var timer = if (track_time) utils.Timer.start() else null;
                _ = buffer.bufferCopyHostStagedSync(src_buf, src_base, dst_buf, dst_base, size) catch |err| {
                    logTensorTransferFailure("device_migration", base, src_idx, device_idx, err);
                    return mapBufferTransferError(err);
                };
                const elapsed_ns: u64 = if (timer) |*tm| tm.read() else 0;
                if (env_cfg.log_device_switch) {
                    const base_name = tensorNameSliceGlobal(base);
                    std.log.info(
                        "vk multi-device: migrate both_hv '{s}' dev {}->{} bytes={} src_flags=0x{x} dst_flags=0x{x} time_ms={d:.2}",
                        .{ base_name, src_idx.?, device_idx, size, src_buf.memory_property_flags, dst_buf.memory_property_flags, @as(f64, @floatFromInt(elapsed_ns)) / 1_000_000.0 },
                    );
                }
                recordMigrationStats(size, elapsed_ns);
                recordTransferBytes(src_idx.?, size);
                recordTransferBytes(device_idx, size);
                scratch.migrated.append(scratch.allocator, base) catch return MultiDeviceError.OutOfMemory;
            } else if (src_hv) {
                scratch.src_hv_migration_groups[src_idx.?].append(scratch.allocator, copy_region) catch return MultiDeviceError.OutOfMemory;
                scratch.migrated.append(scratch.allocator, base) catch return MultiDeviceError.OutOfMemory;
                has_any_migration = true;
            } else if (dst_hv) {
                scratch.dst_hv_migration_groups[src_idx.?].append(scratch.allocator, copy_region) catch return MultiDeviceError.OutOfMemory;
                scratch.migrated.append(scratch.allocator, base) catch return MultiDeviceError.OutOfMemory;
                has_any_migration = true;
            } else {
                scratch.migration_groups[src_idx.?].append(scratch.allocator, copy_region) catch return MultiDeviceError.OutOfMemory;
                scratch.migrated.append(scratch.allocator, base) catch return MultiDeviceError.OutOfMemory;
                has_any_migration = true;
            }
            continue;
        }

        // Fallback: handle per tensor (device->host->device) or allocate+upload from host pointer.
        if (try ensureTensorOnDeviceWithTransferFlag(allocator, base, device_idx)) {
            did_gpu_dst_transfer = true;
        }
    }

    if (scratch.write_regions.items.len != 0) {
        const res = buffer.bufferWriteManySyncPipelined(scratch.write_regions.items) catch |err| {
            std.log.err(
                "vk tensor transfer failed stage=batched_host_upload device={} regions={} error={s}",
                .{ device_idx, scratch.write_regions.items.len, @errorName(err) },
            );
            for (scratch.write_tensors.items, 0..) |tensor, region_idx| {
                const base = tensorBaseGlobal(tensor);
                const name_len = std.mem.indexOfScalar(u8, base.name[0..], 0) orelse base.name.len;
                const region = scratch.write_regions.items[region_idx];
                std.log.err(
                    "vk tensor transfer failed upload_region={} tensor='{s}' type={s} dims={any} bytes={} dst_offset={} owner={any} base_data={} flags={}",
                    .{ region_idx, base.name[0..name_len], @tagName(base.type_), base.dims, base.nbytes(), region.dst_offset, getTensorDeviceIdx(base), base.data != null, base.flags },
                );
            }
            return mapBufferTransferError(err);
        };

        // Stats: count bytes moved regardless of whether host-visible shortcuts applied.
        recordTransferBytes(device_idx, res.bytes);
        if (res.submits != 0) {
            did_gpu_dst_transfer = true;
            var s: u32 = 0;
            while (s < res.submits) : (s += 1) recordTransferSubmitOnly(device_idx);
        }

        for (scratch.write_tensors.items) |t| {
            const base = tensorBaseGlobal(t);
            try recordTensorOwnerGlobal(base, device_idx);
            if (runtime_uploaded) |set| {
                const flags: i32 = base.flags;
                if ((flags & @backingInt(ggml.ggml_tensor_flag.INPUT)) != 0 or base.type_ == .I32) {
                    set.put(.{ .device_idx = device_idx, .tensor = base }, {}) catch return MultiDeviceError.OutOfMemory;
                }
            }
        }
    }

    if (!has_any_migration) {
        for (scratch.migrated.items) |t| {
            try recordTensorOwnerGlobal(t, device_idx);
        }
        return did_gpu_dst_transfer;
    }

    // Second pass: batch device-local and mixed host-visible migrations by source device.
    return runMigrationGroups(scratch, device_idx);
}

/// Execute cross-device copies deferred by `ensureTensorsOnDeviceBatchDeferred`
/// after producer fences complete, then update tensor ownership.
pub fn executeDeferredMigrations(
    allocator: std.mem.Allocator,
    batch: *DeferredMigrationBatch,
) MultiDeviceError!bool {
    if (batch.isEmpty()) return false;
    const device_idx = batch.dst_device_idx;

    const scratch = getGlobalBatchTransferScratch(allocator);
    std.Io.Threaded.mutexLockUncancelable(&scratch.mutex);
    defer std.Io.Threaded.mutexUnlock(&scratch.mutex);

    scratch.beginEnsure(batch.entries.items.len) catch return MultiDeviceError.OutOfMemory;
    const env_cfg = env.config();
    const track_time = env_cfg.log_device_switch or env_cfg.multi_device_stats;
    var has_any_migration = false;

    for (batch.entries.items) |entry| {
        const src_hv = entry.region.src.isHostVisible();
        const dst_hv = entry.region.dst.isHostVisible();
        if (src_hv and dst_hv) {
            var timer = if (track_time) utils.Timer.start() else null;
            _ = buffer.bufferCopyHostStagedSync(entry.region.src, entry.region.src_offset, entry.region.dst, entry.region.dst_offset, entry.region.size) catch |err| {
                logTensorTransferFailure("device_migration", entry.base, entry.src_dev_idx, device_idx, err);
                return mapBufferTransferError(err);
            };
            const elapsed_ns: u64 = if (timer) |*tm| tm.read() else 0;
            if (env_cfg.log_device_switch) {
                const base_name = tensorNameSliceGlobal(entry.base);
                std.log.info(
                    "vk multi-device: migrate both_hv '{s}' dev {}->{} bytes={} src_flags=0x{x} dst_flags=0x{x} time_ms={d:.2}",
                    .{ base_name, entry.src_dev_idx, device_idx, entry.region.size, entry.region.src.memory_property_flags, entry.region.dst.memory_property_flags, @as(f64, @floatFromInt(elapsed_ns)) / 1_000_000.0 },
                );
            }
            recordMigrationStats(entry.region.size, elapsed_ns);
            recordTransferBytes(entry.src_dev_idx, entry.region.size);
            recordTransferBytes(device_idx, entry.region.size);
            scratch.migrated.append(scratch.allocator, entry.base) catch return MultiDeviceError.OutOfMemory;
        } else if (src_hv) {
            scratch.src_hv_migration_groups[entry.src_dev_idx].append(scratch.allocator, entry.region) catch return MultiDeviceError.OutOfMemory;
            scratch.migrated.append(scratch.allocator, entry.base) catch return MultiDeviceError.OutOfMemory;
            has_any_migration = true;
        } else if (dst_hv) {
            scratch.dst_hv_migration_groups[entry.src_dev_idx].append(scratch.allocator, entry.region) catch return MultiDeviceError.OutOfMemory;
            scratch.migrated.append(scratch.allocator, entry.base) catch return MultiDeviceError.OutOfMemory;
            has_any_migration = true;
        } else {
            scratch.migration_groups[entry.src_dev_idx].append(scratch.allocator, entry.region) catch return MultiDeviceError.OutOfMemory;
            scratch.migrated.append(scratch.allocator, entry.base) catch return MultiDeviceError.OutOfMemory;
            has_any_migration = true;
        }
    }

    const did_gpu_dst_transfer = if (has_any_migration)
        try runMigrationGroups(scratch, device_idx)
    else blk: {
        for (scratch.migrated.items) |t| {
            try recordTensorOwnerGlobal(t, device_idx);
        }
        break :blk false;
    };
    batch.clearRetainingCapacity();
    return did_gpu_dst_transfer;
}

fn runMigrationGroups(scratch: *BatchTransferScratch, device_idx: usize) MultiDeviceError!bool {
    var did_gpu_dst_transfer = false;
    const dst_dev = device_mod.getDevice(device_idx) orelse return MultiDeviceError.AllocationFailed;
    const mig_cfg = env.config();
    const max_chunk_mib: u64 = mig_cfg.migration_max_chunk_mib;
    const max_batch_bytes: u64 = max_chunk_mib * 1024 * 1024;
    const log_migrations = mig_cfg.log_device_switch;
    const track_migration_time = log_migrations or mig_cfg.multi_device_stats;

    for (0..instance.GGML_VK_MAX_DEVICES) |src_idx| {
        const src_hv_list = &scratch.src_hv_migration_groups[src_idx];
        if (src_hv_list.items.len != 0) {
            var timer = if (track_migration_time) utils.Timer.start() else null;
            const res = buffer.bufferCopyHostVisibleSrcManySync(dst_dev, src_hv_list.items, max_batch_bytes) catch |err| {
                std.log.err(
                    "vk tensor transfer failed stage=batched_src_hv_migration src_device={} dst_device={} regions={} max_batch_bytes={} error={s}",
                    .{ src_idx, device_idx, src_hv_list.items.len, max_batch_bytes, @errorName(err) },
                );
                return mapBufferTransferError(err);
            };
            const elapsed_ns: u64 = if (timer) |*tm| tm.read() else 0;
            if (log_migrations) {
                std.log.info(
                    "vk multi-device: migrate src_hv dev {}->{} regions={} bytes={} time_ms={d:.2}",
                    .{ src_idx, device_idx, src_hv_list.items.len, res.bytes, @as(f64, @floatFromInt(elapsed_ns)) / 1_000_000.0 },
                );
            }
            recordMigrationStats(res.bytes, elapsed_ns);
            recordTransferBytes(src_idx, res.bytes);
            recordTransferBytes(device_idx, res.bytes);
            if (res.dst_submits != 0) {
                did_gpu_dst_transfer = true;
                var s: u32 = 0;
                while (s < res.dst_submits) : (s += 1) recordTransferSubmitOnly(device_idx);
            }
        }

        const dst_hv_list = &scratch.dst_hv_migration_groups[src_idx];
        if (dst_hv_list.items.len != 0) {
            const src_dev = device_mod.getDevice(src_idx) orelse return MultiDeviceError.TensorNotFound;
            var timer = if (track_migration_time) utils.Timer.start() else null;
            const res = buffer.bufferCopyHostVisibleDstManySync(src_dev, dst_hv_list.items, max_batch_bytes) catch |err| {
                std.log.err(
                    "vk tensor transfer failed stage=batched_dst_hv_migration src_device={} dst_device={} regions={} max_batch_bytes={} error={s}",
                    .{ src_idx, device_idx, dst_hv_list.items.len, max_batch_bytes, @errorName(err) },
                );
                return mapBufferTransferError(err);
            };
            const elapsed_ns: u64 = if (timer) |*tm| tm.read() else 0;
            if (log_migrations) {
                std.log.info(
                    "vk multi-device: migrate dst_hv dev {}->{} regions={} bytes={} time_ms={d:.2}",
                    .{ src_idx, device_idx, dst_hv_list.items.len, res.bytes, @as(f64, @floatFromInt(elapsed_ns)) / 1_000_000.0 },
                );
            }
            recordMigrationStats(res.bytes, elapsed_ns);
            recordTransferBytes(src_idx, res.bytes);
            recordTransferBytes(device_idx, res.bytes);
            var s: u32 = 0;
            while (s < res.src_submits) : (s += 1) recordTransferSubmitOnly(src_idx);
        }

        const list = &scratch.migration_groups[src_idx];
        if (list.items.len == 0) continue;

        const src_dev = device_mod.getDevice(src_idx) orelse return MultiDeviceError.TensorNotFound;

        var timer = if (track_migration_time) utils.Timer.start() else null;
        const res = buffer.bufferCopyHostStagedManySyncPipelined(src_dev, dst_dev, list.items, max_batch_bytes) catch |err| {
            std.log.err(
                "vk tensor transfer failed stage=batched_device_migration src_device={} dst_device={} regions={} max_batch_bytes={} error={s}",
                .{ src_idx, device_idx, list.items.len, max_batch_bytes, @errorName(err) },
            );
            return mapBufferTransferError(err);
        };
        const elapsed_ns: u64 = if (timer) |*t| t.read() else 0;
        if (log_migrations) {
            std.log.info(
                "vk multi-device: migrate dev_local dev {}->{} regions={} bytes={} time_ms={d:.2}",
                .{ src_idx, device_idx, list.items.len, res.bytes, @as(f64, @floatFromInt(elapsed_ns)) / 1_000_000.0 },
            );
        }
        recordMigrationStats(res.bytes, elapsed_ns);

        // Stats: count bytes moved on both devices.
        recordTransferBytes(src_idx, res.bytes);
        recordTransferBytes(device_idx, res.bytes);

        var s: u32 = 0;
        while (s < res.src_submits) : (s += 1) recordTransferSubmitOnly(src_idx);
        if (res.dst_submits != 0) {
            did_gpu_dst_transfer = true;
            s = 0;
            while (s < res.dst_submits) : (s += 1) recordTransferSubmitOnly(device_idx);
        }
    }

    for (scratch.migrated.items) |t| {
        try recordTensorOwnerGlobal(t, device_idx);
    }

    return did_gpu_dst_transfer;
}

const BatchTransferScratch = struct {
    allocator: std.mem.Allocator,
    mutex: std.Io.Mutex = .init,
    upload_groups: [instance.GGML_VK_MAX_DEVICES]std.ArrayList(*ggml.ggml_tensor_struct),
    migration_groups: [instance.GGML_VK_MAX_DEVICES]std.ArrayList(buffer.HostStagedCopyRegion),
    src_hv_migration_groups: [instance.GGML_VK_MAX_DEVICES]std.ArrayList(buffer.HostStagedCopyRegion),
    dst_hv_migration_groups: [instance.GGML_VK_MAX_DEVICES]std.ArrayList(buffer.HostStagedCopyRegion),
    write_regions: std.ArrayList(buffer.BufferWriteRegion) = .empty,
    write_tensors: std.ArrayList(*ggml.ggml_tensor_struct) = .empty,
    uploaded_params: std.ArrayList(*ggml.ggml_tensor_struct) = .empty,
    migrated: std.ArrayList(*ggml.ggml_tensor_struct) = .empty,

    fn init(allocator: std.mem.Allocator) BatchTransferScratch {
        var scratch = BatchTransferScratch{
            .allocator = allocator,
            .upload_groups = undefined,
            .migration_groups = undefined,
            .src_hv_migration_groups = undefined,
            .dst_hv_migration_groups = undefined,
        };
        for (&scratch.upload_groups) |*list| {
            list.* = .empty;
        }
        for (&scratch.migration_groups) |*list| {
            list.* = .empty;
        }
        for (&scratch.src_hv_migration_groups) |*list| {
            list.* = .empty;
        }
        for (&scratch.dst_hv_migration_groups) |*list| {
            list.* = .empty;
        }
        return scratch;
    }

    fn deinit(self: *BatchTransferScratch) void {
        for (&self.upload_groups) |*list| {
            list.deinit(self.allocator);
        }
        for (&self.migration_groups) |*list| {
            list.deinit(self.allocator);
        }
        for (&self.src_hv_migration_groups) |*list| {
            list.deinit(self.allocator);
        }
        for (&self.dst_hv_migration_groups) |*list| {
            list.deinit(self.allocator);
        }
        self.write_regions.deinit(self.allocator);
        self.write_tensors.deinit(self.allocator);
        self.uploaded_params.deinit(self.allocator);
        self.migrated.deinit(self.allocator);
    }

    fn beginUpload(self: *BatchTransferScratch, reserve: usize) !void {
        for (&self.upload_groups) |*list| {
            list.clearRetainingCapacity();
        }
        try self.write_regions.ensureTotalCapacity(self.allocator, reserve);
        self.write_regions.clearRetainingCapacity();
        try self.write_tensors.ensureTotalCapacity(self.allocator, reserve);
        self.write_tensors.clearRetainingCapacity();
        try self.uploaded_params.ensureTotalCapacity(self.allocator, reserve);
        self.uploaded_params.clearRetainingCapacity();
    }

    fn beginUploadRegions(self: *BatchTransferScratch, reserve: usize) !void {
        try self.write_regions.ensureTotalCapacity(self.allocator, reserve);
        self.write_regions.clearRetainingCapacity();
        try self.write_tensors.ensureTotalCapacity(self.allocator, reserve);
        self.write_tensors.clearRetainingCapacity();
        try self.uploaded_params.ensureTotalCapacity(self.allocator, reserve);
        self.uploaded_params.clearRetainingCapacity();
    }

    fn beginEnsure(self: *BatchTransferScratch, reserve: usize) !void {
        const group_count: usize = if (instance.isInitialized())
            @min(instance.GGML_VK_MAX_DEVICES, instance.getDeviceCount())
        else
            instance.GGML_VK_MAX_DEVICES;
        for (self.migration_groups[0..group_count]) |*list| {
            list.clearRetainingCapacity();
        }
        for (self.src_hv_migration_groups[0..group_count]) |*list| {
            list.clearRetainingCapacity();
        }
        for (self.dst_hv_migration_groups[0..group_count]) |*list| {
            list.clearRetainingCapacity();
        }
        try self.write_regions.ensureTotalCapacity(self.allocator, reserve);
        self.write_regions.clearRetainingCapacity();
        try self.write_tensors.ensureTotalCapacity(self.allocator, reserve);
        self.write_tensors.clearRetainingCapacity();
        try self.migrated.ensureTotalCapacity(self.allocator, reserve);
        self.migrated.clearRetainingCapacity();
    }
};

var global_batch_transfer_scratch: ?BatchTransferScratch = null;

fn getGlobalBatchTransferScratch(allocator: std.mem.Allocator) *BatchTransferScratch {
    if (global_batch_transfer_scratch == null) {
        global_batch_transfer_scratch = BatchTransferScratch.init(allocator);
    }
    return &global_batch_transfer_scratch.?;
}

fn deinitGlobalBatchTransferScratch() void {
    if (global_batch_transfer_scratch) |*scratch| {
        scratch.deinit();
        global_batch_transfer_scratch = null;
    }
}

const HostScratchKey = struct {
    thread_id: usize,
};

const HostScratchCache = struct {
    allocator: std.mem.Allocator,
    mutex: std.Io.Mutex = .init,
    map: std.AutoHashMap(HostScratchKey, std.ArrayList(u8)),

    fn init(allocator: std.mem.Allocator) HostScratchCache {
        return .{ .allocator = allocator, .map = std.AutoHashMap(HostScratchKey, std.ArrayList(u8)).init(allocator) };
    }

    fn deinit(self: *HostScratchCache) void {
        var it = self.map.valueIterator();
        while (it.next()) |list| {
            list.deinit(self.allocator);
        }
        self.map.deinit();
    }

    fn getSlice(self: *HostScratchCache, size: usize) ![]u8 {
        const key = HostScratchKey{ .thread_id = @intCast(std.Thread.getCurrentId()) };

        std.Io.Threaded.mutexLockUncancelable(&self.mutex);
        defer std.Io.Threaded.mutexUnlock(&self.mutex);

        const gop = try self.map.getOrPut(key);
        if (!gop.found_existing) {
            gop.value_ptr.* = std.ArrayList(u8).empty;
        }

        try gop.value_ptr.ensureTotalCapacity(self.allocator, size);
        gop.value_ptr.items.len = size;
        return gop.value_ptr.items;
    }
};

var global_host_scratch_cache: ?HostScratchCache = null;

fn getGlobalHostScratch(allocator: std.mem.Allocator) *HostScratchCache {
    if (global_host_scratch_cache == null) {
        global_host_scratch_cache = HostScratchCache.init(allocator);
    }
    return &global_host_scratch_cache.?;
}

fn deinitGlobalHostScratch() void {
    if (global_host_scratch_cache) |*cache| {
        cache.deinit();
        global_host_scratch_cache = null;
    }
}

/// Global buffer context that maps GGML tensors to Vulkan buffers
pub const BufferContext = struct {
    /// Map from tensor pointer to VkBuffer
    buffers: std.AutoHashMap(*ggml.ggml_tensor_struct, *buffer.VkBuffer),

    /// Map from tensor pointer to offset within buffer (for suballocated buffers)
    offsets: std.AutoHashMap(*ggml.ggml_tensor_struct, u64),

    /// Device used for buffer allocation
    device: *device_mod.VkDevice,

    /// Allocator for internal structures
    allocator: std.mem.Allocator,

    /// Default memory allocation strategy
    default_strategy: memory.MemoryAllocationStrategy,

    /// Total allocated memory
    total_allocated: u64 = 0,

    /// Buffers removed from the tensor maps but kept alive until a backend sync.
    /// This prevents destroying VkBuffer/VkDeviceMemory while commands that reference them
    /// are still in-flight on the GPU (or even still being recorded for a later submit).
    deferred_destroy: std.ArrayList(*buffer.VkBuffer) = .empty,
    /// Allocation-free fallback when `deferred_destroy` cannot grow. Each buffer
    /// remains owned here until a synchronization-safe flush.
    deferred_destroy_fallback: ?*buffer.VkBuffer = null,

    /// Recycled short-lived scratch buffers (returned to this pool only inside
    /// `flushDeferredDestroys`, after GPU synchronization).
    scratch_pool: std.ArrayList(*buffer.VkBuffer) = .empty,
    scratch_pool_bytes: u64 = 0,

    /// Newly allocated buffers that should be zero-filled before first use.
    ///
    /// Rationale: doing `vkCmdFillBuffer` + fence wait per tensor is extremely slow for
    /// workloads that allocate thousands of tensors at startup (KV cache, intermediates).
    /// We batch fills and wait once per device by flushing this queue.
    ///
    /// Items are *base* tensor pointers (not VkBuffer pointers) to avoid:
    /// - use-after-free when a just-allocated VkBuffer is immediately destroyed/reallocated
    ///   during layer placement fallback, and
    /// - dereferencing freed tensor headers during shutdown (we only use these pointers as
    ///   hash-map keys).
    deferred_zero: std.ArrayList(*ggml.ggml_tensor_struct) = .empty,

    /// Tracks which PARAM tensors (weights) have been uploaded at least once to this
    /// device context.
    ///
    /// This avoids re-uploading many GiB of weights when building additional graphs
    /// (e.g. prompt prefill variants) that reference the same model parameters.
    uploaded_params: std.AutoHashMap(*ggml.ggml_tensor_struct, void),

    pub fn init(allocator: std.mem.Allocator, dev: *device_mod.VkDevice) BufferContext {
        // Ported behavior: pick a fallback chain based on device/env toggles.
        const caps = memory.DeviceMemoryCapabilities{
            .uma = dev.uma,
            .has_rebar = dev.rebar,
            .prefer_host_memory = dev.prefer_host_memory,
            .disable_host_visible_vidmem = dev.disable_host_visible_vidmem,
            .allow_sysmem_fallback = dev.allow_sysmem_fallback,
        };
        const default_strategy = memory.buildDeviceMemoryStrategy(&caps);
        return .{
            .buffers = std.AutoHashMap(*ggml.ggml_tensor_struct, *buffer.VkBuffer).init(allocator),
            .offsets = std.AutoHashMap(*ggml.ggml_tensor_struct, u64).init(allocator),
            .device = dev,
            .allocator = allocator,
            .default_strategy = default_strategy,
            .deferred_destroy = .empty,
            .deferred_destroy_fallback = null,
            .scratch_pool = .empty,
            .scratch_pool_bytes = 0,
            .deferred_zero = .empty,
            .uploaded_params = std.AutoHashMap(*ggml.ggml_tensor_struct, void).init(allocator),
        };
    }

    pub fn deinit(self: *BufferContext) void {
        // Zero-fills are required before a live tensor is first used, but have no
        // purpose during teardown. Do not submit new GPU work while releasing the
        // context; backend shutdown drains transfer caches before calling deinit.
        self.deferred_zero.clearRetainingCapacity();
        self.flushDeferredDestroys();

        // Free all buffers
        var it = self.buffers.valueIterator();
        while (it.next()) |buf| {
            buffer.destroyBuffer(self.allocator, buf.*);
        }
        for (self.scratch_pool.items) |buf| {
            buffer.destroyBuffer(self.allocator, buf);
        }
        self.scratch_pool_bytes = 0;

        self.buffers.deinit();
        self.offsets.deinit();
        self.deferred_destroy.deinit(self.allocator);
        self.scratch_pool.deinit(self.allocator);
        self.deferred_zero.deinit(self.allocator);
        self.uploaded_params.deinit();
    }

    /// Flush any queued zero-fills for this device.
    pub fn flushDeferredZeros(self: *BufferContext) !void {
        if (self.deferred_zero.items.len == 0) return;
        // Convert queued base tensors to current buffers. We intentionally store base
        // tensor pointers (not VkBuffer pointers) to avoid use-after-free when a just-
        // allocated VkBuffer is immediately destroyed/reallocated during layer placement
        // fallback, and to avoid touching freed tensor headers during shutdown.
        var bufs = try std.ArrayList(*buffer.VkBuffer).initCapacity(self.allocator, self.deferred_zero.items.len);
        defer bufs.deinit(self.allocator);

        const log_times = env.config().log_load_times;
        var timer = if (log_times) utils.Timer.start() else null;
        var total_bytes: u64 = 0;

        for (self.deferred_zero.items) |base| {
            const b = self.buffers.get(base) orelse continue;
            const buffer_device = b.device orelse return BufferContextError.InvalidTensor;
            if (buffer_device.idx != self.device.idx) return BufferContextError.InvalidTensor;
            total_bytes +|= b.size;
            bufs.appendAssumeCapacity(b);
        }

        try buffer.bufferMemsetMany(bufs.items, 0);

        if (timer) |*t| {
            const ns = t.read();
            const ms: f64 = @as(f64, @floatFromInt(ns)) / 1_000_000.0;
            const gib: f64 = @as(f64, @floatFromInt(total_bytes)) / (1024.0 * 1024.0 * 1024.0);
            const gib_s: f64 = if (ns == 0) 0 else gib / (@as(f64, @floatFromInt(ns)) / 1_000_000_000.0);
            std.log.info(
                "vk load: zero device_idx={} buffers={} bytes={} ({d:.2} GiB) time_ms={d:.2} bw={d:.2} GiB/s",
                .{ self.device.idx, bufs.items.len, total_bytes, gib, ms, gib_s },
            );
        }

        self.deferred_zero.clearRetainingCapacity();
    }

    fn isCacheableHostUpload(tensor: *ggml.ggml_tensor_struct) bool {
        if (tensor.data == null) return false;
        // Avoid caching for runtime-updated input tensors (token/pos/etc.) which are I32.
        if (tensor.type_ == .I32) return false;

        // Only cache sufficiently large host uploads. This is targeted at model weights
        // to avoid re-uploading many GiB when building additional graphs (prefill variants).
        const min_kib: u64 = env.config().upload_cache_min_kib;
        const min_bytes: u64 = min_kib * 1024;
        const nbytes: u64 = @as(u64, @intCast(tensor.nbytes()));
        return nbytes >= min_bytes;
    }

    fn wasParamUploaded(self: *BufferContext, tensor: *ggml.ggml_tensor_struct) bool {
        const base = tensorBase(tensor);
        return self.uploaded_params.contains(base);
    }

    fn markParamUploaded(self: *BufferContext, tensor: *ggml.ggml_tensor_struct) void {
        const base = tensorBase(tensor);
        _ = self.uploaded_params.put(base, {}) catch {};
    }

    fn clearParamUploaded(self: *BufferContext, tensor: *ggml.ggml_tensor_struct) void {
        const base = tensorBase(tensor);
        _ = self.uploaded_params.remove(base);
    }

    /// Get VkBuffer for a tensor, allocating if necessary
    pub fn getOrAllocate(self: *BufferContext, tensor: *ggml.ggml_tensor_struct) !*buffer.VkBuffer {
        // Check if buffer already exists (including view tensors).
        if (self.getTensorBuffer(tensor)) |buf| return buf;

        // Allocate new buffer for tensor
        return try self.allocateForTensor(tensor);
    }

    pub const TensorBufferAndOffset = struct {
        buf: *buffer.VkBuffer,
        offset: u64,
    };

    /// Get existing VkBuffer and absolute ancestor-inclusive offset in one view-chain walk.
    pub fn getTensorBufferAndOffset(self: *BufferContext, tensor: *ggml.ggml_tensor_struct) ?TensorBufferAndOffset {
        if (tensor.view_src == null) {
            const buf = self.buffers.get(tensor) orelse return null;
            const offset: u64 = if (self.offsets.count() == 0) 0 else self.offsets.get(tensor) orelse 0;
            return .{ .buf = buf, .offset = offset };
        }
        const resolved = resolveTensorBaseAndAncestorOffset(tensor) orelse return null;
        const buf = self.buffers.get(resolved.base) orelse return null;
        const base_off: u64 = if (self.offsets.count() == 0) 0 else self.offsets.get(resolved.base) orelse 0;
        const offset = std.math.add(u64, base_off, resolved.ancestor_offs) catch {
            std.log.warn("BufferContext: tensor offset overflow (base_off={} ancestor_offs={})", .{ base_off, resolved.ancestor_offs });
            return null;
        };
        return .{ .buf = buf, .offset = offset };
    }

    /// Get existing VkBuffer for a tensor (returns null if not allocated)
    pub fn getTensorBuffer(self: *BufferContext, tensor: *ggml.ggml_tensor_struct) ?*buffer.VkBuffer {
        const base = tensorBase(tensor);
        return self.buffers.get(base);
    }

    /// Get offset of tensor within its buffer
    pub fn getTensorOffset(self: *BufferContext, tensor: *ggml.ggml_tensor_struct) u64 {
        // NOTE: callers are responsible for adding the *current* tensor's `view_offs`.
        // However, ggml views can chain (view -> view -> base), and in that case
        // the current tensor's `view_offs` is relative to its `view_src`'s data.
        // We therefore include all *ancestor* view offsets here so that
        // `getTensorOffset(t) + t.view_offs` yields the correct absolute byte
        // offset within the underlying Vulkan buffer.
        const resolved = resolveTensorBaseAndAncestorOffset(tensor) orelse return 0;
        const base_off: u64 = if (self.offsets.count() == 0) 0 else self.offsets.get(resolved.base) orelse 0;
        return std.math.add(u64, base_off, resolved.ancestor_offs) catch {
            std.log.warn("BufferContext: tensor offset overflow (base_off={} ancestor_offs={})", .{ base_off, resolved.ancestor_offs });
            return 0;
        };
    }

    fn resolveTensorBaseAndAncestorOffset(tensor: *ggml.ggml_tensor_struct) ?struct { base: *ggml.ggml_tensor_struct, ancestor_offs: u64 } {
        var ancestor_offs: u64 = 0;
        var cur = tensor;
        while (cur.view_src) |src| {
            ancestor_offs = std.math.add(u64, ancestor_offs, @as(u64, src.view_offs)) catch {
                std.log.warn("BufferContext: ancestor view_offs overflow in tensor view chain", .{});
                return null;
            };
            cur = src;
        }
        return .{ .base = cur, .ancestor_offs = ancestor_offs };
    }

    fn tensorBase(tensor: *ggml.ggml_tensor_struct) *ggml.ggml_tensor_struct {
        // Views may chain (view -> view -> base). Normalize consistently.
        var cur = tensor;
        while (cur.view_src) |src| cur = src;
        return cur;
    }

    fn allocateForTensorImpl(self: *BufferContext, tensor: *ggml.ggml_tensor_struct) !*buffer.VkBuffer {
        const base = tensorBase(tensor);

        // Safety/idempotency: avoid overwriting an existing buffer entry.
        // Overwrites would leak the old VkBuffer allocation and desync `total_allocated`.
        if (self.buffers.get(base)) |existing| return existing;

        // Test hook: allow deterministic simulation of allocation failure on a specific
        // device index to exercise fallback paths without requiring actual VRAM pressure.
        if (builtin.is_test) {
            if (ggml.env.getString("GGML_VK_TEST_FORCE_ALLOC_FAIL_DEVICE_IDX")) |raw| {
                const forced_idx = std.fmt.parseInt(usize, raw[0..raw.len], 10) catch null;
                if (forced_idx != null and forced_idx.? == self.device.idx) {
                    return BufferContextError.AllocationFailed;
                }
            }
        }

        // Allocate based on ggml's computed byte size.
        // This is critical for quantized types like Q4_K/Q6_K, where a naive
        // element-size calculation can over-allocate by orders of magnitude.
        const raw_size: u64 = @as(u64, @intCast(tensor.nbytes()));
        if (raw_size == 0) return BufferContextError.InvalidTensor;
        const tensor_size: u64 = std.mem.alignForward(u64, raw_size, 16);

        // Allocate buffer (on AllocationFailed, release idle pooled scratch buffers and retry once).
        const buf = buffer.createBuffer(
            self.allocator,
            self.device,
            tensor_size,
            &self.default_strategy,
        ) catch |err| switch (err) {
            buffer.BufferError.DeviceLost => return BufferContextError.DeviceLost,
            else => blk: {
                if (self.scratch_pool.items.len == 0) return BufferContextError.AllocationFailed;
                self.trimScratchPool();
                break :blk buffer.createBuffer(
                    self.allocator,
                    self.device,
                    tensor_size,
                    &self.default_strategy,
                ) catch |retry_err| {
                    if (retry_err == buffer.BufferError.DeviceLost) return BufferContextError.DeviceLost;
                    return BufferContextError.AllocationFailed;
                };
            },
        };

        // Correctness: Vulkan does not guarantee freshly allocated memory is zeroed.
        //
        // Performance: clearing *every* allocation synchronously is extremely expensive during
        // model load (especially per-layer KV cache). We therefore:
        // - always clear buffers that do not have host data (`tensor.data == null`) so unwritten
        //   regions behave as zero (e.g. sparse KV-cache updates)
        // - skip clearing for host-uploaded tensors by default (weights), unless forced
        //
        // Opt-out: set `GGML_VK_DISABLE_ALLOC_ZERO=1`.
        // Force: `GGML_ZERO_NEW_BUFFERS=1` clears everything (including weights).
        const snap_zero = env.load();
        const force_zero = snap_zero.trace.zero_new_buffers;
        const zero_enabled = !snap_zero.config.disable_alloc_zero or force_zero;
        const should_zero = zero_enabled and (force_zero or (tensor.data == null));

        // Register buffer (offsets defaults to 0; skip map insert to avoid per-lookup hashing).
        self.buffers.put(base, buf) catch |err| {
            buffer.destroyBuffer(self.allocator, buf);
            return err;
        };

        if (should_zero) {
            // Batch fills and wait once per device by deferring.
            self.deferred_zero.append(self.allocator, base) catch {
                _ = self.buffers.remove(base);
                buffer.destroyBuffer(self.allocator, buf);
                return BufferContextError.OutOfMemory;
            };
        }

        // Ensure the tensor is marked as having a backend buffer so the Vulkan
        // graph compute path doesn't skip it.
        if (base.buffer == null) {
            base.buffer = &global_backend_buffer_tag;
        }

        self.total_allocated += tensor_size;

        return buf;
    }

    fn tensorNameSlice(tensor: *const ggml.ggml_tensor_struct) []const u8 {
        // ggml tensor names are fixed-size arrays; treat them as C strings when possible.
        const n = std.mem.indexOfScalar(u8, tensor.name[0..], 0) orelse tensor.name.len;
        return tensor.name[0..n];
    }

    fn isKvTensorName(name: []const u8) bool {
        return std.mem.endsWith(u8, name, ".k_cache") or std.mem.endsWith(u8, name, ".v_cache");
    }

    fn explicitSplitDeviceIdx(self: *BufferContext, tensor: *const ggml.ggml_tensor_struct) ?usize {
        const spec = env.config().layer_split orelse return null;

        if (!instance.isInitialized()) return null;
        const n_devices = instance.getDeviceCount();
        if (n_devices == 0) return null;

        const layer_idx = layer_split.parseLayerIndexFromTensorName(tensorNameSlice(tensor)) orelse return null;

        // If a layer was already overridden (e.g. due to allocation fallback), honor it.
        if (getAssignedLayerDevice(layer_idx)) |idx| return idx;

        // Weights split: requires n_layers during load. If available, compute once and cache.
        if (getOrComputeWeightsSplitPlan(self.allocator, spec, n_devices)) |ranges| {
            if (deviceForLayerFromRanges(ranges, layer_idx)) |idx| return idx;
        }

        // Counts split: doesn't require knowing total n_layers.
        var parsed = layer_split.parseFixedSplitSpec(self.allocator, spec, n_devices) catch |err| {
            std.log.warn("vk layer split: failed to parse counts spec='{s}': {s}", .{ spec, @errorName(err) });
            return null;
        };
        defer parsed.deinit(self.allocator);
        switch (parsed) {
            .counts => |counts| return layer_split.deviceForLayerFromCounts(counts, layer_idx),
            .weights => return null,
        }
    }

    fn recordLayerTensor(layer_idx: u32, tensor: *ggml.ggml_tensor_struct) BufferContextError!void {
        std.Io.Threaded.mutexLockUncancelable(&global_mutex);
        defer std.Io.Threaded.mutexUnlock(&global_mutex);

        if (global_contexts) |*contexts| {
            try appendLayerTensor(&contexts.layer_tensors, contexts.allocator, layer_idx, tensor);
        }
    }

    fn noteKvTensorAllocated(device_idx: usize, tensor_bytes: u64) void {
        std.Io.Threaded.mutexLockUncancelable(&global_mutex);
        defer std.Io.Threaded.mutexUnlock(&global_mutex);

        if (global_contexts) |*contexts| {
            if (contexts.kv_bytes_per_layer == 0) return;
            if (device_idx >= contexts.kv_future_bytes.len) return;
            contexts.kv_future_bytes[device_idx] = contexts.kv_future_bytes[device_idx] -| tensor_bytes;
        }
    }

    fn shouldSwitchLayerForHeadroom(allocator: std.mem.Allocator, device_idx: usize, next_alloc_bytes: u64) bool {
        _ = allocator;

        if (!instance.isInitialized()) return false;

        var free: u64 = 0;
        var total: u64 = 0;
        getDeviceMemory(device_idx, &free, &total);

        const reserve_mib: u64 = env.config().layer_auto_split_reserve_mib;
        const reserve_bytes: u64 = reserve_mib * 1024 * 1024;

        var kv_future: u64 = 0;
        std.Io.Threaded.mutexLockUncancelable(&global_mutex);
        if (global_contexts) |*contexts| {
            // Best-effort: destroying deferred buffers improves budget accuracy.
            if (contexts.contexts.get(device_idx)) |ctx_ptr| {
                ctx_ptr.flushDeferredDestroys();
            }

            if (device_idx < contexts.kv_future_bytes.len) {
                kv_future = contexts.kv_future_bytes[device_idx];
            }
        }
        std.Io.Threaded.mutexUnlock(&global_mutex);

        const headroom: u64 = reserve_bytes + kv_future;
        return free < (next_alloc_bytes + headroom);
    }

    fn setLayerDeviceLocked(contexts: *GlobalContexts, layer_idx: u32, device_idx: usize) void {
        setLayerDeviceLockedGlobal(contexts, layer_idx, device_idx);
    }

    fn getOrAssignAutoLayerDevice(allocator: std.mem.Allocator, layer_idx: u32) ?usize {
        // Two-phase lock to avoid doing allocations / Vulkan queries under the mutex.
        std.Io.Threaded.mutexLockUncancelable(&global_mutex);
        var existing: ?usize = null;
        var existing_skipped = false;
        if (global_contexts) |*contexts| {
            existing = contexts.layer_device.get(layer_idx);
            if (existing) |idx| existing_skipped = isLayerDeviceSkippedLocked(contexts, idx);
        }
        std.Io.Threaded.mutexUnlock(&global_mutex);
        if (existing) |idx| {
            if (!existing_skipped) return idx;
        }

        if (!instance.isInitialized()) return null;
        const n_devices = instance.getDeviceCount();
        if (n_devices > 1 and env.config().layer_split == null) {
            if (getOrComputeAutoSplitPlan(allocator, n_devices)) |ranges| {
                if (deviceForLayerFromRanges(ranges, layer_idx)) |auto_idx| {
                    std.Io.Threaded.mutexLockUncancelable(&global_mutex);
                    defer std.Io.Threaded.mutexUnlock(&global_mutex);
                    if (global_contexts) |*contexts| {
                        if (contexts.layer_device.get(layer_idx)) |idx| {
                            if (!isLayerDeviceSkippedLocked(contexts, idx)) return idx;
                        }
                        setLayerDeviceLocked(contexts, layer_idx, auto_idx);
                        return auto_idx;
                    }
                    return auto_idx;
                }
            }
        }

        const preferred = pickPreferredDeviceIdxAvoiding(allocator) orelse return null;

        std.Io.Threaded.mutexLockUncancelable(&global_mutex);
        defer std.Io.Threaded.mutexUnlock(&global_mutex);
        if (global_contexts) |*contexts| {
            if (contexts.layer_device.get(layer_idx)) |idx| {
                if (!isLayerDeviceSkippedLocked(contexts, idx)) return idx;
            }
            setLayerDeviceLocked(contexts, layer_idx, preferred);
            return preferred;
        }
        return null;
    }

    fn setAutoLayerDevice(layer_idx: u32, device_idx: usize) void {
        std.Io.Threaded.mutexLockUncancelable(&global_mutex);
        defer std.Io.Threaded.mutexUnlock(&global_mutex);

        if (global_contexts) |*contexts| {
            setLayerDeviceLocked(contexts, layer_idx, device_idx);
        }
    }

    fn setAutoLayerDeviceRangeFrom(layer_idx: u32, device_idx: usize) void {
        if (!autoLayerSplitEnabled()) {
            setAutoLayerDevice(layer_idx, device_idx);
            return;
        }
        if (parseAutoSplitPolicy() != .fit) {
            // Proportional planners manage split ranges globally; do not cascade tail changes.
            setAutoLayerDevice(layer_idx, device_idx);
            return;
        }
        if (!instance.isInitialized()) {
            setAutoLayerDevice(layer_idx, device_idx);
            return;
        }
        if (env.config().layer_split != null) {
            // Explicit split spec present: do not override ranges.
            setAutoLayerDevice(layer_idx, device_idx);
            return;
        }

        const n_devices = instance.getDeviceCount();
        if (n_devices < 2) {
            setAutoLayerDevice(layer_idx, device_idx);
            return;
        }

        std.Io.Threaded.mutexLockUncancelable(&global_mutex);
        defer std.Io.Threaded.mutexUnlock(&global_mutex);
        if (global_contexts) |*contexts| {
            const n_layers = contexts.model_n_layers orelse return;
            setAutoLayerDeviceRangeFromLocked(contexts, layer_idx, device_idx, n_layers, n_devices);
        }
    }

    fn migrateLayerToDevice(
        self: *BufferContext,
        layer_idx: u32,
        from_device_idx: usize,
        to_device_idx: usize,
    ) MultiDeviceError!bool {
        if (from_device_idx == to_device_idx) return true;

        // Snapshot the list of tensors allocated for this layer so far.
        var snapshot = std.ArrayList(*ggml.ggml_tensor_struct).initCapacity(self.allocator, 0) catch return false;
        defer snapshot.deinit(self.allocator);

        std.Io.Threaded.mutexLockUncancelable(&global_mutex);
        const got_list = if (global_contexts) |*contexts| contexts.layer_tensors.get(layer_idx) else null;
        if (got_list) |list| {
            snapshot.appendSlice(self.allocator, list.items) catch {
                std.Io.Threaded.mutexUnlock(&global_mutex);
                return false;
            };
            std.Io.Threaded.mutexUnlock(&global_mutex);
        } else {
            std.Io.Threaded.mutexUnlock(&global_mutex);
            // Nothing recorded yet; still update assignment so future allocations land on the new device.
            setAutoLayerDevice(layer_idx, to_device_idx);
            return true;
        }

        const from_ctx = getContextByDeviceIdx(from_device_idx) orelse return false;
        _ = ensureGlobalContextForDevice(self.allocator, to_device_idx) orelse return false;

        // Transactional-ish best-effort migration:
        // - Ensure tensor contents exist on the destination device (host-staged copy if needed)
        // - Only then free the old device allocation
        //
        // If any individual tensor can't be migrated, we leave it on the source device; the
        // multi-device scheduler can still migrate it later at execution time.
        for (snapshot.items) |t| {
            ensureTensorOnDevice(self.allocator, t, to_device_idx) catch |err| {
                if (isBestEffortLayerMigrationError(err)) continue;
                // Transfer failures are fatal to graph execution. Do not hide a lost device
                // behind a successful placement update; the caller must stop this allocation
                // attempt and avoid scheduling more work on the failed transfer path.
                return err;
            };
            from_ctx.freeTensorBuffer(t);
        }

        setAutoLayerDevice(layer_idx, to_device_idx);
        return true;
    }

    /// Allocate a new VkBuffer for a tensor.
    ///
    /// If GGML_VK_LAYER_SPLIT is set to an explicit per-device layer-count list,
    /// tensors with llama.cpp-style names like "blk.<n>.…" will be allocated on
    /// the device owning that layer index.
    pub fn allocateForTensor(self: *BufferContext, tensor: *ggml.ggml_tensor_struct) !*buffer.VkBuffer {
        // Idempotency: if already allocated (including via a view chain), reuse.
        if (self.getTensorBuffer(tensor)) |buf| {
            if (tensor.buffer == null) {
                tensor.buffer = &global_backend_buffer_tag;
            }
            return buf;
        }

        // ggml views alias their source storage. Allocate only the source tensor.
        if (tensor.view_src) |src| {
            // Ensure the tensor is marked as having a backend buffer so the Vulkan
            // graph compute path doesn't skip it.
            if (tensor.buffer == null) {
                tensor.buffer = &global_backend_buffer_tag;
            }
            return try self.allocateForTensor(src);
        }

        const name = tensorNameSlice(tensor);
        const layer_idx = layer_split.parseLayerIndexFromTensorName(name);

        // 1) Explicit split (counts) if provided.
        if (self.explicitSplitDeviceIdx(tensor)) |target_idx| {
            if (target_idx == self.device.idx) {
                const buf = try self.allocateForTensorImpl(tensor);
                if (layer_idx) |li| try recordLayerTensor(li, tensor);
                return buf;
            }

            const target_ctx = ensureGlobalContextForDevice(self.allocator, target_idx) orelse blk: {
                // If the split-assigned device can't even initialize, treat it as unavailable
                // and fall back to the next-best visible device.
                const li = layer_idx orelse return BufferContextError.AllocationFailed;
                const fallback_idx = pickBestFallbackDeviceIdx(self.allocator, target_idx) orelse return BufferContextError.AllocationFailed;
                std.log.warn(
                    "vk layer placement: device {} could not be initialized for tensor '{s}' (layer {}); falling back to device {}",
                    .{ target_idx, name, li, fallback_idx },
                );
                setAutoLayerDevice(li, fallback_idx);
                _ = try migrateLayerToDevice(self, li, target_idx, fallback_idx);
                break :blk (ensureGlobalContextForDevice(self.allocator, fallback_idx) orelse return BufferContextError.AllocationFailed);
            };
            const buf = target_ctx.allocateForTensorImpl(tensor) catch |err| {
                if (err != BufferContextError.AllocationFailed) return err;

                // Soft-fallback: if the split-assigned device can't allocate this layer
                // tensor (most commonly VRAM pressure), pick the next-best visible device
                // and override placement for this repeating layer index.
                const li = layer_idx orelse return BufferContextError.AllocationFailed;
                const fallback_idx = pickBestFallbackDeviceIdx(self.allocator, target_idx) orelse return BufferContextError.AllocationFailed;

                std.log.warn(
                    "vk layer placement: device {} failed to allocate tensor '{s}' (layer {}); falling back to device {}",
                    .{ target_idx, name, li, fallback_idx },
                );

                // Override prediction + future allocations for this layer.
                setAutoLayerDevice(li, fallback_idx);

                // Best-effort: migrate any already-allocated tensors for this layer off
                // the failing device (reduces future cross-device migrations).
                _ = try migrateLayerToDevice(self, li, target_idx, fallback_idx);

                const fallback_ctx = ensureGlobalContextForDevice(self.allocator, fallback_idx) orelse return BufferContextError.AllocationFailed;
                return try fallback_ctx.allocateForTensorImpl(tensor);
            };
            if (buf.device) |dev| {
                warnOnceIfNonActiveAllocation(dev.idx, name);
            } else {
                warnOnceIfNonActiveAllocation(target_idx, name);
            }
            if (layer_idx) |li| try recordLayerTensor(li, tensor);
            return buf;
        }

        // 2) Default: fit-first by VRAM, layer-granularity.
        if (layer_idx) |li| {
            const preferred_idx = getOrAssignAutoLayerDevice(self.allocator, li) orelse blk: {
                const skip_mask = snapshotDeviceSkipMask();
                if (self.device.idx < skip_mask.len and skip_mask[self.device.idx]) {
                    return BufferContextError.AllocationFailed;
                }
                break :blk self.device.idx;
            };

            var cur_idx = preferred_idx;
            var attempted_devices: [instance.GGML_VK_MAX_DEVICES]bool = @splat(false);
            while (true) {
                const cur_ctx = blk: {
                    if (cur_idx == self.device.idx) break :blk self;
                    if (ensureGlobalContextForDevice(self.allocator, cur_idx)) |ctx| break :blk ctx;

                    // Device couldn't be initialized; try the next-best device and pin
                    // this repeating layer to it to avoid repeated failures.
                    attempted_devices[cur_idx] = true;
                    const next_idx = pickNextUnattemptedDeviceIdxAvoiding(self.allocator, cur_idx, &attempted_devices) orelse
                        return BufferContextError.AllocationFailed;
                    setAutoLayerDeviceRangeFrom(li, next_idx);
                    cur_idx = next_idx;
                    continue;
                };

                if (cur_idx != self.device.idx) {
                    warnOnceIfNonActiveAllocation(cur_idx, name);
                }

                // Preemptive headroom check: when auto-placing weights, avoid dipping below
                // (reserve + expected KV bytes) on a device. This helps prevent "weights fit,
                // KV cache OOM" scenarios and avoids falling back into non-device-local memory.
                if (tensor.data != null) {
                    const raw: u64 = @as(u64, @intCast(tensor.nbytes()));
                    if (raw == 0) return BufferContextError.InvalidTensor;
                    const alloc_size: u64 = std.mem.alignForward(u64, raw, 16);
                    if (shouldSwitchLayerForHeadroom(self.allocator, cur_idx, alloc_size)) {
                        attempted_devices[cur_idx] = true;
                        noteAutoLayerAvoidDevice(self.allocator, cur_idx, .insufficient_headroom);
                        const next_idx = pickNextUnattemptedDeviceIdxAvoiding(self.allocator, cur_idx, &attempted_devices) orelse
                            return BufferContextError.AllocationFailed;
                        setAutoLayerDeviceRangeFrom(li, next_idx);
                        _ = try migrateLayerToDevice(self, li, cur_idx, next_idx);
                        cur_idx = next_idx;
                        continue;
                    }
                }

                const buf2 = cur_ctx.allocateForTensorImpl(tensor) catch |err| {
                    if (err != BufferContextError.AllocationFailed) return err;

                    attempted_devices[cur_idx] = true;
                    noteAutoLayerAvoidDevice(self.allocator, cur_idx, .allocation_failed);
                    const next_idx = pickNextUnattemptedDeviceIdxAvoiding(self.allocator, cur_idx, &attempted_devices) orelse
                        return BufferContextError.AllocationFailed;

                    setAutoLayerDeviceRangeFrom(li, next_idx);
                    // Migrate already-allocated tensors for this layer, then retry on next device.
                    if (!(try migrateLayerToDevice(self, li, cur_idx, next_idx))) {
                        return BufferContextError.AllocationFailed;
                    }
                    cur_idx = next_idx;
                    continue;
                };

                // If we landed in system memory on a discrete GPU, prefer moving the entire
                // layer to another visible device (when available) instead of continuing
                // with a PCIe-hosted allocation that is typically extremely slow.
                //
                // This is intentionally *only* for auto placement (no explicit split spec).
                // Explicit layer splits are treated as user intent and are not overridden.
                if (!cur_ctx.device.uma and buf2.isHostVisible() and !buf2.isDeviceLocal()) {
                    // Remember the spill even if no alternate GPU is available now, so
                    // later unassigned layers do not get sent back to this device.
                    noteAutoLayerAvoidDevice(self.allocator, cur_idx, .non_device_local_spill);
                    if (pickNextDeviceIdxAvoiding(self.allocator, cur_idx)) |next_idx| {
                        // This allocation likely landed in system memory. That's usually an
                        // extremely slow path on discrete GPUs, so treat it as a signal that
                        // this device is "effectively out of VRAM" for new layer weights.
                        if (env.config().trace_layer_placement) {
                            std.log.info(
                                "vk layer placement: moving repeating layer {} tensor '{s}' from device {} -> device {} due to non-device-local allocation",
                                .{ li, name, cur_idx, next_idx },
                            );
                        }

                        // Undo this allocation and shift the layer to the next device.
                        cur_ctx.freeTensorBuffer(tensor);
                        setAutoLayerDeviceRangeFrom(li, next_idx);
                        _ = try migrateLayerToDevice(self, li, cur_idx, next_idx);
                        cur_idx = next_idx;
                        continue;
                    }
                }

                try recordLayerTensor(li, tensor);
                if (isKvTensorName(name)) {
                    noteKvTensorAllocated(cur_idx, buf2.size);
                }
                return buf2;
            }
        }

        // 3) Non-layer tensors: use the device with the most available memory
        // when automatic multi-device placement is enabled. This includes graph
        // intermediates, whose names do not carry a repeating layer index.
        if (autoLayerSplitEnabled() and instance.isInitialized() and
            instance.getDeviceCount() > 1 and env.config().layer_split == null)
        {
            const order = pickDeviceOrderByAvailableMemory(self.allocator, tensor) orelse
                return BufferContextError.AllocationFailed;
            defer self.allocator.free(order);
            const skip_mask = snapshotDeviceSkipMask();

            for (order) |device_idx| {
                if (device_idx < skip_mask.len and skip_mask[device_idx]) continue;
                const target_ctx = if (device_idx == self.device.idx)
                    self
                else
                    ensureGlobalContextForDevice(self.allocator, device_idx) orelse continue;

                const buf = target_ctx.allocateForTensorImpl(tensor) catch |err| {
                    if (err == BufferContextError.AllocationFailed) {
                        noteAutoLayerAvoidDevice(self.allocator, device_idx, .allocation_failed);
                        continue;
                    }
                    return err;
                };
                try recordTensorOwnerGlobal(tensor, device_idx);
                if (isKvTensorName(name)) noteKvTensorAllocated(device_idx, buf.size);
                return buf;
            }
            return BufferContextError.AllocationFailed;
        }

        return self.allocateForTensorImpl(tensor);
    }

    /// Allocate buffer and copy tensor data to it
    pub fn allocateAndUpload(self: *BufferContext, tensor: *ggml.ggml_tensor_struct) !*buffer.VkBuffer {
        const buf = try self.allocateForTensor(tensor);

        // Upload initial contents when provided.
        // Note: we intentionally use ggml's `nbytes()` here (not `calculateTensorSize`)
        // because allocation size may include padding/alignment that doesn't exist
        // in the host-provided backing memory.
        if (tensor.data != null) {
            const size: u64 = @as(u64, @intCast(tensor.nbytes()));
            if (size != 0) {
                // Compute the base offset using the owning context. This matters if the
                // tensor was allocated on a different device (e.g. layer splits).
                var base_ctx: *BufferContext = self;
                if (buf.device) |dev| {
                    if (dev.idx != self.device.idx) {
                        if (getContextByDeviceIdx(dev.idx)) |ctx| base_ctx = ctx;
                    }
                }
                const base: u64 = base_ctx.getTensorOffset(tensor) + @as(u64, @intCast(tensor.view_offs));
                const src_ptr: [*]const u8 = @ptrCast(tensor.data.?);

                // Debug trace for token upload
                if (tensor.type_ == .I32 and size == 4 and env.trace().trace_upload) {
                    const val: *const i32 = @ptrCast(@alignCast(src_ptr));
                    std.debug.print("[UPLOAD] I32 tensor: buf={x} base={} size={} value={} host_visible={} tensor_ptr={x}\n", .{
                        @backingInt(buf.buffer), base, size, val.*, buf.isHostVisible(), @intFromPtr(tensor),
                    });
                }

                buffer.bufferWrite(buf, base, src_ptr, size) catch |err| return mapBufferUploadError(err);
                if (buf.device) |dev| {
                    try recordTensorOwnerGlobal(tensor, dev.idx);
                    if (BufferContext.isCacheableHostUpload(tensor)) {
                        if (getContextByDeviceIdx(dev.idx)) |owner_ctx| {
                            owner_ctx.markParamUploaded(tensor);
                        } else {
                            self.markParamUploaded(tensor);
                        }
                    }
                } else {
                    try recordTensorOwnerGlobal(tensor, self.device.idx);
                    if (BufferContext.isCacheableHostUpload(tensor)) {
                        self.markParamUploaded(tensor);
                    }
                }
            }
        }

        return buf;
    }

    /// Free buffer associated with a tensor
    pub fn freeTensorBuffer(self: *BufferContext, tensor: *ggml.ggml_tensor_struct) void {
        const base = tensorBase(tensor);
        removeDeferredZero(&self.deferred_zero, base);
        if (self.buffers.fetchRemove(base)) |entry| {
            const buf = entry.value;
            self.total_allocated -= buf.size;
            buffer.destroyBuffer(self.allocator, buf);
        }
        if (self.offsets.count() != 0) _ = self.offsets.remove(base);
        self.clearParamUploaded(base);
    }

    /// Remove a tensor's buffer mapping but defer the VkBuffer destruction until after
    /// the backend synchronizes (queue idle / fence wait).
    ///
    /// This is required for short-lived "scratch" tensors used during graph execution:
    /// command buffers are often recorded long before they are submitted, so immediate
    /// buffer destruction can turn into a use-after-free on the GPU.
    pub fn deferFreeTensorBuffer(self: *BufferContext, tensor: *ggml.ggml_tensor_struct) void {
        const base = tensorBase(tensor);
        removeDeferredZero(&self.deferred_zero, base);
        if (self.buffers.fetchRemove(base)) |entry| {
            const buf = entry.value;
            self.total_allocated -= buf.size;
            self.deferDestroyBuffer(buf);
        }
        if (self.offsets.count() != 0) _ = self.offsets.remove(base);
        self.clearParamUploaded(base);
    }

    pub fn deferDestroyBuffer(self: *BufferContext, buf: *buffer.VkBuffer) void {
        self.deferred_destroy.append(self.allocator, buf) catch {
            // Do not destroy immediately: the GPU may still be using this buffer.
            // The intrusive fallback requires no allocation and keeps ownership until flush.
            retainDeferredDestroyFallback(&self.deferred_destroy_fallback, buf);
        };
    }

    const max_scratch_pool_buffers: usize = 64;
    const max_scratch_pool_bytes: u64 = 128 * 1024 * 1024;

    fn shouldReuseScratchBufferSize(buf_size: u64, needed: u64) bool {
        if (needed == 0 or buf_size < needed) return false;
        const max_acceptable = @max(needed *| 2, @as(u64, 65536));
        return buf_size <= max_acceptable;
    }

    /// Destroy all idle buffers currently parked in `scratch_pool`.
    pub fn trimScratchPool(self: *BufferContext) void {
        for (self.scratch_pool.items) |buf| {
            buffer.destroyBuffer(self.allocator, buf);
        }
        self.scratch_pool.clearRetainingCapacity();
        self.scratch_pool_bytes = 0;
    }

    /// Acquire a recyclable scratch buffer for a short-lived tensor, reusing a
    /// previously deferred scratch buffer from `scratch_pool` when available.
    ///
    /// Intentionally skips `deferred_zero` to avoid an extra barrier: callers must
    /// overwrite every logical byte they read before dispatch/copy-back.
    pub fn allocateScratchForTensor(self: *BufferContext, tensor: *ggml.ggml_tensor_struct) !*buffer.VkBuffer {
        const base = tensorBase(tensor);
        if (self.buffers.get(base)) |existing| return existing;

        const raw_size: u64 = @as(u64, @intCast(tensor.nbytes()));
        if (raw_size == 0) return BufferContextError.InvalidTensor;
        const needed: u64 = std.mem.alignForward(u64, raw_size, 16);

        var best_idx: ?usize = null;
        var best_size: u64 = std.math.maxInt(u64);
        for (self.scratch_pool.items, 0..) |candidate, idx| {
            if (shouldReuseScratchBufferSize(candidate.size, needed) and candidate.size < best_size) {
                best_idx = idx;
                best_size = candidate.size;
            }
        }

        const buf: *buffer.VkBuffer = if (best_idx) |idx| blk: {
            const reused = self.scratch_pool.swapRemove(idx);
            self.scratch_pool_bytes -|= reused.size;
            reused.set_rows_cleared = false;
            break :blk reused;
        } else blk: {
            const bucket_align: u64 = if (needed >= 1024 * 1024) 1024 * 1024 else 4096;
            const alloc_size: u64 = if (needed > std.math.maxInt(u64) - (bucket_align - 1))
                needed
            else
                std.mem.alignForward(u64, needed, bucket_align);
            const created = buffer.createBuffer(
                self.allocator,
                self.device,
                alloc_size,
                &self.default_strategy,
            ) catch |err| switch (err) {
                buffer.BufferError.DeviceLost => return BufferContextError.DeviceLost,
                else => retry_blk: {
                    if (self.scratch_pool.items.len == 0) return BufferContextError.AllocationFailed;
                    self.trimScratchPool();
                    break :retry_blk buffer.createBuffer(
                        self.allocator,
                        self.device,
                        alloc_size,
                        &self.default_strategy,
                    ) catch |retry_err| {
                        if (retry_err == buffer.BufferError.DeviceLost) return BufferContextError.DeviceLost;
                        return BufferContextError.AllocationFailed;
                    };
                },
            };
            created.recyclable = true;
            break :blk created;
        };

        self.buffers.put(base, buf) catch |err| {
            self.recycleOrDestroyBuffer(buf);
            return err;
        };
        if (base.buffer == null) {
            base.buffer = &global_backend_buffer_tag;
        }
        self.total_allocated += buf.size;
        return buf;
    }

    fn recycleOrDestroyBuffer(self: *BufferContext, buf: *buffer.VkBuffer) void {
        if (buf.recyclable and
            buf.device == self.device and
            self.scratch_pool.items.len < max_scratch_pool_buffers and
            self.scratch_pool_bytes +| buf.size <= max_scratch_pool_bytes)
        {
            self.scratch_pool.append(self.allocator, buf) catch {
                buffer.destroyBuffer(self.allocator, buf);
                return;
            };
            self.scratch_pool_bytes +|= buf.size;
            return;
        }
        buffer.destroyBuffer(self.allocator, buf);
    }

    pub fn flushDeferredDestroys(self: *BufferContext) void {
        for (self.deferred_destroy.items) |buf| {
            self.recycleOrDestroyBuffer(buf);
        }
        self.deferred_destroy.clearRetainingCapacity();

        var pending = self.deferred_destroy_fallback;
        self.deferred_destroy_fallback = null;
        while (pending) |buf| {
            pending = buf.deferred_destroy_next;
            buf.deferred_destroy_next = null;
            self.recycleOrDestroyBuffer(buf);
        }
    }

    /// Calculate total size needed for a tensor (including padding)
    // Delegates to `ggml_type` helpers instead of duplicating block/element sizes.
    fn calculateTensorSize(self: *BufferContext, tensor: *ggml.ggml_tensor_struct) u64 {
        _ = self;

        const ne0_i = tensor.dims[0];
        const ne1_i = tensor.dims[1];
        const ne2_i = tensor.dims[2];
        const ne3_i = tensor.dims[3];
        if (ne0_i <= 0 or ne1_i <= 0 or ne2_i <= 0 or ne3_i <= 0) return 0;

        const type_size: u64 = @intCast(tensor.type_.type_size());
        if (type_size == 0) return 0;

        const ne0: u64 = @intCast(ne0_i);
        const ne1: u64 = @intCast(ne1_i);
        const ne2: u64 = @intCast(ne2_i);
        const ne3: u64 = @intCast(ne3_i);
        const n_rows = ne1 * ne2 * ne3;

        const bs_i = tensor.type_.blck_size();
        const bs: u64 = if (bs_i > 0) @intCast(bs_i) else 1;

        const size: u64 = if (bs > 1) blk: {
            const blocks_per_row = (ne0 + bs - 1) / bs;
            break :blk blocks_per_row * n_rows * type_size;
        } else ne0 * n_rows * type_size;

        // Align to 16 bytes for GPU access
        return std.mem.alignForward(u64, size, 16);
    }

    /// Check if tensor has an allocated buffer when the caller already normalized `base`.
    pub fn hasTensorBufferBase(self: *BufferContext, base: *ggml.ggml_tensor_struct) bool {
        return self.buffers.contains(base);
    }

    /// Check if tensor has an allocated buffer
    pub fn hasTensorBuffer(self: *BufferContext, tensor: *ggml.ggml_tensor_struct) bool {
        const base = tensorBase(tensor);
        return self.hasTensorBufferBase(base);
    }

    /// Get statistics about allocated buffers
    pub fn getStats(self: *BufferContext) struct {
        buffer_count: usize,
        total_allocated: u64,
    } {
        return .{
            .buffer_count = self.buffers.count() + self.scratch_pool.items.len,
            .total_allocated = self.total_allocated +| self.scratch_pool_bytes,
        };
    }
};

// Global buffer context instance (initialized when backend is initialized)
const GlobalContexts = struct {
    allocator: std.mem.Allocator,
    contexts: std.AutoHashMap(usize, *BufferContext),
    active_device_idx: ?usize = null,

    // Tensor ownership for multi-device execution.
    // Key: tensor pointer
    // Value: device idx considered authoritative for contents.
    tensor_owner: std.AutoHashMap(*ggml.ggml_tensor_struct, usize),

    // Total repeating layer count for the currently-loading model, if known.
    // This enables weight-based layer splits.
    model_n_layers: ?u32 = null,

    // Expected KV cache bytes (K+V) per repeating layer, used for autosplit headroom.
    kv_bytes_per_layer: u64 = 0,
    // Per-device "future KV" reservation budget. This is adjusted when layers are
    // assigned/migrated and decremented as KV tensors are actually allocated.
    kv_future_bytes: [instance.GGML_VK_MAX_DEVICES]u64 = @as([instance.GGML_VK_MAX_DEVICES]u64, @splat(0)),

    // Layer placement state (model-load time).
    // Key: repeating layer index (0-based)
    // Value: device idx chosen for that layer.
    layer_device: std.AutoHashMap(u32, usize),
    // Key: repeating layer index
    // Value: tensors already allocated for this layer (used for best-effort migration).
    layer_tensors: std.AutoHashMap(u32, std.ArrayList(*ggml.ggml_tensor_struct)),

    // Cached per-device benchmark ordering (fastest-first).
    // Populated on demand when GGML_VK_LAYER_AUTO_ORDER=bench (or default).
    bench_order: std.ArrayList(usize),
    bench_order_ready: bool = false,
    // Raw score used for ranking (higher is better). This may be matmul-based or bandwidth-derived.
    bench_score_ns: std.AutoHashMap(usize, u64),

    // One-time logging / warnings.
    bench_logged: bool = false,
    non_active_alloc_warned: bool = false,
    // Once we observe a discrete device spilling allocations into non-device-local memory
    // (typically system RAM), avoid assigning new auto-placed layers to that device.
    auto_layer_avoid: [instance.GGML_VK_MAX_DEVICES]bool = @as([instance.GGML_VK_MAX_DEVICES]bool, @splat(false)),
    auto_layer_avoid_logged: [instance.GGML_VK_MAX_DEVICES]bool = @as([instance.GGML_VK_MAX_DEVICES]bool, @splat(false)),
    // If a device fails to initialize (device creation / queues / etc.), exclude it from
    // layer placement and split planning to avoid repeated allocation failures.
    device_disabled: [instance.GGML_VK_MAX_DEVICES]bool = @as([instance.GGML_VK_MAX_DEVICES]bool, @splat(false)),
    device_disabled_logged: [instance.GGML_VK_MAX_DEVICES]bool = @as([instance.GGML_VK_MAX_DEVICES]bool, @splat(false)),
    // A failed fence and device-idle drain leaves the last submission in flight.
    // Global tensor frees must defer buffers on these devices until a later drain.
    pending_device_work: [instance.GGML_VK_MAX_DEVICES]bool = @as([instance.GGML_VK_MAX_DEVICES]bool, @splat(false)),
    pending_device_work_gen: [instance.GGML_VK_MAX_DEVICES]u64 = @as([instance.GGML_VK_MAX_DEVICES]u64, @splat(0)),

    // Multi-device execution stats (best-effort observability).
    // These are reset per run when requested by the scheduler.
    md_migration_count: u64 = 0,
    md_migration_bytes: u64 = 0,
    md_migration_time_ns: u64 = 0,
    md_compute_submit_count: std.AutoHashMap(usize, u64),
    md_transfer_submit_count: std.AutoHashMap(usize, u64),
    md_transfer_bytes: std.AutoHashMap(usize, u64),

    // Cached weights-based layer split plan.
    weights_split_spec: ?[]const u8 = null,
    weights_split_n_devices: usize = 0,
    weights_split_plan: ?layer_split.LayerSplitPlan = null,

    // Cached automatic (VRAM-derived) layer split plan when GGML_VK_LAYER_SPLIT is not set.
    auto_split_n_devices: usize = 0,
    auto_split_plan: ?layer_split.LayerSplitPlan = null,
    auto_split_logged: bool = false,
    auto_split_revision: u32 = 0,

    fn init(allocator: std.mem.Allocator) GlobalContexts {
        return .{
            .allocator = allocator,
            .contexts = std.AutoHashMap(usize, *BufferContext).init(allocator),
            .active_device_idx = null,
            .tensor_owner = std.AutoHashMap(*ggml.ggml_tensor_struct, usize).init(allocator),
            .model_n_layers = null,
            .kv_bytes_per_layer = 0,
            .kv_future_bytes = @as([instance.GGML_VK_MAX_DEVICES]u64, @splat(0)),
            .layer_device = std.AutoHashMap(u32, usize).init(allocator),
            .layer_tensors = std.AutoHashMap(u32, std.ArrayList(*ggml.ggml_tensor_struct)).init(allocator),
            .bench_order = .empty,
            .bench_order_ready = false,
            .bench_score_ns = std.AutoHashMap(usize, u64).init(allocator),
            .bench_logged = false,
            .non_active_alloc_warned = false,
            .auto_layer_avoid = @as([instance.GGML_VK_MAX_DEVICES]bool, @splat(false)),
            .auto_layer_avoid_logged = @as([instance.GGML_VK_MAX_DEVICES]bool, @splat(false)),
            .device_disabled = @as([instance.GGML_VK_MAX_DEVICES]bool, @splat(false)),
            .device_disabled_logged = @as([instance.GGML_VK_MAX_DEVICES]bool, @splat(false)),
            .pending_device_work = @as([instance.GGML_VK_MAX_DEVICES]bool, @splat(false)),
            .pending_device_work_gen = @as([instance.GGML_VK_MAX_DEVICES]u64, @splat(0)),
            .md_migration_count = 0,
            .md_migration_bytes = 0,
            .md_migration_time_ns = 0,
            .md_compute_submit_count = std.AutoHashMap(usize, u64).init(allocator),
            .md_transfer_submit_count = std.AutoHashMap(usize, u64).init(allocator),
            .md_transfer_bytes = std.AutoHashMap(usize, u64).init(allocator),
            .weights_split_spec = null,
            .weights_split_n_devices = 0,
            .weights_split_plan = null,
            .auto_split_n_devices = 0,
            .auto_split_plan = null,
            .auto_split_logged = false,
            .auto_split_revision = 0,
        };
    }

    fn deinit(self: *GlobalContexts) void {
        var it = self.contexts.valueIterator();
        while (it.next()) |ctx_ptr| {
            ctx_ptr.*.deinit();
            self.allocator.destroy(ctx_ptr.*);
        }
        self.contexts.deinit();

        self.tensor_owner.deinit();

        // Free per-layer tensor lists.
        var lt_it = self.layer_tensors.valueIterator();
        while (lt_it.next()) |list| {
            list.deinit(self.allocator);
        }
        self.layer_tensors.deinit();
        self.layer_device.deinit();

        self.bench_order.deinit(self.allocator);
        self.bench_score_ns.deinit();
        self.bench_order_ready = false;
        self.bench_logged = false;
        self.non_active_alloc_warned = false;
        self.auto_layer_avoid = @as([instance.GGML_VK_MAX_DEVICES]bool, @splat(false));
        self.auto_layer_avoid_logged = @as([instance.GGML_VK_MAX_DEVICES]bool, @splat(false));
        self.device_disabled = @as([instance.GGML_VK_MAX_DEVICES]bool, @splat(false));
        self.device_disabled_logged = @as([instance.GGML_VK_MAX_DEVICES]bool, @splat(false));

        self.md_compute_submit_count.deinit();
        self.md_transfer_submit_count.deinit();
        self.md_transfer_bytes.deinit();
        self.md_migration_count = 0;
        self.md_migration_bytes = 0;
        self.md_migration_time_ns = 0;

        if (self.weights_split_plan) |*plan| {
            plan.deinit(self.allocator);
        }
        self.weights_split_plan = null;
        self.weights_split_spec = null;
        self.weights_split_n_devices = 0;

        if (self.auto_split_plan) |*plan| {
            plan.deinit(self.allocator);
        }
        self.auto_split_plan = null;
        self.auto_split_n_devices = 0;
        self.auto_split_logged = false;
        self.auto_split_revision = 0;
        self.model_n_layers = null;

        self.active_device_idx = null;
    }
};

fn resetMultiDeviceStatsGlobal(contexts: *GlobalContexts) void {
    contexts.md_migration_count = 0;
    contexts.md_migration_bytes = 0;
    contexts.md_migration_time_ns = 0;
    contexts.md_compute_submit_count.clearRetainingCapacity();
    contexts.md_transfer_submit_count.clearRetainingCapacity();
    contexts.md_transfer_bytes.clearRetainingCapacity();
}

pub fn resetMultiDeviceStats() void {
    std.Io.Threaded.mutexLockUncancelable(&global_mutex);
    defer std.Io.Threaded.mutexUnlock(&global_mutex);

    if (global_contexts) |*contexts| {
        resetMultiDeviceStatsGlobal(contexts);
    }
}

fn recordMigrationStats(bytes: u64, elapsed_ns: u64) void {
    std.Io.Threaded.mutexLockUncancelable(&global_mutex);
    defer std.Io.Threaded.mutexUnlock(&global_mutex);

    if (global_contexts) |*contexts| {
        contexts.md_migration_count += 1;
        contexts.md_migration_bytes += bytes;
        contexts.md_migration_time_ns += elapsed_ns;
    }
}

pub fn recordComputeSubmit(device_idx: usize) void {
    std.Io.Threaded.mutexLockUncancelable(&global_mutex);
    defer std.Io.Threaded.mutexUnlock(&global_mutex);

    if (global_contexts) |*contexts| {
        const gop = contexts.md_compute_submit_count.getOrPut(device_idx) catch |err| {
            std.log.debug("vk stats: md_compute_submit_count.getOrPut failed (device={d}): {s}", .{ device_idx, @errorName(err) });
            return;
        };
        if (!gop.found_existing) gop.value_ptr.* = 0;
        gop.value_ptr.* += 1;
    }
}

pub fn recordTransferSubmit(device_idx: usize, bytes: u64) void {
    std.Io.Threaded.mutexLockUncancelable(&global_mutex);
    defer std.Io.Threaded.mutexUnlock(&global_mutex);

    if (global_contexts) |*contexts| {
        const gop_submits = contexts.md_transfer_submit_count.getOrPut(device_idx) catch |err| {
            std.log.debug("vk stats: md_transfer_submit_count.getOrPut failed (device={d}): {s}", .{ device_idx, @errorName(err) });
            return;
        };
        if (!gop_submits.found_existing) gop_submits.value_ptr.* = 0;
        gop_submits.value_ptr.* += 1;

        const gop_bytes = contexts.md_transfer_bytes.getOrPut(device_idx) catch |err| {
            std.log.debug("vk stats: md_transfer_bytes.getOrPut failed (device={d}): {s}", .{ device_idx, @errorName(err) });
            return;
        };
        if (!gop_bytes.found_existing) gop_bytes.value_ptr.* = 0;
        gop_bytes.value_ptr.* += bytes;
    }
}

pub fn recordTransferBytes(device_idx: usize, bytes: u64) void {
    std.Io.Threaded.mutexLockUncancelable(&global_mutex);
    defer std.Io.Threaded.mutexUnlock(&global_mutex);

    if (global_contexts) |*contexts| {
        const gop_bytes = contexts.md_transfer_bytes.getOrPut(device_idx) catch |err| {
            std.log.debug("vk stats: md_transfer_bytes.getOrPut failed (device={d}): {s}", .{ device_idx, @errorName(err) });
            return;
        };
        if (!gop_bytes.found_existing) gop_bytes.value_ptr.* = 0;
        gop_bytes.value_ptr.* += bytes;
    }
}

pub fn recordTransferSubmitOnly(device_idx: usize) void {
    std.Io.Threaded.mutexLockUncancelable(&global_mutex);
    defer std.Io.Threaded.mutexUnlock(&global_mutex);

    if (global_contexts) |*contexts| {
        const gop_submits = contexts.md_transfer_submit_count.getOrPut(device_idx) catch |err| {
            std.log.debug("vk stats: md_transfer_submit_count.getOrPut failed (device={d}): {s}", .{ device_idx, @errorName(err) });
            return;
        };
        if (!gop_submits.found_existing) gop_submits.value_ptr.* = 0;
        gop_submits.value_ptr.* += 1;
    }
}

pub fn logMultiDeviceStatsIfEnabled() void {
    // Default-on for tests (so `zig build test-e2e` shows this), opt-in for normal runs.
    // Opt-out supported via `GGML_VK_MULTI_DEVICE_STATS=0`.
    if (!env.config().multi_device_stats) return;

    std.Io.Threaded.mutexLockUncancelable(&global_mutex);
    defer std.Io.Threaded.mutexUnlock(&global_mutex);

    const contexts = global_contexts orelse return;

    const bytes = contexts.md_migration_bytes;
    const time_ns = contexts.md_migration_time_ns;

    const mib: f64 = @as(f64, @floatFromInt(bytes)) / (1024.0 * 1024.0);
    const ms: f64 = @as(f64, @floatFromInt(time_ns)) / 1_000_000.0;
    const gib_s: f64 = if (time_ns == 0)
        0
    else
        (@as(f64, @floatFromInt(bytes)) / (1024.0 * 1024.0 * 1024.0)) / (@as(f64, @floatFromInt(time_ns)) / 1_000_000_000.0);

    // NOTE: The repo's simple test runner clamps log output to `warn`.
    // Emit at warn level so `zig build test-e2e` shows this without changing global log config.
    std.log.warn(
        "vk multi-device: migrations={} bytes={} ({d:.2} MiB) time_ns={} ({d:.2} ms) approx={d:.2} GiB/s",
        .{ contexts.md_migration_count, bytes, mib, time_ns, ms, gib_s },
    );

    // For clarity, report all visible devices (including those with 0 submits).
    const visible_count: usize = if (instance.isInitialized()) instance.getDeviceCount() else 0;
    if (visible_count == 0) return;

    for (0..visible_count) |dev_idx| {
        var dev_name: []const u8 = "<unknown>";
        var dev_tag: []const u8 = "";
        var tag_buf: [128]u8 = undefined;
        if (device_mod.getDevice(dev_idx)) |dev| {
            dev_name = std.mem.sliceTo(&dev.properties.device_name, 0);
            dev_tag = dev.formatIdentityTag(&tag_buf);
        }

        const submits: u64 = contexts.md_compute_submit_count.get(dev_idx) orelse 0;
        const xfer_submits: u64 = contexts.md_transfer_submit_count.get(dev_idx) orelse 0;
        const xfer_bytes: u64 = contexts.md_transfer_bytes.get(dev_idx) orelse 0;
        const xfer_mib: f64 = @as(f64, @floatFromInt(xfer_bytes)) / (1024.0 * 1024.0);
        std.log.warn(
            "vk multi-device: device_idx={} device=\"{s}\" ({s}) compute_submits={} transfer_submits={} transfer={d:.2} MiB",
            .{ dev_idx, dev_name, dev_tag, submits, xfer_submits, xfer_mib },
        );
    }
}

fn recordTensorOwnerGlobal(tensor: *ggml.ggml_tensor_struct, device_idx: usize) MultiDeviceError!void {
    std.Io.Threaded.mutexLockUncancelable(&global_mutex);
    defer std.Io.Threaded.mutexUnlock(&global_mutex);

    if (global_contexts) |*contexts| {
        const base = tensorBaseGlobal(tensor);
        if (contexts.tensor_owner.get(base)) |existing| {
            if (existing == device_idx) return;
        }
        contexts.tensor_owner.put(base, device_idx) catch return MultiDeviceError.OutOfMemory;
    }
}

/// Mark `tensor`'s authoritative device.
///
/// Multi-device execution relies on this last-writer record when a tensor has
/// copies on multiple devices. Allocation failure is returned so the caller can
/// stop before a later graph node reads a stale copy.
pub fn setTensorOwner(tensor: *ggml.ggml_tensor_struct, device_idx: usize) MultiDeviceError!void {
    try recordTensorOwnerGlobal(tensor, device_idx);
}

fn clearLayerPlacementState(contexts: *GlobalContexts) void {
    contexts.layer_device.clearRetainingCapacity();
    contexts.auto_layer_avoid = @as([instance.GGML_VK_MAX_DEVICES]bool, @splat(false));
    contexts.auto_layer_avoid_logged = @as([instance.GGML_VK_MAX_DEVICES]bool, @splat(false));
    contexts.device_disabled = @as([instance.GGML_VK_MAX_DEVICES]bool, @splat(false));
    contexts.device_disabled_logged = @as([instance.GGML_VK_MAX_DEVICES]bool, @splat(false));
    contexts.auto_split_logged = false;
    contexts.auto_split_revision = 0;
    contexts.kv_future_bytes = @as([instance.GGML_VK_MAX_DEVICES]u64, @splat(0));

    var lt_it = contexts.layer_tensors.valueIterator();
    while (lt_it.next()) |list| {
        list.deinit(contexts.allocator);
    }
    contexts.layer_tensors.clearRetainingCapacity();
}

fn invalidateWeightsSplitCache(contexts: *GlobalContexts) void {
    if (contexts.weights_split_plan) |*plan| {
        plan.deinit(contexts.allocator);
    }
    contexts.weights_split_plan = null;
    contexts.weights_split_spec = null;
    contexts.weights_split_n_devices = 0;

    if (contexts.auto_split_plan) |*plan| {
        plan.deinit(contexts.allocator);
    }
    contexts.auto_split_plan = null;
    contexts.auto_split_n_devices = 0;
}

/// Inform the Vulkan layer-placement logic of the model's repeating layer count.
///
/// This is optional, but required for weight-based `GGML_VK_LAYER_SPLIT` specs.
/// Call this once near the start of model load (before allocating layer tensors).
pub fn setModelLayerCount(n_layers: u32) void {
    std.Io.Threaded.mutexLockUncancelable(&global_mutex);
    defer std.Io.Threaded.mutexUnlock(&global_mutex);

    if (global_contexts) |*contexts| {
        if (contexts.model_n_layers != null and contexts.model_n_layers.? == n_layers) return;
        contexts.model_n_layers = n_layers;
        invalidateWeightsSplitCache(contexts);
        clearLayerPlacementState(contexts);
    }
}

/// Provide an expected KV cache size (K+V) per repeating layer for autosplit headroom.
///
/// This is optional. When set, multi-GPU auto placement will keep additional device-local
/// headroom for KV cache allocations that occur later during initialization.
pub fn setExpectedKvBytesPerLayer(bytes: u64) void {
    std.Io.Threaded.mutexLockUncancelable(&global_mutex);
    defer std.Io.Threaded.mutexUnlock(&global_mutex);

    if (global_contexts) |*contexts| {
        contexts.kv_bytes_per_layer = bytes;
        contexts.kv_future_bytes = @as([instance.GGML_VK_MAX_DEVICES]u64, @splat(0));

        // If layers were already assigned (rare), reconstruct the reservation budget.
        var it = contexts.layer_device.valueIterator();
        while (it.next()) |dev_idx_ptr| {
            const dev_idx = dev_idx_ptr.*;
            if (dev_idx >= contexts.kv_future_bytes.len) continue;
            contexts.kv_future_bytes[dev_idx] +|= bytes;
        }
    }
}

fn deviceForLayerFromRanges(ranges: []const layer_split.LayerSplitRange, layer_idx: u32) ?usize {
    for (ranges) |r| {
        if (layer_idx >= r.layer_start and layer_idx < r.layer_end) return r.device_idx;
    }
    return null;
}

fn getOrComputeWeightsSplitPlan(
    allocator: std.mem.Allocator,
    spec: []const u8,
    n_devices: usize,
) ?[]const layer_split.LayerSplitRange {
    // Fast path: cached.
    std.Io.Threaded.mutexLockUncancelable(&global_mutex);
    if (global_contexts) |*contexts| {
        if (contexts.weights_split_plan) |plan| {
            if (contexts.weights_split_spec != null and
                std.mem.eql(u8, contexts.weights_split_spec.?, spec) and
                contexts.weights_split_n_devices == n_devices)
            {
                const ranges = plan.ranges;
                std.Io.Threaded.mutexUnlock(&global_mutex);
                return ranges;
            }
        }
    }
    std.Io.Threaded.mutexUnlock(&global_mutex);

    // Need n_layers to compute a weights plan.
    const n_layers: u32 = blk: {
        std.Io.Threaded.mutexLockUncancelable(&global_mutex);
        defer std.Io.Threaded.mutexUnlock(&global_mutex);
        if (global_contexts) |*contexts| {
            break :blk contexts.model_n_layers orelse return null;
        }
        return null;
    };

    var parsed = layer_split.parseFixedSplitSpec(allocator, spec, n_devices) catch |err| {
        std.log.warn("vk layer split: failed to parse weights spec='{s}': {s}", .{ spec, @errorName(err) });
        return null;
    };
    defer parsed.deinit(allocator);

    const weights = switch (parsed) {
        .weights => |w| w,
        .counts => return null,
    };

    var plan = layer_split.planFromWeights(allocator, n_layers, weights) catch |err| {
        std.log.warn("vk layer split: planFromWeights failed for spec='{s}': {s}", .{ spec, @errorName(err) });
        return null;
    };
    errdefer plan.deinit(allocator);

    std.Io.Threaded.mutexLockUncancelable(&global_mutex);
    defer std.Io.Threaded.mutexUnlock(&global_mutex);
    if (global_contexts) |*contexts| {
        invalidateWeightsSplitCache(contexts);
        contexts.weights_split_spec = spec;
        contexts.weights_split_n_devices = n_devices;
        contexts.weights_split_plan = plan;
        return contexts.weights_split_plan.?.ranges;
    }

    // No global context to cache into; clean up.
    plan.deinit(allocator);
    return null;
}

fn setLayerDeviceLockedGlobal(contexts: *GlobalContexts, layer_idx: u32, device_idx: usize) void {
    const old = contexts.layer_device.get(layer_idx);
    contexts.layer_device.put(layer_idx, device_idx) catch |err| {
        std.log.debug("vk layer_device.put failed (layer={d}, device={d}): {s}", .{ layer_idx, device_idx, @errorName(err) });
        return;
    };

    const per = contexts.kv_bytes_per_layer;
    if (per == 0) return;
    if (device_idx >= contexts.kv_future_bytes.len) return;

    if (old) |old_idx| {
        if (old_idx == device_idx) return;
        if (old_idx < contexts.kv_future_bytes.len) {
            contexts.kv_future_bytes[old_idx] = contexts.kv_future_bytes[old_idx] -| per;
        }
        contexts.kv_future_bytes[device_idx] +|= per;
        return;
    }

    contexts.kv_future_bytes[device_idx] +|= per;
}

fn rebuildAutoSplitPlanLocked(contexts: *GlobalContexts, n_layers: u32, n_devices: usize) void {
    if (contexts.auto_split_plan) |*plan| {
        plan.deinit(contexts.allocator);
    }
    contexts.auto_split_plan = null;
    contexts.auto_split_n_devices = n_devices;

    if (n_layers == 0) return;

    var ranges = std.ArrayList(layer_split.LayerSplitRange).empty;
    defer ranges.deinit(contexts.allocator);

    var cur: u32 = 0;
    while (cur < n_layers) {
        const dev_idx = contexts.layer_device.get(cur) orelse 0;
        var end: u32 = cur + 1;
        while (end < n_layers) : (end += 1) {
            const next_dev = contexts.layer_device.get(end) orelse dev_idx;
            if (next_dev != dev_idx) break;
        }

        ranges.append(contexts.allocator, .{
            .device_idx = dev_idx,
            .layer_start = cur,
            .layer_end = end,
        }) catch |err| {
            std.log.debug("vk auto_split_plan ranges.append failed (layer={d}): {s}", .{ cur, @errorName(err) });
            return;
        };
        cur = end;
    }

    const owned = ranges.toOwnedSlice(contexts.allocator) catch |err| {
        std.log.debug("vk auto_split_plan ranges.toOwnedSlice failed: {s}", .{@errorName(err)});
        return;
    };
    contexts.auto_split_plan = .{ .ranges = owned, .n_layers = n_layers };
}

fn availableLayerSplitBytes(free_bytes: u64, reserve_bytes: u64) u64 {
    return if (free_bytes > reserve_bytes) free_bytes - reserve_bytes else 0;
}

fn assignedDeviceCount(ranges: []const layer_split.LayerSplitRange) usize {
    var seen: [instance.GGML_VK_MAX_DEVICES]bool = @splat(false);
    var count: usize = 0;
    for (ranges) |range| {
        if (range.device_idx >= seen.len or seen[range.device_idx]) continue;
        seen[range.device_idx] = true;
        count += 1;
    }
    return count;
}

fn logAutoSplitPlanLocked(contexts: *GlobalContexts, n_layers: u32, n_devices: usize, policy: AutoSplitPolicy) void {
    const is_first = contexts.auto_split_revision == 1;
    const plan = contexts.auto_split_plan orelse return;
    const n_assigned_devices = assignedDeviceCount(plan.ranges);
    if (is_first) {
        std.log.info(
            "vk layer placement: auto-split enabled ({} layers, visible_devices={}, assigned_devices={}, policy={s}, rev={})",
            .{ n_layers, n_devices, n_assigned_devices, @tagName(policy), contexts.auto_split_revision },
        );
    } else {
        std.log.info(
            "vk layer placement: auto-split updated ({} layers, visible_devices={}, assigned_devices={}, policy={s}, rev={})",
            .{ n_layers, n_devices, n_assigned_devices, @tagName(policy), contexts.auto_split_revision },
        );
    }

    for (plan.ranges) |r| {
        var free: u64 = 0;
        var total: u64 = 0;
        getDeviceMemory(r.device_idx, &free, &total);
        std.log.info(
            "  device {}: layers [{}..{}) free_vram={} total_vram={}",
            .{ r.device_idx, r.layer_start, r.layer_end, free, total },
        );
    }
}

fn setAutoLayerDeviceRangeFromLocked(contexts: *GlobalContexts, layer_start: u32, device_idx: usize, n_layers: u32, n_devices: usize) void {
    var li: u32 = layer_start;
    while (li < n_layers) : (li += 1) {
        setLayerDeviceLockedGlobal(contexts, li, device_idx);
    }
    rebuildAutoSplitPlanLocked(contexts, n_layers, n_devices);
    contexts.auto_split_revision +|= 1;
    contexts.auto_split_logged = true;
    logAutoSplitPlanLocked(contexts, n_layers, n_devices, parseAutoSplitPolicy());
}

fn getOrComputeAutoSplitPlan(
    allocator: std.mem.Allocator,
    n_devices: usize,
) ?[]const layer_split.LayerSplitRange {
    if (!autoLayerSplitEnabled()) return null;
    if (n_devices < 2) return null;
    if (env.config().layer_split != null) return null;

    const policy = parseAutoSplitPolicy();
    // Seed fit placement from each device's available budget instead of assigning the
    // entire model to the fastest device and waiting for allocator pressure to split it.
    // The per-layer headroom and allocation checks below still move the remaining tail
    // when real layer sizes differ from the capacity-based estimate.

    // Fast path: cached.
    std.Io.Threaded.mutexLockUncancelable(&global_mutex);
    if (global_contexts) |*contexts| {
        if (contexts.auto_split_plan) |plan| {
            if (contexts.auto_split_n_devices == n_devices) {
                const ranges = plan.ranges;
                std.Io.Threaded.mutexUnlock(&global_mutex);
                return ranges;
            }
        }
    }
    std.Io.Threaded.mutexUnlock(&global_mutex);

    // Need n_layers to compute a plan.
    const n_layers: u32 = blk: {
        std.Io.Threaded.mutexLockUncancelable(&global_mutex);
        defer std.Io.Threaded.mutexUnlock(&global_mutex);
        if (global_contexts) |*contexts| {
            break :blk contexts.model_n_layers orelse return null;
        }
        return null;
    };

    // Order determines which device gets the earliest (contiguous) layer range.
    const order = pickDeviceOrder(allocator) orelse return null;
    defer allocator.free(order);

    if (policy == .bench) {
        if (pickDeviceOrderByBench(allocator)) |bench_order| {
            allocator.free(bench_order);
        }
    }

    if (n_devices > instance.GGML_VK_MAX_DEVICES) return null;
    var weights_buf: [instance.GGML_VK_MAX_DEVICES]f64 = @splat(0);
    const weights = weights_buf[0..n_devices];

    const avoid_mask = snapshotDeviceSkipMask();

    const reserve_mib: u64 = env.config().layer_auto_split_reserve_mib;
    const reserve_bytes: u64 = reserve_mib * 1024 * 1024;
    var max_score: u64 = 0;
    if (policy == .bench) {
        std.Io.Threaded.mutexLockUncancelable(&global_mutex);
        if (global_contexts) |*contexts| {
            for (0..n_devices) |i| {
                const s = contexts.bench_score_ns.get(i) orelse 0;
                if (s > max_score) max_score = s;
            }
        }
        std.Io.Threaded.mutexUnlock(&global_mutex);
    }

    for (weights, 0..) |*w, i| {
        if (i < avoid_mask.len and avoid_mask[i]) {
            w.* = 0;
            continue;
        }

        var free: u64 = 0;
        var total: u64 = 0;
        getDeviceMemory(i, &free, &total);
        const usable = availableLayerSplitBytes(free, reserve_bytes);
        if (usable == 0) {
            w.* = 0;
            continue;
        }

        var factor: f64 = 1.0;
        if (policy == .bench) {
            var score: u64 = 0;
            std.Io.Threaded.mutexLockUncancelable(&global_mutex);
            if (global_contexts) |*contexts| {
                score = contexts.bench_score_ns.get(i) orelse 0;
            }
            std.Io.Threaded.mutexUnlock(&global_mutex);

            const ratio: f64 = if (max_score > 0) @as(f64, @floatFromInt(score)) / @as(f64, @floatFromInt(max_score)) else 1.0;
            factor = 0.25 + 0.75 * ratio;
        }

        w.* = @as(f64, @floatFromInt(usable)) * factor;
    }

    var plan = layer_split.planFromWeightsWithOrder(allocator, n_layers, order, weights) catch |err| {
        std.log.warn("vk auto layer split: planFromWeightsWithOrder failed: {s}", .{@errorName(err)});
        return null;
    };
    errdefer plan.deinit(allocator);

    std.Io.Threaded.mutexLockUncancelable(&global_mutex);
    defer std.Io.Threaded.mutexUnlock(&global_mutex);
    if (global_contexts) |*contexts| {
        invalidateWeightsSplitCache(contexts);
        contexts.auto_split_n_devices = n_devices;
        contexts.auto_split_plan = plan;
        contexts.auto_split_revision +|= 1;

        if (!contexts.auto_split_logged) {
            contexts.auto_split_logged = true;
            logAutoSplitPlanLocked(contexts, n_layers, n_devices, policy);
        } else if (env.config().trace_layer_placement) {
            logAutoSplitPlanLocked(contexts, n_layers, n_devices, policy);
        }

        return contexts.auto_split_plan.?.ranges;
    }

    plan.deinit(allocator);
    return null;
}

var global_contexts: ?GlobalContexts = null;
var global_mutex: std.Io.Mutex = .init;

/// Initialize global buffer context
pub fn initGlobalContext(allocator: std.mem.Allocator, dev: *device_mod.VkDevice) !void {
    std.Io.Threaded.mutexLockUncancelable(&global_mutex);
    defer std.Io.Threaded.mutexUnlock(&global_mutex);

    if (global_contexts == null) {
        global_contexts = GlobalContexts.init(allocator);
    }

    var contexts = &global_contexts.?;
    if (contexts.contexts.contains(dev.idx)) {
        if (contexts.active_device_idx == null) {
            contexts.active_device_idx = dev.idx;
        }
        return;
    }

    const ctx = try allocator.create(BufferContext);
    ctx.* = BufferContext.init(allocator, dev);
    try contexts.contexts.put(dev.idx, ctx);
    if (contexts.active_device_idx == null) {
        contexts.active_device_idx = dev.idx;
    }
}

/// Get global buffer context
pub fn getGlobalContext() ?*BufferContext {
    std.Io.Threaded.mutexLockUncancelable(&global_mutex);
    defer std.Io.Threaded.mutexUnlock(&global_mutex);

    if (global_contexts) |*contexts| {
        if (contexts.active_device_idx) |active_idx| {
            return contexts.contexts.get(active_idx);
        }
        // Fallback: return any context (stable enough for single-device callers).
        var it = contexts.contexts.valueIterator();
        if (it.next()) |ctx_ptr| {
            return ctx_ptr.*;
        }
        return null;
    }
    return null;
}

/// Get buffer context for a specific device by index
///
/// CRITICAL for multi-device: Use this instead of getGlobalContext() when you need
/// a specific device's context (e.g., to get buffers for tensors allocated on device N).
pub fn getContextForDevice(device_idx: usize) ?*BufferContext {
    std.Io.Threaded.mutexLockUncancelable(&global_mutex);
    defer std.Io.Threaded.mutexUnlock(&global_mutex);

    if (global_contexts) |*contexts| {
        return contexts.contexts.get(device_idx);
    }
    return null;
}

/// Flush queued zero-fills for every initialized device context.
///
/// Intended for model-load phases that allocate many CPU-uninitialized tensors
/// (KV cache, intermediates). This is a best-effort correctness barrier before
/// first graph execution.
pub fn flushDeferredZerosAllDevices() !void {
    var list: [instance.GGML_VK_MAX_DEVICES]?*BufferContext = @as([instance.GGML_VK_MAX_DEVICES]?*BufferContext, @splat(null));
    var n: usize = 0;

    std.Io.Threaded.mutexLockUncancelable(&global_mutex);
    if (global_contexts) |*contexts| {
        var it = contexts.contexts.valueIterator();
        while (it.next()) |ctx_ptr| {
            if (n >= list.len) break;
            list[n] = ctx_ptr.*;
            n += 1;
        }
    }
    std.Io.Threaded.mutexUnlock(&global_mutex);

    var i: usize = 0;
    while (i < n) : (i += 1) {
        const ctx = list[i] orelse continue;
        try ctx.flushDeferredZeros();
    }
}

pub fn tensorBaseGlobal(tensor: *ggml.ggml_tensor_struct) *ggml.ggml_tensor_struct {
    var cur = tensor;
    while (cur.view_src) |src| cur = src;
    return cur;
}

fn markTensorAndBaseBackendBuffer(tensor: *ggml.ggml_tensor_struct, base: *ggml.ggml_tensor_struct) void {
    if (tensor.buffer == null) tensor.buffer = &global_backend_buffer_tag;
    if (base.buffer == null) base.buffer = &global_backend_buffer_tag;
}

fn markTensorBackendBuffer(tensor: *ggml.ggml_tensor_struct) void {
    markTensorAndBaseBackendBuffer(tensor, tensorBaseGlobal(tensor));
}

fn logTensorTransferFailure(
    stage: []const u8,
    tensor: *ggml.ggml_tensor_struct,
    src_device_idx: ?usize,
    dst_device_idx: usize,
    err: anyerror,
) void {
    std.log.err(
        "vk tensor transfer failed stage={s} tensor='{s}' type={s} dims={any} bytes={} src_device={any} dst_device={} error={s}",
        .{ stage, tensorNameSliceGlobal(tensor), @tagName(tensor.type_), tensor.dims, tensor.nbytes(), src_device_idx, dst_device_idx, @errorName(err) },
    );
}

/// Frees `tensor`'s Vulkan buffer from whichever global device context owns it.
///
/// This is primarily intended for shutdown / graph teardown helpers that do not
/// know which device a tensor was allocated on (e.g. auto layer splits).
pub fn freeTensorBufferGlobal(tensor: *ggml.ggml_tensor_struct) void {
    const base = tensorBaseGlobal(tensor);

    std.Io.Threaded.mutexLockUncancelable(&global_mutex);
    defer std.Io.Threaded.mutexUnlock(&global_mutex);

    if (global_contexts) |*contexts| {
        // Fast path: use cached owner.
        if (contexts.tensor_owner.get(base)) |owner_idx| {
            if (contexts.contexts.get(owner_idx)) |owner_ctx| {
                if (owner_ctx.hasTensorBuffer(base)) {
                    if (owner_idx < contexts.pending_device_work.len and contexts.pending_device_work[owner_idx]) {
                        owner_ctx.deferFreeTensorBuffer(base);
                    } else {
                        owner_ctx.freeTensorBuffer(base);
                    }
                    _ = contexts.tensor_owner.remove(base);
                    return;
                }
            }
        }

        // The owner cache can be stale after a best-effort cross-device move.
        // Search every context before dropping the cache entry so teardown cannot
        // leave a buffer behind on a different device.
        var it = contexts.contexts.iterator();
        while (it.next()) |ctx_ptr| {
            const device_idx = ctx_ptr.key_ptr.*;
            if (device_idx < contexts.pending_device_work.len and contexts.pending_device_work[device_idx]) {
                ctx_ptr.value_ptr.*.deferFreeTensorBuffer(base);
            } else {
                ctx_ptr.value_ptr.*.freeTensorBuffer(base);
            }
        }
        _ = contexts.tensor_owner.remove(base);
    }
}

pub fn markDeviceWorkPending(device_idx: usize) void {
    if (device_idx >= instance.GGML_VK_MAX_DEVICES) return;
    std.Io.Threaded.mutexLockUncancelable(&global_mutex);
    defer std.Io.Threaded.mutexUnlock(&global_mutex);
    if (global_contexts) |*contexts| {
        contexts.pending_device_work[device_idx] = true;
        contexts.pending_device_work_gen[device_idx] +%= 1;
    }
}

pub fn pendingDeviceWorkGen(device_idx: usize) u64 {
    if (device_idx >= instance.GGML_VK_MAX_DEVICES) return 0;
    std.Io.Threaded.mutexLockUncancelable(&global_mutex);
    defer std.Io.Threaded.mutexUnlock(&global_mutex);
    if (global_contexts) |*contexts| return contexts.pending_device_work_gen[device_idx];
    return 0;
}

/// Clears `pending_device_work[device_idx]` only if no new work was marked pending
/// since `expected_gen` was captured before an unlocked drain wait.
pub fn clearDeviceWorkPendingIfUnchanged(device_idx: usize, expected_gen: u64) bool {
    if (device_idx >= instance.GGML_VK_MAX_DEVICES) return false;
    std.Io.Threaded.mutexLockUncancelable(&global_mutex);
    defer std.Io.Threaded.mutexUnlock(&global_mutex);
    if (global_contexts) |*contexts| {
        if (contexts.pending_device_work_gen[device_idx] != expected_gen) return false;
        contexts.pending_device_work[device_idx] = false;
        return true;
    }
    return true;
}

pub fn clearDeviceWorkPending(device_idx: usize) void {
    if (device_idx >= instance.GGML_VK_MAX_DEVICES) return;
    std.Io.Threaded.mutexLockUncancelable(&global_mutex);
    defer std.Io.Threaded.mutexUnlock(&global_mutex);
    if (global_contexts) |*contexts| contexts.pending_device_work[device_idx] = false;
}

pub fn hasPendingDeviceWork(device_idx: usize) bool {
    if (device_idx >= instance.GGML_VK_MAX_DEVICES) return false;
    std.Io.Threaded.mutexLockUncancelable(&global_mutex);
    defer std.Io.Threaded.mutexUnlock(&global_mutex);
    if (global_contexts) |*contexts| return contexts.pending_device_work[device_idx];
    return false;
}

pub fn hasAnyPendingDeviceWork() bool {
    std.Io.Threaded.mutexLockUncancelable(&global_mutex);
    defer std.Io.Threaded.mutexUnlock(&global_mutex);

    if (global_contexts) |*contexts| {
        for (contexts.pending_device_work) |pending| {
            if (pending) return true;
        }
    }
    return false;
}

pub fn drainPendingDeviceWork(device_idx: usize) bool {
    if (device_idx >= instance.GGML_VK_MAX_DEVICES) return false;
    if (!hasPendingDeviceWork(device_idx)) return true;

    const dev = device_mod.getDevice(device_idx) orelse return false;
    const vkd = dev.vkd orelse return false;
    const pending_gen = pendingDeviceWorkGen(device_idx);
    queue_mod.deviceWaitIdleSerializedWithMutex(&dev.queue_api_mutex, vkd, dev.device) catch |err| {
        if (err != error.DeviceLost) {
            std.log.err("vk cleanup: device-wide drain failed device={} error={s}", .{ device_idx, @errorName(err) });
            return false;
        }
    };

    std.Io.Threaded.mutexLockUncancelable(&global_mutex);
    defer std.Io.Threaded.mutexUnlock(&global_mutex);
    if (global_contexts) |*contexts| {
        if (contexts.pending_device_work_gen[device_idx] != pending_gen) return false;
        contexts.pending_device_work[device_idx] = false;
        if (contexts.contexts.get(device_idx)) |ctx_ptr| ctx_ptr.flushDeferredDestroys();
    }
    return true;
}

pub fn drainAllPendingDeviceWork() bool {
    var all_drained = true;
    for (0..instance.GGML_VK_MAX_DEVICES) |device_idx| {
        if (hasPendingDeviceWork(device_idx) and !drainPendingDeviceWork(device_idx)) all_drained = false;
    }
    return all_drained;
}

/// Destroy any buffers deferred via `BufferContext.deferFreeTensorBuffer`.
///
/// Call this only after GPU work that may reference those buffers has completed
/// (e.g. after `backendSynchronize` returns).
pub fn flushDeferredDestroys(device_idx: usize) void {
    std.Io.Threaded.mutexLockUncancelable(&global_mutex);
    defer std.Io.Threaded.mutexUnlock(&global_mutex);

    if (global_contexts) |*contexts| {
        if (contexts.contexts.get(device_idx)) |ctx_ptr| {
            ctx_ptr.flushDeferredDestroys();
        }
    }
}

pub fn deferDestroyBuffer(device_idx: usize, buf: *buffer.VkBuffer) void {
    std.Io.Threaded.mutexLockUncancelable(&global_mutex);
    defer std.Io.Threaded.mutexUnlock(&global_mutex);

    if (global_contexts) |*contexts| {
        if (contexts.contexts.get(device_idx)) |ctx_ptr| {
            ctx_ptr.deferDestroyBuffer(buf);
            return;
        }
    }

    const allocator = if (buf.device) |dev| dev.allocator else std.heap.page_allocator;
    buffer.destroyBuffer(allocator, buf);
}

pub const TensorBufferLocation = struct {
    device_idx: usize,
    buf: *buffer.VkBuffer,
    base_offset: u64,
};

fn lookupBufferLocationInCtx(
    ctx_ptr: *BufferContext,
    dev_idx: usize,
    base: *ggml.ggml_tensor_struct,
    ancestor_offs: u64,
) ?TensorBufferLocation {
    const buf = ctx_ptr.buffers.get(base) orelse return null;
    const base_off: u64 = if (ctx_ptr.offsets.count() == 0) 0 else ctx_ptr.offsets.get(base) orelse 0;
    const offset = std.math.add(u64, base_off, ancestor_offs) catch {
        std.log.warn("BufferContext: tensor offset overflow on device {} (base_off={} ancestor_offs={})", .{ dev_idx, base_off, ancestor_offs });
        return null;
    };
    return .{
        .device_idx = dev_idx,
        .buf = buf,
        .base_offset = offset,
    };
}

fn lookupTensorBufferLocation(contexts: *GlobalContexts, tensor: *ggml.ggml_tensor_struct) ?TensorBufferLocation {
    const resolved = BufferContext.resolveTensorBaseAndAncestorOffset(tensor) orelse return null;

    if (contexts.tensor_owner.get(resolved.base)) |owner_idx| {
        if (contexts.contexts.get(owner_idx)) |owner_ctx| {
            if (lookupBufferLocationInCtx(owner_ctx, owner_idx, resolved.base, resolved.ancestor_offs)) |loc| {
                return loc;
            }
        }
    }

    var it = contexts.contexts.iterator();
    while (it.next()) |entry| {
        const dev_idx = entry.key_ptr.*;
        const ctx_ptr = entry.value_ptr.*;
        if (lookupBufferLocationInCtx(ctx_ptr, dev_idx, resolved.base, resolved.ancestor_offs)) |loc| {
            contexts.tensor_owner.put(resolved.base, dev_idx) catch |err| {
                std.log.debug("vk tensor owner cache put failed (device={d}): {s}", .{ dev_idx, @errorName(err) });
            };
            return loc;
        }
    }
    return null;
}

/// Resolve owning device, VkBuffer, and ancestor-inclusive base offset in one lock and one view-chain walk.
pub fn getTensorBufferLocation(tensor: *ggml.ggml_tensor_struct) ?TensorBufferLocation {
    std.Io.Threaded.mutexLockUncancelable(&global_mutex);
    defer std.Io.Threaded.mutexUnlock(&global_mutex);

    if (global_contexts) |*contexts| {
        return lookupTensorBufferLocation(contexts, tensor);
    }
    return null;
}

/// Returns the device index that currently owns `tensor`'s Vulkan buffer.
///
pub const OwnerReader = struct {
    contexts: *GlobalContexts,
    last_dev_idx: ?usize = null,
    last_ctx: ?*BufferContext = null,

    pub fn getDeviceIdxBase(self: *OwnerReader, base: *ggml.ggml_tensor_struct) ?usize {
        if (self.contexts.tensor_owner.get(base)) |owner_idx| {
            const owner_ctx = if (self.last_dev_idx == owner_idx)
                self.last_ctx
            else blk: {
                const c = self.contexts.contexts.get(owner_idx);
                if (c != null) {
                    self.last_dev_idx = owner_idx;
                    self.last_ctx = c;
                }
                break :blk c;
            };
            if (owner_ctx) |ctx_ptr| {
                if (ctx_ptr.hasTensorBufferBase(base)) return owner_idx;
            }
        }
        var it = self.contexts.contexts.iterator();
        while (it.next()) |entry| {
            const dev_idx = entry.key_ptr.*;
            const ctx_ptr = entry.value_ptr.*;
            if (ctx_ptr.hasTensorBufferBase(base)) {
                self.contexts.tensor_owner.put(base, dev_idx) catch {};
                self.last_dev_idx = dev_idx;
                self.last_ctx = ctx_ptr;
                return dev_idx;
            }
        }
        return null;
    }

    pub fn getAssignedLayerDevice(self: *const OwnerReader, layer_idx: u32) ?usize {
        return self.contexts.layer_device.get(layer_idx);
    }

    pub fn end(self: *OwnerReader) void {
        self.last_dev_idx = null;
        self.last_ctx = null;
        std.Io.Threaded.mutexUnlock(&global_mutex);
    }
};

/// Acquires `global_mutex` once for a pure owner-lookup batch; pair with `defer reader.end()`.
/// Do not call other `buffer_context` locking APIs while holding this guard.
pub fn beginOwnerRead() ?OwnerReader {
    std.Io.Threaded.mutexLockUncancelable(&global_mutex);
    if (global_contexts) |*contexts| {
        return .{ .contexts = contexts };
    }
    std.Io.Threaded.mutexUnlock(&global_mutex);
    return null;
}

/// Refactor: helper for ggml multi-device scheduling (no vendor equivalent).
pub fn getTensorDeviceIdx(tensor: *ggml.ggml_tensor_struct) ?usize {
    const base = tensorBaseGlobal(tensor);

    std.Io.Threaded.mutexLockUncancelable(&global_mutex);
    defer std.Io.Threaded.mutexUnlock(&global_mutex);

    if (global_contexts) |*contexts| {
        // Prefer the recorded owner if it's still valid.
        if (contexts.tensor_owner.get(base)) |owner_idx| {
            if (contexts.contexts.get(owner_idx)) |owner_ctx| {
                if (owner_ctx.hasTensorBufferBase(base)) return owner_idx;
            }
        }

        var it = contexts.contexts.iterator();
        while (it.next()) |entry| {
            const dev_idx = entry.key_ptr.*;
            const ctx_ptr = entry.value_ptr.*;
            if (ctx_ptr.hasTensorBufferBase(base)) {
                // Best-effort: cache the discovered owner for future lookups.
                contexts.tensor_owner.put(base, dev_idx) catch |err| {
                    std.log.debug("vk tensor owner cache put failed (device={d}): {s}", .{ dev_idx, @errorName(err) });
                };
                return dev_idx;
            }
        }
    }
    return null;
}

/// Ensures `tensor` exists on `device_idx` with valid contents.
///
/// If the tensor currently exists on a different device, performs a synchronous
/// host-staged migration: device A -> host -> device B.
///
/// Refactor: helper for ggml multi-device scheduling (no vendor equivalent).
pub fn ensureTensorOnDevice(allocator: std.mem.Allocator, tensor: *ggml.ggml_tensor_struct, device_idx: usize) MultiDeviceError!void {
    _ = try ensureTensorOnDeviceWithTransferFlag(allocator, tensor, device_idx);
}

fn ensureTensorOnDeviceWithTransferFlag(allocator: std.mem.Allocator, tensor: *ggml.ggml_tensor_struct, device_idx: usize) MultiDeviceError!bool {
    // DEBUG: Trace tensor uploads
    if (env.trace().trace_ensure) {
        const name_slice = std.mem.sliceTo(&tensor.name, 0);
        std.debug.print("[ENSURE] name={s} size={d} device={d}\n", .{
            name_slice, tensor.nbytes(), device_idx,
        });
    }

    const target_ctx = ensureGlobalContextForDevice(allocator, device_idx) orelse return MultiDeviceError.AllocationFailed;

    const maybe_src_idx = getTensorDeviceIdx(tensor);

    if (maybe_src_idx) |src_idx| {
        if (src_idx != device_idx) {
            // Optimization: if the tensor has a host pointer, treat it as the canonical
            // source of truth and upload directly instead of doing a device->host readback.
            //
            // This notably speeds up multi-device execution for read-only weights and
            // CPU-updated inputs (tokens/pos), and avoids extra work when the
            // "authoritative" device is out of memory.
            if (tensor.data != null) {
                const dst_buf = target_ctx.getTensorBuffer(tensor) orelse
                    (target_ctx.allocateForTensorImpl(tensor) catch |err| return mapBufferContextAllocationError(err));
                markTensorBackendBuffer(tensor);

                const size: u64 = @as(u64, @intCast(tensor.nbytes()));
                if (size == 0) return false;
                const base: u64 = target_ctx.getTensorOffset(tensor) + @as(u64, @intCast(tensor.view_offs));
                const src_ptr: [*]const u8 = @ptrCast(tensor.data.?);
                const submitted = buffer.bufferWriteWithSubmitInfo(dst_buf, base, src_ptr, size) catch |err| {
                    logTensorTransferFailure("host_upload", tensor, src_idx, device_idx, err);
                    return mapBufferTransferError(err);
                };
                recordTransferBytes(device_idx, size);
                if (submitted) recordTransferSubmitOnly(device_idx);
                try recordTensorOwnerGlobal(tensor, device_idx);
                return submitted;
            }

            // Migrate/overwrite from the authoritative source device.
            const src_ctx = getContextByDeviceIdx(src_idx) orelse return MultiDeviceError.TensorNotFound;
            const src_buf = src_ctx.getTensorBuffer(tensor) orelse return MultiDeviceError.TensorNotFound;

            const dst_buf = target_ctx.getTensorBuffer(tensor) orelse
                (target_ctx.allocateForTensorImpl(tensor) catch |err| return mapBufferContextAllocationError(err));
            markTensorBackendBuffer(tensor);

            // Cancel the deferred zero fill queued for this host-less destination: the
            // migration copy below fills it, and a flush at the next device-segment switch
            // would otherwise overwrite the contents we just copied (persistent caches such
            // as the recurrent/GDN state would then decode from zeros).
            removeDeferredZero(&target_ctx.deferred_zero, tensorBaseGlobal(tensor));

            const size: u64 = @as(u64, @intCast(tensor.nbytes()));
            const src_base: u64 = src_ctx.getTensorOffset(tensor) + @as(u64, @intCast(tensor.view_offs));
            const dst_base: u64 = target_ctx.getTensorOffset(tensor) + @as(u64, @intCast(tensor.view_offs));

            // Chunked host-staged migration to cap temporary host buffer size.
            // This reduces peak RAM usage and keeps staging caches bounded.
            //
            // NOTE: Each bufferRead/bufferWrite may submit+wait on a transfer queue.
            // Using larger chunks reduces the number of submit+wait cycles.
            const mig_cfg = env.config();
            const track_time = mig_cfg.log_device_switch or mig_cfg.multi_device_stats;
            var timer = if (track_time) utils.Timer.start() else null;

            // Prefer larger chunks to reduce per-migration submission overhead.
            // Keep this capped to avoid unbounded host scratch / staging allocations.
            //
            // Tuning:
            // - `GGML_VK_MIGRATION_MAX_CHUNK_MIB` controls the preferred max chunk size.
            // - If allocation fails at that size, we fall back by halving down to 1 MiB.
            const max_chunk_mib: u64 = mig_cfg.migration_max_chunk_mib;
            const preferred_max_chunk: u64 = max_chunk_mib * 1024 * 1024;

            var transferred: u64 = 0;
            var dst_submitted_any = false;
            while (transferred < size) {
                const remain: u64 = size - transferred;
                const chunk_u64: u64 = @min(remain, preferred_max_chunk);

                const res = buffer.bufferCopyHostStagedSync(
                    src_buf,
                    src_base + transferred,
                    dst_buf,
                    dst_base + transferred,
                    chunk_u64,
                ) catch |err| {
                    logTensorTransferFailure("device_migration", tensor, src_idx, device_idx, err);
                    return mapBufferTransferError(err);
                };

                // Count bytes moved regardless of whether it required a GPU submit
                // (e.g. host-visible allocations can be satisfied by CPU memcpy).
                recordTransferBytes(src_idx, chunk_u64);
                recordTransferBytes(device_idx, chunk_u64);

                if (res.src_submitted) recordTransferSubmitOnly(src_idx);
                if (res.dst_submitted) {
                    dst_submitted_any = true;
                    recordTransferSubmitOnly(device_idx);
                }
                transferred += chunk_u64;
            }

            const elapsed_ns: u64 = if (timer) |*t| t.read() else 0;
            if (env.config().log_device_switch) {
                const t_name = tensorNameSliceGlobal(tensor);
                std.log.info(
                    "vk multi-device: migrate fallback '{s}' dev {}->{} bytes={} src_flags=0x{x} dst_flags=0x{x} time_ms={d:.2}",
                    .{ t_name, src_idx, device_idx, size, src_buf.memory_property_flags, dst_buf.memory_property_flags, @as(f64, @floatFromInt(elapsed_ns)) / 1_000_000.0 },
                );
            }
            recordMigrationStats(size, elapsed_ns);
            try recordTensorOwnerGlobal(tensor, device_idx);
            if (BufferContext.isCacheableHostUpload(tensor)) {
                target_ctx.markParamUploaded(tensor);
            }

            // Memory hygiene: when migrating transient (non-parameter) tensors between devices,
            // opportunistically drop the stale copy from the source device to avoid duplicated
            // scratch allocations across devices.
            //
            // This is important for multi-device execution when a graph allocator (or a prior
            // single-device run) pre-allocated intermediate buffers on the root device: once we
            // start executing those ops on other devices, keeping the unused root-device copies
            // can quickly exhaust VRAM.
            //
            // Safety:
            // - We only evict tensors that are not marked INPUT/OUTPUT/PARAM and are not
            //   persistent caches (KV / recurrent / GDN / PLE state).
            // - The scheduler already waits for the producing device fence before cross-device
            //   migration, so the source-side buffer is not in flight.
            //
            // Refactor: no vendor equivalent.
            const maybeEvict = struct {
                fn call(src_device_idx: usize, t: *ggml.ggml_tensor_struct) void {
                    // Never evict model parameters (weights) or externally-visible I/O.
                    const flags: i32 = t.flags;
                    if ((flags & @backingInt(ggml.ggml_tensor_flag.PARAM)) != 0) return;
                    if ((flags & @backingInt(ggml.ggml_tensor_flag.INPUT)) != 0) return;
                    if ((flags & @backingInt(ggml.ggml_tensor_flag.OUTPUT)) != 0) return;

                    // Also avoid evicting large host-backed tensors (model weights) even if they are
                    // not flagged as PARAM by the upstream graph builder.
                    if (BufferContext.isCacheableHostUpload(t)) return;

                    // Never evict persistent cache tensors (KV caches and the recurrent/GDN/PLE
                    // state): their contents may exist only on the GPU, so dropping the source
                    // copy during migration would lose the state entirely.
                    const name = tensorNameSliceGlobal(t);
                    if (isPersistentCacheName(name)) return;

                    const src_ctx_evict = getContextByDeviceIdx(src_device_idx) orelse return;
                    if (!src_ctx_evict.hasTensorBuffer(t)) return;

                    // Defer destruction to avoid GPU use-after-free if any driver still has
                    // pending references (defensive).
                    src_ctx_evict.deferFreeTensorBuffer(t);
                }
            }.call;

            maybeEvict(src_idx, tensor);
            return dst_submitted_any;
        }

        // Source says it's already on this device.
        if (target_ctx.hasTensorBuffer(tensor)) {
            markTensorBackendBuffer(tensor);
            return false;
        }
    }

    // Best-effort: allocate (or reuse) and upload from host pointer if available.
    const dst_buf = target_ctx.getTensorBuffer(tensor) orelse
        (target_ctx.allocateForTensorImpl(tensor) catch |err| return mapBufferContextAllocationError(err));
    markTensorBackendBuffer(tensor);

    if (tensor.data == null) return MultiDeviceError.TensorNotFound;
    const size: u64 = @as(u64, @intCast(tensor.nbytes()));
    if (size == 0) return false;
    const base: u64 = target_ctx.getTensorOffset(tensor) + @as(u64, @intCast(tensor.view_offs));
    const src_ptr: [*]const u8 = @ptrCast(tensor.data.?);
    const submitted = buffer.bufferWriteWithSubmitInfo(dst_buf, base, src_ptr, size) catch |err| {
        logTensorTransferFailure("host_upload", tensor, null, device_idx, err);
        return mapBufferTransferError(err);
    };
    recordTransferBytes(device_idx, size);
    if (submitted) recordTransferSubmitOnly(device_idx);
    try recordTensorOwnerGlobal(tensor, device_idx);
    if (BufferContext.isCacheableHostUpload(tensor)) {
        target_ctx.markParamUploaded(tensor);
    }
    return submitted;
}

/// Ensures `tensor` has a Vulkan buffer allocated on `device_idx`.
///
/// Unlike `ensureTensorOnDevice`, this does *not* require a host pointer (`tensor.data`)
/// when the tensor has never been allocated before. This is used for destination/output
/// tensors in multi-device scheduling, where the tensor will be written by the current
/// device segment.
pub fn canSkipDestinationMigration(tensor: *const ggml.ggml_tensor_struct) bool {
    if (tensor.view_src != null or tensor.view_offs != 0 or tensor.data != null) return false;
    const flags: i32 = tensor.flags;
    const pinned_mask = @backingInt(ggml.ggml_tensor_flag.PARAM) |
        @backingInt(ggml.ggml_tensor_flag.INPUT) |
        @backingInt(ggml.ggml_tensor_flag.OUTPUT);
    if ((flags & pinned_mask) != 0) return false;

    switch (tensor.op) {
        .SET_ROWS, .CPY, .NONE, .VIEW, .RESHAPE, .PERMUTE, .TRANSPOSE, .OPT_STEP_ADAMW => return false,
        else => {},
    }

    if (isPersistentCacheName(tensorNameSliceGlobal(tensor))) return false;

    for (tensor.src) |src_opt| {
        const src_t = src_opt orelse continue;
        if (src_t == tensor or tensorBaseGlobal(src_t) == tensor) return false;
    }

    return true;
}

pub fn ensureTensorAllocatedOnDeviceForWrite(
    allocator: std.mem.Allocator,
    tensor: *ggml.ggml_tensor_struct,
    device_idx: usize,
) MultiDeviceError!bool {
    const target_ctx = ensureGlobalContextForDevice(allocator, device_idx) orelse return MultiDeviceError.AllocationFailed;
    return ensureTensorAllocatedOnDeviceInternal(allocator, target_ctx, tensor, device_idx, true);
}

pub fn ensureTensorAllocatedOnDeviceForWriteWithCtx(
    allocator: std.mem.Allocator,
    target_ctx: *BufferContext,
    tensor: *ggml.ggml_tensor_struct,
    device_idx: usize,
) MultiDeviceError!bool {
    return ensureTensorAllocatedOnDeviceInternal(allocator, target_ctx, tensor, device_idx, true);
}

pub fn ensureTensorAllocatedOnDevice(
    allocator: std.mem.Allocator,
    tensor: *ggml.ggml_tensor_struct,
    device_idx: usize,
) MultiDeviceError!void {
    const target_ctx = ensureGlobalContextForDevice(allocator, device_idx) orelse return MultiDeviceError.AllocationFailed;
    _ = try ensureTensorAllocatedOnDeviceInternal(allocator, target_ctx, tensor, device_idx, false);
}

fn ensureTensorAllocatedOnDeviceInternal(
    allocator: std.mem.Allocator,
    target_ctx: *BufferContext,
    tensor: *ggml.ggml_tensor_struct,
    device_idx: usize,
    check_overwrite_only: bool,
) MultiDeviceError!bool {
    const base = tensorBaseGlobal(tensor);
    const OwnerState = union(enum) {
        owned_here,
        owned_here_missing,
        elsewhere: usize,
        missing,
    };

    const owner_state: OwnerState = blk: {
        std.Io.Threaded.mutexLockUncancelable(&global_mutex);
        defer std.Io.Threaded.mutexUnlock(&global_mutex);
        if (global_contexts) |*contexts| {
            if (contexts.tensor_owner.get(base)) |owner_idx| {
                if (owner_idx == device_idx) {
                    if (target_ctx.hasTensorBufferBase(base)) break :blk .owned_here;
                } else if (contexts.contexts.get(owner_idx)) |owner_ctx| {
                    if (owner_ctx.hasTensorBufferBase(base)) break :blk .{ .elsewhere = owner_idx };
                }
            }
            var it = contexts.contexts.iterator();
            while (it.next()) |entry| {
                const dev_idx = entry.key_ptr.*;
                if (entry.value_ptr.*.hasTensorBufferBase(base)) {
                    contexts.tensor_owner.put(base, dev_idx) catch {};
                    break :blk if (dev_idx == device_idx) .owned_here else .{ .elsewhere = dev_idx };
                }
            }
            if (contexts.tensor_owner.get(base)) |owner_idx| {
                if (owner_idx == device_idx) break :blk .owned_here_missing;
            }
        }
        break :blk .missing;
    };

    switch (owner_state) {
        .owned_here => {
            markTensorAndBaseBackendBuffer(tensor, base);
            return false;
        },
        .owned_here_missing => {
            // If ownership says it's here but buffer isn't found, treat as missing and reallocate.
            _ = target_ctx.allocateForTensorImpl(tensor) catch |err| return mapBufferContextAllocationError(err);
            try recordTensorOwnerGlobal(tensor, device_idx);
            markTensorAndBaseBackendBuffer(tensor, base);
            return false;
        },
        .elsewhere => |src_idx| {
            if (check_overwrite_only and canSkipDestinationMigration(tensor)) {
                // Destination will be completely overwritten by the upcoming op; reuse/allocate
                // on the target device without copying stale bytes from the previous owner.
                _ = target_ctx.getTensorBuffer(tensor) orelse
                    (target_ctx.allocateForTensorImpl(tensor) catch |err| return mapBufferContextAllocationError(err));
                removeDeferredZero(&target_ctx.deferred_zero, base);
                try recordTensorOwnerGlobal(tensor, device_idx);
                markTensorAndBaseBackendBuffer(tensor, base);
                return false;
            }

            if (env.config().log_device_switch) {
                std.log.info(
                    "vk multi-device: dst migrate required op={s} view={} offs={} cache={} flags=0x{x} bytes={} dev {}->{}",
                    .{
                        @tagName(tensor.op),
                        tensor.view_src != null,
                        tensor.view_offs,
                        isPersistentCacheName(tensorNameSliceGlobal(tensor)),
                        tensor.flags,
                        tensor.nbytes(),
                        src_idx,
                        device_idx,
                    },
                );
            }

            // Exists elsewhere: migrate to keep contents consistent (best-effort).
            return try ensureTensorOnDeviceWithTransferFlag(allocator, tensor, device_idx);
        },
        .missing => {
            // Not allocated anywhere: just allocate on the target device.
            _ = target_ctx.getTensorBuffer(tensor) orelse
                (target_ctx.allocateForTensorImpl(tensor) catch |err| return mapBufferContextAllocationError(err));
            try recordTensorOwnerGlobal(tensor, device_idx);
            markTensorAndBaseBackendBuffer(tensor, base);
            return false;
        },
    }
}

fn tensorNameSliceGlobal(tensor: *const ggml.ggml_tensor_struct) []const u8 {
    const n = std.mem.indexOfScalar(u8, tensor.name[0..], 0) orelse tensor.name.len;
    return tensor.name[0..n];
}

fn getAssignedLayerDevice(layer_idx: u32) ?usize {
    std.Io.Threaded.mutexLockUncancelable(&global_mutex);
    defer std.Io.Threaded.mutexUnlock(&global_mutex);
    if (global_contexts) |*contexts| {
        return contexts.layer_device.get(layer_idx);
    }
    return null;
}

fn getOrAssignAutoLayerDeviceGlobal(allocator: std.mem.Allocator, layer_idx: u32) ?usize {
    if (getAssignedLayerDevice(layer_idx)) |idx| {
        std.Io.Threaded.mutexLockUncancelable(&global_mutex);
        const skipped = if (global_contexts) |*contexts| isLayerDeviceSkippedLocked(contexts, idx) else false;
        std.Io.Threaded.mutexUnlock(&global_mutex);
        if (!skipped) return idx;
    }

    if (!instance.isInitialized()) return null;
    const n_devices = instance.getDeviceCount();
    if (n_devices > 1 and env.config().layer_split == null) {
        if (getOrComputeAutoSplitPlan(allocator, n_devices)) |ranges| {
            if (deviceForLayerFromRanges(ranges, layer_idx)) |auto_idx| {
                std.Io.Threaded.mutexLockUncancelable(&global_mutex);
                defer std.Io.Threaded.mutexUnlock(&global_mutex);
                if (global_contexts) |*contexts| {
                    if (contexts.layer_device.get(layer_idx)) |idx| {
                        if (!isLayerDeviceSkippedLocked(contexts, idx)) return idx;
                    }
                    contexts.layer_device.put(layer_idx, auto_idx) catch |err| {
                        std.log.debug("vk layer_device.put failed (layer={d}, auto_device={d}): {s}", .{ layer_idx, auto_idx, @errorName(err) });
                        return null;
                    };
                    return auto_idx;
                }
                return auto_idx;
            }
        }
    }

    const preferred = pickPreferredDeviceIdxAvoiding(allocator) orelse return null;

    std.Io.Threaded.mutexLockUncancelable(&global_mutex);
    defer std.Io.Threaded.mutexUnlock(&global_mutex);
    if (global_contexts) |*contexts| {
        if (contexts.layer_device.get(layer_idx)) |idx| {
            if (!isLayerDeviceSkippedLocked(contexts, idx)) return idx;
        }
        contexts.layer_device.put(layer_idx, preferred) catch |err| {
            std.log.debug("vk layer_device.put failed (layer={d}, preferred_device={d}): {s}", .{ layer_idx, preferred, @errorName(err) });
            return null;
        };
        return preferred;
    }
    return null;
}

/// Predict the device index that should execute/own `tensor`.
///
/// This is used by multi-device scheduling when the tensor hasn't been allocated
/// yet (so `getTensorDeviceIdx` returns null).
///
/// Decision order:
/// - If already allocated, return owning device.
/// - If tensor name implies a repeating layer index, use explicit split (counts/weights)
///   when configured; otherwise use cached/bench/visible auto layer assignment.
pub fn predictDeviceForTensor(allocator: std.mem.Allocator, tensor: *const ggml.ggml_tensor_struct) ?usize {
    if (getTensorDeviceIdx(@constCast(tensor))) |idx| return idx;

    if (!instance.isInitialized()) return null;
    const n_devices = instance.getDeviceCount();
    if (n_devices == 0) return null;

    const name = tensorNameSliceGlobal(tensor);
    const layer_idx = layer_split.parseLayerIndexFromTensorName(name) orelse return null;

    // If a layer was already assigned/overridden (e.g. due to allocation fallback),
    // honor it for scheduling even when an explicit split spec is present.
    if (getAssignedLayerDevice(layer_idx)) |idx| return idx;

    if (env.config().layer_split) |spec| {
        // Weights split (requires model layer count).
        if (getOrComputeWeightsSplitPlan(allocator, spec, n_devices)) |ranges| {
            if (deviceForLayerFromRanges(ranges, layer_idx)) |idx| return idx;
        }

        // Counts split.
        var parsed = layer_split.parseFixedSplitSpec(allocator, spec, n_devices) catch |err| {
            std.log.warn("vk layer split: failed to parse spec='{s}': {s}", .{ spec, @errorName(err) });
            return null;
        };
        defer parsed.deinit(allocator);
        switch (parsed) {
            .counts => |counts| return layer_split.deviceForLayerFromCounts(counts, layer_idx),
            .weights => {},
        }
    }

    return getOrAssignAutoLayerDeviceGlobal(allocator, layer_idx);
}

// Refactor: extracted layer-based scheduling hints from `predictDeviceForTensor`
// Reason: multi-device graph scheduling needs the *planned* layer device even when a tensor is currently allocated on another device
// Diff: `predictDeviceForLayer`/`predictDeviceForTensorByName` ignore current buffer ownership and consult split/auto assignment

// Ported conceptually from vendor/llama.cpp/src/llama-model.cpp: `llama_model::load_tensors` (layer->device assignment)
/// Predict the device index that should execute/own a repeating-layer index.
///
/// Unlike `predictDeviceForTensor`, this does *not* consult the current owning device of any tensor.
/// It is intended for scheduling decisions, where the graph may temporarily contain tensors that
/// still reside on the previous device and will be migrated to the layer's assigned device.
pub fn predictDeviceForLayer(allocator: std.mem.Allocator, layer_idx: u32) ?usize {
    if (getAssignedLayerDevice(layer_idx)) |idx| return idx;

    if (!instance.isInitialized()) return null;
    const n_devices = instance.getDeviceCount();
    if (n_devices == 0) return null;

    if (env.config().layer_split) |spec| {
        // Weights split (requires model layer count).
        if (getOrComputeWeightsSplitPlan(allocator, spec, n_devices)) |ranges| {
            if (deviceForLayerFromRanges(ranges, layer_idx)) |idx| return idx;
        }

        // Counts split.
        var parsed = layer_split.parseFixedSplitSpec(allocator, spec, n_devices) catch |err| {
            std.log.warn("vk layer split: failed to parse spec='{s}': {s}", .{ spec, @errorName(err) });
            return null;
        };
        defer parsed.deinit(allocator);
        switch (parsed) {
            .counts => |counts| return layer_split.deviceForLayerFromCounts(counts, layer_idx),
            .weights => {},
        }
    }

    return getOrAssignAutoLayerDeviceGlobal(allocator, layer_idx);
}

// Ported conceptually from vendor/llama.cpp/src/llama-model.cpp: `llama_model::load_tensors` (tensor-name layer mapping and device assignment)
/// Predict device index using only tensor name -> repeating-layer mapping.
///
/// This is a scheduling helper: it ignores the tensor's current owning device and uses
/// the configured layer split / auto-split assignment.
pub fn predictDeviceForTensorByName(allocator: std.mem.Allocator, tensor: *const ggml.ggml_tensor_struct) ?usize {
    if (!instance.isInitialized()) return null;
    if (instance.getDeviceCount() == 0) return null;

    const name = tensorNameSliceGlobal(tensor);
    const layer_idx = layer_split.parseLayerIndexFromTensorName(name) orelse return null;
    return predictDeviceForLayer(allocator, layer_idx);
}

/// Per-graph cached wrapper around `predictDeviceForTensorByName` to avoid locking
/// `global_mutex` and re-parsing split specs on every operand of every node.
pub fn predictDeviceForTensorByNameCached(
    allocator: std.mem.Allocator,
    cache: *std.AutoHashMap(u32, ?usize),
    tensor: *const ggml.ggml_tensor_struct,
) ?usize {
    const name = tensorNameSliceGlobal(tensor);
    const layer_idx = layer_split.parseLayerIndexFromTensorName(name) orelse return null;
    if (cache.get(layer_idx)) |cached| return cached;
    const predicted = predictDeviceForLayer(allocator, layer_idx);
    cache.put(layer_idx, predicted) catch {};
    return predicted;
}

fn getContextByDeviceIdx(device_idx: usize) ?*BufferContext {
    std.Io.Threaded.mutexLockUncancelable(&global_mutex);
    defer std.Io.Threaded.mutexUnlock(&global_mutex);

    if (global_contexts) |contexts| {
        return contexts.contexts.get(device_idx);
    }
    return null;
}

fn ensureGlobalContextForDevice(allocator: std.mem.Allocator, device_idx: usize) ?*BufferContext {
    if (getContextByDeviceIdx(device_idx)) |ctx| return ctx;
    const dev = device_init.getDevice(allocator, device_idx) catch |err| {
        noteDeviceDisabled(device_idx, err);
        return null;
    };
    initGlobalContext(allocator, dev) catch |err| {
        noteDeviceDisabled(device_idx, err);
        return null;
    };
    return getContextByDeviceIdx(device_idx);
}

/// Select which device's global BufferContext is returned by `getGlobalContext()`.
///
/// This is required for multi-device execution in a single process, since most
/// of the compute path currently queries `getGlobalContext()` without passing a
/// device handle.
pub fn setActiveDevice(device_idx: usize) bool {
    std.Io.Threaded.mutexLockUncancelable(&global_mutex);
    defer std.Io.Threaded.mutexUnlock(&global_mutex);

    if (global_contexts) |*contexts| {
        if (!contexts.contexts.contains(device_idx)) return false;
        contexts.active_device_idx = device_idx;
        return true;
    }
    return false;
}

/// Deinitialize global buffer context
pub fn deinitGlobalContext(allocator: std.mem.Allocator) void {
    if (!drainAllPendingDeviceWork()) {
        std.log.err("vk cleanup: retaining global buffer contexts because device work remains pending", .{});
        return;
    }

    std.Io.Threaded.mutexLockUncancelable(&global_mutex);
    defer std.Io.Threaded.mutexUnlock(&global_mutex);

    if (global_contexts) |*contexts| {
        if (env.config().trace_ops) {
            var total_buffers: usize = 0;
            var total_bytes: u64 = 0;
            var it = contexts.contexts.iterator();
            while (it.next()) |entry| {
                const dev_idx = entry.key_ptr.*;
                const ctx_ptr = entry.value_ptr.*;
                const stats = ctx_ptr.getStats();
                total_buffers += stats.buffer_count;
                total_bytes += stats.total_allocated;
                std.debug.print("[vk] global ctx dev {}: {} buffers ({} bytes)\n", .{ dev_idx, stats.buffer_count, stats.total_allocated });
                if (stats.buffer_count != 0) {
                    var buffer_it = ctx_ptr.buffers.iterator();
                    var shown: usize = 0;
                    while (buffer_it.next()) |buffer_entry| : (shown += 1) {
                        if (shown == 16) break;
                        const tensor = buffer_entry.key_ptr.*;
                        std.debug.print("[vk] outstanding buffer dev {}: bytes={} tensor={x}\n", .{
                            dev_idx,
                            buffer_entry.value_ptr.*.size,
                            @intFromPtr(tensor),
                        });
                    }
                    if (stats.buffer_count > shown) {
                        std.debug.print("[vk] outstanding buffer dev {}: {} additional buffers omitted\n", .{ dev_idx, stats.buffer_count - shown });
                    }
                }
            }
            std.debug.print("[vk] global ctx total: {} buffers ({} bytes)\n", .{ total_buffers, total_bytes });
        }

        // Prefer the allocator that created the map/contexts.
        _ = allocator;
        contexts.deinit();
        global_contexts = null;
    }

    deinitGlobalHostScratch();
    deinitGlobalBatchTransferScratch();
}

// ============================================================================
// Tests
// ============================================================================

fn requireTestDevice(allocator: std.mem.Allocator, idx: usize) !*device_mod.VkDevice {
    return device_init.getDevice(allocator, idx) catch return error.SkipZigTest;
}

fn requireTestGlobalContext(allocator: std.mem.Allocator, idx: usize) !*BufferContext {
    const dev = try requireTestDevice(allocator, idx);
    try initGlobalContext(allocator, dev);
    if (!setActiveDevice(idx)) return error.SkipZigTest;
    return getContextByDeviceIdx(idx) orelse return error.SkipZigTest;
}

test "buffer_context: owner-backed view tensors restore backend buffer markers" {
    var base: ggml.ggml_tensor_struct = std.mem.zeroes(ggml.ggml_tensor_struct);
    var view: ggml.ggml_tensor_struct = std.mem.zeroes(ggml.ggml_tensor_struct);
    view.view_src = &base;

    markTensorBackendBuffer(&view);

    try std.testing.expect(view.buffer != null);
    try std.testing.expect(base.buffer != null);
}

test "buffer_context: deferred destroy fallback retains buffers without allocation" {
    var first = buffer.VkBuffer{};
    var second = buffer.VkBuffer{};
    var head: ?*buffer.VkBuffer = null;

    retainDeferredDestroyFallback(&head, &first);
    retainDeferredDestroyFallback(&head, &second);

    try std.testing.expectEqual(@as(?*buffer.VkBuffer, &second), head);
    try std.testing.expectEqual(@as(?*buffer.VkBuffer, &first), second.deferred_destroy_next);
    try std.testing.expectEqual(@as(?*buffer.VkBuffer, null), first.deferred_destroy_next);
}

test "buffer_context: freeing a tensor removes pending zero fills" {
    var first: ggml.ggml_tensor_struct = std.mem.zeroes(ggml.ggml_tensor_struct);
    var second: ggml.ggml_tensor_struct = std.mem.zeroes(ggml.ggml_tensor_struct);
    var queued: std.ArrayList(*ggml.ggml_tensor_struct) = .empty;
    defer queued.deinit(std.testing.allocator);

    try queued.append(std.testing.allocator, &first);
    try queued.append(std.testing.allocator, &second);
    try queued.append(std.testing.allocator, &first);
    removeDeferredZero(&queued, &first);

    try std.testing.expectEqual(@as(usize, 1), queued.items.len);
    try std.testing.expectEqual(&second, queued.items[0]);
}

test "buffer_context: layer tensor tracking reports allocation failures" {
    var tensor: ggml.ggml_tensor_struct = std.mem.zeroes(ggml.ggml_tensor_struct);

    var map_allocator = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = 0 });
    var map_failure = std.AutoHashMap(u32, std.ArrayList(*ggml.ggml_tensor_struct)).init(map_allocator.allocator());
    defer map_failure.deinit();
    try std.testing.expectError(
        BufferContextError.OutOfMemory,
        appendLayerTensor(&map_failure, map_allocator.allocator(), 7, &tensor),
    );
    try std.testing.expectEqual(@as(usize, 0), map_failure.count());

    var list_allocator = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = 1 });
    var list_failure = std.AutoHashMap(u32, std.ArrayList(*ggml.ggml_tensor_struct)).init(list_allocator.allocator());
    defer list_failure.deinit();
    try std.testing.expectError(
        BufferContextError.OutOfMemory,
        appendLayerTensor(&list_failure, list_allocator.allocator(), 7, &tensor),
    );
    try std.testing.expectEqual(@as(usize, 0), list_failure.count());
}

test "buffer_context: batch transfer scratch retains capacities across reuse" {
    var scratch = BatchTransferScratch.init(std.testing.allocator);
    defer scratch.deinit();

    var fake_tensor = std.mem.zeroes(ggml.ggml_tensor_struct);
    var fake_buf: buffer.VkBuffer = undefined;

    try scratch.beginUpload(3);
    try scratch.upload_groups[0].append(std.testing.allocator, &fake_tensor);
    try scratch.beginUploadRegions(2);
    scratch.write_regions.appendAssumeCapacity(.{
        .dst = &fake_buf,
        .dst_offset = 0,
        .src = @ptrFromInt(1),
        .size = 16,
    });
    scratch.write_tensors.appendAssumeCapacity(&fake_tensor);
    scratch.uploaded_params.appendAssumeCapacity(&fake_tensor);

    const upload_group_capacity = scratch.upload_groups[0].capacity;
    const write_region_capacity = scratch.write_regions.capacity;
    const write_tensor_capacity = scratch.write_tensors.capacity;
    const uploaded_params_capacity = scratch.uploaded_params.capacity;

    try scratch.beginUpload(1);
    try std.testing.expectEqual(@as(usize, 0), scratch.upload_groups[0].items.len);
    try std.testing.expect(scratch.upload_groups[0].capacity >= upload_group_capacity);

    try scratch.beginUploadRegions(1);
    try std.testing.expectEqual(@as(usize, 0), scratch.write_regions.items.len);
    try std.testing.expectEqual(@as(usize, 0), scratch.write_tensors.items.len);
    try std.testing.expectEqual(@as(usize, 0), scratch.uploaded_params.items.len);
    try std.testing.expect(scratch.write_regions.capacity >= write_region_capacity);
    try std.testing.expect(scratch.write_tensors.capacity >= write_tensor_capacity);
    try std.testing.expect(scratch.uploaded_params.capacity >= uploaded_params_capacity);

    try scratch.beginEnsure(2);
    try scratch.write_tensors.append(std.testing.allocator, &fake_tensor);
    try scratch.migration_groups[1].append(std.testing.allocator, .{
        .src = &fake_buf,
        .src_offset = 8,
        .dst = &fake_buf,
        .dst_offset = 24,
        .size = 32,
    });
    try scratch.migrated.append(std.testing.allocator, &fake_tensor);

    const migration_group_capacity = scratch.migration_groups[1].capacity;
    const migrated_capacity = scratch.migrated.capacity;

    try scratch.beginEnsure(1);
    try std.testing.expectEqual(@as(usize, 0), scratch.migration_groups[1].items.len);
    try std.testing.expectEqual(@as(usize, 0), scratch.write_tensors.items.len);
    try std.testing.expectEqual(@as(usize, 0), scratch.migrated.items.len);
    try std.testing.expect(scratch.migration_groups[1].capacity >= migration_group_capacity);
    try std.testing.expect(scratch.migrated.capacity >= migrated_capacity);
}

test "buffer_context: basic allocation" {
    const allocator = std.testing.allocator;
    const instance_mod = @import("../device/instance.zig");

    try instance_mod.instanceInit(allocator);
    defer instance_mod.instanceDeinit();

    const dev = try requireTestDevice(allocator, 0);

    var ctx = BufferContext.init(allocator, dev);
    defer ctx.deinit();

    // Create a simple test tensor
    var test_tensor = ggml.ggml_tensor_struct{
        .type_ = .F32,
        .buffer = null,
        .dims = .{ 16, 16, 1, 1 },
        .strides = .{ 4, 64, 1024, 1024 },
        .op = .NONE,
        .op_params = undefined,
        .flags = 0,
        .src = undefined,
        .view_src = null,
        .view_offs = 0,
        .data = null,
        .name = undefined,
        .extra = null,
        .padding = undefined,
    };

    // Allocate buffer for tensor
    const buf = try ctx.allocateForTensor(&test_tensor);
    try std.testing.expect(buf.size > 0);

    // Verify it's registered
    try std.testing.expect(ctx.hasTensorBuffer(&test_tensor));

    // Get stats
    const stats = ctx.getStats();
    try std.testing.expect(stats.buffer_count == 1);
    try std.testing.expect(stats.total_allocated > 0);
}

test "buffer_context: tensor size calculation" {
    const allocator = std.testing.allocator;
    const instance_mod = @import("../device/instance.zig");

    try instance_mod.instanceInit(allocator);
    defer instance_mod.instanceDeinit();

    const dev = try requireTestDevice(allocator, 0);

    var ctx = BufferContext.init(allocator, dev);
    defer ctx.deinit();

    // Test F32 tensor: 16x16 = 256 elements * 4 bytes = 1024 bytes (aligned to 1024)
    var f32_tensor = ggml.ggml_tensor_struct{
        .type_ = .F32,
        .buffer = null,
        .dims = .{ 16, 16, 1, 1 },
        .strides = .{ 4, 64, 1024, 1024 },
        .op = .NONE,
        .op_params = undefined,
        .flags = 0,
        .src = undefined,
        .view_src = null,
        .view_offs = 0,
        .data = null,
        .name = undefined,
        .extra = null,
        .padding = undefined,
    };

    const size = ctx.calculateTensorSize(&f32_tensor);
    try std.testing.expect(size >= 1024);
    try std.testing.expect(size % 16 == 0); // Should be 16-byte aligned
}

test "buffer_context: calculateTensorSize matches ggml_type block and element sizes" {
    var ctx: BufferContext = undefined;
    const cases = [_]struct {
        t: ggml.ggml_type,
        dims: [4]i64,
        expected: u64,
    }{
        .{ .t = .Q4_1, .dims = .{ 64, 4, 1, 1 }, .expected = 160 },
        .{ .t = .Q5_1, .dims = .{ 32, 8, 1, 1 }, .expected = 192 },
        .{ .t = .Q8_1, .dims = .{ 32, 8, 1, 1 }, .expected = 288 },
        .{ .t = .Q4_K, .dims = .{ 256, 2, 1, 1 }, .expected = 288 },
        .{ .t = .IQ4_NL, .dims = .{ 32, 2, 1, 1 }, .expected = 48 },
        .{ .t = .IQ4_XS, .dims = .{ 256, 1, 1, 1 }, .expected = 144 },
        .{ .t = .MXFP4, .dims = .{ 32, 2, 1, 1 }, .expected = 48 },
        .{ .t = .BF16, .dims = .{ 16, 1, 1, 1 }, .expected = 32 },
        .{ .t = .I64, .dims = .{ 4, 1, 1, 1 }, .expected = 32 },
        .{ .t = .F64, .dims = .{ 4, 1, 1, 1 }, .expected = 32 },
        .{ .t = .Q4_0, .dims = .{ 16, 2, 1, 1 }, .expected = 48 },
        .{ .t = .F32, .dims = .{ 0, 4, 1, 1 }, .expected = 0 },
    };

    inline for (cases) |c| {
        var tensor = std.mem.zeroes(ggml.ggml_tensor_struct);
        tensor.type_ = c.t;
        tensor.dims = c.dims;
        try std.testing.expectEqual(c.expected, ctx.calculateTensorSize(&tensor));
    }
}

test "buffer_context: ensureTensorAllocatedOnDevice allocates without host data" {
    const allocator = std.testing.allocator;
    const instance_mod = @import("../device/instance.zig");

    try instance_mod.instanceInit(allocator);
    defer instance_mod.instanceDeinit();

    const dev0 = try requireTestDevice(allocator, 0);

    try initGlobalContext(allocator, dev0);
    defer deinitGlobalContext(allocator);

    if (!setActiveDevice(0)) return error.SkipZigTest;

    var t = ggml.ggml_tensor_struct{
        .type_ = .F32,
        .buffer = null,
        .dims = .{ 16, 16, 1, 1 },
        .strides = .{ 4, 64, 1024, 1024 },
        .op = .NONE,
        .op_params = undefined,
        .flags = 0,
        .src = undefined,
        .view_src = null,
        .view_offs = 0,
        .data = null, // output tensors often have no host pointer
        .name = undefined,
        .extra = null,
        .padding = undefined,
    };

    const nm = "tmp.output";
    @memcpy(t.name[0..nm.len], nm);
    t.name[nm.len] = 0;

    try ensureTensorAllocatedOnDevice(allocator, &t, 0);

    const ctx0 = getContextByDeviceIdx(0) orelse return error.TestUnexpectedResult;
    try std.testing.expect(ctx0.hasTensorBuffer(&t));
    try std.testing.expectEqual(@as(usize, 0), getTensorDeviceIdx(&t).?);

    ctx0.freeTensorBuffer(&t);
}

test "buffer_context: canSkipDestinationMigration rejects views, caches, pinned, and aliased outputs" {
    var t = std.mem.zeroes(ggml.ggml_tensor_struct);
    t.op = .MUL;
    try std.testing.expect(canSkipDestinationMigration(&t));

    t.op = .SET_ROWS;
    try std.testing.expect(!canSkipDestinationMigration(&t));
    t.op = .CPY;
    try std.testing.expect(!canSkipDestinationMigration(&t));
    t.op = .MUL;

    var backing = std.mem.zeroes(ggml.ggml_tensor_struct);
    t.view_src = &backing;
    try std.testing.expect(!canSkipDestinationMigration(&t));
    t.view_src = null;

    t.view_offs = 64;
    try std.testing.expect(!canSkipDestinationMigration(&t));
    t.view_offs = 0;

    t.flags = @backingInt(ggml.ggml_tensor_flag.OUTPUT);
    try std.testing.expect(!canSkipDestinationMigration(&t));
    t.flags = 0;

    t.src[0] = &t;
    try std.testing.expect(!canSkipDestinationMigration(&t));
    t.src[0] = null;

    const cache_name = "blk.0.k_cache";
    @memcpy(t.name[0..cache_name.len], cache_name);
    try std.testing.expect(!canSkipDestinationMigration(&t));
}

test "buffer_context: view tensors alias source buffer" {
    const allocator = std.testing.allocator;
    const instance_mod = @import("../device/instance.zig");

    try instance_mod.instanceInit(allocator);
    defer instance_mod.instanceDeinit();

    const dev = try requireTestDevice(allocator, 0);

    var ctx = BufferContext.init(allocator, dev);
    defer ctx.deinit();

    var base_tensor = ggml.ggml_tensor_struct{
        .type_ = .F32,
        .buffer = null,
        .dims = .{ 16, 16, 1, 1 },
        .strides = .{ 4, 64, 1024, 1024 },
        .op = .NONE,
        .op_params = undefined,
        .flags = 0,
        .src = undefined,
        .view_src = null,
        .view_offs = 0,
        .data = null,
        .name = undefined,
        .extra = null,
        .padding = undefined,
    };

    const base_buf = try ctx.allocateForTensor(&base_tensor);
    try std.testing.expect(ctx.hasTensorBuffer(&base_tensor));

    var view_tensor = ggml.ggml_tensor_struct{
        .type_ = .F32,
        .buffer = null,
        .dims = .{ 8, 16, 1, 1 },
        .strides = .{ 4, 64, 1024, 1024 },
        .op = .NONE,
        .op_params = undefined,
        .flags = 0,
        .src = undefined,
        .view_src = &base_tensor,
        .view_offs = 16,
        .data = null,
        .name = undefined,
        .extra = null,
        .padding = undefined,
    };

    const view_buf = try ctx.getOrAllocate(&view_tensor);
    try std.testing.expect(view_buf == base_buf);
    try std.testing.expect(ctx.hasTensorBuffer(&view_tensor));
    try std.testing.expect(ctx.getTensorBuffer(&view_tensor).? == base_buf);
    try std.testing.expect(ctx.getTensorOffset(&view_tensor) == ctx.getTensorOffset(&base_tensor));
}

test "buffer_context: chained view offsets accumulate" {
    const allocator = std.testing.allocator;
    const instance_mod = @import("../device/instance.zig");

    try instance_mod.instanceInit(allocator);
    defer instance_mod.instanceDeinit();

    const ctx = try requireTestGlobalContext(allocator, 0);
    defer deinitGlobalContext(allocator);

    var base_tensor = ggml.ggml_tensor_struct{
        .type_ = ggml.ggml_type.F32,
        .dims = .{ 128, 1, 1, 1 },
        .strides = .{ 4, 4 * 128, 4 * 128, 4 * 128 },
        .op = .NONE,
        .op_params = std.mem.zeroes([ggml.GGML_MAX_OP_PARAMS / @sizeOf(i32)]i32),
        .flags = 0,
        .src = .{ null, null, null, null, null, null, null, null, null, null },
        .data = @as(*anyopaque, @ptrFromInt(0x2000)),
        .view_src = null,
        .view_offs = 0,
        .name = std.mem.zeroes([ggml.GGML_MAX_NAME]u8),
        .extra = null,
        .padding = undefined,
        .buffer = null,
    };

    _ = try ctx.allocateForTensor(&base_tensor);
    const base_off = ctx.getTensorOffset(&base_tensor);

    var view1 = base_tensor;
    view1.view_src = &base_tensor;
    view1.view_offs = 64;

    var view2 = base_tensor;
    view2.view_src = &view1;
    view2.view_offs = 16;

    // With chained views, the correct absolute offset is base_off + view1.view_offs + view2.view_offs.
    const abs2 = ctx.getTensorOffset(&view2) + @as(u64, @intCast(view2.view_offs));
    try std.testing.expectEqual(base_off + 64 + 16, abs2);
}

// Regression test for layer placement allocation behavior.
// Ensures that when the active device matches the preferred device order (visible order),
// the allocation stays on the active device and does not emit a non-active allocation warning.
test "buffer_context: layer allocation stays on active preferred device" {
    const allocator = std.testing.allocator;
    const instance_mod = @import("../device/instance.zig");

    // This regression test requires at least 2 physical devices. On single-device
    // systems, setting GGML_VK_VISIBLE_DEVICES to include "1" would fail instance
    // init before we can skip.
    //
    // First, init once without forcing GGML_VK_VISIBLE_DEVICES to detect device
    // count safely, then re-init with the forced visible order.
    try instance_mod.instanceInit(allocator);
    const device_count = instance_mod.getDeviceCount();
    instance_mod.instanceDeinit();

    if (device_count < 2) return error.SkipZigTest;

    // Force visible device order to prefer device 1 over device 0.
    _ = setenv("GGML_VK_VISIBLE_DEVICES", "1,0", 1);
    defer _ = unsetenv("GGML_VK_VISIBLE_DEVICES");

    try instance_mod.instanceInit(allocator);
    defer instance_mod.instanceDeinit();

    const dev0 = try requireTestDevice(allocator, 0);
    const dev1 = try requireTestDevice(allocator, 1);

    // Initialize global contexts for both devices
    try initGlobalContext(allocator, dev0);
    try initGlobalContext(allocator, dev1);
    defer deinitGlobalContext(allocator);

    // Set active device to 0
    if (!setActiveDevice(0)) return error.SkipZigTest;

    // Create a layer tensor name that parses to layer 0
    var t = ggml.ggml_tensor_struct{
        .type_ = .F32,
        .buffer = null,
        .dims = .{ 4, 4, 1, 1 },
        .strides = .{ 4, 16, 64, 64 },
        .op = .NONE,
        .op_params = undefined,
        .flags = 0,
        .src = undefined,
        .view_src = null,
        .view_offs = 0,
        .data = null,
        .name = undefined,
        .extra = null,
        .padding = undefined,
    };

    // Write C-string name "blk.0.weight" into tensor.name
    const nm = "blk.0.weight";
    @memcpy(t.name[0..nm.len], nm);
    t.name[nm.len] = 0; // null-terminate

    // Allocate via active device's BufferContext
    const ctx = getContextByDeviceIdx(0) orelse return error.SkipZigTest;

    const buf = try ctx.allocateForTensor(&t);

    // Expect buffer to be on the active device (conservative behavior)
    try std.testing.expect(buf.device.?.idx == 0);

    // No non-active allocation warning should have been emitted
    if (global_contexts) |*gc| {
        try std.testing.expect(!gc.non_active_alloc_warned);
    }

    // Cleanup
    ctx.freeTensorBuffer(&t);
}

test "buffer_context: next layer device wraps while honoring skipped devices" {
    const order = [_]usize{ 0, 1, 2 };
    const skip_device_one = [_]bool{ false, true, false };
    const skip_all = [_]bool{ true, true, true };

    try std.testing.expectEqual(@as(?usize, 2), nextAllowedDeviceIdxAfter(&order, 0, &skip_device_one));
    try std.testing.expectEqual(@as(?usize, 0), nextAllowedDeviceIdxAfter(&order, 2, &skip_device_one));
    try std.testing.expectEqual(@as(?usize, null), nextAllowedDeviceIdxAfter(&order, 2, &skip_all));

    const two_devices = [_]usize{ 0, 1 };
    const device_one_avoided = [_]bool{ false, true };
    try std.testing.expectEqual(@as(?usize, null), nextAllowedDeviceIdxAfter(&two_devices, 0, &device_one_avoided));
}

test "buffer_context: device loss stays distinct from allocation failure" {
    try std.testing.expectEqual(MultiDeviceError.DeviceLost, mapBufferContextAllocationError(BufferContextError.DeviceLost));
    try std.testing.expectEqual(MultiDeviceError.OutOfMemory, mapBufferContextAllocationError(BufferContextError.OutOfMemory));
    try std.testing.expectEqual(MultiDeviceError.TransferFailed, mapBufferContextAllocationError(BufferContextError.TransferFailed));
    try std.testing.expectEqual(MultiDeviceError.AllocationFailed, mapBufferContextAllocationError(BufferContextError.AllocationFailed));
    try std.testing.expectEqual(BufferContextError.DeviceLost, mapBufferUploadError(error.DeviceLost));
    try std.testing.expectEqual(BufferContextError.OutOfMemory, mapBufferUploadError(error.OutOfMemory));
    try std.testing.expectEqual(BufferContextError.AllocationFailed, mapBufferUploadError(error.AllocationFailed));
    try std.testing.expectEqual(BufferContextError.TransferFailed, mapBufferUploadError(error.VulkanError));
    try std.testing.expectEqual(MultiDeviceError.DeviceLost, mapBufferTransferError(error.DeviceLost));
    try std.testing.expectEqual(MultiDeviceError.OutOfMemory, mapBufferTransferError(error.OutOfHostMemory));
    try std.testing.expectEqual(MultiDeviceError.AllocationFailed, mapBufferTransferError(error.OutOfDeviceMemory));
    try std.testing.expectEqual(MultiDeviceError.TransferFailed, mapBufferTransferError(error.VulkanError));
}

test "buffer_context: layer migration does not suppress transfer failures" {
    try std.testing.expect(isBestEffortLayerMigrationError(error.AllocationFailed));
    try std.testing.expect(isBestEffortLayerMigrationError(error.TensorNotFound));
    try std.testing.expect(isBestEffortLayerMigrationError(error.InvalidTensor));
    try std.testing.expect(!isBestEffortLayerMigrationError(error.DeviceLost));
    try std.testing.expect(!isBestEffortLayerMigrationError(error.TransferFailed));
}

test "buffer_context: automatic scratch order prefers available VRAM and skips avoided devices" {
    var order = [_]usize{ 0, 1, 2 };
    const free_bytes = [_]u64{ 1024, 20 * 1024, 5 * 1024 };
    const skip_device_one = [_]bool{ false, true, false };

    sortDeviceOrderByFreeBytes(&order, &free_bytes, &skip_device_one);

    try std.testing.expectEqual(@as(usize, 2), order[0]);
    try std.testing.expectEqual(@as(usize, 0), order[1]);
    try std.testing.expectEqual(@as(usize, 1), order[2]);
}

test "buffer_context: initial fit split apportions available VRAM in priority order" {
    const allocator = std.testing.allocator;
    const order = [_]usize{ 1, 0 };
    const free_bytes = [_]u64{ 18 * 1024 * 1024 * 1024, 11 * 1024 * 1024 * 1024 };
    const reserve_bytes: u64 = 1024 * 1024 * 1024;
    const weights = [_]f64{
        @floatFromInt(availableLayerSplitBytes(free_bytes[0], reserve_bytes)),
        @floatFromInt(availableLayerSplitBytes(free_bytes[1], reserve_bytes)),
    };

    var plan = try layer_split.planFromWeightsWithOrder(allocator, 40, &order, &weights);
    defer plan.deinit(allocator);

    try std.testing.expectEqual(@as(usize, 2), plan.ranges.len);
    try std.testing.expectEqual(@as(usize, 1), plan.ranges[0].device_idx);
    try std.testing.expectEqual(@as(u32, 0), plan.ranges[0].layer_start);
    try std.testing.expectEqual(@as(u32, 15), plan.ranges[0].layer_end);
    try std.testing.expectEqual(@as(usize, 0), plan.ranges[1].device_idx);
    try std.testing.expectEqual(@as(u32, 15), plan.ranges[1].layer_start);
    try std.testing.expectEqual(@as(u32, 40), plan.ranges[1].layer_end);
}

test "buffer_context: split log counts assigned devices from ranges" {
    const one_device = [_]layer_split.LayerSplitRange{
        .{ .device_idx = 1, .layer_start = 0, .layer_end = 40 },
    };
    const two_devices = [_]layer_split.LayerSplitRange{
        .{ .device_idx = 1, .layer_start = 0, .layer_end = 15 },
        .{ .device_idx = 0, .layer_start = 15, .layer_end = 40 },
    };

    try std.testing.expectEqual(@as(usize, 1), assignedDeviceCount(&one_device));
    try std.testing.expectEqual(@as(usize, 2), assignedDeviceCount(&two_devices));
}

test "buffer_context: explicit layer split falls back on allocation failure" {
    const allocator = std.testing.allocator;
    const instance_mod = @import("../device/instance.zig");

    // Determine whether we can run (requires 2+ devices).
    try instance_mod.instanceInit(allocator);
    const device_count = instance_mod.getDeviceCount();
    instance_mod.instanceDeinit();
    if (device_count < 2) return error.SkipZigTest;

    // Force all layers onto device 1, then force buffer allocation to fail on device 1.
    _ = setenv("GGML_VK_LAYER_SPLIT", "0,999", 1);
    defer _ = unsetenv("GGML_VK_LAYER_SPLIT");
    _ = setenv("GGML_VK_TEST_FORCE_ALLOC_FAIL_DEVICE_IDX", "1", 1);
    defer _ = unsetenv("GGML_VK_TEST_FORCE_ALLOC_FAIL_DEVICE_IDX");

    try instance_mod.instanceInit(allocator);
    defer instance_mod.instanceDeinit();

    const dev0 = try requireTestDevice(allocator, 0);
    const dev1 = try requireTestDevice(allocator, 1);

    try initGlobalContext(allocator, dev0);
    try initGlobalContext(allocator, dev1);
    defer deinitGlobalContext(allocator);

    if (!setActiveDevice(0)) return error.SkipZigTest;

    var t = ggml.ggml_tensor_struct{
        .type_ = .F32,
        .buffer = null,
        .dims = .{ 4, 4, 1, 1 },
        .strides = .{ 4, 16, 64, 64 },
        .op = .NONE,
        .op_params = undefined,
        .flags = 0,
        .src = undefined,
        .view_src = null,
        .view_offs = 0,
        .data = null,
        .name = undefined,
        .extra = null,
        .padding = undefined,
    };

    const nm = "blk.0.weight";
    @memcpy(t.name[0..nm.len], nm);
    t.name[nm.len] = 0;

    const ctx = getContextByDeviceIdx(0) orelse return error.SkipZigTest;
    const buf = try ctx.allocateForTensor(&t);
    try std.testing.expectEqual(@as(usize, 0), buf.device.?.idx);

    // Ensure scheduling honors the per-layer override even with the split spec set.
    const predicted = predictDeviceForTensor(allocator, &t) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(usize, 0), predicted);

    ctx.freeTensorBuffer(&t);
}

test "BufferContext: scratch recycle fit rejects undersized and oversized buffers" {
    try std.testing.expect(!BufferContext.shouldReuseScratchBufferSize(0, 0));
    try std.testing.expect(!BufferContext.shouldReuseScratchBufferSize(2048, 4096));
    try std.testing.expect(BufferContext.shouldReuseScratchBufferSize(4096, 4096));
    try std.testing.expect(BufferContext.shouldReuseScratchBufferSize(65536, 1024));
    try std.testing.expect(BufferContext.shouldReuseScratchBufferSize(8 * 1024 * 1024, 4 * 1024 * 1024));
    try std.testing.expect(!BufferContext.shouldReuseScratchBufferSize(9 * 1024 * 1024, 4 * 1024 * 1024));
}

test "BufferContext: getTensorBufferAndOffset walks chained views once" {
    var base: ggml.ggml_tensor_struct = std.mem.zeroes(ggml.ggml_tensor_struct);
    var mid: ggml.ggml_tensor_struct = std.mem.zeroes(ggml.ggml_tensor_struct);
    var leaf: ggml.ggml_tensor_struct = std.mem.zeroes(ggml.ggml_tensor_struct);
    base.view_offs = 16;
    mid.view_src = &base;
    mid.view_offs = 32;
    leaf.view_src = &mid;
    leaf.view_offs = 64;

    var fake_dev = device_mod.VkDevice.init(std.testing.allocator, 0);
    var ctx = BufferContext.init(std.testing.allocator, &fake_dev);
    defer {
        // Remove the stack dummy buffer before deinit() calls destroyBuffer().
        ctx.buffers.clearRetainingCapacity();
        ctx.deinit();
    }

    var dummy_buf: buffer.VkBuffer = undefined;
    try ctx.buffers.put(&base, &dummy_buf);
    const zero_got = ctx.getTensorBufferAndOffset(&base) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(u64, 0), zero_got.offset);
    try std.testing.expectEqual(@as(usize, 0), ctx.offsets.count());
    try ctx.offsets.put(&base, 128);

    const got = ctx.getTensorBufferAndOffset(&leaf) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(&dummy_buf, got.buf);
    // Includes base offset (128) + ancestor view offsets (32 + 16), excluding leaf.view_offs (64).
    try std.testing.expectEqual(@as(u64, 176), got.offset);

    // Overflowing ancestor offset addition fails safely instead of wrapping or panicking.
    mid.view_offs = std.math.maxInt(usize);
    try std.testing.expect(ctx.getTensorBufferAndOffset(&leaf) == null);
}

test "BufferContext: lookupTensorBufferLocation resolves cached owner and stale fallback" {
    const allocator = std.testing.allocator;
    var dev0 = device_mod.VkDevice.init(allocator, 0);
    var dev1 = device_mod.VkDevice.init(allocator, 1);

    var ctx0 = BufferContext.init(allocator, &dev0);
    defer {
        ctx0.buffers.clearRetainingCapacity();
        ctx0.deinit();
    }
    var ctx1 = BufferContext.init(allocator, &dev1);
    defer {
        ctx1.buffers.clearRetainingCapacity();
        ctx1.deinit();
    }

    var contexts = GlobalContexts.init(allocator);
    defer {
        contexts.contexts.clearRetainingCapacity();
        contexts.deinit();
    }
    try contexts.contexts.put(0, &ctx0);
    try contexts.contexts.put(1, &ctx1);

    var base: ggml.ggml_tensor_struct = std.mem.zeroes(ggml.ggml_tensor_struct);
    var leaf: ggml.ggml_tensor_struct = std.mem.zeroes(ggml.ggml_tensor_struct);
    base.view_offs = 8;
    leaf.view_src = &base;

    var dummy_buf: buffer.VkBuffer = undefined;
    try ctx1.buffers.put(&base, &dummy_buf);
    try ctx1.offsets.put(&base, 64);

    // Stale owner cache (device 0) falls back to context scan and updates owner to device 1.
    try contexts.tensor_owner.put(&base, 0);
    const loc = lookupTensorBufferLocation(&contexts, &leaf) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(usize, 1), loc.device_idx);
    try std.testing.expectEqual(&dummy_buf, loc.buf);
    try std.testing.expectEqual(@as(u64, 72), loc.base_offset);
    try std.testing.expectEqual(@as(usize, 1), contexts.tensor_owner.get(&base).?);

    // Owner fast-path hit returns identical result.
    const cached = lookupTensorBufferLocation(&contexts, &leaf) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(usize, 1), cached.device_idx);
    try std.testing.expectEqual(@as(u64, 72), cached.base_offset);

    // Overflowing base + ancestor view_offs returns null.
    base.view_offs = std.math.maxInt(usize);
    try std.testing.expect(lookupTensorBufferLocation(&contexts, &leaf) == null);
}
