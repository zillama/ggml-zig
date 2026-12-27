// Graph Compute Module
//
//
// This module provides the main graph compute execution logic,
// including operation dispatch and node scheduling.

const std = @import("std");
const vk_mod = @import("../core/vk.zig");
const vk = vk_mod.vk;
const ops = @import("ops.zig");
const device_mod = @import("../device/device.zig");
const constants = @import("../core/constants.zig");
const context_mod = @import("../core/context.zig");
const env = @import("../env.zig");
const device_profiles = @import("../device/profiles.zig");
const pipeline = @import("../pipeline/pipeline.zig");
const buffer = @import("../memory/buffer.zig");
const buffer_context = @import("../memory/buffer_context.zig");
const dispatch = @import("dispatch.zig");
const push_constants = @import("../pipeline/push_constants.zig");
const op_impl = @import("ops/index.zig");
const op_helpers = @import("ops/helpers.zig");
const fusion = @import("fusion.zig");
const ggml = @import("../../../ggml.zig");
const types = @import("../../../types.zig");
const utils = @import("../utils.zig");

// ============================================================================
// Type Conversion Helpers
// ============================================================================

/// Convert ggml_type to Vulkan GgmlType
/// The main tensor uses ggml_type (i32-based enum) but Vulkan backend uses GgmlType (u32-based)
fn toVkType(t: @import("../../../types.zig").ggml_type) ops.GgmlType {
    return ops.GgmlType.fromGgmlType(t);
}

// ============================================================================
// Graph Compute Errors
// ============================================================================

pub const GraphComputeError = error{
    NoDevice,
    NoComputeContext,
    InvalidTensor,
    UnsupportedOp,
    DispatchFailed,
    SyncFailed,
    OutOfMemory,
    InvalidGraph,
};

/// Map OpError to GraphComputeError
fn mapOpError(err: op_impl.OpError) GraphComputeError {
    return switch (err) {
        op_impl.OpError.NoDevice => GraphComputeError.NoDevice,
        op_impl.OpError.NoPipeline => blk: {
            std.log.debug("vk graph mapOpError: mapping OpError.NoPipeline -> GraphComputeError.DispatchFailed", .{});
            break :blk GraphComputeError.DispatchFailed;
        },
        op_impl.OpError.InvalidTensor => GraphComputeError.InvalidTensor,
        op_impl.OpError.InvalidType => blk: {
            std.log.debug("vk graph mapOpError: mapping OpError.InvalidType -> GraphComputeError.InvalidTensor", .{});
            break :blk GraphComputeError.InvalidTensor;
        },
        op_impl.OpError.DispatchFailed => GraphComputeError.DispatchFailed,
        op_impl.OpError.SyncFailed => GraphComputeError.SyncFailed,
        op_impl.OpError.OutOfMemory => GraphComputeError.OutOfMemory,
        op_impl.OpError.NotImplemented => GraphComputeError.UnsupportedOp,
    };
}

fn logAndMapSyncError(stage: []const u8, err: anyerror) GraphComputeError {
    std.log.err("vk graph sync failed stage={s}: {s}", .{ stage, @errorName(err) });
    return GraphComputeError.SyncFailed;
}

fn logAndMapHazardError(stage: []const u8, err: anyerror) GraphComputeError {
    if (err == error.OutOfMemory) return GraphComputeError.OutOfMemory;
    std.log.err("vk graph hazard tracking failed stage={s}: {s}", .{ stage, @errorName(err) });
    return GraphComputeError.DispatchFailed;
}

// ============================================================================
// Tensor Context (per-node state during graph execution)
// ============================================================================

/// Per-tensor context during graph compute
pub const TensorContext = struct {
    /// Associated buffer for this tensor
    buffer: ?*buffer.VkBuffer = null,

    /// Offset within the buffer
    offset: u64 = 0,

    /// Size of tensor data
    size: u64 = 0,

    /// Whether tensor data has been synchronized
    synced: bool = false,

    /// Whether this tensor is an output
    is_output: bool = false,
};

test "graph: operation synchronization errors remain fatal" {
    try std.testing.expect(mapOpError(op_impl.OpError.SyncFailed) == GraphComputeError.SyncFailed);
    try std.testing.expect(mapOpError(op_impl.OpError.DispatchFailed) == GraphComputeError.DispatchFailed);
}

const UnsyncedRange = struct {
    base: u64,
    size: u64,
};

const TensorRange = struct {
    buf: *buffer.VkBuffer,
    range: UnsyncedRange,
};

const UnsyncedBufferRanges = struct {
    buf: *buffer.VkBuffer,
    gen: u64 = 0,
    ranges: std.ArrayList(UnsyncedRange) = .empty,
};

pub const BuildGraphPhasePerfStats = struct {
    hazard_check_ns: u64 = 0,
    hazard_record_ns: u64 = 0,
    forced_sync_ns: u64 = 0,
    dispatch_ns: u64 = 0,
    forced_sync_count: u32 = 0,
    tensor_range_queries: u32 = 0,
    tensor_range_records: u32 = 0,
};

// ============================================================================
// Graph Compute Context
// ============================================================================

const BucketLookupCache = struct {
    bufs: [4]?*buffer.VkBuffer = @splat(null),
    idxs: [4]usize = @splat(0),
    next: usize = 0,

    fn lookup(self: *const BucketLookupCache, buckets: []const UnsyncedBufferRanges, buf: *buffer.VkBuffer) ?usize {
        inline for (0..4) |i| {
            if (self.bufs[i] == buf) {
                const idx = self.idxs[i];
                if (idx < buckets.len and buckets[idx].buf == buf) {
                    return idx;
                }
            }
        }
        return null;
    }

    fn put(self: *BucketLookupCache, buf: *buffer.VkBuffer, idx: usize) void {
        inline for (0..4) |i| {
            if (self.bufs[i] == buf) {
                self.idxs[i] = idx;
                return;
            }
        }
        self.bufs[self.next] = buf;
        self.idxs[self.next] = idx;
        self.next = (self.next + 1) & 3;
    }
};

/// Context for executing a computation graph
pub const GraphComputeContext = struct {
    // Device reference
    device: ?*device_mod.VkDevice = null,

    // Compute command pool
    compute_cmd_pool: ?*dispatch.VkCommandPool = null,

    // Current compute context (weak reference in vendor code)
    compute_ctx: ?*context_mod.VkContext = null,
    // Optional active-device BufferContext cached for the duration of a graph/segment
    // to avoid locking `global_mutex` on every node in `buildGraph`.
    active_buf_ctx: ?*buffer_context.BufferContext = null,

    // Whether this GraphComputeContext owns `compute_ctx` and must destroy it.
    owns_compute_ctx: bool = false,

    // Unsynced ranges for dependency tracking.
    // Refactor: bucketed by VkBuffer to avoid scanning unrelated buffers during overlap checks.
    unsynced_nodes_written: std.ArrayList(UnsyncedBufferRanges),
    unsynced_nodes_read: std.ArrayList(UnsyncedBufferRanges),
    unsynced_nodes_written_bucket_map: std.AutoHashMap(*buffer.VkBuffer, usize),
    unsynced_nodes_read_bucket_map: std.AutoHashMap(*buffer.VkBuffer, usize),
    unsynced_nodes_written_active: usize = 0,
    unsynced_nodes_read_active: usize = 0,
    written_bucket_cache: BucketLookupCache = .{},
    read_bucket_cache: BucketLookupCache = .{},
    // Generation counter for O(1) hazard clears between barriers without wiping bucket maps.
    hazard_gen: u64 = 1,
    // Conservative estimate: incremented on each record call (may over-count merges).
    unsynced_nodes_written_range_count: usize = 0,
    unsynced_nodes_read_range_count: usize = 0,

    // Number of additional fused ops (for op fusion)
    num_additional_fused_ops: i32 = 0,

    // Fused ops write mask
    fused_ops_write_mask: u32 = 0,

    // Descriptor set index
    descriptor_set_idx: u32 = 0,

    // Semaphore index for current submission
    semaphore_idx: u32 = 0,

    // Almost ready fence pending flag
    almost_ready_fence_pending: bool = false,

    // Scratch buffer reserved for multi-pass reductions such as topk.
    prealloc_size_x: u64 = 0,
    prealloc_x: ?*buffer.VkBuffer = null,
    prealloc_x_need_sync: bool = false,
    // Scratch buffer reserved for staged/quantized RHS tensors used by matmul-id paths.
    prealloc_size_y: u64 = 0,
    prealloc_y: ?*buffer.VkBuffer = null,
    prealloc_y_need_sync: bool = false,
    // Last Q8_1-quantized RHS cached in `prealloc_y` to skip redundant quantize + barriers.
    prealloc_y_last_tensor: ?*GgmlTensor = null,
    prealloc_y_last_vk_buffer: vk.Buffer = .null_handle,
    prealloc_y_last_offset: u64 = 0,
    prealloc_y_last_src_size: u64 = 0,
    prealloc_y_last_size: u64 = 0,
    prealloc_y_last_pipeline: ?*pipeline.VkPipeline = null,
    prealloc_y_last_was_q8_1: bool = false,
    // Scratch buffer reserved for temporary non-contiguous output staging/copy-back.
    prealloc_size_z: u64 = 0,
    prealloc_z: ?*buffer.VkBuffer = null,
    prealloc_z_need_sync: bool = false,
    // Scratch buffer reserved for matmul split-K partial sums (f32).
    prealloc_size_split_k: u64 = 0,
    prealloc_split_k: ?*buffer.VkBuffer = null,
    prealloc_split_k_need_sync: bool = false,

    // Exit tensor index for early exit optimization
    exit_tensor_idx: i32 = -1,

    // Allocator
    allocator: std.mem.Allocator,
    // Debug/trace controls (set by backendGraphCompute).
    vk_config: device_profiles.DeviceConfig = .{},
    trace: env.TraceFlags = .{},
    trace_ops: bool = false,
    trace_perf: bool = false,
    build_phase_stats: BuildGraphPhasePerfStats = .{},

    /// Initialize a graph compute context
    pub fn init(allocator: std.mem.Allocator) GraphComputeContext {
        const snap = env.load();
        return GraphComputeContext{
            .unsynced_nodes_written = .empty,
            .unsynced_nodes_read = .empty,
            .unsynced_nodes_written_bucket_map = std.AutoHashMap(*buffer.VkBuffer, usize).init(allocator),
            .unsynced_nodes_read_bucket_map = std.AutoHashMap(*buffer.VkBuffer, usize).init(allocator),
            .unsynced_nodes_written_active = 0,
            .unsynced_nodes_read_active = 0,
            .unsynced_nodes_written_range_count = 0,
            .unsynced_nodes_read_range_count = 0,
            .allocator = allocator,
            .vk_config = .{},
            .trace = snap.trace,
        };
    }

    /// Deinitialize
    pub fn deinit(self: *GraphComputeContext) void {
        for (self.unsynced_nodes_written.items) |*bucket| {
            bucket.ranges.deinit(self.allocator);
        }
        for (self.unsynced_nodes_read.items) |*bucket| {
            bucket.ranges.deinit(self.allocator);
        }
        self.unsynced_nodes_written.deinit(self.allocator);
        self.unsynced_nodes_read.deinit(self.allocator);
        self.unsynced_nodes_written_bucket_map.deinit();
        self.unsynced_nodes_read_bucket_map.deinit();

        const destroy_allocator = if (self.device) |dev| dev.allocator else self.allocator;
        buffer.destroyBuffer(destroy_allocator, self.prealloc_x);
        self.prealloc_x = null;
        self.prealloc_size_x = 0;
        self.prealloc_x_need_sync = false;
        buffer.destroyBuffer(destroy_allocator, self.prealloc_y);
        self.prealloc_y = null;
        self.prealloc_size_y = 0;
        self.prealloc_y_need_sync = false;
        buffer.destroyBuffer(destroy_allocator, self.prealloc_z);
        self.prealloc_z = null;
        self.prealloc_size_z = 0;
        self.prealloc_z_need_sync = false;
        buffer.destroyBuffer(destroy_allocator, self.prealloc_split_k);
        self.prealloc_split_k = null;
        self.prealloc_size_split_k = 0;
        self.prealloc_split_k_need_sync = false;

        if (self.owns_compute_ctx) {
            if (self.compute_ctx) |c| {
                c.deinit();
                self.allocator.destroy(c);
            }
            self.compute_ctx = null;
            self.owns_compute_ctx = false;
        }
    }

    /// Reset for new graph execution
    pub fn reset(self: *GraphComputeContext, node_count: usize) !void {
        _ = node_count;
        self.unsynced_nodes_written_active = 0;
        self.unsynced_nodes_read_active = 0;
        self.written_bucket_cache = .{};
        self.read_bucket_cache = .{};
        self.hazard_gen = 1;
        self.unsynced_nodes_written_bucket_map.clearRetainingCapacity();
        self.unsynced_nodes_read_bucket_map.clearRetainingCapacity();
        self.unsynced_nodes_written_range_count = 0;
        self.unsynced_nodes_read_range_count = 0;
        self.num_additional_fused_ops = 0;
        self.fused_ops_write_mask = 0;
        self.descriptor_set_idx = 0;
        self.semaphore_idx = 0;
        self.almost_ready_fence_pending = false;
        self.prealloc_x_need_sync = false;
        self.prealloc_y_need_sync = false;
        self.clearPreallocYCache();
        self.prealloc_z_need_sync = false;
        self.prealloc_split_k_need_sync = false;
        self.build_phase_stats = .{};
    }

    pub fn clearPreallocYCache(self: *GraphComputeContext) void {
        self.prealloc_y_last_tensor = null;
        self.prealloc_y_last_vk_buffer = .null_handle;
        self.prealloc_y_last_offset = 0;
        self.prealloc_y_last_src_size = 0;
        self.prealloc_y_last_size = 0;
        self.prealloc_y_last_pipeline = null;
        self.prealloc_y_last_was_q8_1 = false;
    }
};

pub fn clearTrackedHazardState(ctx: *GraphComputeContext) void {
    ctx.unsynced_nodes_written_active = 0;
    ctx.unsynced_nodes_read_active = 0;
    ctx.unsynced_nodes_written_range_count = 0;
    ctx.unsynced_nodes_read_range_count = 0;
    ctx.hazard_gen +%= 1;
    if (ctx.hazard_gen == 0) {
        ctx.hazard_gen = 1;
        ctx.written_bucket_cache = .{};
        ctx.read_bucket_cache = .{};
        ctx.unsynced_nodes_written_bucket_map.clearRetainingCapacity();
        ctx.unsynced_nodes_read_bucket_map.clearRetainingCapacity();
    }
}

fn rangesOverlap(a: UnsyncedRange, b: UnsyncedRange) bool {
    if (a.size == 0 or b.size == 0) return false;
    const a_end = a.base + a.size;
    const b_end = b.base + b.size;
    return a.base < b_end and b.base < a_end;
}

fn lowerBoundByBase(list: []const UnsyncedRange, base: u64) usize {
    var lo: usize = 0;
    var hi: usize = list.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        if (list[mid].base < base) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
}

fn overlapsAny(r: UnsyncedRange, list: []const UnsyncedRange) bool {
    // Fast path: `list` is maintained sorted by base and merged (no overlaps/adjoining).
    // Only immediate neighbors around the insertion point can overlap.
    if (list.len == 0 or r.size == 0) return false;
    if (list.len == 1) return rangesOverlap(r, list[0]);
    const idx = lowerBoundByBase(list, r.base);
    if (idx > 0 and rangesOverlap(r, list[idx - 1])) return true;
    if (idx < list.len and rangesOverlap(r, list[idx])) return true;
    return false;
}

fn rangeTouchesOrOverlaps(a: UnsyncedRange, b: UnsyncedRange) bool {
    if (a.size == 0 or b.size == 0) return false;
    const a_end = a.base + a.size;
    const b_end = b.base + b.size;
    // Overlap or exact adjacency.
    return a.base <= b_end and b.base <= a_end;
}

fn mergeRanges(a: UnsyncedRange, b: UnsyncedRange) UnsyncedRange {
    const start = @min(a.base, b.base);
    const end = @max(a.base + a.size, b.base + b.size);
    return .{ .base = start, .size = end - start };
}

fn recordUnsyncedRange(list: *std.ArrayList(UnsyncedRange), allocator: std.mem.Allocator, r: UnsyncedRange) !void {
    if (r.size == 0) return;
    if (list.items.len == 0) {
        try list.append(allocator, r);
        return;
    }
    if (list.items.len == 1) {
        if (rangeTouchesOrOverlaps(r, list.items[0])) {
            list.items[0] = mergeRanges(r, list.items[0]);
        } else if (r.base > list.items[0].base) {
            try list.append(allocator, r);
        } else {
            try list.insert(allocator, 0, r);
        }
        return;
    }

    // Maintain `list` sorted by base and merged (no overlaps/adjacency).
    var merged = r;
    var idx = lowerBoundByBase(list.items, merged.base);

    // Merge with previous neighbor if needed.
    if (idx > 0 and rangeTouchesOrOverlaps(merged, list.items[idx - 1])) {
        idx -= 1;
        merged = mergeRanges(merged, list.items[idx]);
        list.items[idx] = merged;
    } else {
        try list.insert(allocator, idx, merged);
    }

    // Merge forward neighbors while the expanded range touches/overlaps.
    while (idx + 1 < list.items.len and rangeTouchesOrOverlaps(list.items[idx], list.items[idx + 1])) {
        list.items[idx] = mergeRanges(list.items[idx], list.items[idx + 1]);
        _ = list.orderedRemove(idx + 1);
    }
}

fn tensorSpanBytes(t: *const GgmlTensor) u64 {
    // Vendor hazard tracking uses ggml_nbytes(node) plus view_offs when checking
    // overlap. Match that behavior here to avoid inventing false hazards for
    // strided tensors whose logical payload is smaller than their backing span.
    return @as(u64, @intCast(@constCast(t).nbytes()));
}

fn getTensorRange(_: *GraphComputeContext, buf_ctx: *buffer_context.BufferContext, t: *GgmlTensor) !TensorRange {
    const resolved = buf_ctx.getTensorBufferAndOffset(t) orelse blk: {
        _ = try buf_ctx.allocateForTensor(t);
        break :blk buf_ctx.getTensorBufferAndOffset(t) orelse {
            const name = std.mem.sliceTo(&t.name, 0);
            std.log.warn(
                "vk hazard range lookup: tensor='{s}' missing from device {} after allocate (cross-device placement or invalid view_offs)",
                .{ name, buf_ctx.device.idx },
            );
            return error.BufferAllocationFailed;
        };
    };
    const base: u64 = resolved.offset + @as(u64, @intCast(t.view_offs));
    const size: u64 = tensorSpanBytes(t);
    return .{ .buf = resolved.buf, .range = .{ .base = base, .size = size } };
}

fn getTensorRangeTracked(ctx: *GraphComputeContext, buf_ctx: *buffer_context.BufferContext, t: *GgmlTensor) !TensorRange {
    if (ctx.trace_perf) {
        ctx.build_phase_stats.tensor_range_queries +|= 1;
    }
    return getTensorRange(ctx, buf_ctx, t);
}

fn findBucket(bucket_map: *const std.AutoHashMap(*buffer.VkBuffer, usize), buf: *buffer.VkBuffer) ?usize {
    return bucket_map.get(buf);
}

fn findBucketCached(
    bucket_map: *const std.AutoHashMap(*buffer.VkBuffer, usize),
    buckets: []const UnsyncedBufferRanges,
    cache: *BucketLookupCache,
    buf: *buffer.VkBuffer,
) ?usize {
    if (cache.lookup(buckets, buf)) |idx| return idx;
    const idx = findBucket(bucket_map, buf) orelse return null;
    cache.put(buf, idx);
    return idx;
}

fn overlapsAnyBucketsCached(
    tr: TensorRange,
    buckets: []const UnsyncedBufferRanges,
    bucket_map: *const std.AutoHashMap(*buffer.VkBuffer, usize),
    cache: *BucketLookupCache,
    hazard_gen: u64,
) bool {
    const idx = findBucketCached(bucket_map, buckets, cache, tr.buf) orelse return false;
    if (idx >= buckets.len) return false;
    const bucket = &buckets[idx];
    if (bucket.gen != hazard_gen) return false;
    return overlapsAny(tr.range, bucket.ranges.items);
}

fn getOrCreateBucket(
    buckets: *std.ArrayList(UnsyncedBufferRanges),
    bucket_map: *std.AutoHashMap(*buffer.VkBuffer, usize),
    cache: *BucketLookupCache,
    active_len: *usize,
    hazard_gen: u64,
    allocator: std.mem.Allocator,
    buf: *buffer.VkBuffer,
) !usize {
    if (findBucketCached(bucket_map, buckets.items, cache, buf)) |idx| {
        if (buckets.items[idx].gen != hazard_gen) {
            buckets.items[idx].gen = hazard_gen;
            buckets.items[idx].ranges.clearRetainingCapacity();
            active_len.* += 1;
        }
        return idx;
    }

    const idx = bucket_map.count();
    if (idx < buckets.items.len) {
        buckets.items[idx].buf = buf;
        buckets.items[idx].gen = hazard_gen;
        buckets.items[idx].ranges.clearRetainingCapacity();
    } else {
        try buckets.append(allocator, .{ .buf = buf, .gen = hazard_gen, .ranges = .empty });
    }
    try bucket_map.put(buf, idx);
    cache.put(buf, idx);
    active_len.* += 1;
    return idx;
}

fn recordTensorRange(
    buckets: *std.ArrayList(UnsyncedBufferRanges),
    bucket_map: *std.AutoHashMap(*buffer.VkBuffer, usize),
    cache: *BucketLookupCache,
    active_len: *usize,
    range_count: *usize,
    hazard_gen: u64,
    allocator: std.mem.Allocator,
    tr: TensorRange,
) !void {
    if (tr.range.size == 0) return;
    const idx = try getOrCreateBucket(buckets, bucket_map, cache, active_len, hazard_gen, allocator, tr.buf);
    try recordUnsyncedRange(&buckets.items[idx].ranges, allocator, tr.range);
    range_count.* += 1;
}

fn recordTensorRangeTracked(
    ctx: *GraphComputeContext,
    buckets: *std.ArrayList(UnsyncedBufferRanges),
    bucket_map: *std.AutoHashMap(*buffer.VkBuffer, usize),
    cache: *BucketLookupCache,
    active_len: *usize,
    range_count: *usize,
    allocator: std.mem.Allocator,
    tr: TensorRange,
) !void {
    try recordTensorRange(buckets, bucket_map, cache, active_len, range_count, ctx.hazard_gen, allocator, tr);
    if (ctx.trace_perf) {
        ctx.build_phase_stats.tensor_range_records +|= 1;
    }
}

fn startBuildPerfTimer(enabled: bool) ?utils.Timer {
    return if (enabled) utils.Timer.start() else null;
}

// Heuristic cap to prevent overlap checks from becoming quadratic on huge graphs.
// When the tracked set gets too large, we conservatively force a barrier and clear it.
const max_unsynced_ranges: usize = 2048;

// ============================================================================
// GGML Graph and Tensor Types
// ============================================================================

// Use real GGML types instead of placeholders

/// GGML computation graph (from ggml.zig)
pub const ComputationGraph = ggml.ggml_cgraph;

/// GGML tensor (from ggml.zig)
/// This is the actual tensor type used throughout GGML
pub const GgmlTensor = ggml.ggml_tensor_struct;

// ============================================================================
// Op Support Check
// ============================================================================

/// Check if an operation is supported by the Vulkan backend
pub fn isOpSupported(op: ops.GgmlOp, device: *const device_mod.VkDevice) bool {
    _ = device; // Would check device capabilities

    return switch (op) {
        // Supported ops (will expand this list)
        .none => true,
        .add, .sub, .mul, .div => true,
        .sqr, .sqrt, .log, .sin, .cos => true,
        .scale, .clamp => true,
        .norm, .rms_norm, .l2_norm, .group_norm => true,
        .soft_max => true,
        .rope, .rope_back => true,
        .mul_mat, .mul_mat_id => true,
        .get_rows, .set_rows => true,
        .cpy, .dup, .cont => true,
        .view, .reshape, .permute, .transpose => true,
        .concat, .repeat, .repeat_back => true,
        .diag_mask_inf => true,
        .unary => true,
        .glu => true,
        .flash_attn_ext => true,
        .pad, .upscale => true,
        .argsort => true,
        .sum, .sum_rows => true,
        .arange, .fill => true,
        .im2col => true,
        .pool_1d, .pool_2d => true,
        .timestep_embedding => true,
        .leaky_relu => true,
        .rwkv_wkv6, .rwkv_wkv7 => true,
        .ssm_conv, .ssm_scan => true,
        .acc => true,
        .add_id => true,
        .silu_back => true,
        .tri, .roll => true,
        .cumsum, .solve_tri => true,
        .top_k => true,

        // Not yet supported
        else => false,
    };
}

/// Check if operation is empty (no-op)
pub fn isOpEmpty(op: ops.GgmlOp) bool {
    return switch (op) {
        .none, .view, .reshape, .permute, .transpose => true,
        else => false,
    };
}

fn isGgmlOpEmpty(op: types.ggml_op) bool {
    return switch (op) {
        .NONE, .VIEW, .RESHAPE, .PERMUTE, .TRANSPOSE => true,
        else => false,
    };
}

// ============================================================================
// Build Graph (Op Dispatch)
// ============================================================================

/// Insert a compute-to-compute memory barrier between back-to-back dispatches.
/// Required on Intel Mesa (and potentially other drivers) which don't provide
/// implicit execution ordering between dispatches in the same command buffer.
fn insertComputeOnlyBarrier(ctx: *GraphComputeContext) GraphComputeError!void {
    const barrier_dev = ctx.device orelse return GraphComputeError.NoDevice;
    const barrier_vkd = barrier_dev.vkd orelse return GraphComputeError.NoDevice;
    const barrier_subctx = ctx.compute_ctx orelse return GraphComputeError.NoComputeContext;
    context_mod.sync_compute_buffers(barrier_subctx, barrier_vkd) catch |err| return logAndMapSyncError("insertComputeOnlyBarrier.sync_compute_buffers", err);
}

fn toVkOp(op: types.ggml_op) ?ops.GgmlOp {
    return switch (op) {
        .DUP => .dup,
        .ADD => .add,
        .SUB => .sub,
        .MUL => .mul,
        .DIV => .div,
        .SQRT => .sqrt,
        .LOG => .log,
        .SUM => .sum,
        .SUM_ROWS => .sum_rows,
        .MEAN => .mean,
        .ARGMAX => .argmax,
        .COUNT_EQUAL => .count_equal,
        .REPEAT => .repeat,
        .REPEAT_BACK => .repeat_back,
        .CONCAT => .concat,
        .SILU_BACK => .silu_back,
        .NORM => .norm,
        .RMS_NORM => .rms_norm,
        .GROUP_NORM => .group_norm,
        .L2_NORM => .l2_norm,
        .MUL_MAT => .mul_mat,
        .MUL_MAT_ID => .mul_mat_id,
        .OUT_PROD => .out_prod,
        .SCALE => .scale,
        .SET => .set,
        .CPY => .cpy,
        .CONT => .cont,
        .RESHAPE => .reshape,
        .VIEW => .view,
        .PERMUTE => .permute,
        .TRANSPOSE => .transpose,
        .GET_ROWS => .get_rows,
        .GET_ROWS_BACK => .get_rows_back,
        .SET_ROWS => .set_rows,
        .DIAG => .diag,
        .DIAG_MASK_INF => .diag_mask_inf,
        .DIAG_MASK_ZERO => .diag_mask_zero,
        .SOFT_MAX => .soft_max,
        .SOFT_MAX_BACK => .soft_max_back,
        .ROPE => .rope,
        .ROPE_BACK => .rope_back,
        .CLAMP => .clamp,
        .CONV_TRANSPOSE_1D => .conv_transpose_1d,
        .IM2COL => .im2col,
        .CONV_TRANSPOSE_2D => .conv_transpose_2d,
        .POOL_1D => .pool_1d,
        .POOL_2D => .pool_2d,
        .UPSCALE => .upscale,
        .PAD => .pad,
        .ARANGE => .arange,
        .TIMESTEP_EMBEDDING => .timestep_embedding,
        .ARGSORT => .argsort,
        .LEAKY_RELU => .leaky_relu,
        .CUMSUM => .cumsum,
        .SOLVE_TRI => .solve_tri,
        .TRI => .tri,
        .FLASH_ATTN => .flash_attn_ext,
        .FLASH_ATTN_BACK => .flash_attn_back,
        .SSM_CONV => .ssm_conv,
        .SSM_SCAN => .ssm_scan,
        .WIN_PART => .win_part,
        .WIN_UNPART => .win_unpart,
        .GET_REL_POS => .get_rel_pos,
        .ADD_REL_POS => .add_rel_pos,
        .GATED_LINEAR_ATTN => .gated_linear_attn,
        .UNARY => .unary,
        .MAP_UNARY => .map_unary,
        .MAP_BINARY => .map_binary,
        .MAP_CUSTOM1_F32 => .map_custom1_f32,
        .MAP_CUSTOM2_F32 => .map_custom2_f32,
        .MAP_CUSTOM3_F32 => .map_custom3_f32,
        .MAP_CUSTOM1 => .map_custom1,
        .MAP_CUSTOM2 => .map_custom2,
        .MAP_CUSTOM3 => .map_custom3,
        .CROSS_ENTROPY_LOSS => .cross_entropy_loss,
        .CROSS_ENTROPY_LOSS_BACK => .cross_entropy_loss_back,
        .OPT_STEP_ADAMW => .opt_step_adamw,
        .ADD_ID => .add_id,
        .FILL => .fill,
        else => null,
    };
}

/// Build graph for a single node - dispatches the appropriate operation
///
/// Returns true if work was enqueued, false if node was skipped
pub fn buildGraph(
    ctx: *GraphComputeContext,
    cgraph: *const ComputationGraph,
    node_idx: usize,
    node_begin: ?*anyopaque,
    node_idx_begin: usize,
    last_node: bool,
    almost_ready: bool,
    do_submit: bool,
) GraphComputeError!bool {
    _ = node_begin;
    _ = node_idx_begin;
    _ = last_node;
    _ = almost_ready;
    _ = do_submit;

    const node_ptr = cgraph.getNode(node_idx) orelse return false;
    const node: *GgmlTensor = @ptrCast(@alignCast(node_ptr));

    // Skip empty nodes
    const vk_op = toVkOp(node.op) orelse {
        std.log.warn("ggml_vulkan: unsupported ggml_op {any}", .{node.op});
        return GraphComputeError.UnsupportedOp;
    };

    // Trace ALL operations hitting buildGraph
    const trace_all_ops = struct {
        var count: u32 = 0;
    };
    if (trace_all_ops.count < 50 and ctx.trace.trace_all_ops) {
        trace_all_ops.count += 1;
        const name_ptr = &node.name;
        const name_slice = std.mem.sliceTo(name_ptr, 0);
        std.debug.print("[BUILD_GRAPH] #{d} op={s} node='{s}' empty={} op_empty={} buf={}\n", .{
            trace_all_ops.count, @tagName(vk_op),  name_slice,
            node.isEmpty(),      isOpEmpty(vk_op), node.buffer != null,
        });
    }

    if (node.isEmpty() or isOpEmpty(vk_op) or node.buffer == null) {
        return false;
    }

    // Reset semaphore index for this node
    ctx.semaphore_idx = 0;

    // Get source tensors
    const src0 = node.src[0];
    const src1 = node.src[1];
    const src2 = node.src[2];
    const src3 = node.src[3];
    const src4 = node.src[4];

    comptime {
        if (ggml.GGML_MAX_SRC > 16) @compileError("CachedGroupRanges.src_mask requires u16 capacity");
    }
    const CachedGroupRanges = struct {
        dst_tr: ?TensorRange = null,
        src_mask: u16 = 0,
        src_trs: [ggml.GGML_MAX_SRC]TensorRange = undefined,

        inline fn getSrc(self: *const @This(), idx: usize) ?TensorRange {
            const bit = @as(u16, 1) << @as(u4, @intCast(idx));
            return if ((self.src_mask & bit) != 0) self.src_trs[idx] else null;
        }

        inline fn setSrc(self: *@This(), idx: usize, tr: TensorRange) void {
            self.src_trs[idx] = tr;
            self.src_mask |= @as(u16, 1) << @as(u4, @intCast(idx));
        }
    };
    const additional_fused_ops: usize = if (ctx.num_additional_fused_ops <= 0)
        0
    else
        @as(usize, @intCast(ctx.num_additional_fused_ops));
    var cached_ranges: [constants.MAX_FUSED_ADDS + 1]CachedGroupRanges = undefined;
    const cached_group_len = @min(additional_fused_ops + 1, cached_ranges.len);
    for (cached_ranges[0..cached_group_len]) |*entry| {
        entry.dst_tr = null;
        entry.src_mask = 0;
    }
    const dispatch_dev = ctx.device orelse return GraphComputeError.NoDevice;

    // Synchronization: only insert a full memory barrier when a real hazard is detected.
    {
        const hazard_check_timer = startBuildPerfTimer(ctx.trace_perf);
        const dev = dispatch_dev;
        const vkd = dev.vkd orelse return GraphComputeError.NoDevice;
        const subctx = ctx.compute_ctx orelse return GraphComputeError.NoComputeContext;
        const buf_ctx = ctx.active_buf_ctx orelse buffer_context.getGlobalContext() orelse return GraphComputeError.NoDevice;

        const isInternalFusedSource = struct {
            fn call(cg: *const ComputationGraph, base_idx: usize, group_offset: usize, src_t: *GgmlTensor) bool {
                var prev: usize = 0;
                while (prev < group_offset) : (prev += 1) {
                    const prev_ptr = cg.getNode(base_idx + prev) orelse break;
                    const prev_node: *GgmlTensor = @ptrCast(@alignCast(prev_ptr));
                    if (prev_node == src_t) return true;
                }
                return false;
            }
        }.call;

        // Debug: allow forcing sync before every operation via env var.
        var need_sync = ctx.trace.force_sync;
        var i: usize = 0;
        while (i <= additional_fused_ops and !need_sync) : (i += 1) {
            const cur_node_ptr = cgraph.getNode(node_idx + i) orelse break;
            const cur_node: *GgmlTensor = @ptrCast(@alignCast(cur_node_ptr));

            const bit = @as(u32, 1) << @as(u5, @intCast(i));
            const writes_to_memory = (ctx.fused_ops_write_mask & bit) != 0;

            if (writes_to_memory) {
                const dst_tr = getTensorRangeTracked(ctx, buf_ctx, cur_node) catch |err| return logAndMapHazardError("detect.dst_range", err);
                if (i < cached_group_len) cached_ranges[i].dst_tr = dst_tr;
                if ((ctx.unsynced_nodes_read_active != 0 and
                    overlapsAnyBucketsCached(dst_tr, ctx.unsynced_nodes_read.items, &ctx.unsynced_nodes_read_bucket_map, &ctx.read_bucket_cache, ctx.hazard_gen)) or
                    (ctx.unsynced_nodes_written_active != 0 and
                        overlapsAnyBucketsCached(dst_tr, ctx.unsynced_nodes_written.items, &ctx.unsynced_nodes_written_bucket_map, &ctx.written_bucket_cache, ctx.hazard_gen)))
                {
                    need_sync = true;
                    break;
                }
            }

            if (cur_node.isEmpty()) continue;
            if (toVkOp(cur_node.op)) |cur_vk_op| {
                if (isOpEmpty(cur_vk_op)) continue;
            }

            for (cur_node.src, 0..) |src_opt, src_idx| {
                const src_t = src_opt orelse continue;
                if (isInternalFusedSource(cgraph, node_idx, i, src_t)) continue;
                const src_tr = getTensorRangeTracked(ctx, buf_ctx, src_t) catch |err| return logAndMapHazardError("detect.src_range", err);
                if (i < cached_group_len) cached_ranges[i].setSrc(src_idx, src_tr);

                // DEBUG: Trace why sync is not detected for MUL->MUL_MAT
                if (ctx.trace.trace_sync_detect) {
                    if (src_t.op == types.ggml_op.MUL and cur_node.op == types.ggml_op.MUL_MAT) {
                        std.debug.print("[SYNC_DETECT] Checking MUL->MUL_MAT: src_buf={x} src_range.base={x} src_range.size={} unsynced_buckets={}\n", .{ @intFromPtr(src_tr.buf), src_tr.range.base, src_tr.range.size, ctx.unsynced_nodes_written_active });
                        if (findBucket(&ctx.unsynced_nodes_written_bucket_map, src_tr.buf)) |bucket_idx| {
                            const bucket = &ctx.unsynced_nodes_written.items[bucket_idx];
                            if (bucket.gen == ctx.hazard_gen) {
                                std.debug.print("  Found bucket[{}] with {} ranges\n", .{ bucket_idx, bucket.ranges.items.len });
                                for (bucket.ranges.items, 0..) |range, idx| {
                                    std.debug.print("    range[{}].base={x} .size={} overlaps={}\n", .{ idx, range.base, range.size, rangesOverlap(src_tr.range, range) });
                                }
                            } else {
                                std.debug.print("  No active bucket found for this buffer!\n", .{});
                            }
                        } else {
                            std.debug.print("  No bucket found for this buffer!\n", .{});
                        }
                    }
                }

                if (ctx.unsynced_nodes_written_active != 0 and
                    overlapsAnyBucketsCached(src_tr, ctx.unsynced_nodes_written.items, &ctx.unsynced_nodes_written_bucket_map, &ctx.written_bucket_cache, ctx.hazard_gen))
                {
                    need_sync = true;
                    break;
                }
            }
        }

        if (ctx.trace_perf) {
            if (hazard_check_timer) |t| {
                ctx.build_phase_stats.hazard_check_ns +|= t.read();
            }
        }

        const trace_sync_logic = struct {
            var count: u32 = 0;
        };
        if (trace_sync_logic.count < 200 and ctx.trace.trace_sync_logic) {
            trace_sync_logic.count += 1;
            const name_slice = std.mem.sliceTo(&node.name, 0);
            std.debug.print(
                "[SYNC_LOGIC #{d}] node_idx={d} op={s} name='{s}' need_sync={} written_buckets={} read_buckets={} written_ranges={} read_ranges={}\n",
                .{
                    trace_sync_logic.count,
                    node_idx,
                    @tagName(vk_op),
                    name_slice,
                    need_sync,
                    ctx.unsynced_nodes_written_active,
                    ctx.unsynced_nodes_read_active,
                    ctx.unsynced_nodes_written_range_count,
                    ctx.unsynced_nodes_read_range_count,
                },
            );

            // Extra detail for operations with need_sync=false
            if (!need_sync and ctx.trace.trace_no_sync) {
                std.debug.print("  [NO_SYNC] dst.dims=[{},{},{},{}] dst.op={}\n", .{ node.dims[0], node.dims[1], node.dims[2], node.dims[3], node.op });
                if (src0) |s0| {
                    std.debug.print("  [NO_SYNC] src0.dims=[{},{},{},{}] src0.op={}\n", .{ s0.dims[0], s0.dims[1], s0.dims[2], s0.dims[3], s0.op });
                }
                if (src1) |s1| {
                    std.debug.print("  [NO_SYNC] src1.dims=[{},{},{},{}] src1.op={}\n", .{ s1.dims[0], s1.dims[1], s1.dims[2], s1.dims[3], s1.op });
                }
            }
        }

        if (need_sync) {
            const forced_sync_timer = startBuildPerfTimer(ctx.trace_perf);
            clearTrackedHazardState(ctx);
            if (ctx.vk_config.legacy_forced_sync) {
                context_mod.ctx_end(subctx, vkd) catch |err| return logAndMapSyncError("legacy_forced_sync.ctx_end", err);
                context_mod.execute_staging_inputs(subctx);
                context_mod.submit(subctx, .null_handle, vkd, dev.compute_queue.queue) catch |err| return logAndMapSyncError("legacy_forced_sync.submit", err);
                context_mod.deviceWaitIdleSerializedWithMutex(&dev.queue_api_mutex, vkd, dev.device) catch |err| return logAndMapSyncError("legacy_forced_sync.deviceWaitIdle", err);
                context_mod.queue_command_pools_cleanup(dev, vkd) catch |err| return logAndMapSyncError("legacy_forced_sync.pool_cleanup", err);
                context_mod.ctx_begin(subctx, dev.device, vkd) catch |err| return logAndMapSyncError("legacy_forced_sync.ctx_begin", err);
            } else {
                insertComputeOnlyBarrier(ctx) catch |err| return logAndMapSyncError("forced_sync.insertComputeOnlyBarrier", err);
            }
            if (ctx.trace_perf) {
                ctx.build_phase_stats.forced_sync_count +|= 1;
                if (forced_sync_timer) |t| {
                    ctx.build_phase_stats.forced_sync_ns +|= t.read();
                }
            }
        }

        // Record ranges touched by this fused group for subsequent dependency checks.
        const hazard_record_timer = startBuildPerfTimer(ctx.trace_perf);
        i = 0;
        while (i <= additional_fused_ops) : (i += 1) {
            const cur_node_ptr = cgraph.getNode(node_idx + i) orelse break;
            const cur_node: *GgmlTensor = @ptrCast(@alignCast(cur_node_ptr));

            const bit = @as(u32, 1) << @as(u5, @intCast(i));
            const writes_to_memory = (ctx.fused_ops_write_mask & bit) != 0;
            if (writes_to_memory) {
                const dst_tr = (if (i < cached_group_len) cached_ranges[i].dst_tr else null) orelse blk: {
                    const tr = getTensorRangeTracked(ctx, buf_ctx, cur_node) catch |err| return logAndMapHazardError("record.dst_range", err);
                    if (i < cached_group_len) cached_ranges[i].dst_tr = tr;
                    break :blk tr;
                };
                if (ctx.prealloc_y_last_was_q8_1 and dst_tr.buf.buffer == ctx.prealloc_y_last_vk_buffer) {
                    const cached_end = ctx.prealloc_y_last_offset +| ctx.prealloc_y_last_src_size;
                    const dst_end = dst_tr.range.base +| dst_tr.range.size;
                    if (dst_tr.range.base < cached_end and ctx.prealloc_y_last_offset < dst_end) {
                        ctx.clearPreallocYCache();
                    }
                }
                recordTensorRangeTracked(
                    ctx,
                    &ctx.unsynced_nodes_written,
                    &ctx.unsynced_nodes_written_bucket_map,
                    &ctx.written_bucket_cache,
                    &ctx.unsynced_nodes_written_active,
                    &ctx.unsynced_nodes_written_range_count,
                    ctx.allocator,
                    dst_tr,
                ) catch |err| return logAndMapHazardError("record.dst_insert", err);
            }

            if (cur_node.isEmpty()) continue;
            if (toVkOp(cur_node.op)) |cur_vk_op| {
                if (isOpEmpty(cur_vk_op)) continue;
            }

            for (cur_node.src, 0..) |src_opt, src_idx| {
                const src_t = src_opt orelse continue;
                if (isInternalFusedSource(cgraph, node_idx, i, src_t)) continue;
                const src_tr = (if (i < cached_group_len) cached_ranges[i].getSrc(src_idx) else null) orelse blk: {
                    const tr = getTensorRangeTracked(ctx, buf_ctx, src_t) catch |err| return logAndMapHazardError("record.src_range", err);
                    if (i < cached_group_len) cached_ranges[i].setSrc(src_idx, tr);
                    break :blk tr;
                };
                recordTensorRangeTracked(
                    ctx,
                    &ctx.unsynced_nodes_read,
                    &ctx.unsynced_nodes_read_bucket_map,
                    &ctx.read_bucket_cache,
                    &ctx.unsynced_nodes_read_active,
                    &ctx.unsynced_nodes_read_range_count,
                    ctx.allocator,
                    src_tr,
                ) catch |err| return logAndMapHazardError("record.src_insert", err);
            }
        }

        if (ctx.trace_perf) {
            if (hazard_record_timer) |t| {
                ctx.build_phase_stats.hazard_record_ns +|= t.read();
            }
        }

        // FIX: Commented out overflow handling to prevent clearing unsynced lists.
        // This allows all dependencies to be tracked correctly, trading memory for correctness.
        // TODO: Implement smarter overflow handling that doesn't lose dependency information.
        //
        // if (ctx.unsynced_nodes_written_range_count + ctx.unsynced_nodes_read_range_count >= max_unsynced_ranges) {
        //     ... overflow handling code removed ...
        // }
    }

    // Reuse validated buffer infos resolved during hazard tracking inside op dispatch.
    op_helpers.beginBufferInfoCache(dispatch_dev, ctx.active_buf_ctx);
    defer op_helpers.resetBufferInfoCache();
    if (!dispatch_dev.trace_buffers) {
        var gi: usize = 0;
        while (gi < cached_group_len) : (gi += 1) {
            const cur_node_ptr = cgraph.getNode(node_idx + gi) orelse break;
            const cur_node: *GgmlTensor = @ptrCast(@alignCast(cur_node_ptr));
            if (cached_ranges[gi].dst_tr) |dst_tr| {
                op_helpers.putBufferInfoCache(cur_node, dispatch_dev, dst_tr.buf, dst_tr.range.base);
            }
            var mask = cached_ranges[gi].src_mask;
            while (mask != 0) {
                const src_idx: usize = @ctz(mask);
                mask &= mask - 1;
                const src_t = cur_node.src[src_idx] orelse continue;
                const src_tr = cached_ranges[gi].src_trs[src_idx];
                op_helpers.putBufferInfoCache(src_t, dispatch_dev, src_tr.buf, src_tr.range.base);
            }
        }
    }

    // Dispatch based on operation type
    const dispatch_timer = startBuildPerfTimer(ctx.trace_perf);
    defer {
        if (ctx.trace_perf) {
            if (dispatch_timer) |t| {
                ctx.build_phase_stats.dispatch_ns +|= t.read();
            }
        }
    }
    switch (vk_op) {
        .repeat => {
            try dispatchRepeat(ctx, src0, node);
        },
        .repeat_back => {
            try dispatchRepeatBack(ctx, src0, node);
        },
        .acc => {
            try dispatchAcc(ctx, src0, src1, node);
        },
        .get_rows => {
            try dispatchGetRows(ctx, src0, src1, node);
        },
        .add => {
            if (ctx.num_additional_fused_ops > 0) {
                try dispatchMultiAdd(ctx, cgraph, node_idx);
            } else {
                try dispatchAdd(ctx, src0, src1, node);
            }
        },
        .sub => {
            try dispatchSub(ctx, src0, src1, node);
        },
        .mul => {
            // Trace MUL operations hitting graph dispatch
            const trace_graph_mul = struct {
                var count: u32 = 0;
            };
            if (trace_graph_mul.count < 20 and ctx.trace.trace_mul_all) {
                trace_graph_mul.count += 1;
                const name_ptr = &node.name;
                const name_slice = std.mem.sliceTo(name_ptr, 0);
                std.debug.print("[GRAPH_MUL] #{d} node='{s}'\n", .{ trace_graph_mul.count, name_slice });
            }
            try dispatchMul(ctx, src0, src1, node);
        },
        .div => {
            try dispatchDiv(ctx, src0, src1, node);
        },
        .add_id => {
            try dispatchAddId(ctx, src0, src1, src2, node);
        },
        .concat => {
            try dispatchConcat(ctx, src0, src1, node);
        },
        .upscale => {
            try dispatchUpscale(ctx, src0, node);
        },
        .scale => {
            try dispatchScale(ctx, src0, node);
        },
        .sqr => {
            try dispatchSqr(ctx, src0, node);
        },
        .sqrt => {
            try dispatchSqrt(ctx, src0, node);
        },
        .sin => {
            try dispatchSin(ctx, src0, node);
        },
        .cos => {
            try dispatchCos(ctx, src0, node);
        },
        .log => {
            try dispatchLog(ctx, src0, node);
        },
        .clamp => {
            try dispatchClamp(ctx, src0, node);
        },
        .pad => {
            try dispatchPad(ctx, src0, node);
        },
        .roll => {
            try dispatchRoll(ctx, src0, node);
        },
        .cpy, .cont, .dup => {
            try dispatchCpy(ctx, src0, node);
        },
        .set_rows => {
            try dispatchSetRows(ctx, src0, src1, node);
        },
        .norm => {
            try dispatchNorm(ctx, src0, node);
        },
        .group_norm => {
            try dispatchGroupNorm(ctx, src0, node);
        },
        .rms_norm => {
            // Trace RMS_NORM fusion states
            const trace_rms = struct {
                var count: u32 = 0;
            };
            if (trace_rms.count < 20 and ctx.trace.trace_rms) {
                trace_rms.count += 1;
                const name_ptr = &node.name;
                const name_slice = std.mem.sliceTo(name_ptr, 0);
                std.debug.print("[GRAPH_RMS] #{d} node='{s}' fused_ops={d}\n", .{ trace_rms.count, name_slice, ctx.num_additional_fused_ops });
            }
            if (ctx.num_additional_fused_ops >= 2) {
                try dispatchRmsNormMulRope(ctx, cgraph, node_idx);
            } else if (ctx.num_additional_fused_ops == 1) {
                try dispatchRmsNormMul(ctx, cgraph, node_idx);
            } else {
                try dispatchRmsNorm(ctx, src0, node);
            }
        },
        .l2_norm => {
            try dispatchL2Norm(ctx, src0, node);
        },
        .unary => {
            try dispatchUnary(ctx, src0, node);
        },
        .glu => {
            try dispatchGlu(ctx, src0, src1, node);
        },
        .diag_mask_inf => {
            try dispatchDiagMaskInf(ctx, src0, node);
        },
        .soft_max => {
            if (ops.numAdditionalOpsToTopkMoeMode(@intCast(ctx.num_additional_fused_ops))) |mode| {
                switch (mode) {
                    .early_softmax_norm, .early_softmax => try dispatchTopkMoe(ctx, cgraph, node_idx),
                    .late_softmax, .count => try dispatchSoftMax(ctx, src0, src1, src2, node),
                }
            } else {
                try dispatchSoftMax(ctx, src0, src1, src2, node);
            }
        },
        .rope, .rope_back => {
            if (ctx.num_additional_fused_ops >= 2) {
                try dispatchRopeSetRows(ctx, cgraph, node_idx);
            } else {
                try dispatchRope(ctx, src0, src1, src2, node);
            }
        },
        .sum, .sum_rows => {
            try dispatchSum(ctx, src0, node);
        },
        .cumsum => {
            try dispatchCumsum(ctx, src0, node);
        },
        .solve_tri => {
            try dispatchSolveTri(ctx, src0, src1, node);
        },
        .argsort => {
            if (ops.numAdditionalOpsToTopkMoeMode(@intCast(ctx.num_additional_fused_ops))) |mode| {
                switch (mode) {
                    .late_softmax => try dispatchTopkMoe(ctx, cgraph, node_idx),
                    .early_softmax_norm, .early_softmax, .count => try dispatchArgsort(ctx, src0, node),
                }
            } else {
                try dispatchArgsort(ctx, src0, node);
            }
        },
        .mul_mat => {
            if (ctx.num_additional_fused_ops > 0) {
                try dispatchMulMatFused(ctx, cgraph, node_idx);
            } else {
                try dispatchMulMat(ctx, src0, src1, node);
            }
        },
        .mul_mat_id => {
            if (ctx.num_additional_fused_ops > 0) {
                try dispatchMulMatIdFused(ctx, cgraph, node_idx);
            } else {
                try dispatchMulMatId(ctx, src0, src1, src2, src3, node);
            }
        },
        .flash_attn_ext => {
            try dispatchFlashAttn(ctx, src0, src1, src2, src3, src4, node);
        },
        .im2col => {
            try dispatchIm2Col(ctx, src0, node);
        },
        .timestep_embedding => {
            try dispatchTimestepEmbedding(ctx, src0, node);
        },
        .pool_1d, .pool_2d => {
            try dispatchPool(ctx, src0, node);
        },
        .leaky_relu => {
            try dispatchLeakyRelu(ctx, src0, node);
        },
        .rwkv_wkv6 => {
            try dispatchRwkvWkv6(ctx, src0, src1, src2, src3, node);
        },
        .rwkv_wkv7 => {
            try dispatchRwkvWkv7(ctx, src0, src1, src2, src3, node);
        },
        .ssm_conv => {
            try dispatchSsmConv(ctx, src0, src1, node);
        },
        .ssm_scan => {
            try dispatchSsmScan(ctx, src0, src1, src2, src3, node);
        },
        .arange => {
            try dispatchArange(ctx, node);
        },
        .fill => {
            try dispatchFill(ctx, node);
        },
        .top_k => {
            try dispatchTopK(ctx, src0, node);
        },
        .tri => {
            try dispatchTri(ctx, src0, node);
        },

        else => {
            // Unsupported operation
            return GraphComputeError.UnsupportedOp;
        },
    }

    // Debug/correctness: force a global compute barrier after every dispatched node.
    // This is expensive, but helps diagnose driver/port ordering issues and can
    // mitigate cases where implicit visibility between back-to-back dispatches
    // is insufficient.
    //
    // Toggle: `GGML_VK_BARRIER_EVERY_OP=1`
    if (ctx.vk_config.barrier_every_op) {
        try insertComputeOnlyBarrier(ctx);
        // When we force barriers, we don't need to keep growing the hazard trackers.
        clearTrackedHazardState(ctx);
    }

    return true;
}

// ============================================================================
// Op Dispatch Functions
// ============================================================================
// These functions delegate to op_impl.zig for actual pipeline dispatch.
// Error conversion wraps OpError into GraphComputeError.

fn dispatchRepeat(ctx: *GraphComputeContext, src0: ?*GgmlTensor, dst: *GgmlTensor) GraphComputeError!void {
    op_impl.dispatchRepeat(ctx, src0, dst) catch |err| return mapOpError(err);
}

fn dispatchRepeatBack(ctx: *GraphComputeContext, src0: ?*GgmlTensor, dst: *GgmlTensor) GraphComputeError!void {
    op_impl.dispatchRepeatBack(ctx, src0, dst) catch |err| return mapOpError(err);
}

fn dispatchAcc(ctx: *GraphComputeContext, src0: ?*GgmlTensor, src1: ?*GgmlTensor, dst: *GgmlTensor) GraphComputeError!void {
    op_impl.dispatchAcc(ctx, src0, src1, dst) catch |err| return mapOpError(err);
}

fn dispatchGetRows(ctx: *GraphComputeContext, src0: ?*GgmlTensor, src1: ?*GgmlTensor, dst: *GgmlTensor) GraphComputeError!void {
    op_impl.dispatchGetRows(ctx, src0, src1, dst) catch |err| return mapOpError(err);
}

fn dispatchAdd(ctx: *GraphComputeContext, src0: ?*GgmlTensor, src1: ?*GgmlTensor, dst: *GgmlTensor) GraphComputeError!void {
    op_impl.dispatchAdd(ctx, src0, src1, dst) catch |err| return mapOpError(err);
}

fn dispatchMultiAdd(ctx: *GraphComputeContext, cgraph: *const ComputationGraph, node_idx: usize) GraphComputeError!void {
    // Fuses multiple consecutive ADD operations for better performance

    const num_adds = ctx.num_additional_fused_ops + 1;
    const num_srcs = num_adds + 1;

    if (num_adds < 2 or num_adds > 8) {
        // Fallback to regular add
        const node_ptr = cgraph.getNode(node_idx) orelse return GraphComputeError.InvalidGraph;
        const node: *GgmlTensor = @ptrCast(@alignCast(node_ptr));
        return dispatchAdd(ctx, node.src[0], node.src[1], node);
    }

    if (ctx.trace_ops) {
        std.log.debug("ggml_vulkan: Multi-add fusion executing {d} ADDs ({d} sources) as single kernel", .{ num_adds, num_srcs });
    }

    // Vendor keys multi_add_N by the number of chained ADD nodes, with
    // specialization constant 0 carrying the number of source tensors.
    const dev = ctx.device orelse return GraphComputeError.NoDevice;
    const registry = &dev.pipeline_registry;
    const fused_pipeline = switch (num_adds) {
        2 => registry.pipelines.pipeline_multi_add_2,
        3 => registry.pipelines.pipeline_multi_add_3,
        4 => registry.pipelines.pipeline_multi_add_4,
        5 => registry.pipelines.pipeline_multi_add_5,
        6 => registry.pipelines.pipeline_multi_add_6,
        7 => registry.pipelines.pipeline_multi_add_7,
        8 => registry.pipelines.pipeline_multi_add_8,
        else => null,
    };

    // If fused pipeline not available, fall back to individual ADDs
    if (fused_pipeline) |pipeline_ptr| {
        if (ctx.trace_ops) {
            std.log.info("ggml_vulkan: Dispatching fused multi_add_{d} shader", .{num_adds});
        }

        // Collect all input tensors and destination
        var inputs: [8]?*GgmlTensor = @as([8]?*GgmlTensor, @splat(null));
        var dst_tensor: ?*GgmlTensor = null;

        var i: usize = 0;
        while (i < num_adds) : (i += 1) {
            const node_ptr = cgraph.getNode(node_idx + i) orelse return GraphComputeError.InvalidGraph;
            const node: *GgmlTensor = @ptrCast(@alignCast(node_ptr));

            // First ADD: collect both src0 and src1
            // Subsequent ADDs: collect only src1 (src0 is previous result)
            if (i == 0) {
                inputs[0] = node.src[0];
                inputs[1] = node.src[1];
            } else {
                inputs[i + 1] = node.src[1];
            }

            // Last ADD node provides destination
            if (i == num_adds - 1) {
                dst_tensor = node;
            }
        }

        const dst = dst_tensor orelse return GraphComputeError.InvalidGraph;

        // Setup multi-input push constants
        var pc = push_constants.OpMultiAddPushConstants.init();
        pc.ne20 = @intCast(dst.dims[0]);
        pc.ne21 = @intCast(dst.dims[1]);
        pc.ne22 = @intCast(dst.dims[2]);
        pc.ne23 = @intCast(dst.dims[3]);
        // pc.num_adds = @intCast(num_adds);  // TODO: Field not in vendor struct

        // Calculate strides for each input
        const dst_type_size = op_impl.getTypeSize(op_impl.toVkType(dst.type_));
        var idx: usize = 0;
        while (idx < num_srcs) : (idx += 1) {
            if (inputs[idx]) |inp| {
                const type_size = op_impl.getTypeSize(op_impl.toVkType(inp.type_));
                // Use nb array instead of stride_a (vendor has nb[MAX_PARAMETER_COUNT][4])
                pc.nb[idx][0] = op_impl.strideInElements(inp.strides[0], type_size);
                pc.nb[idx][1] = op_impl.strideInElements(inp.strides[1], type_size);
                pc.nb[idx][2] = op_impl.strideInElements(inp.strides[2], type_size);
                pc.nb[idx][3] = op_impl.strideInElements(inp.strides[3], type_size);
            }
        }

        // Destination strides go in the last slot of nb
        const dst_idx: usize = @intCast(num_srcs);
        pc.nb[dst_idx][0] = op_impl.strideInElements(dst.strides[0], dst_type_size);
        pc.nb[dst_idx][1] = op_impl.strideInElements(dst.strides[1], dst_type_size);
        pc.nb[dst_idx][2] = op_impl.strideInElements(dst.strides[2], dst_type_size);
        pc.nb[dst_idx][3] = op_impl.strideInElements(dst.strides[3], dst_type_size);

        // Collect all input tensors (so fusion dispatch can respect view offsets)
        var input_tensors: [9]*GgmlTensor = undefined;
        var input_count: usize = 0;

        for (0..@as(usize, @intCast(num_srcs))) |tensor_idx| {
            const maybe_inp = inputs[tensor_idx];
            if (maybe_inp) |inp| {
                input_tensors[input_count] = inp;
                input_count += 1;
            } else {
                std.log.warn("Missing tensor for input {d}, falling back", .{tensor_idx});
                input_count = 0;
                break;
            }
        }

        if (input_count == num_srcs) {
            const num_elements = op_impl.tensorNElements(dst);
            const elements = op_impl.calcStandardElements(num_elements);
            const pc_bytes = std.mem.asBytes(&pc);

            if (op_impl.opDispatchMultiInput(
                ctx,
                pipeline_ptr,
                input_tensors[0..input_count],
                dst,
                pc_bytes,
                elements,
            )) |_| {
                if (ctx.trace_ops) {
                    std.log.info("✅ Fused multi_add_{d} dispatched successfully", .{num_adds});
                }
                return;
            } else |err| {
                std.log.warn("Fusion dispatch failed: {}, falling back", .{err});
            }
        }
    }

    // Fallback: execute operations separately (always correct)
    if (ctx.trace_ops) {
        std.log.debug("ggml_vulkan: Using fallback multi-add execution", .{});
    }
    var fallback_i: usize = 0;
    while (fallback_i < num_adds) : (fallback_i += 1) {
        if (fallback_i > 0) {
            try insertComputeOnlyBarrier(ctx);
        }
        const node_ptr = cgraph.getNode(node_idx + fallback_i) orelse return GraphComputeError.InvalidGraph;
        const node: *GgmlTensor = @ptrCast(@alignCast(node_ptr));
        try dispatchAdd(ctx, node.src[0], node.src[1], node);
    }
}

fn dispatchSub(ctx: *GraphComputeContext, src0: ?*GgmlTensor, src1: ?*GgmlTensor, dst: *GgmlTensor) GraphComputeError!void {
    op_impl.dispatchSub(ctx, src0, src1, dst) catch |err| return mapOpError(err);
}

fn dispatchMul(ctx: *GraphComputeContext, src0: ?*GgmlTensor, src1: ?*GgmlTensor, dst: *GgmlTensor) GraphComputeError!void {
    op_impl.dispatchMul(ctx, src0, src1, dst) catch |err| return mapOpError(err);
}

fn dispatchDiv(ctx: *GraphComputeContext, src0: ?*GgmlTensor, src1: ?*GgmlTensor, dst: *GgmlTensor) GraphComputeError!void {
    op_impl.dispatchDiv(ctx, src0, src1, dst) catch |err| return mapOpError(err);
}

fn dispatchAddId(ctx: *GraphComputeContext, src0: ?*GgmlTensor, src1: ?*GgmlTensor, src2: ?*GgmlTensor, dst: *GgmlTensor) GraphComputeError!void {
    op_impl.dispatchAddId(ctx, src0, src1, src2, dst) catch |err| return mapOpError(err);
}

fn dispatchConcat(ctx: *GraphComputeContext, src0: ?*GgmlTensor, src1: ?*GgmlTensor, dst: *GgmlTensor) GraphComputeError!void {
    op_impl.dispatchConcat(ctx, src0, src1, dst) catch |err| return mapOpError(err);
}

fn dispatchUpscale(ctx: *GraphComputeContext, src0: ?*GgmlTensor, dst: *GgmlTensor) GraphComputeError!void {
    op_impl.dispatchUpscale(ctx, src0, dst) catch |err| return mapOpError(err);
}

fn dispatchScale(ctx: *GraphComputeContext, src0: ?*GgmlTensor, dst: *GgmlTensor) GraphComputeError!void {
    op_impl.dispatchScale(ctx, src0, dst) catch |err| return mapOpError(err);
}

fn dispatchSqr(ctx: *GraphComputeContext, src0: ?*GgmlTensor, dst: *GgmlTensor) GraphComputeError!void {
    op_impl.dispatchSqr(ctx, src0, dst) catch |err| return mapOpError(err);
}

fn dispatchSqrt(ctx: *GraphComputeContext, src0: ?*GgmlTensor, dst: *GgmlTensor) GraphComputeError!void {
    op_impl.dispatchSqrt(ctx, src0, dst) catch |err| return mapOpError(err);
}

fn dispatchSin(ctx: *GraphComputeContext, src0: ?*GgmlTensor, dst: *GgmlTensor) GraphComputeError!void {
    op_impl.dispatchSin(ctx, src0, dst) catch |err| return mapOpError(err);
}

fn dispatchCos(ctx: *GraphComputeContext, src0: ?*GgmlTensor, dst: *GgmlTensor) GraphComputeError!void {
    op_impl.dispatchCos(ctx, src0, dst) catch |err| return mapOpError(err);
}

fn dispatchLog(ctx: *GraphComputeContext, src0: ?*GgmlTensor, dst: *GgmlTensor) GraphComputeError!void {
    op_impl.dispatchLog(ctx, src0, dst) catch |err| return mapOpError(err);
}

fn dispatchClamp(ctx: *GraphComputeContext, src0: ?*GgmlTensor, dst: *GgmlTensor) GraphComputeError!void {
    op_impl.dispatchClamp(ctx, src0, dst) catch |err| return mapOpError(err);
}

fn dispatchPad(ctx: *GraphComputeContext, src0: ?*GgmlTensor, dst: *GgmlTensor) GraphComputeError!void {
    op_impl.dispatchPad(ctx, src0, dst) catch |err| return mapOpError(err);
}

fn dispatchRoll(ctx: *GraphComputeContext, src0: ?*GgmlTensor, dst: *GgmlTensor) GraphComputeError!void {
    op_impl.dispatchRoll(ctx, src0, dst) catch |err| return mapOpError(err);
}

fn dispatchCpy(ctx: *GraphComputeContext, src0: ?*GgmlTensor, dst: *GgmlTensor) GraphComputeError!void {
    op_impl.dispatchCpy(ctx, src0, dst) catch |err| return mapOpError(err);
}

fn dispatchSetRows(ctx: *GraphComputeContext, src0: ?*GgmlTensor, src1: ?*GgmlTensor, dst: *GgmlTensor) GraphComputeError!void {
    op_impl.dispatchSetRows(ctx, src0, src1, dst) catch |err| return mapOpError(err);
}

fn dispatchNorm(ctx: *GraphComputeContext, src0: ?*GgmlTensor, dst: *GgmlTensor) GraphComputeError!void {
    op_impl.dispatchNorm(ctx, src0, dst) catch |err| return mapOpError(err);
}

fn dispatchGroupNorm(ctx: *GraphComputeContext, src0: ?*GgmlTensor, dst: *GgmlTensor) GraphComputeError!void {
    op_impl.dispatchGroupNorm(ctx, src0, dst) catch |err| return mapOpError(err);
}

fn dispatchRmsNorm(ctx: *GraphComputeContext, src0: ?*GgmlTensor, dst: *GgmlTensor) GraphComputeError!void {
    op_impl.dispatchRmsNorm(ctx, src0, dst) catch |err| return mapOpError(err);
}

fn dispatchRmsNormMul(ctx: *GraphComputeContext, cgraph: *const ComputationGraph, node_idx: usize) GraphComputeError!void {
    // Fuses RMS normalization with multiplication for LLaMA attention

    // Get the RMS_NORM node (current)
    const rms_ptr = cgraph.getNode(node_idx) orelse return GraphComputeError.InvalidGraph;
    const rms_node: *GgmlTensor = @ptrCast(@alignCast(rms_ptr));

    // Get the MUL node (next in sequence, already detected by fusion analysis)
    const mul_ptr = cgraph.getNode(node_idx + 1) orelse return GraphComputeError.InvalidGraph;
    const mul_node: *GgmlTensor = @ptrCast(@alignCast(mul_ptr));

    if (ctx.trace_ops) {
        std.log.debug("ggml_vulkan: RMS_NORM+MUL fusion executing as single kernel", .{});
    }

    // DEBUG: Trace fusion path selection
    const trace_rms_mul = struct {
        var checked: bool = false;
    };
    if (!trace_rms_mul.checked and ctx.trace.trace_rms_mul) {
        trace_rms_mul.checked = true;
        std.debug.print("[RMS_MUL] Entry: node_idx={d}\n", .{node_idx});
    }

    // Determine which tensor from MUL is the scale (not the RMS output)
    const rms_src = rms_node.src[0];
    const mul_src0 = mul_node.src[0];
    const mul_src1 = mul_node.src[1];

    // The scale tensor is whichever MUL input is NOT the RMS output
    const scale_tensor = if (mul_src0 == rms_node) mul_src1 else mul_src0;

    // Get fused pipeline
    const rms_dev = ctx.device orelse return GraphComputeError.NoDevice;
    const rms_registry = &rms_dev.pipeline_registry;

    // rms_norm_mul does not use add_rms partial sums; honor only disable_fusion.
    if (rms_dev.disable_fusion) {
        // Fallback: dispatch separately (below).
    } else if (rms_registry.pipelines.pipeline_rms_norm_mul) |pipeline_ptr| {
        if (ctx.trace_ops) {
            std.log.info("ggml_vulkan: Dispatching fused rms_norm_mul shader", .{});
        }

        // Setup push constants for RMS+MUL fusion
        var pc = push_constants.OpBinaryPushConstants{};
        const src0_type_size = op_impl.getTypeSize(op_impl.toVkType(rms_src.?.type_));
        const scale_type_size = op_impl.getTypeSize(op_impl.toVkType(scale_tensor.?.type_));
        const dst_type_size = op_impl.getTypeSize(op_impl.toVkType(mul_node.type_));

        pc.ne = @intCast(op_impl.tensorNElements(mul_node));
        pc.ne00 = @intCast(rms_src.?.dims[0]);
        pc.ne01 = @intCast(rms_src.?.dims[1]);
        pc.ne02 = @intCast(rms_src.?.dims[2]);
        pc.ne03 = @intCast(rms_src.?.dims[3]);

        pc.nb00 = op_impl.strideInElements(rms_src.?.strides[0], src0_type_size);
        pc.nb01 = op_impl.strideInElements(rms_src.?.strides[1], src0_type_size);
        pc.nb02 = op_impl.strideInElements(rms_src.?.strides[2], src0_type_size);
        pc.nb03 = op_impl.strideInElements(rms_src.?.strides[3], src0_type_size);

        pc.nb10 = op_impl.strideInElements(scale_tensor.?.strides[0], scale_type_size);
        pc.nb11 = op_impl.strideInElements(scale_tensor.?.strides[1], scale_type_size);
        pc.nb12 = op_impl.strideInElements(scale_tensor.?.strides[2], scale_type_size);
        pc.nb13 = op_impl.strideInElements(scale_tensor.?.strides[3], scale_type_size);

        pc.ne10 = @intCast(scale_tensor.?.dims[0]);
        pc.ne11 = @intCast(scale_tensor.?.dims[1]);
        pc.ne12 = @intCast(scale_tensor.?.dims[2]);
        pc.ne13 = @intCast(scale_tensor.?.dims[3]);

        pc.ne20 = @intCast(mul_node.dims[0]);
        pc.ne21 = @intCast(mul_node.dims[1]);
        pc.ne22 = @intCast(mul_node.dims[2]);
        pc.ne23 = @intCast(mul_node.dims[3]);

        pc.nb20 = op_impl.strideInElements(mul_node.strides[0], dst_type_size);
        pc.nb21 = op_impl.strideInElements(mul_node.strides[1], dst_type_size);
        pc.nb22 = op_impl.strideInElements(mul_node.strides[2], dst_type_size);
        pc.nb23 = op_impl.strideInElements(mul_node.strides[3], dst_type_size);

        pc.misalign_offsets = 0;
        // Vendor reads RMS epsilon from rms_node.op_params[0] (float bits)
        pc.param1 = @bitCast(rms_node.op_params[0]);
        pc.param2 = 0;
        pc.param3 = 0;

        if (rms_src) |input_t| {
            if (scale_tensor) |scale_t| {
                // Vendor rms_norm.comp mapping:
                // - Workgroups: x=nrows, y=nchannels, z=nsamples
                // - Local size: 512 threads across ncols (p.ne00)
                const nrows: u32 = @intCast(input_t.dims[1]);
                const nchannels: u32 = @intCast(input_t.dims[2]);
                const nsamples: u32 = @intCast(input_t.dims[3]);
                const elements = [3]u32{ nrows, nchannels, nsamples };

                const pc_bytes = std.mem.asBytes(&pc);

                // Vendor binding order for RMS_NORM (including rms_norm_mul_f32):
                //   { src0, src1, dst, a_buf }, where a_buf is src0 unless RMS partials are enabled.
                var desc_tensors = [_]*GgmlTensor{ input_t, scale_t, mul_node, input_t };

                if (op_impl.opDispatchWithDescriptorBuffers(
                    ctx,
                    pipeline_ptr,
                    &desc_tensors,
                    pc_bytes,
                    elements,
                )) |_| {
                    if (ctx.trace_ops) {
                        std.log.info("✅ Fused rms_norm_mul dispatched successfully", .{});
                    }
                    return;
                } else |err| {
                    const warn_once = struct {
                        var warned: bool = false;
                    };
                    if (!warn_once.warned) {
                        warn_once.warned = true;
                        std.log.warn("RMS fusion dispatch failed: {}, falling back", .{err});
                    }
                }
            }
        }
    }

    // Fallback: dispatch separately
    // DEBUG: Trace fallback path
    if (ctx.trace.trace_rms_mul) {
        std.debug.print("[RMS_MUL] Using FALLBACK path (fusion disabled or no fused pipeline)\n", .{});
        const name_ptr = &mul_node.name;
        const name_slice = std.mem.sliceTo(name_ptr, 0);
        std.debug.print("[RMS_MUL] mul_node name='{s}' dst_ptr={x}\n", .{
            name_slice, @intFromPtr(mul_node),
        });
        const scale_name_ptr = &scale_tensor.?.name;
        const scale_name_slice = std.mem.sliceTo(scale_name_ptr, 0);
        std.debug.print("[RMS_MUL] scale_tensor name='{s}' ptr={x}\n", .{
            scale_name_slice, @intFromPtr(scale_tensor.?),
        });
    }
    // DEBUG: Trace RMS_NORM input BEFORE dispatch
    const trace_pre_rms = struct {
        var checked: bool = false;
    };
    if (!trace_pre_rms.checked and ctx.trace.trace_post_mul) {
        trace_pre_rms.checked = true;
        std.debug.print("[PRE_RMS] About to dispatch RMS_NORM\n", .{});
        if (rms_src) |src| {
            const src_name_ptr = &src.name;
            const src_name_slice = std.mem.sliceTo(src_name_ptr, 0);
            std.debug.print("[PRE_RMS] src name='{s}' type={d} op={d} dims=[{d},{d},{d},{d}]\n", .{
                src_name_slice, @backingInt(src.type_), @backingInt(src.op), src.dims[0], src.dims[1], src.dims[2], src.dims[3],
            });
            // Print what produces this tensor
            if (src.src[0]) |parent0| {
                const p0_name = std.mem.sliceTo(&parent0.name, 0);
                std.debug.print("[PRE_RMS] src.src[0] name='{s}' op={d} type={d}\n", .{
                    p0_name, @backingInt(parent0.op), @backingInt(parent0.type_),
                });
            }
            // Read input buffer
            if (buffer_context.getGlobalContext()) |buf_ctx| {
                if (buf_ctx.getTensorBuffer(src)) |buf| {
                    const offset = buf_ctx.getTensorOffset(src);
                    var readback: [16]u8 align(4) = undefined;
                    buffer.bufferRead(buf, offset, &readback, 16) catch {
                        std.debug.print("[PRE_RMS] Failed to read src buffer\n", .{});
                        return GraphComputeError.SyncFailed;
                    };
                    const floats: *const [4]f32 = @ptrCast(&readback);
                    std.debug.print("[PRE_RMS] src data: [{d:.6}, {d:.6}, {d:.6}, {d:.6}]\n", .{
                        floats[0], floats[1], floats[2], floats[3],
                    });
                } else {
                    std.debug.print("[PRE_RMS] src has NO buffer!\n", .{});
                }
            }
        } else {
            std.debug.print("[PRE_RMS] src is NULL!\n", .{});
        }
        // Also print rms_node info
        const rms_name_ptr = &rms_node.name;
        const rms_name_slice = std.mem.sliceTo(rms_name_ptr, 0);
        std.debug.print("[PRE_RMS] dst name='{s}' type={d} dims=[{d},{d},{d},{d}]\n", .{
            rms_name_slice, @backingInt(rms_node.type_), rms_node.dims[0], rms_node.dims[1], rms_node.dims[2], rms_node.dims[3],
        });
    }
    try dispatchRmsNorm(ctx, rms_src, rms_node);

    // CRITICAL: Insert a memory barrier between RMS_NORM and MUL dispatches.
    // On Intel Mesa (and potentially other drivers), there's no implicit execution
    // ordering guarantee between dispatches in the same command buffer.
    // Without this barrier, MUL may read uninitialized/stale data from the RMS output.
    try insertComputeOnlyBarrier(ctx);

    // DEBUG: Trace RMS_NORM output BEFORE MUL
    const trace_post_rms = struct {
        var checked: bool = false;
    };
    if (!trace_post_rms.checked and ctx.trace.trace_post_mul) {
        trace_post_rms.checked = true;
        // Sync GPU to ensure RMS_NORM is complete
        const vk_dev = ctx.device orelse return GraphComputeError.NoDevice;
        const vkd = vk_dev.vkd orelse return GraphComputeError.NoDevice;
        context_mod.deviceWaitIdleSerializedWithMutex(&vk_dev.queue_api_mutex, vkd, vk_dev.device) catch |err| return logAndMapSyncError("debug_check.deviceWaitIdle", err);
        std.debug.print("[POST_RMS] (after deviceWaitIdle)\n", .{});
        // Read rms_node buffer
        if (buffer_context.getGlobalContext()) |buf_ctx| {
            if (buf_ctx.getTensorBuffer(rms_node)) |buf| {
                const offset = buf_ctx.getTensorOffset(rms_node);
                var readback: [16]u8 align(4) = undefined;
                buffer.bufferRead(buf, offset, &readback, 16) catch {
                    std.debug.print("[POST_RMS] Failed to read rms_node buffer\n", .{});
                    return GraphComputeError.SyncFailed;
                };
                const floats: *const [4]f32 = @ptrCast(&readback);
                std.debug.print("[POST_RMS] rms_node output: [{d:.6}, {d:.6}, {d:.6}, {d:.6}]\n", .{
                    floats[0], floats[1], floats[2], floats[3],
                });
            }
        }
    }

    try dispatchMul(ctx, rms_node, scale_tensor, mul_node);

    // DEBUG: Trace buffer contents AFTER MUL dispatch (before sync)
    const trace_post_mul = struct {
        var checked: bool = false;
    };
    if (!trace_post_mul.checked and ctx.trace.trace_post_mul) {
        trace_post_mul.checked = true;
        // Read back buffers AFTER dispatch (but before full graph sync)
        if (buffer_context.getGlobalContext()) |buf_ctx| {
            // RMS_NORM output (MUL src0)
            if (buf_ctx.getTensorBuffer(rms_node)) |buf| {
                const offset = buf_ctx.getTensorOffset(rms_node);
                var readback: [16]u8 align(4) = undefined;
                buffer.bufferRead(buf, offset, &readback, 16) catch {
                    std.debug.print("[POST_MUL] Failed to read rms_node buffer\n", .{});
                    return GraphComputeError.SyncFailed;
                };
                const floats: *const [4]f32 = @ptrCast(&readback);
                std.debug.print("[POST_MUL] rms_node (MUL src0): [{d:.6}, {d:.6}, {d:.6}, {d:.6}]\n", .{
                    floats[0], floats[1], floats[2], floats[3],
                });
            }
            // Scale tensor (MUL src1)
            if (scale_tensor) |st| {
                if (buf_ctx.getTensorBuffer(st)) |buf| {
                    const offset = buf_ctx.getTensorOffset(st);
                    var readback: [16]u8 align(4) = undefined;
                    buffer.bufferRead(buf, offset, &readback, 16) catch {
                        std.debug.print("[POST_MUL] Failed to read scale_tensor buffer\n", .{});
                        return GraphComputeError.SyncFailed;
                    };
                    const floats: *const [4]f32 = @ptrCast(&readback);
                    std.debug.print("[POST_MUL] scale_tensor (MUL src1): [{d:.6}, {d:.6}, {d:.6}, {d:.6}]\n", .{
                        floats[0], floats[1], floats[2], floats[3],
                    });
                }
            }
            // MUL output
            if (buf_ctx.getTensorBuffer(mul_node)) |buf| {
                const offset = buf_ctx.getTensorOffset(mul_node);
                var readback: [16]u8 align(4) = undefined;
                buffer.bufferRead(buf, offset, &readback, 16) catch {
                    std.debug.print("[POST_MUL] Failed to read mul_node buffer\n", .{});
                    return GraphComputeError.SyncFailed;
                };
                const floats: *const [4]f32 = @ptrCast(&readback);
                std.debug.print("[POST_MUL] mul_node (MUL dst): [{d:.6}, {d:.6}, {d:.6}, {d:.6}]\n", .{
                    floats[0], floats[1], floats[2], floats[3],
                });
            }
        }
    }

    // Mark that we've consumed the MUL node
    // Graph traversal should skip it (handled by caller via num_additional_fused_ops)
}

fn dispatchRmsNormMulRopeFallback(
    ctx: *GraphComputeContext,
    rms_node: *GgmlTensor,
    mul_node: *GgmlTensor,
    scale_tensor: ?*GgmlTensor,
    rope_node: *GgmlTensor,
) GraphComputeError!void {
    try dispatchRmsNorm(ctx, rms_node.src[0], rms_node);
    try insertComputeOnlyBarrier(ctx);
    try dispatchMul(ctx, rms_node, scale_tensor, mul_node);
    try insertComputeOnlyBarrier(ctx);
    try dispatchRope(ctx, mul_node, rope_node.src[1], rope_node.src[2], rope_node);
}

fn dispatchRmsNormMulRope(ctx: *GraphComputeContext, cgraph: *const ComputationGraph, node_idx: usize) GraphComputeError!void {
    // Most complex fusion: combines normalization, multiplication, and position embedding

    // DEBUG: Trace if fused path is entered
    if (ctx.trace.trace_rope_pc) {
        std.debug.print("[FUSED_RMS_MUL_ROPE] Entering fused dispatch\n", .{});
    }

    const rms_ptr = cgraph.getNode(node_idx + 0) orelse return GraphComputeError.InvalidGraph;
    const mul_ptr = cgraph.getNode(node_idx + 1) orelse return GraphComputeError.InvalidGraph;
    const rope_ptr = cgraph.getNode(node_idx + 2) orelse return GraphComputeError.InvalidGraph;

    const rms_node: *GgmlTensor = @ptrCast(@alignCast(rms_ptr));
    const mul_node: *GgmlTensor = @ptrCast(@alignCast(mul_ptr));
    const rope_node: *GgmlTensor = @ptrCast(@alignCast(rope_ptr));

    // Get scale tensor (from MUL, not the RMS output)
    const mul_src0 = mul_node.src[0];
    const mul_src1 = mul_node.src[1];
    const scale_tensor = if (mul_src0 == rms_node) mul_src1 else mul_src0;

    // Determine ROPE mode to select appropriate fused shader
    const mode_int = rope_node.op_params[2];
    const mode = fusion.RopeType.fromInt(mode_int) orelse {
        std.log.warn("ggml_vulkan: Unknown ROPE mode {d}, falling back to unfused", .{mode_int});
        return dispatchRmsNormMulRopeFallback(ctx, rms_node, mul_node, scale_tensor, rope_node);
    };

    if (mode == .normal) {
        if (ctx.trace_ops) {
            std.log.debug("ggml_vulkan: RMS_NORM+MUL+ROPE (NORMAL) fusion executing as single kernel", .{});
        }
    } else if (mode == .neox) {
        if (ctx.trace_ops) {
            std.log.debug("ggml_vulkan: RMS_NORM+MUL+ROPE (NEOX) fusion executing as single kernel", .{});
        }
    } else {
        // Unsupported mode, fall back
        std.log.warn("ggml_vulkan: ROPE mode {any} not supported for fusion, falling back", .{mode});
        return dispatchRmsNormMulRopeFallback(ctx, rms_node, mul_node, scale_tensor, rope_node);
    }

    // Get mode-specific fused pipeline
    const dev = ctx.device orelse return GraphComputeError.NoDevice;
    if (dev.disable_fusion) {
        return dispatchRmsNormMulRopeFallback(ctx, rms_node, mul_node, scale_tensor, rope_node);
    }
    const registry = &dev.pipeline_registry;
    const fused_pipeline = if (mode == .normal)
        registry.pipelines.pipeline_rms_norm_mul_rope_norm
    else
        registry.pipelines.pipeline_rms_norm_mul_rope_neox;

    // If fused pipeline available, dispatch fused kernel
    if (fused_pipeline) |pipeline_ptr| {
        // Collect input tensors: RMS input, scale weights, position IDs
        const rms_src = rms_node.src[0] orelse {
            std.log.warn("ggml_vulkan: RMS_NORM+MUL+ROPE fusion missing RMS input, falling back", .{});
            return dispatchRmsNormMulRopeFallback(ctx, rms_node, mul_node, scale_tensor, rope_node);
        };

        const pos_tensor = rope_node.src[1] orelse {
            std.log.warn("ggml_vulkan: RMS_NORM+MUL+ROPE fusion missing position tensor, falling back", .{});
            return dispatchRmsNormMulRopeFallback(ctx, rms_node, mul_node, scale_tensor, rope_node);
        };

        const ff_tensor = rope_node.src[2];

        const scale_t = scale_tensor orelse {
            std.log.warn("ggml_vulkan: RMS_NORM+MUL+ROPE fusion missing scale tensor, falling back", .{});
            return dispatchRmsNormMulRopeFallback(ctx, rms_node, mul_node, scale_tensor, rope_node);
        };

        const ff_t = if (ff_tensor) |ff_ptr| ff_ptr else pos_tensor;

        // Setup push constants with RMS epsilon and ROPE parameters.
        // Vendor builds the binary push constants against the intermediate MUL
        // output, not the final ROPE destination.
        var pc = push_constants.OpRmsNormMulRopePushConstants{};

        // Binary part (RMS + MUL dims/strides)
        const src0_type_size = op_impl.getTypeSize(op_impl.toVkType(rms_src.type_));
        const scale_type_size = op_impl.getTypeSize(op_impl.toVkType(scale_tensor.?.type_));
        const mul_type_size = op_impl.getTypeSize(op_impl.toVkType(mul_node.type_));

        pc.bin.ne = @intCast(op_impl.tensorNElements(rms_src));
        pc.bin.ne00 = @intCast(rms_src.dims[0]);
        pc.bin.ne01 = @intCast(rms_src.dims[1]);
        pc.bin.ne02 = @intCast(rms_src.dims[2]);
        pc.bin.ne03 = @intCast(rms_src.dims[3]);
        pc.bin.nb00 = op_impl.strideInElements(rms_src.strides[0], src0_type_size);
        pc.bin.nb01 = op_impl.strideInElements(rms_src.strides[1], src0_type_size);
        pc.bin.nb02 = op_impl.strideInElements(rms_src.strides[2], src0_type_size);
        pc.bin.nb03 = op_impl.strideInElements(rms_src.strides[3], src0_type_size);

        pc.bin.ne10 = @intCast(scale_tensor.?.dims[0]);
        pc.bin.ne11 = @intCast(scale_tensor.?.dims[1]);
        pc.bin.ne12 = @intCast(scale_tensor.?.dims[2]);
        pc.bin.ne13 = @intCast(scale_tensor.?.dims[3]);
        pc.bin.nb10 = op_impl.strideInElements(scale_tensor.?.strides[0], scale_type_size);
        pc.bin.nb11 = op_impl.strideInElements(scale_tensor.?.strides[1], scale_type_size);
        pc.bin.nb12 = op_impl.strideInElements(scale_tensor.?.strides[2], scale_type_size);
        pc.bin.nb13 = op_impl.strideInElements(scale_tensor.?.strides[3], scale_type_size);

        pc.bin.ne20 = @intCast(mul_node.dims[0]);
        pc.bin.ne21 = @intCast(mul_node.dims[1]);
        pc.bin.ne22 = @intCast(mul_node.dims[2]);
        pc.bin.ne23 = @intCast(mul_node.dims[3]);
        pc.bin.nb20 = op_impl.strideInElements(mul_node.strides[0], mul_type_size);
        pc.bin.nb21 = op_impl.strideInElements(mul_node.strides[1], mul_type_size);
        pc.bin.nb22 = op_impl.strideInElements(mul_node.strides[2], mul_type_size);
        pc.bin.nb23 = op_impl.strideInElements(mul_node.strides[3], mul_type_size);

        pc.bin.misalign_offsets = 0;
        // Vendor parity: RMS epsilon is stored in the RMS_NORM node op_params[0].
        pc.bin.param1 = @bitCast(rms_node.op_params[0]);
        pc.bin.param2 = 0;
        pc.bin.param3 = 0;

        // ROPE part
        // Keep the ROPE constants fully populated (p_delta_rows, YaRN params, etc.).
        pc.rope = op_impl.makeRopePushConstants(mul_node, rope_node, ff_tensor != null, false, 0);

        // DEBUG: Trace RoPE push constants for position indexing bug
        if (ctx.trace.trace_rope_pc) {
            const trace_rope_pc = struct {
                var printed: bool = false;
            };
            if (!trace_rope_pc.printed) {
                trace_rope_pc.printed = true;
                std.debug.print("[ROPE_PC] rms_src.dims=[{},{},{},{}] p_delta_rows={} ncols={}\n", .{
                    rms_src.dims[0],      rms_src.dims[1], rms_src.dims[2], rms_src.dims[3],
                    pc.rope.p_delta_rows, pc.rope.ncols,
                });
            }
        }

        const trace_qk_norm = struct {
            var printed: bool = false;
        };
        if (!trace_qk_norm.printed and ctx.trace.trace_qk_norm) {
            trace_qk_norm.printed = true;
            const eps: f32 = pc.bin.param1;
            std.debug.print(
                "[QK_NORM] fused_rms_mul_rope: rms_src dims=[{d},{d},{d},{d}] type={d} scale dims=[{d},{d},{d},{d}] type={d} eps={d:.8}\n",
                .{
                    rms_src.dims[0], rms_src.dims[1], rms_src.dims[2], rms_src.dims[3], @backingInt(rms_src.type_),
                    scale_t.dims[0], scale_t.dims[1], scale_t.dims[2], scale_t.dims[3], @backingInt(scale_t.type_),
                    eps,
                },
            );
            std.debug.print(
                "[QK_NORM] rope: mode={d} n_dims={d} n_ctx_orig={d} freq_base={d:.1} freq_scale={d:.6} ext_factor={d:.6} attn_factor={d:.6} corr_dims=[{d:.2},{d:.2}] theta_scale={d:.8}\n",
                .{
                    @as(i32, @bitCast(pc.rope.rope_mode)),
                    pc.rope.n_dims,
                    @as(i32, @intCast(rope_node.op_params[4])),
                    pc.rope.freq_base,
                    pc.rope.freq_scale,
                    pc.rope.ext_factor,
                    pc.rope.attn_factor,
                    pc.rope.corr_dims[0],
                    pc.rope.corr_dims[1],
                    pc.rope.theta_scale,
                },
            );
        }

        const pc_bytes = std.mem.asBytes(&pc);

        // Vendor rms_norm.comp mapping:
        // - Workgroups: x=nrows, y=nchannels, z=nsamples
        const nrows: u32 = @intCast(rms_src.dims[1]);
        const nchannels: u32 = @intCast(rms_src.dims[2]);
        const nsamples: u32 = @intCast(rms_src.dims[3]);
        const elements = [3]u32{ nrows, nchannels, nsamples };

        // Vendor RMS_NORM_MUL_ROPE bindings (ggml-vulkan.cpp):
        // 0=rms->src[0], 1=other_src (mul non-rms input), 2=unused (points to src[0]), 3=pos, 4=ff, 5=dst, 6=indices (set_rows; unused here)
        var desc_tensors = [_]*GgmlTensor{ rms_src, scale_t, rms_src, pos_tensor, ff_t, rope_node, rms_src };

        // Dispatch fused 3-op kernel
        op_impl.opDispatchWithDescriptorBuffers(ctx, pipeline_ptr, &desc_tensors, pc_bytes, elements) catch |err| {
            std.log.warn("ggml_vulkan: RMS+MUL+ROPE fusion dispatch failed: {}, falling back", .{err});
            return dispatchRmsNormMulRopeFallback(ctx, rms_node, mul_node, scale_tensor, rope_node);
        };

        if (ctx.trace_ops) {
            std.log.info("✅ Fused rms_norm_mul_rope_{s} dispatched successfully", .{if (mode == .normal) "norm" else "neox"});
        }
        return; // Success - skip fallback
    }

    // Fallback: dispatch separately with barriers between operations
    return dispatchRmsNormMulRopeFallback(ctx, rms_node, mul_node, scale_tensor, rope_node);

    // Mark that we've consumed 3 nodes total
    // Graph traversal skips MUL and ROPE (handled by caller)
}

fn dispatchL2Norm(ctx: *GraphComputeContext, src0: ?*GgmlTensor, dst: *GgmlTensor) GraphComputeError!void {
    op_impl.dispatchL2Norm(ctx, src0, dst) catch |err| return mapOpError(err);
}

fn dispatchUnary(ctx: *GraphComputeContext, src0: ?*GgmlTensor, dst: *GgmlTensor) GraphComputeError!void {
    op_impl.dispatchUnary(ctx, src0, dst) catch |err| return mapOpError(err);
}

fn dispatchGlu(ctx: *GraphComputeContext, src0: ?*GgmlTensor, src1: ?*GgmlTensor, dst: *GgmlTensor) GraphComputeError!void {
    op_impl.dispatchGlu(ctx, src0, src1, dst) catch |err| return mapOpError(err);
}

fn dispatchDiagMaskInf(ctx: *GraphComputeContext, src0: ?*GgmlTensor, dst: *GgmlTensor) GraphComputeError!void {
    op_impl.dispatchDiagMaskInf(ctx, src0, dst) catch |err| return mapOpError(err);
}

fn dispatchSoftMax(ctx: *GraphComputeContext, src0: ?*GgmlTensor, src1: ?*GgmlTensor, src2: ?*GgmlTensor, dst: *GgmlTensor) GraphComputeError!void {
    op_impl.dispatchSoftMax(ctx, src0, src1, src2, dst) catch |err| return mapOpError(err);
}

fn dispatchRope(ctx: *GraphComputeContext, src0: ?*GgmlTensor, src1: ?*GgmlTensor, src2: ?*GgmlTensor, dst: *GgmlTensor) GraphComputeError!void {
    op_impl.dispatchRope(ctx, src0, src1, src2, dst) catch |err| return mapOpError(err);
}

fn dispatchRopeSetRows(ctx: *GraphComputeContext, cgraph: *const ComputationGraph, node_idx: usize) GraphComputeError!void {
    // Fuses position embedding with row setting for KV cache updates

    const rope_ptr = cgraph.getNode(node_idx + 0) orelse return GraphComputeError.InvalidGraph;
    const view_ptr = cgraph.getNode(node_idx + 1) orelse return GraphComputeError.InvalidGraph; // VIEW node
    const set_rows_ptr = cgraph.getNode(node_idx + 2) orelse return GraphComputeError.InvalidGraph;

    const rope_node: *GgmlTensor = @ptrCast(@alignCast(rope_ptr));
    const view_node: *GgmlTensor = @ptrCast(@alignCast(view_ptr));
    const set_rows_node: *GgmlTensor = @ptrCast(@alignCast(set_rows_ptr));

    if (ctx.trace_ops) {
        std.log.debug("ggml_vulkan: ROPE+VIEW+SET_ROWS fusion executing as single kernel", .{});
    }

    // Get ROPE mode
    const mode_int = rope_node.op_params[2];
    const mode = fusion.RopeType.fromInt(mode_int) orelse {
        std.log.warn("ggml_vulkan: Unknown ROPE mode {d} in fusion, falling back", .{mode_int});
        try dispatchRope(ctx, rope_node.src[0], rope_node.src[1], rope_node.src[2], rope_node);
        try dispatchSetRows(ctx, set_rows_node.src[0], set_rows_node.src[1], set_rows_node);
        return;
    };

    if (mode != .normal and mode != .neox) {
        std.log.warn("ggml_vulkan: ROPE mode {any} not supported for SET_ROWS fusion", .{mode});
        try dispatchRope(ctx, rope_node.src[0], rope_node.src[1], rope_node.src[2], rope_node);
        try dispatchSetRows(ctx, set_rows_node.src[0], set_rows_node.src[1], set_rows_node);
        return;
    }

    // Get fused ROPE+SET_ROWS pipeline
    const dev = ctx.device orelse return GraphComputeError.NoDevice;
    const registry = &dev.pipeline_registry;
    const fused_pipeline = registry.pipelines.pipeline_rope_set_rows;

    // If fused pipeline available, dispatch fused kernel
    if (fused_pipeline) |pipeline_ptr| {
        // Collect input tensors: ROPE input, position IDs, row indices
        const rope_src = rope_node.src[0] orelse {
            std.log.warn("ggml_vulkan: ROPE+SET_ROWS fusion missing ROPE input, falling back", .{});
            try dispatchRope(ctx, rope_node.src[0], rope_node.src[1], rope_node.src[2], rope_node);
            try dispatchSetRows(ctx, view_node, set_rows_node.src[1], set_rows_node);
            return;
        };

        const pos_tensor = rope_node.src[1] orelse {
            std.log.warn("ggml_vulkan: ROPE+SET_ROWS fusion missing position tensor, falling back", .{});
            try dispatchRope(ctx, rope_node.src[0], rope_node.src[1], rope_node.src[2], rope_node);
            try dispatchSetRows(ctx, view_node, set_rows_node.src[1], set_rows_node);
            return;
        };

        const row_indices = set_rows_node.src[1] orelse {
            std.log.warn("ggml_vulkan: ROPE+SET_ROWS fusion missing row indices, falling back", .{});
            try dispatchRope(ctx, rope_node.src[0], rope_node.src[1], rope_node.src[2], rope_node);
            try dispatchSetRows(ctx, view_node, set_rows_node.src[1], set_rows_node);
            return;
        };

        const ff_tensor = rope_node.src[2];
        const ff_t = if (ff_tensor) |ff_ptr| ff_ptr else pos_tensor;

        const dst_type_size = op_impl.getTypeSize(op_impl.toVkType(set_rows_node.type_));
        const set_rows_stride: u32 = @intCast(op_impl.strideInElements(set_rows_node.strides[1], dst_type_size));

        // Setup push constants with full ROPE parameters + SET_ROWS stride.
        // This must match shader expectations in `rope_params.glsl`/`rope_funcs.glsl`.
        var pc = op_impl.makeRopePushConstants(rope_src, rope_node, ff_tensor != null, false, set_rows_stride);

        const pc_bytes = std.mem.asBytes(&pc);

        // Match vendor ROPE mapping (x=nrows(src0), y=ncols)
        const nrows_u64: u64 = @intCast(rope_src.dims[1] * rope_src.dims[2] * rope_src.dims[3]);
        const ncols_u64: u64 = @intCast(rope_src.dims[0]);
        const elements = [3]u32{ @intCast(nrows_u64), @intCast(ncols_u64), 1 };

        // Vendor rope_head.glsl bindings:
        // 0=data, 1=pos, 2=ff, 3=dst, 4=indices
        var desc_tensors = [_]*GgmlTensor{ rope_src, pos_tensor, ff_t, set_rows_node, row_indices };

        // Correctness: `rope_set_rows` writes sparsely into the KV cache. Ensure the destination
        // buffer is cleared once so unwritten regions behave as zero (Vulkan allocations are
        // not guaranteed to be zero-initialized).
        op_impl.ensureSparseDstClearedOnce(ctx, set_rows_node) catch |err| return mapOpError(err);

        // Dispatch fused ROPE+SET_ROWS kernel
        op_impl.opDispatchWithDescriptorBuffers(ctx, pipeline_ptr, &desc_tensors, pc_bytes, elements) catch |err| {
            std.log.warn("ggml_vulkan: ROPE+SET_ROWS fusion dispatch failed: {}, falling back", .{err});
            try dispatchRope(ctx, rope_node.src[0], rope_node.src[1], rope_node.src[2], rope_node);
            try dispatchSetRows(ctx, view_node, set_rows_node.src[1], set_rows_node);
            return;
        };

        if (ctx.trace_ops) {
            std.log.info("✅ Fused rope_set_rows dispatched successfully (mode: {s})", .{@tagName(mode)});
        }
        return; // Success - skip fallback
    }

    // Fallback: dispatch separately with barrier between operations
    try dispatchRope(ctx, rope_node.src[0], rope_node.src[1], rope_node.src[2], rope_node);

    // Barrier: ROPE output -> SET_ROWS input
    try insertComputeOnlyBarrier(ctx);

    // VIEW is effectively a no-op - just changes tensor shape/stride interpretation
    try dispatchSetRows(ctx, view_node, set_rows_node.src[1], set_rows_node);

    // Mark that we've consumed 3 nodes (ROPE + VIEW + SET_ROWS)
    // Graph traversal handles skip via num_additional_fused_ops
}

fn dispatchSum(ctx: *GraphComputeContext, src0: ?*GgmlTensor, dst: *GgmlTensor) GraphComputeError!void {
    op_impl.dispatchSum(ctx, src0, dst) catch |err| return mapOpError(err);
}

fn dispatchCumsum(ctx: *GraphComputeContext, src0: ?*GgmlTensor, dst: *GgmlTensor) GraphComputeError!void {
    op_impl.dispatchCumsum(ctx, src0, dst) catch |err| return mapOpError(err);
}

fn dispatchSolveTri(ctx: *GraphComputeContext, src0: ?*GgmlTensor, src1: ?*GgmlTensor, dst: *GgmlTensor) GraphComputeError!void {
    op_impl.dispatchSolveTri(ctx, src0, src1, dst) catch |err| return mapOpError(err);
}

fn dispatchTopkMoe(ctx: *GraphComputeContext, cgraph: *const ComputationGraph, node_idx: usize) GraphComputeError!void {
    const mode = ops.numAdditionalOpsToTopkMoeMode(@intCast(ctx.num_additional_fused_ops)) orelse {
        return GraphComputeError.InvalidGraph;
    };

    const base_ptr = cgraph.getNode(node_idx) orelse return GraphComputeError.InvalidGraph;
    const base_node: *GgmlTensor = @ptrCast(@alignCast(base_ptr));
    const logits = base_node.src[0] orelse return GraphComputeError.InvalidGraph;
    const dev = ctx.device orelse return GraphComputeError.NoDevice;
    const registry = &dev.pipeline_registry;

    const weights_idx = switch (mode) {
        .early_softmax_norm => node_idx + 9,
        .early_softmax => node_idx + 4,
        .late_softmax => node_idx + 5,
        .count => return GraphComputeError.InvalidGraph,
    };
    const ids_idx = switch (mode) {
        .late_softmax => node_idx + 1,
        else => node_idx + 3,
    };

    const weights_ptr = cgraph.getNode(weights_idx) orelse return GraphComputeError.InvalidGraph;
    const ids_ptr = cgraph.getNode(ids_idx) orelse return GraphComputeError.InvalidGraph;
    const weights: *GgmlTensor = @ptrCast(@alignCast(weights_ptr));
    const ids: *GgmlTensor = @ptrCast(@alignCast(ids_ptr));

    if (logits.type_ != .F32 or weights.type_ != .F32 or ids.type_ != .I32) {
        return GraphComputeError.DispatchFailed;
    }

    const n_experts: u32 = @intCast(logits.dims[0]);
    if (!std.math.isPowerOfTwo(n_experts)) {
        return GraphComputeError.DispatchFailed;
    }

    const pipeline_idx = std.math.log2_int(u32, n_experts);
    const pipeline_ptr = registry.getOrCreateTopkMoePipeline(pipeline_idx, mode) orelse {
        return GraphComputeError.DispatchFailed;
    };

    var pc = push_constants.OpTopkMoePushConstants{
        .n_rows = @intCast(logits.dims[1]),
        .n_expert_used = @intCast(weights.dims[1]),
    };

    if (mode == .early_softmax_norm) {
        const clamp_ptr = cgraph.getNode(node_idx + 7) orelse return GraphComputeError.InvalidGraph;
        const clamp_node: *GgmlTensor = @ptrCast(@alignCast(clamp_ptr));
        pc.clamp_min = @as(f32, @bitCast(clamp_node.op_params[0]));
        pc.clamp_max = @as(f32, @bitCast(clamp_node.op_params[1]));
    }

    const descriptor_infos = [_]vk.DescriptorBufferInfo{
        op_impl.getBufferInfo(logits, dev),
        op_impl.getBufferInfo(weights, dev),
        op_impl.getBufferInfo(ids, dev),
    };
    const rows_per_block: u32 = 4;
    const elements = [3]u32{ (pc.n_rows + rows_per_block - 1) / rows_per_block, 1, 1 };

    op_impl.dispatchPipeline(ctx, pipeline_ptr, &descriptor_infos, std.mem.asBytes(&pc), elements) catch |err| {
        return mapOpError(err);
    };
}

fn dispatchArgsort(ctx: *GraphComputeContext, src0: ?*GgmlTensor, dst: *GgmlTensor) GraphComputeError!void {
    op_impl.dispatchArgsort(ctx, src0, dst) catch |err| return mapOpError(err);
}

fn dispatchMulMat(ctx: *GraphComputeContext, src0: ?*GgmlTensor, src1: ?*GgmlTensor, dst: *GgmlTensor) GraphComputeError!void {
    op_impl.dispatchMulMat(ctx, src0, src1, dst) catch |err| return mapOpError(err);
}

fn dispatchMulMatFused(ctx: *GraphComputeContext, cgraph: *const ComputationGraph, node_idx: usize) GraphComputeError!void {
    // Fuses matrix multiplication with subsequent ADD or MUL operation

    const mm_ptr = cgraph.getNode(node_idx) orelse return GraphComputeError.InvalidGraph;
    const mm_node: *GgmlTensor = @ptrCast(@alignCast(mm_ptr));

    if (ctx.num_additional_fused_ops == 0) {
        // No fusion, just regular matmul
        return dispatchMulMat(ctx, mm_node.src[0], mm_node.src[1], mm_node);
    }

    // Fused op is at node_idx + 1 (typically ADD or MUL after matmul)
    const fused_ptr = cgraph.getNode(node_idx + 1) orelse return GraphComputeError.InvalidGraph;
    const fused_node: *GgmlTensor = @ptrCast(@alignCast(fused_ptr));

    const fusion_type = if (@backingInt(fused_node.op) == @backingInt(types.ggml_op.ADD))
        "ADD"
    else if (@backingInt(fused_node.op) == @backingInt(types.ggml_op.MUL))
        "MUL"
    else
        "UNKNOWN";

    if (ctx.trace_ops) {
        std.log.debug("ggml_vulkan: MUL_MAT+{s} fusion executing", .{fusion_type});
    }

    // Determine which tensor from the fused op is the bias/scale (not the matmul output)
    const fused_src0 = fused_node.src[0];
    const fused_src1 = fused_node.src[1];
    const bias_or_scale = if (fused_src0 == mm_node) fused_src1 else fused_src0;

    // TODO: Fused matmul pipelines not yet implemented
    // Get fused matmul pipeline (basic fusion, variant selection would be based on matrix size)
    // const dev = ctx.device orelse return GraphComputeError.NoDevice;
    // const registry = &dev.pipeline_registry;
    // const fused_pipeline = if (@intFromEnum(fused_node.op) == @intFromEnum(types.ggml_op.ADD))
    //     registry.pipeline_mul_mat_add // MATMUL + ADD (bias)
    // else if (@intFromEnum(fused_node.op) == @intFromEnum(types.ggml_op.MUL))
    //     registry.pipeline_mul_mat_mul // MATMUL + MUL (scale)
    // else
    //     null;

    // Fallback: dispatch separate ops until fused pipelines are implemented
    try dispatchMulMat(ctx, mm_node.src[0], mm_node.src[1], mm_node);

    // Barrier: MUL_MAT output -> ADD/MUL input
    try insertComputeOnlyBarrier(ctx);

    if (@backingInt(fused_node.op) == @backingInt(types.ggml_op.ADD)) {
        try dispatchAdd(ctx, mm_node, bias_or_scale, fused_node);
    } else if (@backingInt(fused_node.op) == @backingInt(types.ggml_op.MUL)) {
        try dispatchMul(ctx, mm_node, bias_or_scale, fused_node);
    }
    // Mark that we've consumed the fused node
    // Graph traversal handles skip via num_additional_fused_ops
}

fn dispatchMulMatId(ctx: *GraphComputeContext, src0: ?*GgmlTensor, src1: ?*GgmlTensor, src2: ?*GgmlTensor, src3: ?*GgmlTensor, dst: *GgmlTensor) GraphComputeError!void {
    op_impl.dispatchMulMatId(ctx, src0, src1, src2, src3, dst) catch |err| return mapOpError(err);
}

fn dispatchMulMatIdFused(ctx: *GraphComputeContext, cgraph: *const ComputationGraph, node_idx: usize) GraphComputeError!void {
    op_impl.dispatchMulMatIdFused(ctx, cgraph, node_idx) catch |err| return mapOpError(err);
}

fn dispatchFlashAttn(ctx: *GraphComputeContext, src0: ?*GgmlTensor, src1: ?*GgmlTensor, src2: ?*GgmlTensor, src3: ?*GgmlTensor, src4: ?*GgmlTensor, dst: *GgmlTensor) GraphComputeError!void {
    op_impl.dispatchFlashAttn(ctx, src0, src1, src2, src3, src4, dst) catch |err| return mapOpError(err);
}

fn dispatchIm2Col(ctx: *GraphComputeContext, src0: ?*GgmlTensor, dst: *GgmlTensor) GraphComputeError!void {
    op_impl.dispatchIm2Col(ctx, src0, dst) catch |err| return mapOpError(err);
}

fn dispatchTimestepEmbedding(ctx: *GraphComputeContext, src0: ?*GgmlTensor, dst: *GgmlTensor) GraphComputeError!void {
    op_impl.dispatchTimestepEmbedding(ctx, src0, dst) catch |err| return mapOpError(err);
}

fn dispatchPool(ctx: *GraphComputeContext, src0: ?*GgmlTensor, dst: *GgmlTensor) GraphComputeError!void {
    op_impl.dispatchPool(ctx, src0, dst) catch |err| return mapOpError(err);
}

fn dispatchLeakyRelu(ctx: *GraphComputeContext, src0: ?*GgmlTensor, dst: *GgmlTensor) GraphComputeError!void {
    op_impl.dispatchLeakyRelu(ctx, src0, dst) catch |err| return mapOpError(err);
}

fn dispatchRwkvWkv6(ctx: *GraphComputeContext, src0: ?*GgmlTensor, src1: ?*GgmlTensor, src2: ?*GgmlTensor, src3: ?*GgmlTensor, dst: *GgmlTensor) GraphComputeError!void {
    op_impl.dispatchRwkvWkv6(ctx, src0, src1, src2, src3, dst) catch |err| return mapOpError(err);
}

fn dispatchRwkvWkv7(ctx: *GraphComputeContext, src0: ?*GgmlTensor, src1: ?*GgmlTensor, src2: ?*GgmlTensor, src3: ?*GgmlTensor, dst: *GgmlTensor) GraphComputeError!void {
    op_impl.dispatchRwkvWkv7(ctx, src0, src1, src2, src3, dst) catch |err| return mapOpError(err);
}

fn dispatchSsmConv(ctx: *GraphComputeContext, src0: ?*GgmlTensor, src1: ?*GgmlTensor, dst: *GgmlTensor) GraphComputeError!void {
    op_impl.dispatchSsmConv(ctx, src0, src1, dst) catch |err| return mapOpError(err);
}

fn dispatchSsmScan(ctx: *GraphComputeContext, src0: ?*GgmlTensor, src1: ?*GgmlTensor, src2: ?*GgmlTensor, src3: ?*GgmlTensor, dst: *GgmlTensor) GraphComputeError!void {
    op_impl.dispatchSsmScan(ctx, src0, src1, src2, src3, dst) catch |err| return mapOpError(err);
}

fn dispatchArange(ctx: *GraphComputeContext, dst: *GgmlTensor) GraphComputeError!void {
    op_impl.dispatchArange(ctx, dst) catch |err| return mapOpError(err);
}

fn dispatchFill(ctx: *GraphComputeContext, dst: *GgmlTensor) GraphComputeError!void {
    op_impl.dispatchFill(ctx, dst) catch |err| return mapOpError(err);
}

fn dispatchTopK(ctx: *GraphComputeContext, src0: ?*GgmlTensor, dst: *GgmlTensor) GraphComputeError!void {
    op_impl.dispatchTopK(ctx, src0, dst) catch |err| return mapOpError(err);
}

fn dispatchTri(ctx: *GraphComputeContext, src0: ?*GgmlTensor, dst: *GgmlTensor) GraphComputeError!void {
    op_impl.dispatchTri(ctx, src0, dst) catch |err| return mapOpError(err);
}

// ============================================================================
// Graph Compute Entry Point
// ============================================================================

/// Main entry point for executing a computation graph
pub fn graphCompute(
    ctx: *GraphComputeContext,
    cgraph: *const ComputationGraph,
) GraphComputeError!void {
    if (ctx.device == null) {
        return GraphComputeError.NoDevice;
    }

    if (cgraph.graph.n_nodes < 0) return GraphComputeError.InvalidGraph;
    const n_nodes: usize = @intCast(cgraph.graph.n_nodes);

    // Reset context for new graph
    try ctx.reset(n_nodes);

    // Find last non-empty node
    var last_node: usize = n_nodes;
    while (last_node > 0) {
        last_node -= 1;
        const node_ptr = cgraph.getNode(last_node);
        if (node_ptr != null) {
            const node: *GgmlTensor = @ptrCast(@alignCast(node_ptr.?));
            if (!node.isEmpty() and !isGgmlOpEmpty(node.op)) {
                break;
            }
        }
    }

    // Process each node
    var submit_node_idx: usize = 0;
    var first_node_in_batch = true;
    var submitted_nodes: usize = 0;
    const nodes_per_submit: usize = 100;

    var i: usize = 0;
    while (i < n_nodes) : (i += 1) {
        if (first_node_in_batch) {
            submit_node_idx = i;
        }

        // Detect operation fusion opportunities (placeholder)
        ctx.num_additional_fused_ops = 0;
        ctx.fused_ops_write_mask = @as(u32, 1) << @as(u5, @intCast(ctx.num_additional_fused_ops));

        // Check if we should submit
        const almost_ready = (n_nodes - i) < n_nodes / 5;
        const do_submit = (submitted_nodes >= nodes_per_submit) or
            (i + @as(usize, @intCast(ctx.num_additional_fused_ops)) >= last_node) or
            (almost_ready and !ctx.almost_ready_fence_pending);

        // Build and enqueue operations for this node
        const enqueued = buildGraph(
            ctx,
            cgraph,
            i,
            cgraph.getNode(submit_node_idx),
            submit_node_idx,
            i + @as(usize, @intCast(ctx.num_additional_fused_ops)) >= last_node,
            almost_ready,
            do_submit,
        ) catch |err| {
            if (err == GraphComputeError.UnsupportedOp) {
                // Skip unsupported ops
                continue;
            }
            return err;
        };

        if (enqueued) {
            submitted_nodes += 1;
            if (first_node_in_batch) {
                first_node_in_batch = false;
            }
        }

        if (do_submit and enqueued) {
            first_node_in_batch = true;
            submitted_nodes = 0;
        }

        // Skip fused ops
        i += @as(usize, @intCast(ctx.num_additional_fused_ops));
    }
}

// ============================================================================
// Tests
// ============================================================================

test "GraphComputeContext init/deinit" {
    const allocator = std.testing.allocator;
    var ctx = GraphComputeContext.init(allocator);
    defer ctx.deinit();

    try ctx.reset(10);
    try std.testing.expectEqual(@as(usize, 0), ctx.unsynced_nodes_written_active);
}

test "graphCompute validates the concrete ggml_cgraph shape before dispatch" {
    const allocator = std.testing.allocator;
    var ctx = GraphComputeContext.init(allocator);
    defer ctx.deinit();
    var cgraph = try ComputationGraph.init(allocator, 0);
    defer cgraph.deinit(allocator);

    try std.testing.expectError(GraphComputeError.NoDevice, graphCompute(&ctx, &cgraph));
}

test "graph: reset clears counters and transient flags" {
    const allocator = std.testing.allocator;
    var ctx = GraphComputeContext.init(allocator);
    defer ctx.deinit();

    ctx.num_additional_fused_ops = 3;
    ctx.fused_ops_write_mask = 9;
    ctx.descriptor_set_idx = 7;
    ctx.semaphore_idx = 5;
    ctx.almost_ready_fence_pending = true;
    ctx.prealloc_x_need_sync = true;
    ctx.prealloc_y_need_sync = true;
    ctx.prealloc_z_need_sync = true;
    ctx.unsynced_nodes_written_active = 4;
    ctx.unsynced_nodes_read_active = 2;
    ctx.unsynced_nodes_written_range_count = 11;
    ctx.unsynced_nodes_read_range_count = 6;
    try ctx.unsynced_nodes_written_bucket_map.put(@ptrFromInt(0x1000), 0);
    try ctx.unsynced_nodes_read_bucket_map.put(@ptrFromInt(0x2000), 0);

    try ctx.reset(2);

    try std.testing.expectEqual(@as(i32, 0), ctx.num_additional_fused_ops);
    try std.testing.expectEqual(@as(u32, 0), ctx.fused_ops_write_mask);
    try std.testing.expectEqual(@as(u32, 0), ctx.descriptor_set_idx);
    try std.testing.expectEqual(@as(u32, 0), ctx.semaphore_idx);
    try std.testing.expect(!ctx.almost_ready_fence_pending);
    try std.testing.expect(!ctx.prealloc_x_need_sync);
    try std.testing.expect(!ctx.prealloc_y_need_sync);
    try std.testing.expect(!ctx.prealloc_z_need_sync);
    try std.testing.expectEqual(@as(usize, 0), ctx.unsynced_nodes_written_active);
    try std.testing.expectEqual(@as(usize, 0), ctx.unsynced_nodes_read_active);
    try std.testing.expectEqual(@as(usize, 0), ctx.unsynced_nodes_written_range_count);
    try std.testing.expectEqual(@as(usize, 0), ctx.unsynced_nodes_read_range_count);
    try std.testing.expectEqual(@as(usize, 0), ctx.unsynced_nodes_written_bucket_map.count());
    try std.testing.expectEqual(@as(usize, 0), ctx.unsynced_nodes_read_bucket_map.count());
}

test "graph: clearTrackedHazardState resets active hazard bookkeeping" {
    const allocator = std.testing.allocator;
    var ctx = GraphComputeContext.init(allocator);
    defer ctx.deinit();

    try ctx.reset(0);
    ctx.unsynced_nodes_written_active = 3;
    ctx.unsynced_nodes_read_active = 2;
    ctx.unsynced_nodes_written_range_count = 9;
    ctx.unsynced_nodes_read_range_count = 7;
    try ctx.unsynced_nodes_written_bucket_map.put(@ptrFromInt(0x1000), 0);
    try ctx.unsynced_nodes_read_bucket_map.put(@ptrFromInt(0x2000), 1);
    ctx.num_additional_fused_ops = 4;
    ctx.fused_ops_write_mask = 11;

    const prev_gen = ctx.hazard_gen;
    clearTrackedHazardState(&ctx);

    try std.testing.expectEqual(@as(usize, 0), ctx.unsynced_nodes_written_active);
    try std.testing.expectEqual(@as(usize, 0), ctx.unsynced_nodes_read_active);
    try std.testing.expectEqual(@as(usize, 0), ctx.unsynced_nodes_written_range_count);
    try std.testing.expectEqual(@as(usize, 0), ctx.unsynced_nodes_read_range_count);
    try std.testing.expect(ctx.hazard_gen != prev_gen);
    try std.testing.expectEqual(@as(i32, 4), ctx.num_additional_fused_ops);
    try std.testing.expectEqual(@as(u32, 11), ctx.fused_ops_write_mask);
}

test "graph: bucket maps reuse buffer indices" {
    const allocator = std.testing.allocator;
    var ctx = GraphComputeContext.init(allocator);
    defer ctx.deinit();

    try ctx.reset(0);

    var buf_a: buffer.VkBuffer = undefined;
    var buf_b: buffer.VkBuffer = undefined;

    try recordTensorRange(
        &ctx.unsynced_nodes_written,
        &ctx.unsynced_nodes_written_bucket_map,
        &ctx.written_bucket_cache,
        &ctx.unsynced_nodes_written_active,
        &ctx.unsynced_nodes_written_range_count,
        ctx.hazard_gen,
        allocator,
        .{ .buf = &buf_a, .range = .{ .base = 0, .size = 16 } },
    );
    try recordTensorRange(
        &ctx.unsynced_nodes_written,
        &ctx.unsynced_nodes_written_bucket_map,
        &ctx.written_bucket_cache,
        &ctx.unsynced_nodes_written_active,
        &ctx.unsynced_nodes_written_range_count,
        ctx.hazard_gen,
        allocator,
        .{ .buf = &buf_a, .range = .{ .base = 16, .size = 16 } },
    );
    try recordTensorRange(
        &ctx.unsynced_nodes_written,
        &ctx.unsynced_nodes_written_bucket_map,
        &ctx.written_bucket_cache,
        &ctx.unsynced_nodes_written_active,
        &ctx.unsynced_nodes_written_range_count,
        ctx.hazard_gen,
        allocator,
        .{ .buf = &buf_b, .range = .{ .base = 64, .size = 16 } },
    );

    try std.testing.expectEqual(@as(usize, 2), ctx.unsynced_nodes_written_active);
    try std.testing.expectEqual(@as(?usize, 0), findBucket(&ctx.unsynced_nodes_written_bucket_map, &buf_a));
    try std.testing.expectEqual(@as(?usize, 1), findBucket(&ctx.unsynced_nodes_written_bucket_map, &buf_b));
    try std.testing.expectEqual(@as(?usize, 0), ctx.written_bucket_cache.lookup(ctx.unsynced_nodes_written.items, &buf_a));
    try std.testing.expectEqual(@as(?usize, 1), ctx.written_bucket_cache.lookup(ctx.unsynced_nodes_written.items, &buf_b));
    try std.testing.expectEqual(@as(usize, 2), ctx.unsynced_nodes_written_bucket_map.count());
    try std.testing.expect(overlapsAnyBucketsCached(
        .{ .buf = &buf_a, .range = .{ .base = 4, .size = 4 } },
        ctx.unsynced_nodes_written.items,
        &ctx.unsynced_nodes_written_bucket_map,
        &ctx.written_bucket_cache,
        ctx.hazard_gen,
    ));
    clearTrackedHazardState(&ctx);
    // Cache stays warm across generation bumps; stale buckets are rejected by gen check.
    try std.testing.expectEqual(@as(?usize, 0), ctx.written_bucket_cache.lookup(ctx.unsynced_nodes_written.items, &buf_a));
    try std.testing.expectEqual(@as(?usize, 1), ctx.written_bucket_cache.lookup(ctx.unsynced_nodes_written.items, &buf_b));
    try std.testing.expect(!overlapsAnyBucketsCached(
        .{ .buf = &buf_a, .range = .{ .base = 0, .size = 16 } },
        ctx.unsynced_nodes_written.items,
        &ctx.unsynced_nodes_written_bucket_map,
        &ctx.written_bucket_cache,
        ctx.hazard_gen,
    ));

    // Reset clears both maps and caches while reusing existing bucket slots.
    const pool_len = ctx.unsynced_nodes_written.items.len;
    try ctx.reset(0);
    try std.testing.expectEqual(@as(?usize, null), ctx.written_bucket_cache.lookup(ctx.unsynced_nodes_written.items, &buf_a));
    try recordTensorRange(
        &ctx.unsynced_nodes_written,
        &ctx.unsynced_nodes_written_bucket_map,
        &ctx.written_bucket_cache,
        &ctx.unsynced_nodes_written_active,
        &ctx.unsynced_nodes_written_range_count,
        ctx.hazard_gen,
        allocator,
        .{ .buf = &buf_a, .range = .{ .base = 0, .size = 16 } },
    );
    try std.testing.expectEqual(pool_len, ctx.unsynced_nodes_written.items.len);
    try std.testing.expectEqual(@as(?usize, 0), findBucket(&ctx.unsynced_nodes_written_bucket_map, &buf_a));
}

test "isOpSupported" {
    // Create a dummy device for testing
    var dummy_device: device_mod.VkDevice = undefined;

    try std.testing.expect(isOpSupported(.add, &dummy_device));
    try std.testing.expect(isOpSupported(.mul_mat, &dummy_device));
    try std.testing.expect(!isOpSupported(.map_custom1, &dummy_device));
}

test "isOpEmpty" {
    try std.testing.expect(isOpEmpty(.none));
    try std.testing.expect(isOpEmpty(.view));
    try std.testing.expect(isOpEmpty(.reshape));
    try std.testing.expect(!isOpEmpty(.add));
    try std.testing.expect(!isOpEmpty(.mul_mat));
}
