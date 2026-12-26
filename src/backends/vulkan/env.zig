// Environment configuration for the Vulkan backend.
// Shared POSIX environ access, comptime `Schema` parser, and `Cached` loader live in src/env.zig.
//
// Design:
// - `VkConfig` defines all `GGML_VK_*` configuration, feature, tuning, and runtime flags.
//   Field names map mechanically to `"GGML_VK_" ++ UPPER(field)`.
// - `TraceFlags` defines legacy un-prefixed `GGML_*` debug, trace, check, and verify flags
//   used by the Vulkan backend. Field names map mechanically to `"GGML_" ++ UPPER(field)`.
// - `load()` returns a single atomically cached `Snapshot` (live scan under `builtin.is_test`).

const std = @import("std");
const builtin = @import("builtin");
const root_env = @import("../../env.zig");

/// All `GGML_VK_*` configuration, feature, tuning, and runtime flags.
pub const VkConfig = struct {
    // Device selection / feature toggles
    visible_devices: ?[]const u8 = null,
    disable_f16: bool = false,
    disable_bf16: bool = false,
    disable_coopmat: bool = false,
    disable_coopmat2: bool = false,
    disable_integer_dot_product: bool = false,
    force_integer_dot_product: bool = false,
    disable_async: bool = false,
    disable_mmvq: bool = false,
    force_mmvq: bool = false,
    disable_fusion: bool = false,
    disable_multi_add: bool = false,
    disable_graph_optimize: bool = false,
    enable_graph_optimize: bool = false,
    enable_fusion: bool = false,
    enable_almost_ready_split: bool = false,
    require_compute_only_queue: bool = false,

    // Runtime self-test / validation / diagnostics
    feature_self_test: bool = false,
    feature_self_test_strict: bool = false,
    validation: bool = false,
    validate_shaders: bool = false,
    debug_markers: bool = false,
    log_load_times: bool = false,
    log_device_features: bool = false,
    log_queue_selection: bool = false,
    log_device_switch: bool = false,
    trace_ops: bool = false,
    trace_every: usize = 1,
    trace_nan: bool = false,
    trace_nan_max_node: usize = 2000,
    trace_graph_perf: bool = false,
    trace_descriptor_updates: bool = false,
    trace_dispatch: bool = false,
    trace_layer_placement: bool = false,
    trace_rms_dispatch: bool = false,
    multi_device_stats: bool = builtin.is_test,
    multi_device_stats_every_graph: bool = builtin.is_test,

    // Memory / suballocator / transfer tuning
    prefer_host_memory: bool = false,
    disable_host_visible_vidmem: bool = false,
    allow_sysmem_fallback: bool = false,
    enable_memory_priority: bool = false,
    disable_suballocation: bool = false,
    disable_alloc_zero: bool = false,
    force_max_allocation_size: ?u64 = null,
    force_max_buffer_size: ?u64 = null,
    suballocation_block_size: ?u64 = null,
    migration_max_chunk_mib: u64 = 64,
    migration_pipeline_lanes: u64 = 2,
    write_batch_mib: u64 = 64,
    write_pipeline_lanes: u64 = 2,
    upload_cache_min_kib: u64 = 256,

    // Sync / execution tuning
    sync_per_submit: bool = false,
    sync_log: bool = false,
    submit_with_fence: bool = false,
    legacy_forced_sync: bool = false,
    barrier_every_op: bool = false,
    clear_sparse_dst: bool = false,
    fence_wait_timeout_ms: ?u64 = null,
    nodes_per_submit: ?usize = null,
    disable_split_k: bool = false,
    force_split_k: u64 = 0,

    // Autotune / staging
    autotune: bool = false,
    autotune_iters: ?u64 = null,
    parallel_staging_memcpy: ?bool = null,
    parallel_staging_memset: ?bool = null,
    parallel_staging_min_bytes: ?u64 = null,
    parallel_staging_max_threads: ?u64 = null,

    // Multi-GPU automatic placement
    layer_split: ?[]const u8 = null,
    layer_auto_order: ?[]const u8 = null,
    layer_auto_split: bool = true,
    layer_auto_split_policy: ?[]const u8 = null,
    layer_auto_split_reserve_mib: u64 = 1024,

    const schema = root_env.Schema(VkConfig, "GGML_VK_", &.{
        .{ "visible_devices", .str_val },
        .{ "validation", .{ .bool_val = false } },
        .{ "require_compute_only_queue", .{ .bool_val = false } },
        .{ "enable_graph_optimize", .{ .bool_val = false } },
        .{ "enable_fusion", .{ .bool_val = false } },
        .{ "enable_almost_ready_split", .{ .bool_val = false } },
        .{ "trace_ops", .{ .bool_val = false } },
        .{ "trace_every", .{ .usize_val = 1 } },
        .{ "trace_nan", .{ .bool_val = false } },
        .{ "trace_nan_max_node", .{ .usize_val = 2000 } },
        .{ "trace_descriptor_updates", .{ .bool_val = false } },
        .{ "trace_dispatch", .{ .bool_val = false } },
        .{ "trace_layer_placement", .{ .bool_val = false } },
        .{ "multi_device_stats", .{ .bool_val = builtin.is_test } },
        .{ "multi_device_stats_every_graph", .{ .bool_val = builtin.is_test } },
        .{ "force_max_allocation_size", .{ .u64_val = 0 } },
        .{ "force_max_buffer_size", .{ .u64_val = 0 } },
        .{ "suballocation_block_size", .{ .u64_val = 64 * 1024 * 1024 } },
        .{ "migration_max_chunk_mib", .{ .min1_u64_val = 64 } },
        .{ "migration_pipeline_lanes", .{ .u64_val = 2 } },
        .{ "write_batch_mib", .{ .u64_val = 64 } },
        .{ "write_pipeline_lanes", .{ .u64_val = 2 } },
        .{ "upload_cache_min_kib", .{ .u64_val = 256 } },
        .{ "sync_per_submit", .{ .bool_val = false } },
        .{ "sync_log", .{ .bool_val = false } },
        .{ "submit_with_fence", .{ .bool_val = false } },
        .{ "legacy_forced_sync", .{ .bool_val = false } },
        .{ "barrier_every_op", .{ .bool_val = false } },
        .{ "fence_wait_timeout_ms", .{ .u64_val = 10_000 } },
        .{ "nodes_per_submit", .{ .usize_val = 100 } },
        .{ "force_split_k", .{ .u64_val = 0 } },
        .{ "autotune_iters", .{ .u64_val = 8 } },
        .{ "parallel_staging_memcpy", .{ .bool_val = false } },
        .{ "parallel_staging_memset", .{ .bool_val = false } },
        .{ "parallel_staging_min_bytes", .{ .u64_val = 8 * 1024 * 1024 } },
        .{ "parallel_staging_max_threads", .{ .u64_val = 8 } },
        .{ "layer_split", .str_val },
        .{ "layer_auto_order", .str_val },
        .{ "layer_auto_split", .{ .bool_val = true } },
        .{ "layer_auto_split_policy", .str_val },
        .{ "layer_auto_split_reserve_mib", .{ .u64_val = 1024 } },
    });

    pub fn record(self: *VkConfig, key: []const u8, val: []const u8) void {
        schema.record(self, key, val);
    }
};

/// Legacy un-prefixed `GGML_*` debug, trace, check, and verify flags used by the Vulkan backend.
pub const TraceFlags = struct {
    // Pipeline / matmul / buffer tracing
    trace_buffers: bool = false,
    trace_matmul_id: bool = false,
    trace_matmul_id_stats: bool = false,
    trace_matvec_scratch_stats: bool = false,
    trace_get_rows_scratch_stats: bool = false,
    trace_repeat_scratch_stats: bool = false,
    trace_barrier: bool = false,
    trace_graph_output: bool = false,
    trace_all_ops: bool = false,
    trace_sync_detect: bool = false,
    trace_sync_logic: bool = false,
    trace_no_sync: bool = false,
    trace_mul_all: bool = false,
    trace_rms: bool = false,
    trace_rms_mul: bool = false,
    trace_post_mul: bool = false,
    trace_rope_pc: bool = false,
    trace_qk_norm: bool = false,
    trace_stride: bool = false,
    trace_vsoftmax: bool = false,
    trace_p021: bool = false,
    trace_p021_verbose: bool = false,
    trace_matmul: bool = false,
    trace_matmul_stage: bool = false,
    trace_npast: bool = false,
    trace_diagmask: bool = false,
    trace_diagmask_pc: bool = false,
    trace_diagmask_bufs: bool = false,
    trace_diagmask_row: bool = false,
    trace_softmax_bufs: bool = false,
    trace_rope_params: bool = false,
    trace_rope_dispatch: bool = false,
    trace_getrows: bool = false,
    trace_order: bool = false,
    trace_set_rows: bool = false,
    trace_mul_3d: bool = false,
    trace_pre_mul: bool = false,
    trace_mul_pc: bool = false,
    trace_rms_norm: bool = false,
    trace_repeat_f16: bool = false,
    trace_repeat_cpy: bool = false,
    trace_ensure: bool = false,
    trace_all_uploads: bool = false,
    trace_q6k_upload: bool = false,
    trace_buf_write: bool = false,
    trace_upload: bool = false,
    trace_pipeline_creation: bool = false,

    // Correctness checks
    check_kq_matmul: bool = false,
    check_p021_output: bool = false,
    check_p021: bool = false,
    check_shader_output: bool = false,
    check_softmax: bool = false,
    check_rope_output: bool = false,
    check_rope_ref: bool = false,
    check_rope_invariant: bool = false,
    check_attn_output: bool = false,
    check_set_rows: bool = false,
    check_set_rows_pos: bool = false,
    check_add: bool = false,
    check_mul_output: bool = false,
    check_mul: bool = false,
    check_rms_input: bool = false,
    check_rmsnorm_columns: bool = false,
    check_rmsnorm: bool = false,
    check_repeat: bool = false,
    check_repeat_src: bool = false,
    check_repeat_f16_out: bool = false,
    check_silu: bool = false,

    // Misc debug / override flags
    force_sync: bool = false,
    disable_batch_n: bool = false,
    disable_p021: bool = false,
    disable_matmul_f16: bool = false,
    enable_matmul_f16: bool = false,
    disable_matmul_f32: bool = false,
    enable_matmul_f32: bool = false,
    disable_q6k_matvec_guard: bool = false,
    zero_new_buffers: bool = false,
    matvec_force_base: bool = false,
    debug_spec_const: bool = false,
    debug_logits_regular: bool = false,
    debug_logits_input: bool = false,
    debug_input_buffer: bool = false,
    debug_logits_output: bool = false,
    verify_weights: bool = false,
    verify_gpu_weights: bool = false,
    verify_gpu_input: bool = false,

    const schema = root_env.Schema(TraceFlags, "GGML_", &.{
        .{ "trace_sync_logic", .{ .bool_val = false } },
    });

    pub fn record(self: *TraceFlags, key: []const u8, val: []const u8) void {
        schema.record(self, key, val);
    }
};

pub const Snapshot = struct {
    config: VkConfig = .{},
    trace: TraceFlags = .{},

    pub fn record(self: *Snapshot, key: []const u8, val: []const u8) void {
        self.config.record(key, val);
        self.trace.record(key, val);
    }
};

const cache = root_env.Cached(Snapshot);

/// Returns the Vulkan environment snapshot.
/// Cached atomically once in production; scanned live under `builtin.is_test`.
pub fn load() Snapshot {
    return cache.load();
}

pub fn config() VkConfig {
    return cache.load().config;
}

pub fn trace() TraceFlags {
    return cache.load().trace;
}

pub fn loadCachedForTest() Snapshot {
    return cache.loadCached();
}

pub fn resetCache() void {
    cache.reset();
}

test "Vulkan env schema parses VkConfig and TraceFlags via single source of truth" {
    var snap = Snapshot{};
    snap.record("UNRELATED_VAR", "1");
    snap.record("GGML_VK_TRACE_OPS", "true");
    snap.record("GGML_VK_TRACE_EVERY", "4");
    snap.record("GGML_VK_FENCE_WAIT_TIMEOUT_MS", "2500");
    snap.record("GGML_VK_CLEAR_SPARSE_DST", "0");
    snap.record("GGML_VK_TRACE_RMS_DISPATCH", "1");
    snap.record("GGML_VK_MIGRATION_MAX_CHUNK_MIB", "0");
    snap.record("GGML_VK_PARALLEL_STAGING_MEMCPY", "off");
    snap.record("GGML_VK_LAYER_AUTO_SPLIT", "0");
    snap.record("GGML_VK_VISIBLE_DEVICES", "1,0");
    snap.record("GGML_CHECK_P021", "1");
    snap.record("GGML_DISABLE_BATCH_N", "1");
    snap.record("GGML_TRACE_MATMUL_ID", "1");
    snap.record("GGML_TRACE_SYNC_LOGIC", "false");

    try std.testing.expect(snap.config.trace_ops);
    try std.testing.expectEqual(@as(usize, 4), snap.config.trace_every);
    try std.testing.expectEqual(@as(?u64, 2500), snap.config.fence_wait_timeout_ms);
    try std.testing.expect(snap.config.clear_sparse_dst);
    try std.testing.expect(snap.config.trace_rms_dispatch);
    try std.testing.expectEqual(@as(u64, 1), snap.config.migration_max_chunk_mib);
    try std.testing.expectEqual(@as(?bool, false), snap.config.parallel_staging_memcpy);
    try std.testing.expect(!snap.config.layer_auto_split);
    try std.testing.expectEqualStrings("1,0", snap.config.visible_devices.?);
    try std.testing.expect(!snap.config.trace_nan);
    try std.testing.expectEqual(@as(?usize, null), snap.config.nodes_per_submit);
    try std.testing.expect(snap.trace.check_p021);
    try std.testing.expect(snap.trace.disable_batch_n);
    try std.testing.expect(snap.trace.trace_matmul_id);
    try std.testing.expect(!snap.trace.trace_sync_logic);
}

test "Vulkan env cache initializes once and resets cleanly" {
    resetCache();
    defer resetCache();

    const first = loadCachedForTest();
    const second = loadCachedForTest();
    try std.testing.expectEqual(first.config.migration_max_chunk_mib, second.config.migration_max_chunk_mib);
    try std.testing.expectEqual(first.config.trace_ops, second.config.trace_ops);
    try std.testing.expectEqual(first.trace.trace_matmul_id, second.trace.trace_matmul_id);
    try std.testing.expect(cache.isInitialized());

    resetCache();
    try std.testing.expect(!cache.isInitialized());
}
