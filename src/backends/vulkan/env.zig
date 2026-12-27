// Environment configuration for global Vulkan backend, diagnostics, and placement flags.
// Per-device feature, tuning, memory, sync, and staging settings live in `device_profiles.DeviceConfig`.
// Shared POSIX environ access, comptime `Schema` parser, and `Cached` loader live in src/env.zig.

const std = @import("std");
const builtin = @import("builtin");
const root_env = @import("../../env.zig");

/// Global `GGML_VK_*` bootstrap, validation, diagnostic, and multi-GPU placement flags.
pub const VkConfig = struct {
    // Device selection and profile bootstrap
    visible_devices: ?[]const u8 = null,
    prebuilt_profiles: bool = true,
    device_tune: ?[]const u8 = null,
    split_layers: ?[]const u8 = null,
    cache_dir: ?[]const u8 = null,

    // Validation and diagnostics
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

    // Multi-GPU automatic placement
    layer_split: ?[]const u8 = null,
    layer_auto_order: ?[]const u8 = null,
    layer_auto_split: bool = true,
    layer_auto_split_policy: ?[]const u8 = null,
    layer_auto_split_reserve_mib: u64 = 1024,

    const schema = root_env.Schema(VkConfig, "GGML_VK_", &.{
        .{ "visible_devices", .str_val },
        .{ "prebuilt_profiles", .{ .bool_val = true } },
        .{ "device_tune", .str_val },
        .{ "split_layers", .str_val },
        .{ "cache_dir", .str_val },
        .{ "validation", .{ .bool_val = false } },
        .{ "trace_ops", .{ .bool_val = false } },
        .{ "trace_every", .{ .usize_val = 1 } },
        .{ "trace_nan", .{ .bool_val = false } },
        .{ "trace_nan_max_node", .{ .usize_val = 2000 } },
        .{ "trace_descriptor_updates", .{ .bool_val = false } },
        .{ "trace_dispatch", .{ .bool_val = false } },
        .{ "trace_layer_placement", .{ .bool_val = false } },
        .{ "multi_device_stats", .{ .bool_val = builtin.is_test } },
        .{ "multi_device_stats_every_graph", .{ .bool_val = builtin.is_test } },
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
    zero_new_buffers: bool = false,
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

test "Vulkan env schema keeps global flags only" {
    var snap = Snapshot{};
    snap.record("UNRELATED_VAR", "1");
    snap.record("GGML_VK_TRACE_OPS", "true");
    snap.record("GGML_VK_TRACE_EVERY", "4");
    snap.record("GGML_VK_TRACE_RMS_DISPATCH", "1");
    snap.record("GGML_VK_LAYER_AUTO_SPLIT", "0");
    snap.record("GGML_VK_VISIBLE_DEVICES", "1,0");
    snap.record("GGML_VK_PREBUILT_PROFILES", "0");
    snap.record("GGML_VK_DEVICE_TUNE", "0:matmul_backends=scalar");
    snap.record("GGML_VK_SPLIT_LAYERS", "0:*");
    snap.record("GGML_VK_CACHE_DIR", "/tmp/vulkan-cache");
    // Per-device flags moved to device_profiles.DeviceConfig must be ignored by global env.
    snap.record("GGML_VK_DISABLE_MMVQ", "1");
    snap.record("GGML_VK_DISABLE_F16", "1");
    snap.record("GGML_VK_ENABLE_FUSION", "1");
    snap.record("GGML_VK_NODES_PER_SUBMIT", "16");
    snap.record("GGML_CHECK_P021", "1");
    snap.record("GGML_DISABLE_BATCH_N", "1");
    snap.record("GGML_TRACE_MATMUL_ID", "1");
    snap.record("GGML_TRACE_SYNC_LOGIC", "false");

    try std.testing.expect(snap.config.trace_ops);
    try std.testing.expectEqual(@as(usize, 4), snap.config.trace_every);
    try std.testing.expect(snap.config.trace_rms_dispatch);
    try std.testing.expect(!snap.config.layer_auto_split);
    try std.testing.expectEqualStrings("1,0", snap.config.visible_devices.?);
    try std.testing.expect(!snap.config.prebuilt_profiles);
    try std.testing.expectEqualStrings("0:matmul_backends=scalar", snap.config.device_tune.?);
    try std.testing.expectEqualStrings("0:*", snap.config.split_layers.?);
    try std.testing.expectEqualStrings("/tmp/vulkan-cache", snap.config.cache_dir.?);
    try std.testing.expect(!snap.config.trace_nan);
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
    try std.testing.expectEqual(first.config.prebuilt_profiles, second.config.prebuilt_profiles);
    try std.testing.expectEqual(first.config.trace_every, second.config.trace_every);
}
