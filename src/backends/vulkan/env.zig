// Environment variable handling for the Vulkan backend.
// Vulkan-specific variable names live here; generic env access lives in src/env.zig.

const std = @import("std");
const builtin = @import("builtin");
const root_env = @import("../../env.zig");

/// All environment variable names used by the Vulkan backend.
pub const Vars = struct {
    // Device selection
    pub const VISIBLE_DEVICES = "GGML_VK_VISIBLE_DEVICES";

    // Feature toggles (presence = enabled/disabled)
    pub const DISABLE_F16 = "GGML_VK_DISABLE_F16";
    pub const DISABLE_COOPMAT = "GGML_VK_DISABLE_COOPMAT";
    pub const DISABLE_COOPMAT2 = "GGML_VK_DISABLE_COOPMAT2";
    pub const DISABLE_INTEGER_DOT_PRODUCT = "GGML_VK_DISABLE_INTEGER_DOT_PRODUCT";
    pub const FORCE_INTEGER_DOT_PRODUCT = "GGML_VK_FORCE_INTEGER_DOT_PRODUCT";

    // Runtime self-test
    pub const FEATURE_SELF_TEST = "GGML_VK_FEATURE_SELF_TEST";
    pub const FEATURE_SELF_TEST_STRICT = "GGML_VK_FEATURE_SELF_TEST_STRICT";
    pub const DISABLE_BFLOAT16 = "GGML_VK_DISABLE_BFLOAT16";
    pub const DISABLE_ASYNC = "GGML_VK_DISABLE_ASYNC";
    pub const DISABLE_MMVQ = "GGML_VK_DISABLE_MMVQ";
    pub const DISABLE_FUSION = "GGML_VK_DISABLE_FUSION";
    pub const DISABLE_MULTI_ADD = "GGML_VK_DISABLE_MULTI_ADD";

    // Memory configuration
    pub const PREFER_HOST_MEMORY = "GGML_VK_PREFER_HOST_MEMORY";
    pub const DISABLE_HOST_VISIBLE_VIDMEM = "GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM";
    pub const ALLOW_SYSMEM_FALLBACK = "GGML_VK_ALLOW_SYSMEM_FALLBACK";
    pub const ENABLE_MEMORY_PRIORITY = "GGML_VK_ENABLE_MEMORY_PRIORITY";
    pub const DISABLE_SUBALLOCATION = "GGML_VK_DISABLE_SUBALLOCATION";

    // Size overrides
    pub const FORCE_MAX_ALLOCATION_SIZE = "GGML_VK_FORCE_MAX_ALLOCATION_SIZE";
    pub const FORCE_MAX_BUFFER_SIZE = "GGML_VK_FORCE_MAX_BUFFER_SIZE";
    pub const SUBALLOCATION_BLOCK_SIZE = "GGML_VK_SUBALLOCATION_BLOCK_SIZE";

    // Optimization toggles
    pub const FORCE_MMVQ = "GGML_VK_FORCE_MMVQ";
    pub const DISABLE_SPLIT_K = "GGML_VK_DISABLE_SPLIT_K";
    pub const FORCE_SPLIT_K = "GGML_VK_FORCE_SPLIT_K";
    pub const DISABLE_GRAPH_OPTIMIZE = "GGML_VK_DISABLE_GRAPH_OPTIMIZE";
    pub const ENABLE_GRAPH_OPTIMIZE = "GGML_VK_ENABLE_GRAPH_OPTIMIZE";
    pub const ENABLE_FUSION = "GGML_VK_ENABLE_FUSION";
    pub const ENABLE_ALMOST_READY_SPLIT = "GGML_VK_ENABLE_ALMOST_READY_SPLIT";

    // Debug
    pub const DEBUG_MARKERS = "GGML_VK_DEBUG_MARKERS";
    pub const REQUIRE_COMPUTE_ONLY_QUEUE = "GGML_VK_REQUIRE_COMPUTE_ONLY_QUEUE";
    pub const TRACE_MATMUL_ID = "GGML_TRACE_MATMUL_ID";
    pub const TRACE_MATMUL_ID_STATS = "GGML_TRACE_MATMUL_ID_STATS";
    pub const TRACE_MATVEC_SCRATCH_STATS = "GGML_TRACE_MATVEC_SCRATCH_STATS";
    pub const TRACE_GET_ROWS_SCRATCH_STATS = "GGML_TRACE_GET_ROWS_SCRATCH_STATS";
    pub const TRACE_REPEAT_SCRATCH_STATS = "GGML_TRACE_REPEAT_SCRATCH_STATS";
    pub const TRACE_GRAPH_PERF = "GGML_VK_TRACE_GRAPH_PERF";

    // Performance tuning
    pub const PARALLEL_STAGING_MEMCPY = "GGML_VK_PARALLEL_STAGING_MEMCPY";
    pub const PARALLEL_STAGING_MEMSET = "GGML_VK_PARALLEL_STAGING_MEMSET";
    pub const PARALLEL_STAGING_MIN_BYTES = "GGML_VK_PARALLEL_STAGING_MIN_BYTES";
    pub const PARALLEL_STAGING_MAX_THREADS = "GGML_VK_PARALLEL_STAGING_MAX_THREADS";

    // Autotuning
    pub const AUTOTUNE = "GGML_VK_AUTOTUNE";
    pub const AUTOTUNE_ITERS = "GGML_VK_AUTOTUNE_ITERS";

    // Multi-GPU automatic placement
    pub const LAYER_AUTO_ORDER = "GGML_VK_LAYER_AUTO_ORDER";
    pub const LAYER_AUTO_SPLIT = "GGML_VK_LAYER_AUTO_SPLIT";
    pub const LAYER_AUTO_SPLIT_RESERVE_MIB = "GGML_VK_LAYER_AUTO_SPLIT_RESERVE_MIB";
    pub const LAYER_AUTO_SPLIT_POLICY = "GGML_VK_LAYER_AUTO_SPLIT_POLICY";
};

pub const LAYER_SPLIT = "GGML_VK_LAYER_SPLIT";

pub const getBool = root_env.getBool;
pub const getBoolValue = root_env.getBoolValue;
pub const isSet = root_env.isSet;
pub const getU64 = root_env.getU64;
pub const getI64 = root_env.getI64;
pub const getUsizeValue = root_env.getUsizeValue;
pub const getString = root_env.getString;
pub const getStringAlloc = root_env.getStringAlloc;
pub const getIndices = root_env.getIndices;

/// Snapshot of frequently checked graph/dispatch environment variables,
/// loaded in a single pass over `environ` to avoid repeated linear scans per op.
pub const HotEnvFlags = struct {
    // Graph / backend / sync / dispatch flags
    trace_ops: bool = false,
    trace_every: usize = 1,
    trace_nan: bool = false,
    trace_nan_max_node: usize = 2000,
    sync_per_submit: bool = false,
    sync_log: bool = false,
    has_fence_wait_timeout_ms: bool = false,
    fence_wait_timeout_ms: u64 = 10_000,
    enable_almost_ready_split: bool = false,
    submit_with_fence: bool = false,
    trace_graph_perf: bool = false,
    trace_matmul_id: bool = false,
    trace_matmul_id_stats: bool = false,
    trace_matvec_scratch_stats: bool = false,
    trace_get_rows_scratch_stats: bool = false,
    trace_repeat_scratch_stats: bool = false,
    enable_graph_optimize: bool = false,
    enable_fusion: bool = false,
    trace_barrier: bool = false,
    has_nodes_per_submit: bool = false,
    nodes_per_submit: usize = 100,
    trace_graph_output: bool = false,
    log_device_switch: bool = false,
    multi_device_stats_every_graph: bool = builtin.is_test,
    trace_descriptor_updates: bool = false,
    trace_dispatch: bool = false,

    // Graph builder / hazard flags
    trace_all_ops: bool = false,
    force_sync: bool = false,
    trace_sync_detect: bool = false,
    trace_sync_logic: bool = false,
    trace_no_sync: bool = false,
    legacy_forced_sync: bool = false,
    trace_mul_all: bool = false,
    trace_rms: bool = false,
    barrier_every_op: bool = false,
    trace_rms_mul: bool = false,
    trace_post_mul: bool = false,
    trace_rope_pc: bool = false,
    trace_qk_norm: bool = false,

    // Op helpers
    clear_sparse_dst: bool = false,

    // Matmul flags
    trace_stride: bool = false,
    debug_logits_regular: bool = false,
    check_kq_matmul: bool = false,
    disable_batch_n: bool = false,
    trace_vsoftmax: bool = false,
    trace_p021: bool = false,
    trace_p021_verbose: bool = false,
    disable_p021: bool = false,
    check_p021_output: bool = false,
    check_p021: bool = false,
    verify_weights: bool = false,
    verify_gpu_weights: bool = false,
    verify_gpu_input: bool = false,
    debug_logits_input: bool = false,
    debug_input_buffer: bool = false,
    trace_matmul: bool = false,
    debug_logits_output: bool = false,
    check_shader_output: bool = false,
    trace_matmul_stage: bool = false,

    // Attention flags
    trace_npast: bool = false,
    trace_diagmask: bool = false,
    trace_diagmask_pc: bool = false,
    trace_diagmask_bufs: bool = false,
    trace_diagmask_row: bool = false,
    trace_softmax_bufs: bool = false,
    check_softmax: bool = false,
    trace_rope_params: bool = false,
    trace_rope_dispatch: bool = false,
    check_rope_output: bool = false,
    check_rope_ref: bool = false,
    check_rope_invariant: bool = false,
    check_attn_output: bool = false,

    // Row flags
    trace_getrows: bool = false,
    trace_order: bool = false,
    trace_set_rows: bool = false,
    check_set_rows: bool = false,
    check_set_rows_pos: bool = false,

    // Binary / norm / tensor / unary flags
    check_add: bool = false,
    trace_mul_3d: bool = false,
    trace_pre_mul: bool = false,
    trace_mul_pc: bool = false,
    check_mul_output: bool = false,
    check_mul: bool = false,
    trace_rms_norm: bool = false,
    trace_rms_dispatch: bool = false,
    vk_trace_rms_dispatch: bool = false,
    check_rms_input: bool = false,
    check_rmsnorm_columns: bool = false,
    check_rmsnorm: bool = false,
    check_repeat: bool = false,
    trace_repeat_f16: bool = false,
    check_repeat_src: bool = false,
    trace_repeat_cpy: bool = false,
    check_repeat_f16_out: bool = false,
    check_silu: bool = false,

    pub fn load() HotEnvFlags {
        var flags = HotEnvFlags{};
        root_env.scan(&flags, record);
        return flags;
    }

    fn record(self: *HotEnvFlags, key: []const u8, val: []const u8) void {
        if (!std.mem.startsWith(u8, key, "GGML_")) return;
        const rest = key[5..];

        if (std.mem.startsWith(u8, rest, "VK_")) {
            const vk_rest = rest[3..];
            if (std.mem.eql(u8, vk_rest, "TRACE_OPS")) {
                self.trace_ops = root_env.parseBoolValue(val, false);
            } else if (std.mem.eql(u8, vk_rest, "TRACE_EVERY")) {
                self.trace_every = std.fmt.parseInt(usize, val, 10) catch 1;
            } else if (std.mem.eql(u8, vk_rest, "TRACE_NAN")) {
                self.trace_nan = root_env.parseBoolValue(val, false);
            } else if (std.mem.eql(u8, vk_rest, "TRACE_NAN_MAX_NODE")) {
                self.trace_nan_max_node = std.fmt.parseInt(usize, val, 10) catch 2000;
            } else if (std.mem.eql(u8, vk_rest, "SYNC_PER_SUBMIT")) {
                self.sync_per_submit = root_env.parseBoolValue(val, false);
            } else if (std.mem.eql(u8, vk_rest, "SYNC_LOG")) {
                self.sync_log = root_env.parseBoolValue(val, false);
            } else if (std.mem.eql(u8, vk_rest, "FENCE_WAIT_TIMEOUT_MS")) {
                self.has_fence_wait_timeout_ms = true;
                self.fence_wait_timeout_ms = std.fmt.parseInt(u64, val, 10) catch 10_000;
            } else if (std.mem.eql(u8, vk_rest, "ENABLE_ALMOST_READY_SPLIT")) {
                self.enable_almost_ready_split = root_env.parseBoolValue(val, false);
            } else if (std.mem.eql(u8, vk_rest, "SUBMIT_WITH_FENCE")) {
                self.submit_with_fence = root_env.parseBoolValue(val, false);
            } else if (std.mem.eql(u8, vk_rest, "TRACE_GRAPH_PERF")) {
                self.trace_graph_perf = true;
            } else if (std.mem.eql(u8, vk_rest, "ENABLE_GRAPH_OPTIMIZE")) {
                self.enable_graph_optimize = root_env.parseBoolValue(val, false);
            } else if (std.mem.eql(u8, vk_rest, "ENABLE_FUSION")) {
                self.enable_fusion = root_env.parseBoolValue(val, false);
            } else if (std.mem.eql(u8, vk_rest, "NODES_PER_SUBMIT")) {
                self.has_nodes_per_submit = true;
                self.nodes_per_submit = std.fmt.parseInt(usize, val, 10) catch 100;
            } else if (std.mem.eql(u8, vk_rest, "LOG_DEVICE_SWITCH")) {
                self.log_device_switch = true;
            } else if (std.mem.eql(u8, vk_rest, "MULTI_DEVICE_STATS_EVERY_GRAPH")) {
                self.multi_device_stats_every_graph = root_env.parseBoolValue(val, builtin.is_test);
            } else if (std.mem.eql(u8, vk_rest, "TRACE_DESCRIPTOR_UPDATES")) {
                self.trace_descriptor_updates = root_env.parseBoolValue(val, false);
            } else if (std.mem.eql(u8, vk_rest, "TRACE_DISPATCH")) {
                self.trace_dispatch = root_env.parseBoolValue(val, false);
            } else if (std.mem.eql(u8, vk_rest, "LEGACY_FORCED_SYNC")) {
                self.legacy_forced_sync = root_env.parseBoolValue(val, false);
            } else if (std.mem.eql(u8, vk_rest, "BARRIER_EVERY_OP")) {
                self.barrier_every_op = root_env.parseBoolValue(val, false);
            } else if (std.mem.eql(u8, vk_rest, "CLEAR_SPARSE_DST")) {
                self.clear_sparse_dst = true;
            } else if (std.mem.eql(u8, vk_rest, "TRACE_RMS_DISPATCH")) {
                self.vk_trace_rms_dispatch = true;
            }
            return;
        }

        if (std.mem.startsWith(u8, rest, "TRACE_")) {
            const tr = rest[6..];
            if (std.mem.eql(u8, tr, "MATMUL_ID")) {
                self.trace_matmul_id = true;
            } else if (std.mem.eql(u8, tr, "MATMUL_ID_STATS")) {
                self.trace_matmul_id_stats = true;
            } else if (std.mem.eql(u8, tr, "MATVEC_SCRATCH_STATS")) {
                self.trace_matvec_scratch_stats = true;
            } else if (std.mem.eql(u8, tr, "GET_ROWS_SCRATCH_STATS")) {
                self.trace_get_rows_scratch_stats = true;
            } else if (std.mem.eql(u8, tr, "REPEAT_SCRATCH_STATS")) {
                self.trace_repeat_scratch_stats = true;
            } else if (std.mem.eql(u8, tr, "BARRIER")) {
                self.trace_barrier = true;
            } else if (std.mem.eql(u8, tr, "GRAPH_OUTPUT")) {
                self.trace_graph_output = true;
            } else if (std.mem.eql(u8, tr, "ALL_OPS")) {
                self.trace_all_ops = true;
            } else if (std.mem.eql(u8, tr, "SYNC_DETECT")) {
                self.trace_sync_detect = true;
            } else if (std.mem.eql(u8, tr, "SYNC_LOGIC")) {
                self.trace_sync_logic = root_env.parseBoolValue(val, false);
            } else if (std.mem.eql(u8, tr, "NO_SYNC")) {
                self.trace_no_sync = true;
            } else if (std.mem.eql(u8, tr, "MUL_ALL")) {
                self.trace_mul_all = true;
            } else if (std.mem.eql(u8, tr, "RMS")) {
                self.trace_rms = true;
            } else if (std.mem.eql(u8, tr, "RMS_MUL")) {
                self.trace_rms_mul = true;
            } else if (std.mem.eql(u8, tr, "POST_MUL")) {
                self.trace_post_mul = true;
            } else if (std.mem.eql(u8, tr, "ROPE_PC")) {
                self.trace_rope_pc = true;
            } else if (std.mem.eql(u8, tr, "QK_NORM")) {
                self.trace_qk_norm = true;
            } else if (std.mem.eql(u8, tr, "STRIDE")) {
                self.trace_stride = true;
            } else if (std.mem.eql(u8, tr, "VSOFTMAX")) {
                self.trace_vsoftmax = true;
            } else if (std.mem.eql(u8, tr, "P021")) {
                self.trace_p021 = true;
            } else if (std.mem.eql(u8, tr, "P021_VERBOSE")) {
                self.trace_p021_verbose = true;
            } else if (std.mem.eql(u8, tr, "MATMUL")) {
                self.trace_matmul = true;
            } else if (std.mem.eql(u8, tr, "MATMUL_STAGE")) {
                self.trace_matmul_stage = true;
            } else if (std.mem.eql(u8, tr, "NPAST")) {
                self.trace_npast = true;
            } else if (std.mem.eql(u8, tr, "DIAGMASK")) {
                self.trace_diagmask = true;
            } else if (std.mem.eql(u8, tr, "DIAGMASK_PC")) {
                self.trace_diagmask_pc = true;
            } else if (std.mem.eql(u8, tr, "DIAGMASK_BUFS")) {
                self.trace_diagmask_bufs = true;
            } else if (std.mem.eql(u8, tr, "DIAGMASK_ROW")) {
                self.trace_diagmask_row = true;
            } else if (std.mem.eql(u8, tr, "SOFTMAX_BUFS")) {
                self.trace_softmax_bufs = true;
            } else if (std.mem.eql(u8, tr, "ROPE_PARAMS")) {
                self.trace_rope_params = true;
            } else if (std.mem.eql(u8, tr, "ROPE_DISPATCH")) {
                self.trace_rope_dispatch = true;
            } else if (std.mem.eql(u8, tr, "GETROWS")) {
                self.trace_getrows = true;
            } else if (std.mem.eql(u8, tr, "ORDER")) {
                self.trace_order = true;
            } else if (std.mem.eql(u8, tr, "SET_ROWS")) {
                self.trace_set_rows = true;
            } else if (std.mem.eql(u8, tr, "MUL_3D")) {
                self.trace_mul_3d = true;
            } else if (std.mem.eql(u8, tr, "PRE_MUL")) {
                self.trace_pre_mul = true;
            } else if (std.mem.eql(u8, tr, "MUL_PC")) {
                self.trace_mul_pc = true;
            } else if (std.mem.eql(u8, tr, "RMS_NORM")) {
                self.trace_rms_norm = true;
            } else if (std.mem.eql(u8, tr, "RMS_DISPATCH")) {
                self.trace_rms_dispatch = true;
            } else if (std.mem.eql(u8, tr, "REPEAT_F16")) {
                self.trace_repeat_f16 = true;
            } else if (std.mem.eql(u8, tr, "REPEAT_CPY")) {
                self.trace_repeat_cpy = true;
            }
            return;
        }

        if (std.mem.startsWith(u8, rest, "CHECK_")) {
            const ch = rest[6..];
            if (std.mem.eql(u8, ch, "KQ_MATMUL")) {
                self.check_kq_matmul = true;
            } else if (std.mem.eql(u8, ch, "P021_OUTPUT")) {
                self.check_p021_output = true;
            } else if (std.mem.eql(u8, ch, "P021")) {
                self.check_p021 = true;
            } else if (std.mem.eql(u8, ch, "SHADER_OUTPUT")) {
                self.check_shader_output = true;
            } else if (std.mem.eql(u8, ch, "SOFTMAX")) {
                self.check_softmax = true;
            } else if (std.mem.eql(u8, ch, "ROPE_OUTPUT")) {
                self.check_rope_output = true;
            } else if (std.mem.eql(u8, ch, "ROPE_REF")) {
                self.check_rope_ref = true;
            } else if (std.mem.eql(u8, ch, "ROPE_INVARIANT")) {
                self.check_rope_invariant = true;
            } else if (std.mem.eql(u8, ch, "ATTN_OUTPUT")) {
                self.check_attn_output = true;
            } else if (std.mem.eql(u8, ch, "SET_ROWS")) {
                self.check_set_rows = true;
            } else if (std.mem.eql(u8, ch, "SET_ROWS_POS")) {
                self.check_set_rows_pos = true;
            } else if (std.mem.eql(u8, ch, "ADD")) {
                self.check_add = true;
            } else if (std.mem.eql(u8, ch, "MUL_OUTPUT")) {
                self.check_mul_output = true;
            } else if (std.mem.eql(u8, ch, "MUL")) {
                self.check_mul = true;
            } else if (std.mem.eql(u8, ch, "RMS_INPUT")) {
                self.check_rms_input = true;
            } else if (std.mem.eql(u8, ch, "RMSNORM_COLUMNS")) {
                self.check_rmsnorm_columns = true;
            } else if (std.mem.eql(u8, ch, "RMSNORM")) {
                self.check_rmsnorm = true;
            } else if (std.mem.eql(u8, ch, "REPEAT")) {
                self.check_repeat = true;
            } else if (std.mem.eql(u8, ch, "REPEAT_SRC")) {
                self.check_repeat_src = true;
            } else if (std.mem.eql(u8, ch, "REPEAT_F16_OUT")) {
                self.check_repeat_f16_out = true;
            } else if (std.mem.eql(u8, ch, "SILU")) {
                self.check_silu = true;
            }
            return;
        }

        if (std.mem.eql(u8, rest, "FORCE_SYNC")) {
            self.force_sync = true;
        } else if (std.mem.eql(u8, rest, "DISABLE_BATCH_N")) {
            self.disable_batch_n = true;
        } else if (std.mem.eql(u8, rest, "DISABLE_P021")) {
            self.disable_p021 = true;
        } else if (std.mem.eql(u8, rest, "DEBUG_LOGITS_REGULAR")) {
            self.debug_logits_regular = true;
        } else if (std.mem.eql(u8, rest, "DEBUG_LOGITS_INPUT")) {
            self.debug_logits_input = true;
        } else if (std.mem.eql(u8, rest, "DEBUG_INPUT_BUFFER")) {
            self.debug_input_buffer = true;
        } else if (std.mem.eql(u8, rest, "DEBUG_LOGITS_OUTPUT")) {
            self.debug_logits_output = true;
        } else if (std.mem.eql(u8, rest, "VERIFY_WEIGHTS")) {
            self.verify_weights = true;
        } else if (std.mem.eql(u8, rest, "VERIFY_GPU_WEIGHTS")) {
            self.verify_gpu_weights = true;
        } else if (std.mem.eql(u8, rest, "VERIFY_GPU_INPUT")) {
            self.verify_gpu_input = true;
        }
    }
};

test "HotEnvFlags.record parses bool, numeric, and presence flags" {
    var flags = HotEnvFlags{};
    flags.record("UNRELATED_VAR", "1");
    flags.record("GGML_VK_TRACE_OPS", "true");
    flags.record("GGML_VK_TRACE_EVERY", "4");
    flags.record("GGML_VK_FENCE_WAIT_TIMEOUT_MS", "2500");
    flags.record("GGML_VK_CLEAR_SPARSE_DST", "0");
    flags.record("GGML_CHECK_P021", "1");
    flags.record("GGML_DISABLE_BATCH_N", "1");

    try std.testing.expect(flags.trace_ops);
    try std.testing.expectEqual(@as(usize, 4), flags.trace_every);
    try std.testing.expect(flags.has_fence_wait_timeout_ms);
    try std.testing.expectEqual(@as(u64, 2500), flags.fence_wait_timeout_ms);
    try std.testing.expect(flags.clear_sparse_dst);
    try std.testing.expect(flags.check_p021);
    try std.testing.expect(flags.disable_batch_n);
    try std.testing.expect(!flags.trace_nan);
}
