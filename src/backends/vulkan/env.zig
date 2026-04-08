// Environment variable handling for the Vulkan backend.
// Vulkan-specific variable names live here; generic env access lives in src/env.zig.

const root_env = @import("../../env.zig");

/// All environment variable names used by the Vulkan backend.
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp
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

    // Size overrides
    pub const FORCE_MAX_ALLOCATION_SIZE = "GGML_VK_FORCE_MAX_ALLOCATION_SIZE";
    pub const FORCE_MAX_BUFFER_SIZE = "GGML_VK_FORCE_MAX_BUFFER_SIZE";
    pub const SUBALLOCATION_BLOCK_SIZE = "GGML_VK_SUBALLOCATION_BLOCK_SIZE";

    // Optimization toggles
    pub const FORCE_MMVQ = "GGML_VK_FORCE_MMVQ";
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
