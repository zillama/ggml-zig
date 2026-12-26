// Backend interface functions (lines 13500-14300)
//
// This file implements the GGML backend interface for Vulkan, providing:
// - Backend initialization and lifecycle
// - Device enumeration and properties
// - Buffer type management
// - Operation support queries

const std = @import("std");
const builtin = @import("builtin");

const vk_mod = @import("core/vk.zig");
const vk = vk_mod.vk;

const instance = @import("device/instance.zig");
const device_mod = @import("device/device.zig");
const device_init = @import("device/device_init.zig");
const queue_mod = @import("device/queue.zig");
const instance_mod = @import("device/instance.zig");
const buffer = @import("memory/buffer.zig");
const buffer_type = @import("memory/buffer_type.zig");
const buffer_context = @import("memory/buffer_context.zig");
const graph = @import("compute/graph.zig");
const context_mod = @import("core/context.zig");
const layer_split = @import("core/layer_split.zig");
const env = @import("env.zig");
const pipeline_registry = @import("pipeline/pipeline_registry.zig");
const push_constants = @import("pipeline/push_constants.zig");
const autotune_mul_mat = @import("pipeline/autotune_mul_mat.zig");
const utils = @import("utils.zig");
const tensor_mod = @import("../../tensor.zig");
const ggml_root = @import("../../ggml.zig");
const compute_ops = @import("compute/ops.zig");
const matmul_ops = @import("compute/ops/matmul.zig");
const row_ops = @import("compute/ops/row.zig");
const tensor_ops = @import("compute/ops/tensor.zig");

// GGML type imports from parent module
const ggml_types = @import("../../types.zig");
const ggml_type = ggml_types.ggml_type;

const ggml_tensor = tensor_mod.Tensor(
    ggml_types.GGML_MAX_DIMS,
    ggml_types.GGML_MAX_SRC,
    ggml_types.GGML_MAX_OP_PARAMS,
    ggml_types.GGML_MAX_NAME,
);

/// Wait for `fence` with a finite timeout.
///
/// vulkan-zig's `waitForFences` wrapper returns a `Result` enum and does NOT
/// raise on VK_TIMEOUT. Ignoring the returned Result silently treats a hung
/// GPU as completed work, after which we reuse the still-in-flight fence and
/// report the subsequent submission as the failure site.
fn waitFenceWithTimeout(
    vkd: anytype,
    device: vk.Device,
    fence: vk.Fence,
    timeout_ns: u64,
    sync_log: bool,
    tag: []const u8,
) BackendError!void {
    const result = vkd.waitForFences(device, &.{fence}, vk.Bool32.true, timeout_ns) catch |err| {
        std.log.err("vk waitForFences({s}) failed: {any}", .{ tag, err });
        return BackendError.SyncFailed;
    };
    if (result == .timeout) {
        std.log.err("vk waitForFences({s}) timed out after {d} ms", .{ tag, timeout_ns / 1_000_000 });
        return BackendError.SyncFailed;
    }
    if (sync_log) {
        std.debug.print("vk waitForFences({s}): done\n", .{tag});
    }
}

fn opFromOpaque(op_ptr: *anyopaque) ?struct { op: GgmlOp, ne1: i64, ne2: i64 } {
    // Vendor API passes a `ggml_tensor *` here. Avoid pointer-tagging (non-portable).
    const addr = @intFromPtr(op_ptr);
    if (!std.mem.isAligned(addr, @alignOf(ggml_tensor))) return null;

    const t: *const ggml_tensor = @ptrCast(@alignCast(op_ptr));
    const op: GgmlOp = switch (t.op) {
        .NONE => .none,
        .DUP => .dup,
        .ADD => .add,
        .ADD_ID => .add_id,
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
        .FLASH_ATTN => .flash_attn_ext,
        .FLASH_ATTN_BACK => .flash_attn_back,
        .SSM_CONV => .ssm_conv,
        .SSM_SCAN => .ssm_scan,
        .WIN_PART => .win_part,
        .WIN_UNPART => .win_unpart,
        .GET_REL_POS => .get_rel_pos,
        .ADD_REL_POS => .add_rel_pos,
        .GATED_LINEAR_ATTN => .gated,
        .UNARY => .unary,
        .OPT_STEP_ADAMW => .opt_step_adamw,
        .FILL => .fill,
        .CUMSUM => .cumsum,
        .L2_NORM => .l2_norm,
        .SOLVE_TRI => .solve_tri,
        .TRI => .tri,
        else => return null,
    };
    return .{ .op = op, .ne1 = t.dims[1], .ne2 = t.dims[2] };
}

/// Backend device type classification
pub const BackendDevType = enum(u32) {
    cpu = 0,
    gpu = 1,
    igpu = 2, // Integrated GPU
    accel = 3, // Accelerator (NPU, etc.)
};

/// Backend capabilities
pub const BackendCaps = struct {
    async_ops: bool = false,
    host_buffer: bool = true,
    buffer_from_host_ptr: bool = false,
    events: bool = false,
};

/// Backend device properties
pub const BackendDevProps = struct {
    name: []const u8,
    description: []const u8,
    dev_type: BackendDevType,
    device_id: ?[]const u8,
    memory_free: u64,
    memory_total: u64,
    caps: BackendCaps,
};

/// Vulkan backend device context
pub const VkDeviceContext = struct {
    device_idx: usize,
    name: [256]u8,
    name_len: usize,
    description: [256]u8,
    desc_len: usize,
    is_integrated_gpu: bool,
    pci_bus_id: [16]u8,
    pci_bus_id_len: usize,

    pub fn getName(self: *const VkDeviceContext) []const u8 {
        return self.name[0..self.name_len];
    }

    pub fn getDescription(self: *const VkDeviceContext) []const u8 {
        return self.description[0..self.desc_len];
    }

    pub fn getPciBusId(self: *const VkDeviceContext) ?[]const u8 {
        if (self.pci_bus_id_len == 0) return null;
        return self.pci_bus_id[0..self.pci_bus_id_len];
    }
};

/// Vulkan backend context
const GraphPerfStats = struct {
    optimize_graph_ns: u64 = 0,
    fusion_detect_ns: u64 = 0,
    build_graph_ns: u64 = 0,
    submit_ns: u64 = 0,
    staging_input_ns: u64 = 0,
    synchronize_ns: u64 = 0,
    wait_almost_ready_fence_ns: u64 = 0,
    wait_fence_ns: u64 = 0,
    wait_queue_compute_ns: u64 = 0,
    wait_queue_transfer_ns: u64 = 0,
    staging_output_ns: u64 = 0,
    cleanup_ns: u64 = 0,
    submit_calls: u32 = 0,
    almost_ready_submit_calls: u32 = 0,
    fence_submit_calls: u32 = 0,
    unfenced_submit_calls: u32 = 0,
    staging_input_memcpy_ops: u32 = 0,
    staging_input_memcpy_bytes: u64 = 0,
    staging_input_memset_ops: u32 = 0,
    staging_input_memset_bytes: u64 = 0,
};

const GraphBuildOpPerfStats = struct {
    mul_mat_calls: u32 = 0,
    mul_mat_ns: u64 = 0,
    mul_mat_id_calls: u32 = 0,
    mul_mat_id_ns: u64 = 0,
    get_rows_calls: u32 = 0,
    get_rows_ns: u64 = 0,
    rope_calls: u32 = 0,
    rope_ns: u64 = 0,
    rms_norm_calls: u32 = 0,
    rms_norm_ns: u64 = 0,
    other_calls: u32 = 0,
    other_ns: u64 = 0,
    other_add: u32 = 0,
    other_mul: u32 = 0,
    other_cpy: u32 = 0,
    other_cont: u32 = 0,
    other_set_rows: u32 = 0,
    other_unary: u32 = 0,
    other_scale: u32 = 0,
    other_soft_max: u32 = 0,
    other_flash_attn: u32 = 0,
    other_ssm: u32 = 0,
    other_rest: u32 = 0,

    fn record(self: *GraphBuildOpPerfStats, op: ggml_root.ggml_op, elapsed_ns: u64) void {
        switch (op) {
            .MUL_MAT => {
                self.mul_mat_calls += 1;
                self.mul_mat_ns +|= elapsed_ns;
            },
            .MUL_MAT_ID => {
                self.mul_mat_id_calls += 1;
                self.mul_mat_id_ns +|= elapsed_ns;
            },
            .GET_ROWS => {
                self.get_rows_calls += 1;
                self.get_rows_ns +|= elapsed_ns;
            },
            .ROPE => {
                self.rope_calls += 1;
                self.rope_ns +|= elapsed_ns;
            },
            .RMS_NORM => {
                self.rms_norm_calls += 1;
                self.rms_norm_ns +|= elapsed_ns;
            },
            else => {
                self.other_calls += 1;
                self.other_ns +|= elapsed_ns;
                switch (op) {
                    .ADD, .ADD_ID => self.other_add += 1,
                    .MUL => self.other_mul += 1,
                    .CPY, .DUP => self.other_cpy += 1,
                    .CONT => self.other_cont += 1,
                    .SET_ROWS => self.other_set_rows += 1,
                    .UNARY => self.other_unary += 1,
                    .SCALE => self.other_scale += 1,
                    .SOFT_MAX => self.other_soft_max += 1,
                    .FLASH_ATTN => self.other_flash_attn += 1,
                    .SSM_CONV, .SSM_SCAN => self.other_ssm += 1,
                    else => self.other_rest += 1,
                }
            },
        }
    }
};

fn addBuildPhaseStats(dst: *graph.BuildGraphPhasePerfStats, src: graph.BuildGraphPhasePerfStats) void {
    dst.hazard_check_ns +|= src.hazard_check_ns;
    dst.hazard_record_ns +|= src.hazard_record_ns;
    dst.forced_sync_ns +|= src.forced_sync_ns;
    dst.dispatch_ns +|= src.dispatch_ns;
    dst.forced_sync_count +|= src.forced_sync_count;
    dst.tensor_range_queries +|= src.tensor_range_queries;
    dst.tensor_range_records +|= src.tensor_range_records;
}

const MultiDevicePerfSummary = struct {
    build_ops: GraphBuildOpPerfStats = .{},
    build_phases: graph.BuildGraphPhasePerfStats = .{},
    build_graph_ns: u64 = 0,
    submit_calls: u32 = 0,
    fence_submit_calls: u32 = 0,
    unfenced_submit_calls: u32 = 0,
};

const ScheduledNodeMap = std.AutoHashMap(*ggml_root.ggml_tensor_struct, void);
const TensorUseCountMap = std.AutoHashMap(*const ggml_root.ggml_tensor_struct, u32);

const GraphScratch = struct {
    allocator: std.mem.Allocator,
    new_order: std.ArrayList(*ggml_root.ggml_tensor_struct) = .empty,
    used: std.ArrayList(bool) = .empty,
    current_set: std.ArrayList(usize) = .empty,
    current_set_flags: std.ArrayList(bool) = .empty,
    scheduled_nodes: ScheduledNodeMap,
    src_use_count: TensorUseCountMap,

    fn init(allocator: std.mem.Allocator) GraphScratch {
        return .{
            .allocator = allocator,
            .scheduled_nodes = ScheduledNodeMap.init(allocator),
            .src_use_count = TensorUseCountMap.init(allocator),
        };
    }

    fn deinit(self: *GraphScratch) void {
        self.new_order.deinit(self.allocator);
        self.used.deinit(self.allocator);
        self.current_set.deinit(self.allocator);
        self.current_set_flags.deinit(self.allocator);
        self.scheduled_nodes.deinit();
        self.src_use_count.deinit();
    }

    fn prepareOrder(self: *GraphScratch, n_nodes: usize) !void {
        try self.new_order.resize(self.allocator, n_nodes);
        try self.used.resize(self.allocator, n_nodes);
        try self.current_set_flags.resize(self.allocator, n_nodes);
        @memset(self.used.items, false);
        @memset(self.current_set_flags.items, false);
        self.current_set.clearRetainingCapacity();
        self.scheduled_nodes.clearRetainingCapacity();
    }

    fn resetCurrentSet(self: *GraphScratch) void {
        for (self.current_set.items) |idx| {
            self.current_set_flags.items[idx] = false;
        }
        self.current_set.clearRetainingCapacity();
    }

    fn appendCurrentSet(self: *GraphScratch, idx: usize) !void {
        if (self.current_set_flags.items[idx]) return;
        self.current_set_flags.items[idx] = true;
        try self.current_set.append(self.allocator, idx);
    }

    fn currentSetContains(self: *const GraphScratch, idx: usize) bool {
        return self.current_set_flags.items[idx];
    }

    fn prepareUseCounts(self: *GraphScratch) *TensorUseCountMap {
        self.src_use_count.clearRetainingCapacity();
        return &self.src_use_count;
    }
};

pub const VkBackendContext = struct {
    name: [64]u8 = undefined,
    name_len: usize = 0,
    device_idx: usize = 0,

    // Device reference
    device: ?*device_mod.VkDevice = null,

    // Synchronization
    fence: vk.Fence = .null_handle,
    fence_pending: bool = false,
    marked_async_pending: bool = false,
    almost_ready_fence: vk.Fence = .null_handle,
    pending_exec_fence: vk.Fence = .null_handle,
    multi_device_fences: [instance.GGML_VK_MAX_DEVICES]vk.Fence = @splat(.null_handle),
    multi_device_fences_pending: u16 = 0,
    multi_device_backends: [instance.GGML_VK_MAX_DEVICES]?*VkBackendContext = @splat(null),
    multi_device_backend_allocs: [instance.GGML_VK_MAX_DEVICES]?std.mem.Allocator = @splat(null),
    multi_device_sched_arena: ?std.heap.ArenaAllocator = null,
    semaphore_idx: u32 = 0,
    event_idx: u32 = 0,

    // Compute state
    compute_ctx: ?*graph.GraphComputeContext = null,

    // Statistics
    disable_gpu: bool = false,
    submit_count: u64 = 0,
    last_total_mul_mat_bytes: u64 = 0,
    trace_graph_perf: bool = false,
    trace_matmul_id_stats: bool = false,
    trace_matvec_scratch_stats: bool = false,
    trace_get_rows_scratch_stats: bool = false,
    trace_repeat_scratch_stats: bool = false,
    graph_perf_stats: GraphPerfStats = .{},
    graph_scratch: ?*GraphScratch = null,

    // Used only when Vulkan cannot prove that submitted work has finished.
    // `pending_free_next` is a non-owning intrusive-list link. The list retains
    // this context and its original allocator until registry shutdown can retry
    // the drain and free it; that allocator must remain valid through shutdown.
    pending_free_allocator: std.mem.Allocator = undefined,
    pending_free_next: ?*VkBackendContext = null,
    pending_free_queued: bool = false,

    pub fn getName(self: *const VkBackendContext) []const u8 {
        return self.name[0..self.name_len];
    }

    pub fn setName(self: *VkBackendContext, name: []const u8) void {
        const len = @min(name.len, self.name.len);
        @memcpy(self.name[0..len], name[0..len]);
        self.name_len = len;
    }
};

/// Backend interface function pointers
pub const BackendInterface = struct {
    get_name: ?*const fn (*VkBackendContext) []const u8 = null,
    free: ?*const fn (*VkBackendContext) void = null,
    set_tensor_async: ?*const fn (*VkBackendContext, *anyopaque, []const u8) BackendError!void = null,
    get_tensor_async: ?*const fn (*VkBackendContext, *anyopaque, []u8) BackendError!void = null,
    cpy_tensor_async: ?*const fn (*VkBackendContext, *anyopaque, *anyopaque) BackendError!void = null,
    synchronize: ?*const fn (*VkBackendContext) BackendError!void = null,
    graph_plan_create: ?*const fn (*VkBackendContext, *anyopaque) ?*anyopaque = null,
    graph_plan_free: ?*const fn (?*anyopaque) void = null,
    graph_plan_compute: ?*const fn (*VkBackendContext, ?*anyopaque) BackendError!void = null,
    graph_compute: ?*const fn (*VkBackendContext, *anyopaque) BackendError!void = null,
};

/// Device interface function pointers
pub const DeviceInterface = struct {
    get_name: ?*const fn (*VkDeviceContext) []const u8 = null,
    get_description: ?*const fn (*VkDeviceContext) []const u8 = null,
    get_memory: ?*const fn (*VkDeviceContext, *u64, *u64) void = null,
    get_type: ?*const fn (*VkDeviceContext) BackendDevType = null,
    get_props: ?*const fn (*VkDeviceContext) BackendDevProps = null,
    init_backend: ?*const fn (*VkDeviceContext, ?[]const u8, std.mem.Allocator) BackendError!*VkBackendContext = null,
    get_buffer_type: ?*const fn (*VkDeviceContext) ?*buffer_type.VkBufferTypeContext = null,
    get_host_buffer_type: ?*const fn (*VkDeviceContext) ?*buffer_type.VkBufferTypeContext = null,
    supports_op: ?*const fn (*VkDeviceContext, *anyopaque) bool = null,
    supports_buft: ?*const fn (*VkDeviceContext, ?*buffer_type.VkBufferTypeContext) bool = null,
    offload_op: ?*const fn (*VkDeviceContext, *anyopaque) bool = null,
};

/// Backend operation errors
pub const BackendError = error{
    NotInitialized,
    DeviceNotFound,
    OutOfMemory,
    GraphComputeFailed,
    SyncFailed,
    InvalidOperation,
    UnsupportedOp,
    VulkanError,
};

fn mapMultiDeviceFailure(err: buffer_context.MultiDeviceError) BackendError {
    return switch (err) {
        error.DeviceLost, error.TransferFailed => blk: {
            std.log.warn("vk multi-device failure mapped to VulkanError: {s}", .{@errorName(err)});
            break :blk BackendError.VulkanError;
        },
        error.OutOfMemory => BackendError.OutOfMemory,
        else => blk: {
            std.log.warn("vk multi-device failure mapped to GraphComputeFailed: {s}", .{@errorName(err)});
            break :blk BackendError.GraphComputeFailed;
        },
    };
}

fn mapGraphComputeFailure(err: graph.GraphComputeError) BackendError {
    return switch (err) {
        error.SyncFailed => BackendError.SyncFailed,
        error.OutOfMemory => BackendError.OutOfMemory,
        else => blk: {
            std.log.warn("vk graph compute failure mapped to GraphComputeFailed: {s}", .{@errorName(err)});
            break :blk BackendError.GraphComputeFailed;
        },
    };
}

fn logAndMapVulkanError(stage: []const u8, device_idx: usize, err: anyerror) BackendError {
    std.log.err("vk {s} failed (device={d}): {s}", .{ stage, device_idx, @errorName(err) });
    return if (err == error.OutOfMemory) BackendError.OutOfMemory else BackendError.VulkanError;
}

fn logAndMapSyncError(stage: []const u8, device_idx: usize, err: anyerror) BackendError {
    std.log.err("vk {s} sync failed (device={d}): {s}", .{ stage, device_idx, @errorName(err) });
    return BackendError.SyncFailed;
}

/// GGML Backend API version
pub const BACKEND_API_VERSION: u32 = 1;

/// Vulkan backend name prefix
pub const VK_NAME_PREFIX = "Vulkan";

const SubmitTraceKind = enum {
    almost_ready,
    fence,
    unfenced,
};

fn startPerfTimer(enabled: bool) ?utils.Timer {
    return if (enabled) utils.Timer.start() else null;
}

fn recordGraphSubmit(ctx: *VkBackendContext, kind: SubmitTraceKind, timer: ?utils.Timer) void {
    if (!ctx.trace_graph_perf) return;

    ctx.graph_perf_stats.submit_calls += 1;
    ctx.submit_count += 1;
    if (timer) |t| {
        ctx.graph_perf_stats.submit_ns += t.read();
    }

    switch (kind) {
        .almost_ready => ctx.graph_perf_stats.almost_ready_submit_calls += 1,
        .fence => ctx.graph_perf_stats.fence_submit_calls += 1,
        .unfenced => ctx.graph_perf_stats.unfenced_submit_calls += 1,
    }
}

fn sumStagingMemcpyBytes(memcpys: []const context_mod.VkStagingMemcpy) u64 {
    var total: u64 = 0;
    for (memcpys) |op| {
        total +|= @as(u64, @intCast(op.n));
    }
    return total;
}

fn sumStagingMemsetBytes(memsets: []const context_mod.VkStagingMemset) u64 {
    var total: u64 = 0;
    for (memsets) |op| {
        total +|= @as(u64, @intCast(op.n));
    }
    return total;
}

fn executeStagingInputsWithPerf(ctx: *VkBackendContext, vkctx: *context_mod.VkContext) void {
    if (!ctx.trace_graph_perf) {
        context_mod.execute_staging_inputs(vkctx);
        return;
    }

    ctx.graph_perf_stats.staging_input_memcpy_ops +|= @as(u32, @intCast(vkctx.in_memcpys.items.len));
    ctx.graph_perf_stats.staging_input_memcpy_bytes +|= sumStagingMemcpyBytes(vkctx.in_memcpys.items);
    ctx.graph_perf_stats.staging_input_memset_ops +|= @as(u32, @intCast(vkctx.memsets.items.len));
    ctx.graph_perf_stats.staging_input_memset_bytes +|= sumStagingMemsetBytes(vkctx.memsets.items);

    const staging_timer = startPerfTimer(true);
    context_mod.execute_staging_inputs(vkctx);
    if (staging_timer) |t| {
        ctx.graph_perf_stats.staging_input_ns +|= t.read();
    }
}

fn logGraphTraceSummary(
    ctx: *VkBackendContext,
    total_ns: u64,
    n_nodes: usize,
    multi_device: bool,
    total_mul_mat_bytes: u64,
    build_ops: GraphBuildOpPerfStats,
    build_phases: graph.BuildGraphPhasePerfStats,
) void {
    if (ctx.trace_graph_perf) {
        const perf = ctx.graph_perf_stats;
        std.debug.print(
            "vk graph-perf: nodes={} multi_device={} submits={} unfenced={} fence={} almost_ready={} optimize_ns={} fusion_detect_ns={} build_ns={} staging_input_ns={} submit_ns={} sync_ns={} wait_almost_ready_ns={} wait_fence_ns={} wait_queue_compute_ns={} wait_queue_transfer_ns={} staging_output_ns={} cleanup_ns={} total_ns={} mul_mat_bytes={}\n",
            .{
                n_nodes,
                multi_device,
                perf.submit_calls,
                perf.unfenced_submit_calls,
                perf.fence_submit_calls,
                perf.almost_ready_submit_calls,
                perf.optimize_graph_ns,
                perf.fusion_detect_ns,
                perf.build_graph_ns,
                perf.staging_input_ns,
                perf.submit_ns,
                perf.synchronize_ns,
                perf.wait_almost_ready_fence_ns,
                perf.wait_fence_ns,
                perf.wait_queue_compute_ns,
                perf.wait_queue_transfer_ns,
                perf.staging_output_ns,
                perf.cleanup_ns,
                total_ns,
                total_mul_mat_bytes,
            },
        );
        std.debug.print(
            "vk graph-staging: input_ns={} input_memcpy_ops={} input_memcpy_bytes={} input_memset_ops={} input_memset_bytes={} output_ns={}\n",
            .{
                perf.staging_input_ns,
                perf.staging_input_memcpy_ops,
                perf.staging_input_memcpy_bytes,
                perf.staging_input_memset_ops,
                perf.staging_input_memset_bytes,
                perf.staging_output_ns,
            },
        );
        std.debug.print(
            "vk graph-build: mul_mat_calls={} mul_mat_ns={} mul_mat_id_calls={} mul_mat_id_ns={} get_rows_calls={} get_rows_ns={} rope_calls={} rope_ns={} rms_norm_calls={} rms_norm_ns={} other_calls={} other_ns={}\n",
            .{
                build_ops.mul_mat_calls,
                build_ops.mul_mat_ns,
                build_ops.mul_mat_id_calls,
                build_ops.mul_mat_id_ns,
                build_ops.get_rows_calls,
                build_ops.get_rows_ns,
                build_ops.rope_calls,
                build_ops.rope_ns,
                build_ops.rms_norm_calls,
                build_ops.rms_norm_ns,
                build_ops.other_calls,
                build_ops.other_ns,
            },
        );
        std.debug.print(
            "vk graph-build-other: add={} mul={} cpy={} cont={} set_rows={} unary={} scale={} soft_max={} flash_attn={} ssm={} rest={}\n",
            .{
                build_ops.other_add,
                build_ops.other_mul,
                build_ops.other_cpy,
                build_ops.other_cont,
                build_ops.other_set_rows,
                build_ops.other_unary,
                build_ops.other_scale,
                build_ops.other_soft_max,
                build_ops.other_flash_attn,
                build_ops.other_ssm,
                build_ops.other_rest,
            },
        );
        std.debug.print(
            "vk graph-build-phases: hazard_check_ns={} hazard_record_ns={} forced_sync_ns={} forced_sync_count={} dispatch_ns={} tensor_range_queries={} tensor_range_records={}\n",
            .{
                build_phases.hazard_check_ns,
                build_phases.hazard_record_ns,
                build_phases.forced_sync_ns,
                build_phases.forced_sync_count,
                build_phases.dispatch_ns,
                build_phases.tensor_range_queries,
                build_phases.tensor_range_records,
            },
        );
    }

    if (ctx.trace_matmul_id_stats) {
        const stats = matmul_ops.snapshotMulMatIdRouteStats();
        const total_routes = stats.vec_id + stats.vec_id_candidate_fallback + stats.per_batch_slice + stats.per_expert_slot + stats.direct;
        std.debug.print(
            "mul_mat_id-stats: graph_mul_mat_id_calls={} total_routes={} vec_id={} vec_id_fused={} vec_id_quantize_y={} vec_id_x_staged={} vec_id_ns={} vec_id_candidate_fallback={} per_batch_slice={} per_batch_slice_ns={} per_expert_slot={} per_expert_slot_ns={} direct={} direct_quantize_y={} direct_staged_lowp={} direct_ns={}\n",
            .{
                build_ops.mul_mat_id_calls,
                total_routes,
                stats.vec_id,
                stats.vec_id_fused,
                stats.vec_id_quantize_y,
                stats.vec_id_x_staged,
                stats.vec_id_ns,
                stats.vec_id_candidate_fallback,
                stats.per_batch_slice,
                stats.per_batch_slice_ns,
                stats.per_expert_slot,
                stats.per_expert_slot_ns,
                stats.direct,
                stats.direct_quantize_y,
                stats.direct_staged_lowp,
                stats.direct_ns,
            },
        );
    }

    if (ctx.trace_matvec_scratch_stats) {
        const stats = matmul_ops.snapshotMatVecScratchStats();
        std.debug.print(
            "matvec_scratch-stats: nc_direct_calls={} regular_noncontig_calls={} regular_x_staged={} regular_y_staged={} regular_dst_copyback={} regular_q8_1_y_quantized={} regular_x_stage_ns={} regular_q8_1_quantize_ns={} regular_x_reuse_sync_calls={} regular_x_reuse_sync_ns={} regular_y_reuse_sync_calls={} regular_y_reuse_sync_ns={} regular_z_reuse_sync_calls={} regular_z_reuse_sync_ns={} regular_pre_dispatch_sync_calls={} regular_pre_dispatch_sync_ns={} regular_pre_dispatch_sync_collapsed={} nc_cpu_upload_calls={} nc_cpu_x_upload={} nc_cpu_y_upload={} nc_cpu_dst_copyback={}\n",
            .{
                stats.nc_direct_calls,
                stats.regular_noncontig_calls,
                stats.regular_x_staged,
                stats.regular_y_staged,
                stats.regular_dst_copyback,
                stats.regular_q8_1_y_quantized,
                stats.regular_x_stage_ns,
                stats.regular_q8_1_quantize_ns,
                stats.regular_x_reuse_sync_calls,
                stats.regular_x_reuse_sync_ns,
                stats.regular_y_reuse_sync_calls,
                stats.regular_y_reuse_sync_ns,
                stats.regular_z_reuse_sync_calls,
                stats.regular_z_reuse_sync_ns,
                stats.regular_pre_dispatch_sync_calls,
                stats.regular_pre_dispatch_sync_ns,
                stats.regular_pre_dispatch_sync_collapsed,
                stats.nc_cpu_upload_calls,
                stats.nc_cpu_x_upload,
                stats.nc_cpu_y_upload,
                stats.nc_cpu_dst_copyback,
            },
        );
    }

    if (ctx.trace_get_rows_scratch_stats) {
        const stats = row_ops.snapshotGetRowsScratchStats();
        std.debug.print(
            "get_rows_scratch-stats: s1_host_upload_calls={} s1_host_upload_bytes={} s1_device_copy_calls={} s1_device_copy_bytes={} dst_copyback_calls={} dst_copyback_bytes={}\n",
            .{
                stats.scratch_s1_host_upload_calls,
                stats.scratch_s1_host_upload_bytes,
                stats.scratch_s1_device_copy_calls,
                stats.scratch_s1_device_copy_bytes,
                stats.scratch_dst_copyback_calls,
                stats.scratch_dst_copyback_bytes,
            },
        );
    }

    if (ctx.trace_repeat_scratch_stats) {
        const stats = tensor_ops.snapshotRepeatScratchStats();
        std.debug.print(
            "repeat_scratch-stats: f16_fallback_calls={} src_scratch_bytes={} dst_scratch_bytes={}\n",
            .{
                stats.f16_fallback_calls,
                stats.src_scratch_bytes,
                stats.dst_scratch_bytes,
            },
        );
    }
}

fn finishSynchronizeCleanup(ctx: *VkBackendContext, dev: *device_mod.VkDevice, vkd: vk.DeviceWrapper) BackendError!void {
    const cleanup_timer = startPerfTimer(ctx.trace_graph_perf);
    buffer_context.flushDeferredDestroys(dev.idx);
    context_mod.queue_command_pools_cleanup(dev, vkd) catch |err| return logAndMapSyncError("finishSynchronizeCleanup.pool_cleanup", ctx.device_idx, err);
    if (ctx.trace_graph_perf) {
        if (cleanup_timer) |t| {
            ctx.graph_perf_stats.cleanup_ns += t.read();
        }
    }
}

fn isContiguousTensor(t: *const ggml_root.ggml_tensor_struct) bool {
    return @constCast(t).is_contiguous();
}

fn trackedMulMatBytes(node: *const ggml_root.ggml_tensor_struct) u64 {
    return switch (node.op) {
        .MUL_MAT, .MUL_MAT_ID => blk: {
            const src0 = node.src[0] orelse break :blk 0;
            break :blk @as(u64, @intCast(src0.nbytes()));
        },
        else => 0,
    };
}

fn toComputeType(t: ggml_type) compute_ops.GgmlType {
    return compute_ops.GgmlType.fromGgmlType(t);
}

const supportsQ8_1MatVecSrcTypeBackend = compute_ops.supportsQ8_1MatVecSrcType;

fn canUseMulMatVecIdFusionPath(mmid: *const ggml_root.ggml_tensor_struct) bool {
    const src0 = mmid.src[0] orelse return false;
    const src1 = mmid.src[1] orelse return false;
    const ids = mmid.src[2] orelse return false;

    const src0_type = toComputeType(src0.type_);
    const src1_type = toComputeType(src1.type_);
    const dst_type = toComputeType(mmid.type_);

    const supported_src1 = src1_type == .f32 or (src1_type == .q8_1 and supportsQ8_1MatVecSrcTypeBackend(src0_type));

    return ids.dims[1] == 1 and
        supported_src1 and
        dst_type == .f32 and
        (src0_type == .f32 or src0_type == .f16 or src0_type == .bf16 or src0_type.isQuantized());
}

fn isStandaloneContiguousTensor(t: *const ggml_root.ggml_tensor_struct) bool {
    return isContiguousTensor(t) and t.view_offs == 0;
}

fn canFuseMulMatIdMulCommon(
    mmid: *const ggml_root.ggml_tensor_struct,
    mul: *const ggml_root.ggml_tensor_struct,
) bool {
    if (mul.op != .MUL) return false;

    const scale = blk: {
        if (mul.src[0] == mmid) break :blk mul.src[1];
        if (mul.src[1] == mmid) break :blk mul.src[0];
        break :blk null;
    } orelse return false;

    if (scale.buffer == null) return false;
    if (mmid.type_ != scale.type_) return false;
    if (!isStandaloneContiguousTensor(scale)) return false;
    if (!sameTensorLayoutTensor(mmid, mul)) return false;

    if (scale.dims[0] != 1 or
        scale.dims[1] != mul.dims[1] or
        scale.dims[2] != 1 or
        scale.dims[3] != 1)
    {
        return false;
    }

    return true;
}

fn sameTensorLayoutTensor(a: *const ggml_root.ggml_tensor_struct, b: *const ggml_root.ggml_tensor_struct) bool {
    if (a.type_ != b.type_) return false;
    if (!std.mem.eql(i64, a.dims[0..], b.dims[0..])) return false;
    if (!std.mem.eql(usize, a.strides[0..], b.strides[0..])) return false;
    return true;
}

fn buildTensorUseCountMap(
    counts: *TensorUseCountMap,
    cgraph: *const ggml_root.ggml_cgraph,
    n_nodes: usize,
) !void {
    counts.clearRetainingCapacity();

    var i: usize = 0;
    while (i < n_nodes) : (i += 1) {
        const node = cgraph.graph.nodes[i];
        if (hasZeroExtent(node)) continue;

        for (node.src) |maybe_src| {
            const src_t = maybe_src orelse continue;

            // Count every graph source edge. A source can have a Vulkan allocation
            // without carrying a GGML buffer marker, and fusion safety depends on
            // its full graph use count rather than that marker. Structural view
            // edges count too because they keep the underlying value live.
            const gop = try counts.getOrPut(src_t);
            if (!gop.found_existing) gop.value_ptr.* = 0;
            gop.value_ptr.* += 1;
        }
    }
}

fn tensorUserCount(counts: *const TensorUseCountMap, needle: *const ggml_root.ggml_tensor_struct) u32 {
    return counts.get(needle) orelse 0;
}

fn canFuseMulMatIdAdditionalOps(
    cgraph: *const ggml_root.ggml_cgraph,
    start_idx: usize,
    n_nodes: usize,
    num_ops: usize,
    counts: *const TensorUseCountMap,
) bool {
    if (start_idx + num_ops >= n_nodes) return false;

    const mmid = cgraph.graph.nodes[start_idx];
    if (mmid.op != .MUL_MAT_ID or mmid.buffer == null) return false;
    if (!canUseMulMatVecIdFusionPath(mmid)) return false;

    const first = cgraph.graph.nodes[start_idx + 1];
    if (tensorUserCount(counts, mmid) != 1) return false;

    if (num_ops == 1 and first.op == .ADD_ID) {
        const bias = first.src[1] orelse return false;
        if (first.src[0] != mmid) return false;
        if (bias.buffer == null) return false;
        if (mmid.type_ != bias.type_) return false;
        if (!isStandaloneContiguousTensor(bias)) return false;
        if (mmid.src[2] != first.src[2]) return false;
        if (!sameTensorLayoutTensor(mmid, first)) return false;
        return true;
    }

    if (num_ops == 1 and first.op == .MUL) {
        return canFuseMulMatIdMulCommon(mmid, first);
    }

    if (num_ops == 2 and first.op == .ADD_ID) {
        const bias = first.src[1] orelse return false;
        const mul = cgraph.graph.nodes[start_idx + 2];
        if (first.src[0] != mmid) return false;
        if (bias.buffer == null) return false;
        if (mmid.type_ != bias.type_) return false;
        if (!isStandaloneContiguousTensor(bias)) return false;
        if (mmid.src[2] != first.src[2]) return false;
        if (!sameTensorLayoutTensor(mmid, first)) return false;
        if (tensorUserCount(counts, first) != 1) return false;
        return canFuseMulMatIdMulCommon(first, mul);
    }

    return false;
}

fn detectMulMatIdAdditionalFusedOps(
    cgraph: *const ggml_root.ggml_cgraph,
    start_idx: usize,
    n_nodes: usize,
    counts: *const TensorUseCountMap,
) i32 {
    if (canFuseMulMatIdAdditionalOps(cgraph, start_idx, n_nodes, 2, counts)) return 2;
    if (canFuseMulMatIdAdditionalOps(cgraph, start_idx, n_nodes, 1, counts)) return 1;
    return 0;
}

fn isSupportedRopeFusionMode(mode: i32) bool {
    return mode == 0 or mode == 2;
}

fn tensorsOverlapButNotEqual(
    a: *const ggml_root.ggml_tensor_struct,
    b: *const ggml_root.ggml_tensor_struct,
) bool {
    if (a.buffer == null or b.buffer == null) return false;

    const global_ctx = buffer_context.getGlobalContext() orelse return false;
    const a_buf = global_ctx.getTensorBuffer(@constCast(a)) orelse return false;
    const b_buf = global_ctx.getTensorBuffer(@constCast(b)) orelse return false;
    if (a_buf != b_buf) return false;

    const a_base = global_ctx.getTensorOffset(@constCast(a)) + @as(u64, @intCast(a.view_offs));
    const b_base = global_ctx.getTensorOffset(@constCast(b)) + @as(u64, @intCast(b.view_offs));
    const a_size: u64 = @intCast(@constCast(a).nbytes());
    const b_size: u64 = @intCast(@constCast(b).nbytes());

    if (a_base == b_base and a_size == b_size) return false;

    return (b_base <= a_base and a_base < b_base + b_size) or
        (a_base <= b_base and b_base < a_base + a_size);
}

fn canFuseRmsNormMulBase(
    cgraph: *const ggml_root.ggml_cgraph,
    start_idx: usize,
    n_nodes: usize,
) bool {
    if (start_idx + 1 >= n_nodes) return false;

    const rms = cgraph.graph.nodes[start_idx];
    if (rms.op != .RMS_NORM or rms.buffer == null) return false;
    const rms_src0 = rms.src[0] orelse return false;
    if (rms_src0.buffer == null) return false;

    const mul = cgraph.graph.nodes[start_idx + 1];
    if (mul.op != .MUL or mul.buffer == null) return false;
    const mul_src0 = mul.src[0] orelse return false;
    const mul_src1 = mul.src[1] orelse return false;

    if (mul_src0 != rms and mul_src1 != rms) return false;

    const scale = if (mul_src0 == rms) mul_src1 else mul_src0;
    if (scale.buffer == null) return false;

    if (!sameTensorLayoutTensor(rms, mul)) return false;
    // Allow broadcast scale tensors (e.g. [head_dim, 1, 1, 1] over [head_dim, n_heads, 1, 1]);
    // rms_norm.comp indexes data_b via src1_idx() and fastmod(col, p.ne10).
    if (scale.type_ != mul.type_) return false;
    if (scale.strides[0] != @as(usize, @intCast(scale.type_.type_size()))) return false;
    if (scale.dims[0] <= 0 or scale.dims[1] <= 0 or scale.dims[2] <= 0 or scale.dims[3] <= 0) return false;
    if (!@constCast(mul).can_repeat(scale)) return false;
    if (rms.type_ != .F32 or mul.type_ != .F32) return false;

    return true;
}

fn canFuseRmsNormMulRopeBase(
    dev: *const device_mod.VkDevice,
    cgraph: *const ggml_root.ggml_cgraph,
    start_idx: usize,
    n_nodes: usize,
) bool {
    if (dev.disable_fusion) return false;
    if (dev.properties.limits.max_push_constants_size < @sizeOf(push_constants.OpRmsNormMulRopePushConstants)) return false;
    if (!canFuseRmsNormMulBase(cgraph, start_idx, n_nodes)) return false;
    if (start_idx + 2 >= n_nodes) return false;

    const rms = cgraph.graph.nodes[start_idx + 0];
    const mul = cgraph.graph.nodes[start_idx + 1];
    const rope = cgraph.graph.nodes[start_idx + 2];

    if (rope.op != .ROPE or rope.buffer == null) return false;
    if (rope.src[0] != mul) return false;

    const rope_pos = rope.src[1] orelse return false;
    if (rope_pos.buffer == null) return false;

    // Bundled fused kernels are F32-only (`rms_norm_mul_rope_f32_f32` / `rms_norm_mul_rope_neox_f32`).
    const rms_src0 = rms.src[0] orelse return false;
    const other_src = if (mul.src[0] == rms)
        mul.src[1] orelse return false
    else
        mul.src[0] orelse return false;
    if (rms.type_ != .F32 or mul.type_ != .F32 or rope.type_ != .F32 or rms_src0.type_ != .F32 or other_src.type_ != .F32) {
        return false;
    }

    if (!isContiguousTensor(rms) or !isContiguousTensor(mul) or !isContiguousTensor(rope)) {
        return false;
    }

    const rope_mode = rope.op_params[2];
    if (!isSupportedRopeFusionMode(rope_mode)) return false;
    if (mul.dims[0] > 1024) return false;

    if (!dev.pipeline_registry_initialized) return false;
    const fused_pip = if (rope_mode == 0)
        dev.pipeline_registry.pipelines.pipeline_rms_norm_mul_rope_norm
    else
        dev.pipeline_registry.pipelines.pipeline_rms_norm_mul_rope_neox;
    const pip = fused_pip orelse return false;
    if (!pip.compiled.load(.acquire)) return false;

    if (tensorsOverlapButNotEqual(rms_src0, rope) or tensorsOverlapButNotEqual(other_src, rope)) {
        return false;
    }

    return true;
}

fn canFuseRopeSetRowsBase(
    cgraph: *const ggml_root.ggml_cgraph,
    start_idx: usize,
    n_nodes: usize,
) bool {
    if (start_idx + 2 >= n_nodes) return false;

    const rope = cgraph.graph.nodes[start_idx + 0];
    const view = cgraph.graph.nodes[start_idx + 1];
    const set_rows = cgraph.graph.nodes[start_idx + 2];

    if (rope.op != .ROPE or rope.buffer == null) return false;
    if (view.op != .VIEW) return false;
    if (set_rows.op != .SET_ROWS or set_rows.buffer == null) return false;
    if (view.src[0] != rope or set_rows.src[0] != view) return false;

    const rope_src0 = rope.src[0] orelse return false;
    if (rope_src0.dims[3] != 1) return false;

    const rope_pos = rope.src[1] orelse return false;
    if (rope_pos.buffer == null) return false;

    if (set_rows.type_ != .F32 and set_rows.type_ != .F16) return false;

    const row_indices = set_rows.src[1] orelse return false;
    if (row_indices.type_ != .I64 or row_indices.buffer == null) return false;

    if (!isContiguousTensor(view) or view.dims[0] != rope.dims[0] * rope.dims[1]) {
        return false;
    }

    if (!isSupportedRopeFusionMode(rope.op_params[2])) return false;

    return true;
}

fn canFuseTopkMoeCommon(
    dev: *const device_mod.VkDevice,
    softmax: *const ggml_root.ggml_tensor_struct,
    weights: *const ggml_root.ggml_tensor_struct,
    ids: *const ggml_root.ggml_tensor_struct,
) bool {
    const logits = softmax.src[0] orelse return false;

    if (softmax.buffer == null or logits.buffer == null or weights.buffer == null or ids.buffer == null) {
        return false;
    }
    if (logits.type_ != .F32 or weights.type_ != .F32 or ids.type_ != .I32) {
        return false;
    }
    if (!isContiguousTensor(logits) or !isContiguousTensor(weights)) {
        return false;
    }

    const scale = @as(f32, @bitCast(softmax.op_params[0]));
    const max_bias = @as(f32, @bitCast(softmax.op_params[1]));
    if (scale != 1.0 or max_bias != 0.0) {
        return false;
    }
    if (softmax.src[1] != null or softmax.src[2] != null) {
        return false;
    }

    const n_expert: u32 = @intCast(softmax.dims[0]);
    if (!std.math.isPowerOfTwo(n_expert) or n_expert > (@as(u32, 1) << @intCast(compute_ops.NUM_TOPK_MOE_PIPELINES - 1))) {
        return false;
    }

    const ids_type_size = ids.type_.type_size();
    if (ids_type_size == 0 or ids.strides[1] / ids_type_size != n_expert) {
        return false;
    }

    if (!dev.subgroup_arithmetic or !dev.subgroup_shuffle or !dev.subgroup_require_full_support or dev.disable_fusion) {
        return false;
    }

    return true;
}

fn canFuseTopkMoeEarlySoftmax(
    dev: *const device_mod.VkDevice,
    cgraph: *const ggml_root.ggml_cgraph,
    start_idx: usize,
    n_nodes: usize,
    with_norm: bool,
    counts: *const TensorUseCountMap,
) bool {
    const last_rel: usize = if (with_norm) 9 else 4;
    if (start_idx + last_rel >= n_nodes) return false;

    const softmax = cgraph.graph.nodes[start_idx + 0];
    const reshape0 = cgraph.graph.nodes[start_idx + 1];
    const argsort = cgraph.graph.nodes[start_idx + 2];
    const view = cgraph.graph.nodes[start_idx + 3];
    const get_rows = cgraph.graph.nodes[start_idx + 4];

    if (softmax.op != .SOFT_MAX or reshape0.op != .RESHAPE or argsort.op != .ARGSORT or view.op != .VIEW or get_rows.op != .GET_ROWS) {
        return false;
    }
    if (reshape0.src[0] != softmax or argsort.src[0] != softmax or view.src[0] != argsort or get_rows.src[0] != reshape0 or get_rows.src[1] != view) {
        return false;
    }
    if (tensorUserCount(counts, softmax) != 2 or
        tensorUserCount(counts, reshape0) != 1 or
        tensorUserCount(counts, argsort) != 1)
    {
        return false;
    }

    if (with_norm) {
        const reshape1 = cgraph.graph.nodes[start_idx + 5];
        const sum_rows = cgraph.graph.nodes[start_idx + 6];
        const clamp = cgraph.graph.nodes[start_idx + 7];
        const div = cgraph.graph.nodes[start_idx + 8];
        const reshape2 = cgraph.graph.nodes[start_idx + 9];

        if (reshape1.op != .RESHAPE or sum_rows.op != .SUM_ROWS or clamp.op != .CLAMP or div.op != .DIV or reshape2.op != .RESHAPE) {
            return false;
        }
        if (reshape1.src[0] != get_rows or sum_rows.src[0] != reshape1 or clamp.src[0] != sum_rows or div.src[0] != reshape1 or div.src[1] != clamp or reshape2.src[0] != div) {
            return false;
        }
        if (tensorUserCount(counts, get_rows) != 1 or
            tensorUserCount(counts, reshape1) != 2 or
            tensorUserCount(counts, sum_rows) != 1 or
            tensorUserCount(counts, clamp) != 1 or
            tensorUserCount(counts, div) != 1)
        {
            return false;
        }

        return canFuseTopkMoeCommon(dev, softmax, reshape2, view);
    }

    return canFuseTopkMoeCommon(dev, softmax, get_rows, view);
}

fn canFuseTopkMoeLateSoftmax(
    dev: *const device_mod.VkDevice,
    cgraph: *const ggml_root.ggml_cgraph,
    start_idx: usize,
    n_nodes: usize,
    counts: *const TensorUseCountMap,
) bool {
    if (start_idx + 5 >= n_nodes) return false;

    const argsort = cgraph.graph.nodes[start_idx + 0];
    const view = cgraph.graph.nodes[start_idx + 1];
    const get_rows = cgraph.graph.nodes[start_idx + 2];
    const reshape0 = cgraph.graph.nodes[start_idx + 3];
    const softmax = cgraph.graph.nodes[start_idx + 4];
    const reshape1 = cgraph.graph.nodes[start_idx + 5];

    if (argsort.op != .ARGSORT or view.op != .VIEW or get_rows.op != .GET_ROWS or reshape0.op != .RESHAPE or softmax.op != .SOFT_MAX or reshape1.op != .RESHAPE) {
        return false;
    }
    if (view.src[0] != argsort or get_rows.src[1] != view or reshape0.src[0] != get_rows or softmax.src[0] != reshape0 or reshape1.src[0] != softmax) {
        return false;
    }
    if (tensorUserCount(counts, argsort) != 1 or
        tensorUserCount(counts, get_rows) != 1 or
        tensorUserCount(counts, reshape0) != 1 or
        tensorUserCount(counts, softmax) != 1)
    {
        return false;
    }

    const logits = argsort.src[0] orelse return false;
    if (!isContiguousTensor(logits)) return false;

    return canFuseTopkMoeCommon(dev, softmax, reshape1, view);
}

fn detectTopkMoeAdditionalFusedOps(
    dev: *const device_mod.VkDevice,
    cgraph: *const ggml_root.ggml_cgraph,
    start_idx: usize,
    n_nodes: usize,
    counts: *const TensorUseCountMap,
) i32 {
    const node = cgraph.graph.nodes[start_idx];
    return switch (node.op) {
        .SOFT_MAX => blk: {
            if (canFuseTopkMoeEarlySoftmax(dev, cgraph, start_idx, n_nodes, true, counts)) break :blk 9;
            if (canFuseTopkMoeEarlySoftmax(dev, cgraph, start_idx, n_nodes, false, counts)) break :blk 4;
            break :blk 0;
        },
        .ARGSORT => if (canFuseTopkMoeLateSoftmax(dev, cgraph, start_idx, n_nodes, counts)) 5 else 0,
        else => 0,
    };
}

fn fusedWriteMaskForAdditionalOps(additional_ops: i32) u32 {
    if (additional_ops < 0 or additional_ops >= 32) return 0;

    var mask: u32 = @as(u32, 1) << @as(u5, @intCast(additional_ops));
    if (compute_ops.numAdditionalOpsToTopkMoeMode(@intCast(additional_ops))) |mode| {
        switch (mode) {
            .early_softmax_norm, .early_softmax => mask |= @as(u32, 1) << 3,
            .late_softmax => mask |= @as(u32, 1) << 1,
            .count => {},
        }
    }
    return mask;
}

// ============================================================================
// Backend Initialization
// ============================================================================

/// Initialize Vulkan backend for a specific device
pub fn backendVkInit(allocator: std.mem.Allocator, dev_num: usize) BackendError!*VkBackendContext {
    // Ensure instance is initialized
    if (!instance_mod.isInitialized()) {
        instance_mod.instanceInit(allocator) catch |err| {
            std.log.err("vk backend init: instanceInit failed (device={d}): {s}", .{ dev_num, @errorName(err) });
            if (err == error.OutOfMemory) return BackendError.OutOfMemory;
            return BackendError.NotInitialized;
        };
    }

    // Validate device number
    const device_count = getDeviceCount();
    if (dev_num >= device_count) {
        return BackendError.DeviceNotFound;
    }

    // Allocate backend context
    const ctx = allocator.create(VkBackendContext) catch return BackendError.OutOfMemory;
    ctx.* = VkBackendContext{
        .device_idx = dev_num,
    };
    errdefer backendVkFree(allocator, ctx);

    const graph_scratch = allocator.create(GraphScratch) catch return BackendError.OutOfMemory;
    graph_scratch.* = GraphScratch.init(allocator);
    ctx.graph_scratch = graph_scratch;

    // Set backend name
    var name_buf: [64]u8 = undefined;
    const name_slice = std.fmt.bufPrint(&name_buf, "{s}{d}", .{ VK_NAME_PREFIX, dev_num }) catch "Vulkan";
    ctx.setName(name_slice);

    // Get or create device reference
    const dev = device_init.getDevice(allocator, dev_num) catch |err| {
        std.log.err("Failed to initialize device {}: {}", .{ dev_num, err });
        if (err == error.DeviceLost) return BackendError.VulkanError;
        return BackendError.DeviceNotFound;
    };
    ctx.device = dev;

    // Wire up buffer type to device
    buffer_type.setDevice(dev);

    // Initialize compute context
    const compute_ctx = allocator.create(graph.GraphComputeContext) catch return BackendError.OutOfMemory;
    compute_ctx.* = graph.GraphComputeContext.init(allocator);
    compute_ctx.device = dev;
    ctx.compute_ctx = compute_ctx;

    // Ensure device pipelines are available for op dispatch.
    if (!dev.pipeline_registry_initialized) {
        // Best-effort: initialize the embedded vendored shader registry so
        // pipeline creation can pick up vendor-provided SPIR-V blobs.
        dev.loadVendoredShaders() catch |err| {
            std.log.warn("Failed to initialize vendored shaders for device {d}: {}", .{ dev_num, err });
        };
        dev.pipeline_registry = pipeline_registry.PipelineRegistry.init(dev.allocator, dev);
        dev.pipeline_registry.loadShaders() catch |err| return logAndMapVulkanError("init.loadShaders", dev_num, err);
        dev.pipeline_registry_initialized = true;
    }

    // Create a Vulkan submission context for graph compute.
    if (compute_ctx.compute_ctx == null) {
        const vkctx = context_mod.create_temporary_context(allocator, &dev.compute_queue.cmd_pool) catch return BackendError.OutOfMemory;
        vkctx.queue_api_mutex = &dev.queue_api_mutex;
        compute_ctx.compute_ctx = vkctx;
        compute_ctx.owns_compute_ctx = true;
    } else if (compute_ctx.compute_ctx) |vkctx| {
        vkctx.queue_api_mutex = &dev.queue_api_mutex;
    }

    // Create a reusable fence for queue submissions so we can synchronize without
    // vkQueueWaitIdle (which can hang indefinitely on some drivers when a dispatch wedges).
    if (ctx.device) |d| {
        if (d.vkd) |vkd| {
            ctx.fence = vkd.createFence(d.device, &vk.FenceCreateInfo{ .flags = .{} }, null) catch |err| return logAndMapVulkanError("init.createFence", dev_num, err);
            ctx.almost_ready_fence = vkd.createFence(d.device, &vk.FenceCreateInfo{ .flags = .{} }, null) catch |err| return logAndMapVulkanError("init.createAlmostReadyFence", dev_num, err);
            ctx.fence_pending = false;
            if (env.config().sync_log) {
                std.debug.print("vk fences created: ctx=0x{x} almost_ready=0x{x}\n", .{ @backingInt(ctx.fence), @backingInt(ctx.almost_ready_fence) });
            }
        }
    }

    // Always-on correctness guard for Q6_K quant mat-vec.
    //
    // Some driver/device combinations can produce incorrect results for subgroup-based
    // mat-vec kernels (manifesting as nonsensical logits / bad text output). We run a
    // tiny probe once per device and fall back to the base (non-subgroup) shader when
    // a mismatch is detected.
    applyMatVecQ6KGuard(ctx, allocator) catch |err| return logAndMapVulkanError("init.applyMatVecQ6KGuard", dev_num, err);

    // Optional correctness probes (self-tests).
    // These run a tiny GPU computation and compare against a CPU reference.
    // If the result is wrong, we warn and (best-effort) disable the feature for this run.
    const init_cfg = env.config();
    if (init_cfg.feature_self_test) {
        const strict = init_cfg.feature_self_test_strict;
        const self_tests_ok = runFeatureSelfTests(ctx, allocator) catch |err| return logAndMapVulkanError("init.runFeatureSelfTests", dev_num, err);
        if (!self_tests_ok) {
            if (strict) {
                std.log.err("vk backend init: strict feature self-test failed (device={d})", .{dev_num});
                return BackendError.VulkanError;
            }
        }
    }

    // Optional runtime autotuning (best-effort; never fails init).
    // Run this *after* correctness probes so any failing self-test can disable
    // problematic features before we benchmark.
    autotune_mul_mat.autotuneMulMatThresholdsF32(dev, allocator) catch |err| {
        if (err == error.DeviceLost) return logAndMapVulkanError("init.autotuneMulMatThresholdsF32", dev_num, err);
        std.log.debug("vk backend init: autotuneMulMatThresholdsF32 skipped (device={d}): {s}", .{ dev_num, @errorName(err) });
    };

    return ctx;
}

fn applyMatVecQ6KGuard(ctx: *VkBackendContext, allocator: std.mem.Allocator) error{FatalBackend}!void {
    const dev = ctx.device orelse return;
    if (dev.matvec_q6k_self_tested) return;
    if (env.trace().disable_q6k_matvec_guard) return;

    dev.matvec_q6k_self_tested = true;

    // Ensure the active BufferContext matches this device for the duration of the probe.
    const prev_active_device_idx: ?usize = blk: {
        if (buffer_context.getGlobalContext()) |prev_ctx| break :blk prev_ctx.device.idx;
        break :blk null;
    };

    buffer_context.initGlobalContext(allocator, dev) catch |err| {
        std.log.warn("vk q6_k matvec guard skipped: initGlobalContext failed (device={d}): {s}", .{ dev.idx, @errorName(err) });
        return;
    };
    if (!buffer_context.setActiveDevice(dev.idx)) return;
    defer if (prev_active_device_idx) |idx| {
        _ = buffer_context.setActiveDevice(idx);
    };

    if (try selfTestMulMatVecQ6_K(ctx, allocator)) return;

    if (!dev.force_matvec_q6k_base) {
        dev.force_matvec_q6k_base = true;
        if (dev.pipeline_registry_initialized) {
            dev.pipeline_registry.clearMulMatVecDynamic();
        }

        if (try selfTestMulMatVecQ6_K(ctx, allocator)) {
            std.log.warn(
                "vk: q6_k matvec mismatch detected; forcing base mul_mat_vec shaders for q6_k only (override with GGML_DISABLE_Q6K_MATVEC_GUARD=1)",
                .{},
            );
            return;
        }
    }

    std.log.warn(
        "vk: q6_k matvec self-test still failing; Vulkan results may be incorrect (try GGML_MATVEC_FORCE_BASE=1 or disable Vulkan backend)",
        .{},
    );
}

fn runFeatureSelfTests(ctx: *VkBackendContext, allocator: std.mem.Allocator) error{FatalBackend}!bool {
    // These probes aim to catch "feature advertised but wrong" and broader
    // shader/driver correctness issues that manifest as nonsensical inference.
    var ok = true;
    ok = try selfTestMulMatVecQ4_0(ctx, allocator) and ok;
    ok = try selfTestMulMatVecQ6_K(ctx, allocator) and ok;
    ok = try selfTestRmsNormF32(ctx, allocator) and ok;
    ok = try selfTestSoftmaxF32(ctx, allocator) and ok;
    return ok;
}

fn isFatalSelfTestError(err: anyerror) bool {
    return err == error.DeviceLost or err == error.TransferFailed or err == BackendError.VulkanError or err == BackendError.SyncFailed;
}

fn selfTestMulMatVecQ4_0(ctx: *VkBackendContext, allocator: std.mem.Allocator) error{FatalBackend}!bool {
    const dev = ctx.device orelse return false;

    buffer_context.initGlobalContext(allocator, dev) catch |err| {
        std.log.warn("vk feature self-test 'q4_0_matvec' skipped (initGlobalContext): {s}", .{@errorName(err)});
        return true;
    };
    const prev_active_device_idx: ?usize = blk: {
        if (buffer_context.getGlobalContext()) |prev_ctx| break :blk prev_ctx.device.idx;
        break :blk null;
    };
    if (!buffer_context.setActiveDevice(dev.idx)) return true;
    defer if (prev_active_device_idx) |idx| {
        _ = buffer_context.setActiveDevice(idx);
    };
    const buf_ctx = buffer_context.getGlobalContext() orelse return true;

    // This probe can optionally disable integer dot product if it finds a mismatch.
    // We still run it even when integer dot product is disabled to catch broader issues.

    // Arena for all temporary host allocations in this self-test.
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();

    const ggml_mod = @import("../../ggml.zig");

    const ggml_ctx = ggml_mod.ggml_init(allocator, .{ .mem_size = 8 * 1024 * 1024, .no_alloc = false, .pool_allocator = null }) catch |err| {
        std.log.warn("vk feature self-test 'q4_0_matvec' skipped (ggml_init): {s}", .{@errorName(err)});
        return true;
    };
    defer ggml_mod.ggml_free(ggml_ctx);

    // Q4_0 block requires K multiple of 32.
    const K: usize = 256;
    const M: usize = 2;

    const w_q = ggml_mod.ggml_new_tensor_2d(ggml_ctx, .Q4_0, @intCast(K), @intCast(M));
    const x = ggml_mod.ggml_new_tensor_2d(ggml_ctx, .F32, @intCast(K), 1);

    // Compute via quantized mat-vec path.
    const y_q = ggml_mod.ggml_mul_mat(ggml_ctx, w_q, x);

    // Compute via an alternate GPU path using CPU-dequantized F32 weights.
    // This avoids relying on a separate quantized CPY-to-F32 conversion path
    // while still validating the non-quantized Vulkan mat-vec route.
    const w_f32 = ggml_mod.ggml_new_tensor_2d(ggml_ctx, .F32, @intCast(K), @intCast(M));
    const y_f = ggml_mod.ggml_mul_mat(ggml_ctx, w_f32, x);

    // Ensure both results are computed in one graph.
    const y_sum = ggml_mod.ggml_add(ggml_ctx, y_q, y_f);

    defer buf_ctx.freeTensorBuffer(y_sum);
    defer buf_ctx.freeTensorBuffer(y_f);
    defer buf_ctx.freeTensorBuffer(y_q);
    defer buf_ctx.freeTensorBuffer(w_f32);
    defer buf_ctx.freeTensorBuffer(x);
    defer buf_ctx.freeTensorBuffer(w_q);

    const row_bytes: usize = ggml_mod.ggml_type.row_size(.Q4_0, @intCast(K));
    if (row_bytes != 144) return true; // unexpected layout; skip probe

    const host_w = aa.alloc(u8, row_bytes * M) catch |err| {
        std.log.warn("vk feature self-test 'q4_0_matvec' skipped (alloc host_w): {s}", .{@errorName(err)});
        return true;
    };
    const host_w_f32 = aa.alloc(f32, K * M) catch |err| {
        std.log.warn("vk feature self-test 'q4_0_matvec' skipped (alloc host_w_f32): {s}", .{@errorName(err)});
        return true;
    };
    const host_x = aa.alloc(f32, K) catch |err| {
        std.log.warn("vk feature self-test 'q4_0_matvec' skipped (alloc host_x): {s}", .{@errorName(err)});
        return true;
    };

    for (0..K) |k| {
        host_x[k] = @as(f32, @floatFromInt(k)) * 0.001;
    }

    const BlockQ40 = @import("../../types.zig").BlockQ4_0;

    for (0..M) |m| {
        const row = host_w[m * row_bytes ..][0..row_bytes];
        @memset(row, 0);

        const blocks_per_row: usize = K / 32;
        if (blocks_per_row != 8) return true;

        for (0..blocks_per_row) |b| {
            const blk_bytes = row[b * @sizeOf(BlockQ40) ..][0..@sizeOf(BlockQ40)];
            var blk: *BlockQ40 = @ptrCast(@alignCast(blk_bytes.ptr));
            blk.d = @as(f16, 1.0);

            const base_k: usize = b * 32;
            for (0..16) |j| {
                const k0: usize = base_k + j;
                const k1: usize = base_k + j + 16;

                const n0: u8 = @intCast((k0 + m) & 0xF);
                const n1: u8 = @intCast((k1 + m) & 0xF);
                blk.qs[j] = n0 | (n1 << 4);

                host_w_f32[k0 + K * m] = @as(f32, @floatFromInt(n0)) - 8.0;
                host_w_f32[k1 + K * m] = @as(f32, @floatFromInt(n1)) - 8.0;
            }
        }
    }

    w_q.data = @ptrCast(host_w.ptr);
    w_f32.data = @ptrCast(host_w_f32.ptr);
    x.data = @ptrCast(host_x.ptr);

    _ = buf_ctx.allocateAndUpload(w_q) catch |err| {
        if (isFatalSelfTestError(err)) return error.FatalBackend;
        return true;
    };
    _ = buf_ctx.allocateAndUpload(w_f32) catch |err| {
        if (isFatalSelfTestError(err)) return error.FatalBackend;
        return true;
    };
    _ = buf_ctx.allocateAndUpload(x) catch |err| {
        if (isFatalSelfTestError(err)) return error.FatalBackend;
        return true;
    };
    _ = buf_ctx.allocateForTensor(y_q) catch |err| {
        if (isFatalSelfTestError(err)) return error.FatalBackend;
        return true;
    };
    _ = buf_ctx.allocateForTensor(y_f) catch |err| {
        if (isFatalSelfTestError(err)) return error.FatalBackend;
        return true;
    };
    _ = buf_ctx.allocateForTensor(y_sum) catch |err| {
        if (isFatalSelfTestError(err)) return error.FatalBackend;
        return true;
    };

    var cgraph = ggml_mod.ggml_cgraph.init(aa, 32) catch |err| {
        std.log.warn("vk feature self-test 'q4_0_matvec' skipped (cgraph.init): {s}", .{@errorName(err)});
        return true;
    };
    defer cgraph.deinit(aa);
    cgraph.build_forward_expand(y_sum) catch |err| {
        std.log.warn("vk feature self-test 'q4_0_matvec' skipped (build_forward_expand): {s}", .{@errorName(err)});
        return true;
    };

    backendGraphCompute(ctx, @ptrCast(&cgraph)) catch |err| {
        if (isFatalSelfTestError(err)) return error.FatalBackend;
        std.log.warn("vk feature self-test: q4_0 matvec dispatch failed; leaving integer dot product enabled", .{});
        return true;
    };

    const got_q = readTensorF32AllocAny(aa, y_q, buf_ctx) catch |err| {
        if (isFatalSelfTestError(err)) return error.FatalBackend;
        return true;
    };
    const got_f = readTensorF32AllocAny(aa, y_f, buf_ctx) catch |err| {
        if (isFatalSelfTestError(err)) return error.FatalBackend;
        return true;
    };

    var max_abs_q: f32 = 0;
    var max_abs_f: f32 = 0;
    var max_abs_qf: f32 = 0;
    for (0..M) |m| {
        var acc: f32 = 0;
        for (0..K) |k| {
            const wv: f32 = @as(f32, @floatFromInt(((k + m) & 0xF))) - 8.0;
            acc += wv * host_x[k];
        }
        const diff_q = @abs(acc - got_q[m]);
        const diff_f = @abs(acc - got_f[m]);
        const diff_qf = @abs(got_q[m] - got_f[m]);
        if (diff_q > max_abs_q) max_abs_q = diff_q;
        if (diff_f > max_abs_f) max_abs_f = diff_f;
        if (diff_qf > max_abs_qf) max_abs_qf = diff_qf;
    }

    const tol: f32 = 1e-1;

    // If the dequant+F32 path is wrong, we consider the backend unreliable.
    if (max_abs_f > tol) {
        std.log.warn(
            "vk feature self-test: q4_0 dequant+f32 matvec mismatch (max_abs_f={d}, max_abs_q={d}, max_abs_qf={d}); backend may be incorrect",
            .{ max_abs_f, max_abs_q, max_abs_qf },
        );
        return false;
    }

    // If the dequant+F32 path matches the CPU reference but the quant path doesn't,
    // that's a strong signal the quant matvec kernel (often using integer dot product)
    // is incorrect on this driver/device.
    if (max_abs_q > tol and max_abs_f <= tol) {
        if (dev.integer_dot_product) {
            std.log.warn(
                "vk feature self-test: q4_0 quant matvec mismatch (max_abs_q={d}, dequant path OK); disabling integer dot product for this run (set {s}=1 to override or {s}=1 to disable explicitly)",
                .{ max_abs_q, "GGML_VK_FORCE_INTEGER_DOT_PRODUCT", "GGML_VK_DISABLE_INTEGER_DOT_PRODUCT" },
            );
            dev.integer_dot_product = false;
        } else {
            std.log.warn(
                "vk feature self-test: q4_0 quant matvec mismatch even with integer dot product disabled (max_abs_q={d}, max_abs_qf={d}); quant matvec path may be broken",
                .{ max_abs_q, max_abs_qf },
            );
        }
        return false;
    }

    std.log.info(
        "vk feature self-test: q4_0 matvec OK (max_abs_q={d}, max_abs_f={d}, max_abs_qf={d})",
        .{ max_abs_q, max_abs_f, max_abs_qf },
    );
    return true;
}

fn selfTestMulMatVecQ6_K(ctx: *VkBackendContext, allocator: std.mem.Allocator) error{FatalBackend}!bool {
    const dev = ctx.device orelse return false;

    buffer_context.initGlobalContext(allocator, dev) catch |err| {
        std.log.warn("vk feature self-test 'q6_k_matvec' skipped (initGlobalContext): {s}", .{@errorName(err)});
        return true;
    };
    const prev_active_device_idx: ?usize = blk: {
        if (buffer_context.getGlobalContext()) |prev_ctx| break :blk prev_ctx.device.idx;
        break :blk null;
    };
    if (!buffer_context.setActiveDevice(dev.idx)) return true;
    defer if (prev_active_device_idx) |idx| {
        _ = buffer_context.setActiveDevice(idx);
    };
    const buf_ctx = buffer_context.getGlobalContext() orelse return true;

    // Arena for all temporary host allocations in this self-test.
    var arena_q6 = std.heap.ArenaAllocator.init(allocator);
    defer arena_q6.deinit();
    const aa = arena_q6.allocator();

    const ggml_mod = @import("../../ggml.zig");

    const ggml_ctx = ggml_mod.ggml_init(allocator, .{ .mem_size = 16 * 1024 * 1024, .no_alloc = false, .pool_allocator = null }) catch |err| {
        std.log.warn("vk feature self-test 'q6_k_matvec' skipped (ggml_init): {s}", .{@errorName(err)});
        return true;
    };
    defer ggml_mod.ggml_free(ggml_ctx);

    const K: usize = 256;
    const M: usize = 8;

    const w = ggml_mod.ggml_new_tensor_2d(ggml_ctx, .Q6_K, @intCast(K), @intCast(M));
    const x = ggml_mod.ggml_new_tensor_2d(ggml_ctx, .F32, @intCast(K), 1);
    const y = ggml_mod.ggml_mul_mat(ggml_ctx, w, x);

    defer buf_ctx.freeTensorBuffer(y);
    defer buf_ctx.freeTensorBuffer(x);
    defer buf_ctx.freeTensorBuffer(w);

    const row_bytes: usize = ggml_mod.ggml_type.row_size(.Q6_K, @intCast(K));
    if (row_bytes != 210) return true; // unexpected layout; skip probe

    const host_w = aa.alloc(u8, row_bytes * M) catch |err| {
        std.log.warn("vk feature self-test 'q6_k_matvec' skipped (alloc host_w): {s}", .{@errorName(err)});
        return true;
    };
    const host_x = aa.alloc(f32, K) catch |err| {
        std.log.warn("vk feature self-test 'q6_k_matvec' skipped (alloc host_x): {s}", .{@errorName(err)});
        return true;
    };

    for (0..K) |k| {
        host_x[k] = @as(f32, @floatFromInt(k)) * 0.001;
    }

    const BlockQ6K = @import("../../types.zig").BlockQ6_K;

    for (0..M) |m| {
        const row = host_w[m * row_bytes ..][0..row_bytes];
        @memset(row, 0);
        var blk: *BlockQ6K = @ptrCast(@alignCast(row.ptr));

        blk.d = @as(f16, 1.0);
        for (&blk.scales) |*s| s.* = 1;

        for (0..2) |chunk128| {
            const base_k: usize = chunk128 * 128;
            for (0..32) |l| {
                const k1: usize = base_k + l;
                const k2: usize = base_k + l + 32;
                const k3: usize = base_k + l + 64;
                const k4: usize = base_k + l + 96;

                const q1_raw: u8 = 32 + @as(u8, @intCast((k1 + m) & 0xF));
                const q2_raw: u8 = 32 + @as(u8, @intCast((k2 + m) & 0xF));
                const q3_raw: u8 = 32 + @as(u8, @intCast((k3 + m) & 0xF));
                const q4_raw: u8 = 32 + @as(u8, @intCast((k4 + m) & 0xF));

                const qh_byte: u8 = ((q1_raw >> 4) & 0x3) |
                    (((q2_raw >> 4) & 0x3) << 2) |
                    (((q3_raw >> 4) & 0x3) << 4) |
                    (((q4_raw >> 4) & 0x3) << 6);

                blk.qh[chunk128 * 32 + l] = qh_byte;
                blk.ql[chunk128 * 64 + l] = (q1_raw & 0xF) | ((q3_raw & 0xF) << 4);
                blk.ql[chunk128 * 64 + 32 + l] = (q2_raw & 0xF) | ((q4_raw & 0xF) << 4);
            }
        }
    }

    w.data = @ptrCast(host_w.ptr);
    x.data = @ptrCast(host_x.ptr);

    _ = buf_ctx.allocateAndUpload(w) catch |err| {
        if (isFatalSelfTestError(err)) return error.FatalBackend;
        return true;
    };
    _ = buf_ctx.allocateAndUpload(x) catch |err| {
        if (isFatalSelfTestError(err)) return error.FatalBackend;
        return true;
    };
    _ = buf_ctx.allocateForTensor(y) catch |err| {
        if (isFatalSelfTestError(err)) return error.FatalBackend;
        return true;
    };

    var cgraph = ggml_mod.ggml_cgraph.init(aa, 32) catch |err| {
        std.log.warn("vk feature self-test 'q6_k_matvec' skipped (cgraph.init): {s}", .{@errorName(err)});
        return true;
    };
    defer cgraph.deinit(aa);
    cgraph.build_forward_expand(y) catch |err| {
        std.log.warn("vk feature self-test 'q6_k_matvec' skipped (build_forward_expand): {s}", .{@errorName(err)});
        return true;
    };

    backendGraphCompute(ctx, @ptrCast(&cgraph)) catch |err| {
        if (isFatalSelfTestError(err)) return error.FatalBackend;
        std.log.warn("vk feature self-test: q6_k matvec dispatch failed", .{});
        return false;
    };

    const got = readTensorF32AllocAny(aa, y, buf_ctx) catch |err| {
        if (isFatalSelfTestError(err)) return error.FatalBackend;
        return true;
    };

    var max_abs: f32 = 0;
    for (0..M) |m| {
        var acc: f32 = 0;
        for (0..K) |k| {
            const wv: f32 = @floatFromInt((k + m) & 0xF);
            acc += wv * host_x[k];
        }
        const diff = @abs(acc - got[m]);
        if (diff > max_abs) max_abs = diff;
    }

    const tol: f32 = 1e-1;
    if (max_abs > tol) {
        std.log.warn("vk feature self-test: q6_k matvec mismatch (max_abs={d})", .{max_abs});
        return false;
    }

    std.log.info("vk feature self-test: q6_k matvec OK (max_abs={d})", .{max_abs});
    return true;
}

fn selfTestRmsNormF32(ctx: *VkBackendContext, allocator: std.mem.Allocator) error{FatalBackend}!bool {
    const dev = ctx.device orelse return false;

    buffer_context.initGlobalContext(allocator, dev) catch |err| {
        std.log.warn("vk feature self-test 'rms_norm' skipped (initGlobalContext): {s}", .{@errorName(err)});
        return true;
    };
    const prev_active_device_idx: ?usize = blk: {
        if (buffer_context.getGlobalContext()) |prev_ctx| break :blk prev_ctx.device.idx;
        break :blk null;
    };
    if (!buffer_context.setActiveDevice(dev.idx)) return true;
    defer if (prev_active_device_idx) |idx| {
        _ = buffer_context.setActiveDevice(idx);
    };
    const buf_ctx = buffer_context.getGlobalContext() orelse return true;

    // Arena for all temporary host allocations in this self-test.
    var arena_rms = std.heap.ArenaAllocator.init(allocator);
    defer arena_rms.deinit();
    const aa = arena_rms.allocator();

    const ggml_mod = @import("../../ggml.zig");

    const ggml_ctx = ggml_mod.ggml_init(allocator, .{ .mem_size = 2 * 1024 * 1024, .no_alloc = false, .pool_allocator = null }) catch |err| {
        std.log.warn("vk feature self-test 'rms_norm' skipped (ggml_init): {s}", .{@errorName(err)});
        return true;
    };
    defer ggml_mod.ggml_free(ggml_ctx);

    const N: usize = 256;
    const eps: f32 = 1e-6;

    const x = ggml_mod.ggml_new_tensor_2d(ggml_ctx, .F32, @intCast(N), 1);
    const y = ggml_mod.ggml_rms_norm(ggml_ctx, x, eps);

    defer buf_ctx.freeTensorBuffer(y);
    defer buf_ctx.freeTensorBuffer(x);

    const host_x = aa.alloc(f32, N) catch |err| {
        std.log.warn("vk feature self-test 'rms_norm' skipped (alloc host_x): {s}", .{@errorName(err)});
        return true;
    };
    for (0..N) |i| {
        host_x[i] = @as(f32, @floatFromInt(@as(i32, @intCast(i)) - 128)) * 0.01;
    }
    x.data = @ptrCast(host_x.ptr);

    _ = buf_ctx.allocateAndUpload(x) catch |err| {
        if (isFatalSelfTestError(err)) return error.FatalBackend;
        std.log.warn("vk feature self-test 'rms_norm' skipped (allocateAndUpload x): {s}", .{@errorName(err)});
        return true;
    };
    _ = buf_ctx.allocateForTensor(y) catch |err| {
        if (isFatalSelfTestError(err)) return error.FatalBackend;
        std.log.warn("vk feature self-test 'rms_norm' skipped (allocateForTensor y): {s}", .{@errorName(err)});
        return true;
    };

    var cgraph = ggml_mod.ggml_cgraph.init(aa, 32) catch |err| {
        std.log.warn("vk feature self-test 'rms_norm' skipped (cgraph.init): {s}", .{@errorName(err)});
        return true;
    };
    defer cgraph.deinit(aa);
    cgraph.build_forward_expand(y) catch |err| {
        std.log.warn("vk feature self-test 'rms_norm' skipped (build_forward_expand): {s}", .{@errorName(err)});
        return true;
    };

    backendGraphCompute(ctx, @ptrCast(&cgraph)) catch |err| {
        if (isFatalSelfTestError(err)) return error.FatalBackend;
        std.log.warn("vk feature self-test: rms_norm dispatch failed", .{});
        return false;
    };

    const got = readTensorF32AllocAny(aa, y, buf_ctx) catch |err| {
        if (isFatalSelfTestError(err)) return error.FatalBackend;
        return false;
    };

    var mean_sq: f32 = 0;
    for (host_x) |v| mean_sq += v * v;
    mean_sq /= @as(f32, @floatFromInt(N));
    const inv_rms: f32 = 1.0 / @sqrt(mean_sq + eps);

    var max_abs: f32 = 0;
    for (0..N) |i| {
        const ref = host_x[i] * inv_rms;
        const diff = @abs(ref - got[i]);
        if (diff > max_abs) max_abs = diff;
    }

    const tol: f32 = 5e-3;
    if (max_abs > tol) {
        std.log.warn("vk feature self-test: rms_norm mismatch (max_abs={d})", .{max_abs});
        return false;
    }

    std.log.info("vk feature self-test: rms_norm OK (max_abs={d})", .{max_abs});
    return true;
}

fn selfTestSoftmaxF32(ctx: *VkBackendContext, allocator: std.mem.Allocator) error{FatalBackend}!bool {
    const dev = ctx.device orelse return false;

    buffer_context.initGlobalContext(allocator, dev) catch |err| {
        std.log.warn("vk feature self-test 'softmax' skipped (initGlobalContext): {s}", .{@errorName(err)});
        return true;
    };
    const prev_active_device_idx: ?usize = blk: {
        if (buffer_context.getGlobalContext()) |prev_ctx| break :blk prev_ctx.device.idx;
        break :blk null;
    };
    if (!buffer_context.setActiveDevice(dev.idx)) return true;
    defer if (prev_active_device_idx) |idx| {
        _ = buffer_context.setActiveDevice(idx);
    };
    const buf_ctx = buffer_context.getGlobalContext() orelse return true;

    // Arena for all temporary host allocations in this self-test.
    var arena_sm = std.heap.ArenaAllocator.init(allocator);
    defer arena_sm.deinit();
    const aa = arena_sm.allocator();

    const ggml_mod = @import("../../ggml.zig");

    const ggml_ctx = ggml_mod.ggml_init(allocator, .{ .mem_size = 2 * 1024 * 1024, .no_alloc = false, .pool_allocator = null }) catch |err| {
        std.log.warn("vk feature self-test 'softmax' skipped (ggml_init): {s}", .{@errorName(err)});
        return true;
    };
    defer ggml_mod.ggml_free(ggml_ctx);

    const N: usize = 128;

    const x = ggml_mod.ggml_new_tensor_2d(ggml_ctx, .F32, @intCast(N), 1);
    const y = ggml_mod.ggml_soft_max(ggml_ctx, x);

    defer buf_ctx.freeTensorBuffer(y);
    defer buf_ctx.freeTensorBuffer(x);

    const host_x = aa.alloc(f32, N) catch |err| {
        std.log.warn("vk feature self-test 'softmax' skipped (alloc host_x): {s}", .{@errorName(err)});
        return true;
    };
    for (0..N) |i| {
        // A shaped pattern with both positive and negative values.
        host_x[i] = @as(f32, @floatFromInt(@as(i32, @intCast(i)) - 64)) * 0.07;
    }
    x.data = @ptrCast(host_x.ptr);

    _ = buf_ctx.allocateAndUpload(x) catch |err| {
        if (isFatalSelfTestError(err)) return error.FatalBackend;
        std.log.warn("vk feature self-test 'softmax' skipped (allocateAndUpload x): {s}", .{@errorName(err)});
        return true;
    };
    _ = buf_ctx.allocateForTensor(y) catch |err| {
        if (isFatalSelfTestError(err)) return error.FatalBackend;
        std.log.warn("vk feature self-test 'softmax' skipped (allocateForTensor y): {s}", .{@errorName(err)});
        return true;
    };

    var cgraph = ggml_mod.ggml_cgraph.init(aa, 32) catch |err| {
        std.log.warn("vk feature self-test 'softmax' skipped (cgraph.init): {s}", .{@errorName(err)});
        return true;
    };
    defer cgraph.deinit(aa);
    cgraph.build_forward_expand(y) catch |err| {
        std.log.warn("vk feature self-test 'softmax' skipped (build_forward_expand): {s}", .{@errorName(err)});
        return true;
    };

    backendGraphCompute(ctx, @ptrCast(&cgraph)) catch |err| {
        if (isFatalSelfTestError(err)) return error.FatalBackend;
        std.log.warn("vk feature self-test: softmax dispatch failed", .{});
        return false;
    };

    const got = readTensorF32AllocAny(aa, y, buf_ctx) catch |err| {
        if (isFatalSelfTestError(err)) return error.FatalBackend;
        return false;
    };

    // CPU reference softmax.
    var max_v: f32 = host_x[0];
    for (host_x[1..]) |v| {
        if (v > max_v) max_v = v;
    }

    var sum: f32 = 0;
    const ref = aa.alloc(f32, N) catch return false;
    for (0..N) |i| {
        const e = @exp(host_x[i] - max_v);
        ref[i] = e;
        sum += e;
    }
    if (sum == 0) return false;
    for (0..N) |i| ref[i] /= sum;

    var max_abs: f32 = 0;
    for (0..N) |i| {
        const diff = @abs(ref[i] - got[i]);
        if (diff > max_abs) max_abs = diff;
    }

    const tol: f32 = 5e-4;
    if (max_abs > tol) {
        std.log.warn("vk feature self-test: softmax mismatch (max_abs={d})", .{max_abs});
        return false;
    }

    std.log.info("vk feature self-test: softmax OK (max_abs={d})", .{max_abs});

    // Edge case: one finite value and the rest -inf (common in attention masking).
    // Expected output is one-hot at index 0.
    for (0..N) |i| {
        host_x[i] = if (i == 0) 0.0 else -std.math.inf(f32);
    }
    x.data = @ptrCast(host_x.ptr);
    _ = buf_ctx.allocateAndUpload(x) catch |err| {
        if (isFatalSelfTestError(err)) return error.FatalBackend;
        return true;
    };

    // Re-run the same graph.
    backendGraphCompute(ctx, @ptrCast(&cgraph)) catch |err| {
        if (isFatalSelfTestError(err)) return error.FatalBackend;
        std.log.warn("vk feature self-test: softmax edge dispatch failed", .{});
        return false;
    };

    const got_edge = readTensorF32AllocAny(aa, y, buf_ctx) catch |err| {
        if (isFatalSelfTestError(err)) return error.FatalBackend;
        return false;
    };

    var max_abs_edge: f32 = 0;
    for (0..N) |i| {
        const expected: f32 = if (i == 0) 1.0 else 0.0;
        const diff = @abs(expected - got_edge[i]);
        if (diff > max_abs_edge) max_abs_edge = diff;
    }
    if (max_abs_edge > 1e-3) {
        std.log.warn("vk feature self-test: softmax edge mismatch (max_abs={d})", .{max_abs_edge});
        return false;
    }

    std.log.info("vk feature self-test: softmax edge OK (max_abs={d})", .{max_abs_edge});
    return true;
}

fn readTensorF32Alloc(
    allocator: std.mem.Allocator,
    tensor: *@import("../../ggml.zig").ggml_tensor_struct,
    buf_ctx: *buffer_context.BufferContext,
) ![]f32 {
    const buf = buf_ctx.getTensorBuffer(tensor) orelse return error.BufferNotFound;
    if (!buf.isHostVisible()) return error.BufferNotHostVisible;

    const num_elements = @as(usize, @intCast(tensor.dims[0] * tensor.dims[1] * tensor.dims[2] * tensor.dims[3]));
    const data_size = num_elements * @sizeOf(f32);

    const result = try allocator.alloc(f32, num_elements);
    errdefer allocator.free(result);
    if (buf.device) |dev| {
        const vkd = dev.vkd orelse return error.NoDeviceWrapper;
        if (dev.compute_queue.queue != .null_handle) {
            try queue_mod.waitIdleSerializedWithMutex(&dev.queue_api_mutex, vkd, dev.compute_queue.queue);
        }
        if (!dev.single_queue and dev.transfer_queue.queue != .null_handle) {
            try queue_mod.waitIdleSerializedWithMutex(&dev.queue_api_mutex, vkd, dev.transfer_queue.queue);
        }
    }
    const base_off: u64 = buf_ctx.getTensorOffset(tensor) + @as(u64, @intCast(tensor.view_offs));
    try buffer.bufferRead(buf, base_off, @ptrCast(result.ptr), @intCast(data_size));
    return result;
}

fn readTensorF32AllocAny(
    allocator: std.mem.Allocator,
    tensor: *@import("../../ggml.zig").ggml_tensor_struct,
    buf_ctx: *buffer_context.BufferContext,
) ![]f32 {
    const buf = buf_ctx.getTensorBuffer(tensor) orelse return error.BufferNotFound;

    const num_elements = @as(usize, @intCast(tensor.dims[0] * tensor.dims[1] * tensor.dims[2] * tensor.dims[3]));
    const data_size = num_elements * @sizeOf(f32);

    const result = try allocator.alloc(f32, num_elements);
    errdefer allocator.free(result);

    const base_off: u64 = buf_ctx.getTensorOffset(tensor) + @as(u64, @intCast(tensor.view_offs));

    if (buf.isHostVisible()) {
        if (buf.device) |dev| {
            const vkd = dev.vkd orelse return error.NoDeviceWrapper;
            if (dev.compute_queue.queue != .null_handle) {
                try queue_mod.waitIdleSerializedWithMutex(&dev.queue_api_mutex, vkd, dev.compute_queue.queue);
            }
            if (!dev.single_queue and dev.transfer_queue.queue != .null_handle) {
                try queue_mod.waitIdleSerializedWithMutex(&dev.queue_api_mutex, vkd, dev.transfer_queue.queue);
            }
        }
        try buffer.bufferRead(buf, base_off, @ptrCast(result.ptr), @intCast(data_size));
        return result;
    }

    try buffer.bufferRead(buf, base_off, @ptrCast(result.ptr), @intCast(data_size));
    return result;
}

/// Check if a backend is Vulkan
pub fn isVkBackend(ctx: *const VkBackendContext) bool {
    // Check by name prefix
    const name = ctx.getName();
    return name.len >= VK_NAME_PREFIX.len and
        std.mem.eql(u8, name[0..VK_NAME_PREFIX.len], VK_NAME_PREFIX);
}

fn hasUnresolvedErrorWork(ctx: *const VkBackendContext, has_global_pending_work: bool) bool {
    return ctx.pending_exec_fence != .null_handle or has_global_pending_work;
}

/// Check local and global state before reusing or freeing a backend context.
fn hasUnresolvedBackendWork(ctx: *const VkBackendContext, has_global_pending_work: bool) bool {
    const local_work_pending = ctx.fence_pending or ctx.multi_device_fences_pending != 0 or ctx.pending_exec_fence != .null_handle or blk: {
        const compute_ctx = ctx.compute_ctx orelse break :blk false;
        break :blk compute_ctx.almost_ready_fence_pending;
    };
    return local_work_pending or has_global_pending_work;
}

fn shouldRunMultiDeviceAsync(
    sync_per_submit: bool,
    force_submit_with_fence: bool,
    disable_async: bool,
    trace_nan: bool,
    trace_graph_output: bool,
) bool {
    return !sync_per_submit and
        !force_submit_with_fence and
        !disable_async and
        !trace_nan and
        !trace_graph_output;
}

fn drainMultiDeviceFences(root_ctx: *VkBackendContext, timeout_ns: u64) BackendError!void {
    comptime {
        if (instance.GGML_VK_MAX_DEVICES > @bitSizeOf(u16)) {
            @compileError("multi_device_fences_pending requires u16 capacity");
        }
    }
    var mask = root_ctx.multi_device_fences_pending;
    while (mask != 0) {
        const dev_idx: usize = @ctz(mask);
        const bit = @as(u16, 1) << @intCast(dev_idx);
        mask &= mask - 1;

        const fence = root_ctx.multi_device_fences[dev_idx];
        const bctx = root_ctx.multi_device_backends[dev_idx] orelse {
            root_ctx.multi_device_fences_pending &= ~bit;
            continue;
        };
        const dev = bctx.device orelse device_mod.getDevice(dev_idx) orelse return BackendError.NotInitialized;
        const vkd = dev.vkd orelse return BackendError.NotInitialized;
        if (fence == .null_handle) {
            clearAsyncComputePending(bctx, dev);
            root_ctx.multi_device_fences_pending &= ~bit;
            continue;
        }

        const wait_res = vkd.waitForFences(dev.device, &.{fence}, vk.Bool32.true, timeout_ns) catch |err| {
            if (err == error.DeviceLost) {
                clearAsyncComputePending(bctx, dev);
                root_ctx.multi_device_fences_pending &= ~bit;
                std.log.err("vk multi-device: device lost waiting for async fence on device {}", .{dev_idx});
                return BackendError.VulkanError;
            }
            std.log.err("vk multi-device: async fence wait failed on device {}: {s}", .{ dev_idx, @errorName(err) });
            return BackendError.SyncFailed;
        };
        if (wait_res == .timeout) {
            std.log.err("vk multi-device: async fence wait timed out on device {}", .{dev_idx});
            return BackendError.SyncFailed;
        }
        clearAsyncComputePending(bctx, dev);
        root_ctx.multi_device_fences_pending &= ~bit;
        buffer_context.flushDeferredDestroys(dev.idx);
        context_mod.queue_command_pools_cleanup(dev, vkd) catch |err| return logAndMapSyncError("multi_device.async_pool_cleanup", dev_idx, err);
    }
}

fn markAsyncComputePending(ctx: *VkBackendContext, dev: *device_mod.VkDevice) void {
    if (ctx.marked_async_pending) return;
    ctx.marked_async_pending = true;
    _ = dev.async_compute_in_flight.fetchAdd(1, .acq_rel);
}

fn clearAsyncComputePending(ctx: *VkBackendContext, dev: *device_mod.VkDevice) void {
    if (!ctx.marked_async_pending) return;
    ctx.marked_async_pending = false;
    const prev = dev.async_compute_in_flight.fetchSub(1, .acq_rel);
    std.debug.assert(prev > 0);
}

fn shouldRunGraphAsync(
    support_async: bool,
    sync_per_submit: bool,
    trace_nan: bool,
    trace_graph_output: bool,
    force_submit_with_fence: bool,
    disable_async: bool,
    has_fence: bool,
    fence_pending: bool,
    has_out_memcpys: bool,
) bool {
    return support_async and
        !sync_per_submit and
        !trace_nan and
        !trace_graph_output and
        !force_submit_with_fence and
        !disable_async and
        has_fence and
        fence_pending and
        !has_out_memcpys;
}

fn multiDeviceNodesPerSubmit(n_nodes: usize, configured: ?usize) usize {
    if (configured) |value| return @max(value, 1);
    // Keep large MoE prefill command buffers smaller. The previous 4096-node
    // default yielded nearly 5k-node graph ranges once skipped nodes were
    // included, which made long device-loss waits hard to isolate and recover.
    return if (n_nodes > 8192) 1024 else 4096;
}

fn shouldFenceMultiDeviceSubmit(
    is_end: bool,
    sync_per_submit: bool,
    force_submit_with_fence: bool,
    support_async: bool,
) bool {
    return is_end or sync_per_submit or force_submit_with_fence or !support_async;
}

fn batchReachedAfterNextNode(submitted_nodes: usize, nodes_per_submit: usize) bool {
    const target = @max(nodes_per_submit, 1);
    return submitted_nodes >= target - 1;
}

fn drainBackendBeforeFree(ctx: *VkBackendContext) bool {
    const global_work_pending = buffer_context.hasPendingDeviceWork(ctx.device_idx);
    if (!hasUnresolvedBackendWork(ctx, global_work_pending)) return true;
    // Publish the pending state before waiting so concurrent graph teardown also
    // defers buffers until this drain proves completion.
    buffer_context.markDeviceWorkPending(ctx.device_idx);

    const dev = ctx.device orelse device_mod.getDevice(ctx.device_idx) orelse {
        std.log.err("vk backend free: retaining device {} backend context because its device handle is unavailable", .{ctx.device_idx});
        return false;
    };
    ctx.device = dev;

    const vkd = dev.vkd orelse {
        std.log.err("vk backend free: retaining device {} backend context because its Vulkan dispatch is unavailable", .{ctx.device_idx});
        return false;
    };

    if (ctx.multi_device_fences_pending != 0) {
        drainMultiDeviceFences(ctx, std.math.maxInt(u64)) catch |err| {
            std.log.err(
                "vk backend free: retaining device {} backend context after multi-device drain error={s}",
                .{ ctx.device_idx, @errorName(err) },
            );
            return false;
        };
    }

    const pending_gen = buffer_context.pendingDeviceWorkGen(ctx.device_idx);
    queue_mod.deviceWaitIdleSerializedWithMutex(&dev.queue_api_mutex, vkd, dev.device) catch |err| {
        if (err != error.DeviceLost) {
            buffer_context.markDeviceWorkPending(ctx.device_idx);
            std.log.err(
                "vk backend free: retaining device {} backend context after drain error={s}",
                .{ ctx.device_idx, @errorName(err) },
            );
            return false;
        }
    };
    ctx.fence_pending = false;
    clearAsyncComputePending(ctx, dev);
    if (ctx.compute_ctx) |compute_ctx| compute_ctx.almost_ready_fence_pending = false;
    if (buffer_context.clearDeviceWorkPendingIfUnchanged(ctx.device_idx, pending_gen)) {
        buffer_context.flushDeferredDestroys(ctx.device_idx);
    }
    return true;
}

/// Free Vulkan backend
pub fn backendVkFree(allocator: std.mem.Allocator, ctx: *VkBackendContext) void {
    if (!drainBackendBeforeFree(ctx)) {
        retainPendingBackendFree(allocator, ctx);
        return;
    }

    // Cleanup reusable fence
    if (ctx.fence != .null_handle) {
        if (ctx.device) |dev| {
            if (dev.vkd) |vkd| {
                if (dev.device != .null_handle) {
                    vkd.destroyFence(dev.device, ctx.fence, null);
                }
            }
        }
        ctx.fence = .null_handle;
        ctx.fence_pending = false;
    }

    if (ctx.almost_ready_fence != .null_handle) {
        if (ctx.device) |dev| {
            if (dev.vkd) |vkd| {
                if (dev.device != .null_handle) {
                    vkd.destroyFence(dev.device, ctx.almost_ready_fence, null);
                }
            }
        }
        ctx.almost_ready_fence = .null_handle;
    }

    if (ctx.pending_exec_fence != .null_handle) {
        if (ctx.device) |dev| {
            if (dev.vkd) |vkd| {
                if (dev.device != .null_handle) {
                    vkd.destroyFence(dev.device, ctx.pending_exec_fence, null);
                }
            }
        }
        ctx.pending_exec_fence = .null_handle;
    }

    for (&ctx.multi_device_fences, 0..) |*fence_slot, dev_idx| {
        if (fence_slot.* == .null_handle) continue;
        if (device_mod.getDevice(dev_idx)) |dev| {
            if (dev.vkd) |vkd| {
                if (dev.device != .null_handle) {
                    vkd.destroyFence(dev.device, fence_slot.*, null);
                }
            }
        }
        fence_slot.* = .null_handle;
    }

    for (&ctx.multi_device_backends, &ctx.multi_device_backend_allocs, 0..) |*bctx_slot, *alloc_slot, dev_idx| {
        const bctx = bctx_slot.* orelse continue;
        const bctx_alloc = alloc_slot.* orelse allocator;
        bctx_slot.* = null;
        alloc_slot.* = null;
        if (dev_idx == ctx.device_idx or bctx == ctx) continue;
        backendVkFree(bctx_alloc, bctx);
    }

    if (ctx.multi_device_sched_arena) |*arena| {
        arena.deinit();
        ctx.multi_device_sched_arena = null;
    }

    // Cleanup compute context
    if (ctx.compute_ctx) |cc| {
        cc.deinit();
        allocator.destroy(cc);
    }

    if (ctx.graph_scratch) |scratch| {
        scratch.deinit();
        allocator.destroy(scratch);
        ctx.graph_scratch = null;
    }

    // Cleanup device reference (device is cached globally, not owned by backend)
    ctx.device = null;

    allocator.destroy(ctx);
}

// ============================================================================
// Device Enumeration
// ============================================================================

/// Get the number of available Vulkan devices
pub fn getDeviceCount() usize {
    if (!instance.isInitialized()) {
        return 0;
    }
    return instance.getDeviceCount();
}

/// Get device description string
pub fn getDeviceDescription(dev_idx: usize, description: []u8) usize {
    if (!instance.isInitialized() or dev_idx >= getDeviceCount()) {
        return 0;
    }

    const dev = device_mod.getDevice(dev_idx) orelse return 0;
    const props = dev.properties;

    const name = std.mem.sliceTo(&props.device_name, 0);
    const len = @min(name.len, description.len);
    @memcpy(description[0..len], name[0..len]);
    return len;
}

/// Get device memory info
pub fn getDeviceMemory(dev_idx: usize, free: *u64, total: *u64) void {
    free.* = 0;
    total.* = 0;

    if (!instance.isInitialized() or dev_idx >= getDeviceCount()) {
        return;
    }

    const dev = device_mod.getDevice(dev_idx) orelse return;
    // If the device supports VK_EXT_memory_budget, query fresh budgets/usages each time.
    // Cached values from device init become stale once allocations begin.
    if (dev.memory_budget_supported) {
        // Preferred: query fresh budgets/usages from the Vulkan instance.
        // Fallback: if we don't have an instance wrapper (e.g. in tests / partial init),
        // use the cached heap budget/usage recorded in the device struct.
        if (dev.vki) |vki| {
            // Some tests create "fake" devices without a physical device handle. In that
            // case we can't query live budgets; fall back to cached values instead.
            if (dev.physical_device == .null_handle) {
                var i: usize = 0;
                const heap_count: usize = @intCast(dev.memory_heap_count);
                while (i < heap_count and i < dev.memory_heap_budget.len) : (i += 1) {
                    if (!dev.memory_heap_device_local[i]) continue;
                    const b = dev.memory_heap_budget[i];
                    const u = dev.memory_heap_usage[i];
                    total.* += b;
                    if (b > u) free.* += (b - u);
                }
                return;
            }

            var mem_props2: vk.PhysicalDeviceMemoryProperties2 = std.mem.zeroes(vk.PhysicalDeviceMemoryProperties2);
            mem_props2.s_type = .physical_device_memory_properties_2;
            var membudget_props: vk.PhysicalDeviceMemoryBudgetPropertiesEXT = std.mem.zeroes(vk.PhysicalDeviceMemoryBudgetPropertiesEXT);
            membudget_props.s_type = .physical_device_memory_budget_properties_ext;
            membudget_props.p_next = null;
            mem_props2.p_next = &membudget_props;

            if (vki.dispatch.vkGetPhysicalDeviceMemoryProperties2) |f| {
                f(dev.physical_device, &mem_props2);
            } else if (vki.dispatch.vkGetPhysicalDeviceMemoryProperties2KHR) |f| {
                f(dev.physical_device, &mem_props2);
            } else {
                // Missing entrypoints: fall back to cached.
                var i: usize = 0;
                const heap_count: usize = @intCast(dev.memory_heap_count);
                while (i < heap_count and i < dev.memory_heap_budget.len) : (i += 1) {
                    if (!dev.memory_heap_device_local[i]) continue;
                    const b = dev.memory_heap_budget[i];
                    const u = dev.memory_heap_usage[i];
                    total.* += b;
                    if (b > u) free.* += (b - u);
                }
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

        // No instance wrapper; fall back to cached budgets/usages.
        var i: usize = 0;
        const heap_count: usize = @intCast(dev.memory_heap_count);
        while (i < heap_count and i < dev.memory_heap_budget.len) : (i += 1) {
            if (!dev.memory_heap_device_local[i]) continue;
            const b = dev.memory_heap_budget[i];
            const u = dev.memory_heap_usage[i];
            total.* += b;
            if (b > u) free.* += (b - u);
        }
        return;
    }

    const vki = dev.vki orelse return;
    const mem_props = vki.getPhysicalDeviceMemoryProperties(dev.physical_device);

    // Sum up device-local heap sizes
    for (mem_props.memory_heaps[0..mem_props.memory_heap_count]) |heap| {
        if (heap.flags.device_local) {
            total.* += heap.size;
            // Without VK_EXT_memory_budget, assume all is free
            free.* += heap.size;
        }
    }
}

/// Get device type (discrete/integrated)
pub fn getDeviceType(dev_idx: usize) BackendDevType {
    if (!instance.isInitialized() or dev_idx >= getDeviceCount()) {
        return .cpu;
    }

    const dev = device_mod.getDevice(dev_idx) orelse return .cpu;
    const props = dev.properties;

    return switch (props.device_type) {
        .integrated_gpu => .igpu,
        .discrete_gpu => .gpu,
        .virtual_gpu => .gpu,
        .cpu => .cpu,
        else => .accel,
    };
}

// ============================================================================
// Device Interface Implementation
// ============================================================================

/// Get device name
fn deviceGetName(ctx: *VkDeviceContext) []const u8 {
    return ctx.getName();
}

/// Get device description
fn deviceGetDescription(ctx: *VkDeviceContext) []const u8 {
    return ctx.getDescription();
}

/// Get device memory
fn deviceGetMemory(ctx: *VkDeviceContext, free: *u64, total: *u64) void {
    getDeviceMemory(ctx.device_idx, free, total);
}

/// Get device type
fn deviceGetType(ctx: *VkDeviceContext) BackendDevType {
    if (ctx.is_integrated_gpu) {
        return .igpu;
    }
    return .gpu;
}

/// Get device properties
fn deviceGetProps(ctx: *VkDeviceContext) BackendDevProps {
    var free: u64 = 0;
    var total: u64 = 0;
    deviceGetMemory(ctx, &free, &total);

    return BackendDevProps{
        .name = ctx.getName(),
        .description = ctx.getDescription(),
        .dev_type = deviceGetType(ctx),
        .device_id = ctx.getPciBusId(),
        .memory_free = free,
        .memory_total = total,
        .caps = BackendCaps{
            .async_ops = if (device_mod.getDevice(ctx.device_idx)) |d| d.support_async else false,
            .host_buffer = true,
            .buffer_from_host_ptr = false,
            .events = false,
        },
    };
}

/// Initialize backend from device
fn deviceInitBackend(ctx: *VkDeviceContext, _: ?[]const u8, allocator: std.mem.Allocator) BackendError!*VkBackendContext {
    return backendVkInit(allocator, ctx.device_idx);
}

/// Get buffer type for device
fn deviceGetBufferType(ctx: *VkDeviceContext) ?*buffer_type.VkBufferTypeContext {
    return buffer_type.ggml_backend_vk_buffer_type(ctx.device_idx);
}

/// Get host buffer type for device
fn deviceGetHostBufferType(_: *VkDeviceContext) ?*buffer_type.VkBufferTypeContext {
    return buffer_type.ggml_backend_vk_host_buffer_type();
}

/// Check if device supports a specific operation
fn deviceSupportsOpFn(ctx: *VkDeviceContext, op_ptr: *anyopaque) bool {
    const info = opFromOpaque(op_ptr) orelse return false;
    return deviceSupportsOp(ctx.device_idx, info.op);
}

/// Check if device supports a buffer type
fn deviceSupportsBuft(ctx: *VkDeviceContext, buft: ?*buffer_type.VkBufferTypeContext) bool {
    _ = ctx;
    const buft_ctx = buft orelse return false;

    // Support our own device buffer types
    if (buft_ctx.buffer_type == .device) {
        return true;
    }

    // Support host-visible buffer types
    if (buft_ctx.buffer_type == .host_visible or buft_ctx.buffer_type == .host) {
        return true;
    }

    return false;
}

/// Check if offloading operation to GPU is beneficial
fn deviceOffloadOp(ctx: *VkDeviceContext, op_ptr: *anyopaque) bool {
    _ = ctx;
    const info = opFromOpaque(op_ptr) orelse return true;
    return shouldOffloadOp(info.op, info.ne1, info.ne2);
}

/// Default device interface
pub const vk_device_interface: DeviceInterface = .{
    .get_name = deviceGetName,
    .get_description = deviceGetDescription,
    .get_memory = deviceGetMemory,
    .get_type = deviceGetType,
    .get_props = deviceGetProps,
    .init_backend = deviceInitBackend,
    .get_buffer_type = deviceGetBufferType,
    .get_host_buffer_type = deviceGetHostBufferType,
    .supports_op = deviceSupportsOpFn,
    .supports_buft = deviceSupportsBuft,
    .offload_op = deviceOffloadOp,
};

// ============================================================================
// Operation Support
// ============================================================================

/// Unary operation types for support checking
pub const UnaryOp = enum(u32) {
    abs = 0,
    sgn = 1,
    neg = 2,
    step = 3,
    tanh = 4,
    elu = 5,
    relu = 6,
    sigmoid = 7,
    gelu = 8,
    gelu_quick = 9,
    silu = 10,
    hardswish = 11,
    hardsigmoid = 12,
    exp = 13,
    softplus = 14,
    gelu_erf = 15,
    round = 16,
    ceil = 17,
    floor = 18,
    trunc = 19,
};

/// GLU operation types for support checking
pub const GluOp = enum(u32) {
    geglu = 0,
    reglu = 1,
    swiglu = 2,
    swiglu_oai = 3,
    geglu_erf = 4,
    geglu_quick = 5,
};

/// GGML operation types (subset for op support)
pub const GgmlOp = enum(u32) {
    none = 0,
    dup = 1,
    add = 2,
    add1 = 3,
    acc = 4,
    sub = 5,
    mul = 6,
    div = 7,
    sqr = 8,
    sqrt = 9,
    log = 10,
    sin = 11,
    cos = 12,
    sum = 13,
    sum_rows = 14,
    mean = 15,
    argmax = 16,
    count_equal = 17,
    repeat = 18,
    repeat_back = 19,
    concat = 20,
    silu_back = 21,
    norm = 22,
    rms_norm = 23,
    rms_norm_back = 24,
    group_norm = 25,
    l2_norm = 26,
    mul_mat = 27,
    mul_mat_id = 28,
    out_prod = 29,
    scale = 30,
    set = 31,
    cpy = 32,
    cont = 33,
    reshape = 34,
    view = 35,
    permute = 36,
    transpose = 37,
    get_rows = 38,
    get_rows_back = 39,
    diag = 40,
    diag_mask_inf = 41,
    diag_mask_zero = 42,
    soft_max = 43,
    soft_max_back = 44,
    rope = 45,
    rope_back = 46,
    clamp = 47,
    im2col = 48,
    im2col_3d = 49,
    conv_transpose_1d = 50,
    conv_2d = 51,
    conv_2d_dw = 52,
    conv_transpose_2d = 53,
    pool_1d = 54,
    pool_2d = 55,
    upscale = 56,
    pad = 57,
    roll = 58,
    arange = 59,
    fill = 60,
    timestep_embedding = 61,
    argsort = 62,
    leaky_relu = 63,
    flash_attn_ext = 64,
    flash_attn_back = 65,
    ssm_conv = 66,
    ssm_scan = 67,
    win_part = 68,
    win_unpart = 69,
    unary = 70,
    get_rel_pos = 71,
    add_rel_pos = 72,
    rwkv_wkv6 = 73,
    rwkv_wkv7 = 74,
    gated = 75,
    set_rows = 76,
    cumsum = 77,
    solve_tri = 78,
    opt_step_adamw = 79,
    opt_step_sgd = 80,
    tri = 81,
    top_k = 82,
    glu = 83,
    add_id = 84,
};

/// Check if device supports an operation
/// Note: Full implementation would check tensor type compatibility per operation.
/// Currently returns support based on operation type only.
pub fn deviceSupportsOp(dev_idx: usize, op: GgmlOp) bool {
    // Device-specific capability checks would go here (e.g., coopmat support for certain matmul variants)
    // For now, all devices support the same operations based on shader availability
    _ = dev_idx;

    return switch (op) {
        // Supported unary/binary ops
        .add, .sub, .mul, .div => true,
        .sqr, .sqrt, .log, .sin, .cos => true,
        .scale, .clamp => true,

        // Normalization
        .norm, .rms_norm, .group_norm, .l2_norm => true,

        // Matrix operations
        .mul_mat, .mul_mat_id => true,
        .flash_attn_ext => true,

        // Memory operations
        .cpy, .cont, .dup => true,
        .get_rows, .set_rows => true,
        .concat, .repeat, .repeat_back => true,
        .pad, .roll, .upscale => true,

        // View/reshape (no compute needed)
        .view, .reshape, .permute, .transpose => true,
        .none => true,

        // Attention/masking
        .soft_max, .soft_max_back => true,
        .diag_mask_inf => true,
        .rope, .rope_back => true,

        // Special ops
        .argsort, .top_k => true,
        .leaky_relu => true,
        .arange, .fill, .tri => true,
        .timestep_embedding => true,

        // Convolution/pooling
        .im2col, .im2col_3d => true,
        .pool_1d, .pool_2d => true,
        .conv_2d, .conv_2d_dw => true,
        .conv_transpose_1d, .conv_transpose_2d => true,

        // RNN ops
        .rwkv_wkv6, .rwkv_wkv7 => false,
        .ssm_conv, .ssm_scan => false,

        // Reduction
        .sum, .sum_rows, .mean => true,
        .argmax, .count_equal => true,

        // Unary/GLU - need per-variant check
        .unary => true,
        .glu => true,

        // Gradient ops
        .silu_back, .rms_norm_back => true,
        .add1, .acc, .add_id => true,
        .opt_step_adamw, .opt_step_sgd => true,

        // Misc
        .cumsum, .solve_tri => true,
        .gated => true,

        // Not supported
        .get_rows_back => false,
        .out_prod => false,
        .set => false,
        .diag => false,
        .diag_mask_zero => false,
        .flash_attn_back => false,
        .win_part, .win_unpart => false,
        .get_rel_pos, .add_rel_pos => false,
    };
}

/// Check if offloading an operation to GPU is beneficial
pub fn shouldOffloadOp(op: GgmlOp, ne1: i64, ne2: i64) bool {
    const min_batch_size: i64 = 32;

    // GET_ROWS has high overhead, only offload for large batches
    if (op == .get_rows) {
        return false;
    }

    // MUL_MAT_ID benefits from GPU for large batch in dim 2
    if (op == .mul_mat_id) {
        return ne2 >= min_batch_size;
    }

    // Most ops benefit from GPU when batch size is large enough
    return ne1 >= min_batch_size;
}

// ============================================================================
// Registry Interface
// ============================================================================

/// Backend registry structure
pub const BackendRegistry = struct {
    api_version: u32 = BACKEND_API_VERSION,
    initialized: bool = false,
    devices: std.ArrayList(*VkDeviceContext) = undefined,
    allocator: std.mem.Allocator = undefined,

    pub fn init(allocator: std.mem.Allocator) !*BackendRegistry {
        const reg = try allocator.create(BackendRegistry);
        reg.* = BackendRegistry{
            .initialized = false,
            .devices = .empty,
            .allocator = allocator,
        };
        return reg;
    }

    pub fn deinit(self: *BackendRegistry) void {
        for (self.devices.items) |dev_ctx| {
            self.allocator.destroy(dev_ctx);
        }
        self.devices.deinit(self.allocator);
        self.allocator.destroy(self);
    }

    /// Get registry name
    pub fn getName(_: *const BackendRegistry) []const u8 {
        return VK_NAME_PREFIX;
    }

    /// Get device count
    pub fn getDeviceCount(self: *const BackendRegistry) usize {
        if (!self.initialized) {
            return 0;
        }
        return self.devices.items.len;
    }

    /// Get device by index
    pub fn getDevice(self: *BackendRegistry, idx: usize) ?*VkDeviceContext {
        if (idx >= self.devices.items.len) {
            return null;
        }
        return self.devices.items[idx];
    }

    /// Initialize registry with available devices
    pub fn initDevices(self: *BackendRegistry) !void {
        if (self.initialized) {
            return;
        }

        // Ensure instance is ready
        if (!instance.isInitialized()) {
            try instance.instanceInit(self.allocator);
        }

        const count = instance.getDeviceCount();
        for (0..count) |i| {
            const dev_ctx = try self.allocator.create(VkDeviceContext);
            dev_ctx.* = VkDeviceContext{
                .device_idx = i,
                .name = undefined,
                .name_len = 0,
                .description = undefined,
                .desc_len = 0,
                .is_integrated_gpu = false,
                .pci_bus_id = undefined,
                .pci_bus_id_len = 0,
            };

            // Set name
            const name_slice = std.fmt.bufPrint(&dev_ctx.name, "{s}{d}", .{ VK_NAME_PREFIX, i }) catch dev_ctx.name[0..0];
            dev_ctx.name_len = name_slice.len;

            // Set description from device properties
            dev_ctx.desc_len = getDeviceDescription(i, &dev_ctx.description);

            // Check if integrated GPU
            dev_ctx.is_integrated_gpu = (getDeviceType(i) == .igpu);

            try self.devices.append(self.allocator, dev_ctx);
        }

        self.initialized = true;

        // Initialize global buffer context with first device
        if (self.devices.items.len > 0) {
            const first_dev = device_mod.getDevice(0);
            if (first_dev) |dev| {
                try buffer_context.initGlobalContext(self.allocator, dev);
            }
        }
    }
};

/// Global registry instance (lazy initialized)
var global_registry: ?*BackendRegistry = null;
var registry_mutex: std.Io.Mutex = .init;
var pending_backend_frees: ?*VkBackendContext = null;
var pending_backend_frees_mutex: std.Io.Mutex = .init;

fn retainPendingBackendFree(allocator: std.mem.Allocator, ctx: *VkBackendContext) void {
    std.Io.Threaded.mutexLockUncancelable(&pending_backend_frees_mutex);
    defer std.Io.Threaded.mutexUnlock(&pending_backend_frees_mutex);

    if (ctx.pending_free_queued) return;
    ctx.pending_free_allocator = allocator;
    ctx.pending_free_next = pending_backend_frees;
    ctx.pending_free_queued = true;
    pending_backend_frees = ctx;
}

fn hasPendingBackendFrees() bool {
    std.Io.Threaded.mutexLockUncancelable(&pending_backend_frees_mutex);
    defer std.Io.Threaded.mutexUnlock(&pending_backend_frees_mutex);
    return pending_backend_frees != null;
}

fn takePendingBackendFrees() ?*VkBackendContext {
    std.Io.Threaded.mutexLockUncancelable(&pending_backend_frees_mutex);
    defer std.Io.Threaded.mutexUnlock(&pending_backend_frees_mutex);

    const pending = pending_backend_frees;
    pending_backend_frees = null;
    return pending;
}

fn retryPendingBackendFrees() void {
    var pending = takePendingBackendFrees();
    while (pending) |ctx| {
        pending = ctx.pending_free_next;
        ctx.pending_free_next = null;
        ctx.pending_free_queued = false;
        backendVkFree(ctx.pending_free_allocator, ctx);
    }
}

var multi_device_log_mutex: std.Io.Mutex = .init;
var multi_device_logged: bool = false;

fn hasZeroExtent(node: *const ggml_root.ggml_tensor_struct) bool {
    return node.dims[0] == 0 or node.dims[1] == 0 or node.dims[2] == 0 or node.dims[3] == 0;
}

// Structural views are not dispatched themselves, but their backing allocations
// still need to be present when a consuming node runs on another device.
fn shouldPrepareGraphInput(node: *const ggml_root.ggml_tensor_struct, has_vulkan_owner: bool) bool {
    return !hasZeroExtent(node) and (node.buffer != null or node.data != null or has_vulkan_owner);
}

fn shouldScheduleGraphNode(node: *const ggml_root.ggml_tensor_struct, has_vulkan_owner: bool) bool {
    return !isEmptyGraphNode(node) and (node.buffer != null or has_vulkan_owner);
}

fn isSchedulableGraphNode(node: *ggml_root.ggml_tensor_struct) bool {
    if (isEmptyGraphNode(node)) return false;
    if (node.buffer != null) return true;
    return buffer_context.getTensorDeviceIdx(node) != null;
}

fn nodeNeedsOwnerAwareScheduling(
    node: *const ggml_root.ggml_tensor_struct,
    owner_idx: ?usize,
    root_device_idx: usize,
) bool {
    if (!shouldScheduleGraphNode(node, owner_idx != null)) return false;
    const owner = owner_idx orelse return false;
    return owner != root_device_idx or node.buffer == null;
}

fn isEmptyGraphNode(node: *const ggml_root.ggml_tensor_struct) bool {
    return hasZeroExtent(node) or
        node.op == .NONE or node.op == .RESHAPE or node.op == .TRANSPOSE or node.op == .VIEW or node.op == .PERMUTE;
}

fn viewBaseTensor(node: *const ggml_root.ggml_tensor_struct) *const ggml_root.ggml_tensor_struct {
    var base = node;
    while (base.view_src) |view_src| base = view_src;
    return base;
}

fn isSrcOfNode(dst: *const ggml_root.ggml_tensor_struct, src: *const ggml_root.ggml_tensor_struct) bool {
    for (dst.src) |maybe_src| {
        if (maybe_src == src) return true;
    }

    return viewBaseTensor(dst) == viewBaseTensor(src);
}

fn matchesPatternAt(
    cgraph: *const ggml_root.ggml_cgraph,
    used: []const bool,
    start_idx: usize,
    pattern: []const ggml_root.ggml_op,
) bool {
    const n_nodes: usize = @as(usize, @intCast(cgraph.graph.n_nodes));
    if (start_idx + pattern.len > n_nodes) return false;

    var j: usize = 0;
    while (j < pattern.len) : (j += 1) {
        if (used[start_idx + j]) return false;
        if (cgraph.graph.nodes[start_idx + j].op != pattern[j]) return false;
    }

    return true;
}

fn optimizeGraphOrder(
    scratch: *GraphScratch,
    dev: *const device_mod.VkDevice,
    cgraph: *ggml_root.ggml_cgraph,
) !void {
    if (dev.disable_graph_optimize) return;

    const n_nodes: usize = @as(usize, @intCast(cgraph.graph.n_nodes));
    if (n_nodes <= 1) return;

    const Tensor = ggml_root.ggml_tensor_struct;
    const topk_moe_early_softmax_norm = [_]ggml_root.ggml_op{ .SOFT_MAX, .RESHAPE, .ARGSORT, .VIEW, .GET_ROWS, .RESHAPE, .SUM_ROWS, .CLAMP, .DIV, .RESHAPE };
    const topk_moe_early_softmax = [_]ggml_root.ggml_op{ .SOFT_MAX, .RESHAPE, .ARGSORT, .VIEW, .GET_ROWS };
    const topk_moe_late_softmax = [_]ggml_root.ggml_op{ .ARGSORT, .VIEW, .GET_ROWS, .RESHAPE, .SOFT_MAX, .RESHAPE };
    const num_to_check: usize = 20;

    try scratch.prepareOrder(n_nodes);
    const new_order = scratch.new_order.items;
    const used = scratch.used.items;
    const scheduled_nodes = &scratch.scheduled_nodes;

    var out_len: usize = 0;
    var first_unused: usize = 0;

    while (first_unused < n_nodes) {
        scratch.resetCurrentSet();
        const current_set = &scratch.current_set;

        const keepPattern = struct {
            fn call(
                cgraph_: *const ggml_root.ggml_cgraph,
                pattern: []const ggml_root.ggml_op,
                used_: []bool,
                new_order_: []*Tensor,
                out_len_: *usize,
                first_unused_: *usize,
                scheduled_nodes_: *ScheduledNodeMap,
            ) !bool {
                if (!matchesPatternAt(cgraph_, used_, first_unused_.*, pattern)) return false;

                var j: usize = 0;
                while (j < pattern.len) : (j += 1) {
                    const idx = first_unused_.* + j;
                    const node = cgraph_.graph.nodes[idx];
                    new_order_[out_len_.*] = node;
                    out_len_.* += 1;
                    used_[idx] = true;
                    try scheduled_nodes_.put(node, {});
                }

                while (first_unused_.* < used_.len and used_[first_unused_.*]) {
                    first_unused_.* += 1;
                }

                return true;
            }
        }.call;

        if (try keepPattern(cgraph, &topk_moe_early_softmax_norm, used, new_order, &out_len, &first_unused, scheduled_nodes)) continue;
        if (try keepPattern(cgraph, &topk_moe_early_softmax, used, new_order, &out_len, &first_unused, scheduled_nodes)) continue;
        if (try keepPattern(cgraph, &topk_moe_late_softmax, used, new_order, &out_len, &first_unused, scheduled_nodes)) continue;

        try scratch.appendCurrentSet(first_unused);

        var j: usize = first_unused + 1;
        while (j < @min(first_unused + num_to_check, n_nodes)) : (j += 1) {
            if (used[j]) continue;
            if (isEmptyGraphNode(cgraph.graph.nodes[j])) continue;
            if (matchesPatternAt(cgraph, used, j, &topk_moe_early_softmax_norm) or
                matchesPatternAt(cgraph, used, j, &topk_moe_early_softmax) or
                matchesPatternAt(cgraph, used, j, &topk_moe_late_softmax))
            {
                continue;
            }

            var ok = true;
            var c: usize = first_unused;
            while (c < j) : (c += 1) {
                const c_in_current_set = scratch.currentSetContains(c);
                const current_last = current_set.items[current_set.items.len - 1];

                const allowed_fusion_dependency =
                    j == c + 1 and c == current_last and ((cgraph.graph.nodes[c].op == .RMS_NORM and cgraph.graph.nodes[j].op == .MUL) or
                        (cgraph.graph.nodes[c].op == .MUL_MAT and cgraph.graph.nodes[j].op == .ADD) or
                        (cgraph.graph.nodes[c].op == .MUL_MAT_ID and cgraph.graph.nodes[j].op == .ADD_ID) or
                        (cgraph.graph.nodes[c].op == .MUL_MAT_ID and cgraph.graph.nodes[j].op == .MUL));

                if (!used[c] and isSrcOfNode(cgraph.graph.nodes[j], cgraph.graph.nodes[c]) and !c_in_current_set and !allowed_fusion_dependency) {
                    ok = false;
                    break;
                }
            }

            if (!ok) continue;

            try scratch.appendCurrentSet(j);

            var rope_idx = j;
            if (j > 0 and
                cgraph.graph.nodes[j].op == .MUL and
                cgraph.graph.nodes[j - 1].op == .RMS_NORM)
            {
                var k: usize = j + 1;
                while (k < @min(j + 15, n_nodes)) : (k += 1) {
                    const rope = cgraph.graph.nodes[k];
                    if (rope.op == .ROPE and
                        rope.src[0] == cgraph.graph.nodes[j] and
                        (rope.src[1] == null or rope.src[1].?.op == .NONE) and
                        (rope.src[2] == null or rope.src[2].?.op == .NONE))
                    {
                        rope_idx = k;
                        try scratch.appendCurrentSet(rope_idx);
                        used[rope_idx] = true;
                        break;
                    }
                }
            }

            if (cgraph.graph.nodes[rope_idx].op == .ROPE) {
                var view_idx: ?usize = null;
                var set_rows_idx: ?usize = null;

                var k: usize = rope_idx + 1;
                while (k < @min(rope_idx + 10, n_nodes)) : (k += 1) {
                    const node = cgraph.graph.nodes[k];
                    if (view_idx == null and node.op == .VIEW and node.src[0] == cgraph.graph.nodes[rope_idx]) {
                        view_idx = k;
                        continue;
                    }
                    if (view_idx != null and set_rows_idx == null and node.op == .SET_ROWS and node.src[0] == cgraph.graph.nodes[view_idx.?]) {
                        set_rows_idx = k;
                        break;
                    }
                }

                if (view_idx) |view_i| {
                    if (set_rows_idx) |set_rows_i| {
                        try scratch.appendCurrentSet(view_i);
                        try scratch.appendCurrentSet(set_rows_i);
                        used[view_i] = true;
                        used[set_rows_i] = true;
                    }
                }
            }

            if (j > 0 and
                cgraph.graph.nodes[j].op == .ADD_ID and
                cgraph.graph.nodes[j - 1].op == .MUL_MAT_ID)
            {
                var k: usize = j + 1;
                while (k < @min(j + 15, n_nodes)) : (k += 1) {
                    const node = cgraph.graph.nodes[k];
                    const src1_ready = if (node.src[1]) |src1|
                        src1.op == .NONE or scheduled_nodes.contains(src1)
                    else
                        false;

                    if (node.op == .MUL and node.src[0] == cgraph.graph.nodes[j] and src1_ready) {
                        try scratch.appendCurrentSet(k);
                        used[k] = true;
                        break;
                    }
                }
            }

            if (j > 0 and
                cgraph.graph.nodes[j].op == .ADD and
                cgraph.graph.nodes[j - 1].op == .MUL_MAT)
            {
                var k: usize = j + 1;
                while (k < @min(j + 15, n_nodes)) : (k += 1) {
                    const node = cgraph.graph.nodes[k];
                    const src1_ready = if (node.src[1]) |src1|
                        src1.op == .NONE or scheduled_nodes.contains(src1)
                    else
                        false;

                    if (node.op == .ADD and node.src[0] == cgraph.graph.nodes[j] and src1_ready) {
                        try scratch.appendCurrentSet(k);
                        used[k] = true;
                        break;
                    }
                }
            }
        }

        const last_idx = current_set.items[current_set.items.len - 1];
        if (cgraph.graph.nodes[last_idx].op != .ADD) {
            var j_view: usize = first_unused + 1;
            while (j_view < @min(first_unused + num_to_check, n_nodes)) : (j_view += 1) {
                if (used[j_view]) continue;
                if (!isEmptyGraphNode(cgraph.graph.nodes[j_view])) continue;

                var ok = true;
                var c: usize = first_unused;
                while (c < j_view) : (c += 1) {
                    const c_in_current_set = scratch.currentSetContains(c);
                    if (!used[c] and isSrcOfNode(cgraph.graph.nodes[j_view], cgraph.graph.nodes[c]) and !c_in_current_set) {
                        ok = false;
                        break;
                    }
                }

                if (ok) {
                    try scratch.appendCurrentSet(j_view);
                }
            }
        }

        for (current_set.items) |idx| {
            const node = cgraph.graph.nodes[idx];
            new_order[out_len] = node;
            out_len += 1;
            used[idx] = true;
            try scheduled_nodes.put(node, {});
        }

        while (first_unused < n_nodes and used[first_unused]) {
            first_unused += 1;
        }
    }

    if (out_len != n_nodes) return;
    @memcpy(cgraph.graph.nodes[0..n_nodes], new_order[0..n_nodes]);
}

/// Get or create the global Vulkan backend registry
pub fn getRegistry(allocator: std.mem.Allocator) !*BackendRegistry {
    std.Io.Threaded.mutexLockUncancelable(&registry_mutex);
    defer std.Io.Threaded.mutexUnlock(&registry_mutex);

    if (global_registry) |reg| {
        return reg;
    }

    const reg = try BackendRegistry.init(allocator);
    try reg.initDevices();
    global_registry = reg;
    return reg;
}

/// Cleanup global registry
pub fn deinitRegistry() void {
    std.Io.Threaded.mutexLockUncancelable(&registry_mutex);
    defer std.Io.Threaded.mutexUnlock(&registry_mutex);

    // Backend contexts can be created directly without first constructing the
    // registry, so their deferred frees must be retried independently of it.
    // Transfer caches, global tensor buffers, and device records can all still
    // contain resources a failed graph references.
    var cleanup_attempt: usize = 0;
    while (cleanup_attempt < 2) : (cleanup_attempt += 1) {
        if (!buffer_context.drainAllPendingDeviceWork()) {
            std.log.err("vk shutdown: retaining backend resources because device work could not be drained", .{});
            return;
        }
        retryPendingBackendFrees();
        if (!hasPendingBackendFrees()) break;
    }
    if (hasPendingBackendFrees() or !buffer_context.drainAllPendingDeviceWork()) {
        std.log.err("vk shutdown: retaining backend resources because cleanup remains in flight", .{});
        return;
    }

    if (global_registry) |reg| {
        const write_cache_safe = buffer.deinitGlobalPipelinedWriteCache();
        const copy_cache_safe = buffer.deinitGlobalPipelinedCopyCache();
        const transfer_cache_safe = buffer.deinitGlobalSyncTransferCache();
        if (!write_cache_safe or !copy_cache_safe or !transfer_cache_safe) {
            std.log.err("vk shutdown: retaining backend registry because transfer resources could not be safely drained", .{});
            return;
        }
        buffer.deinitGlobalSyncStagingCache();
        buffer_context.deinitGlobalContext(reg.allocator);
        reg.deinit();
        global_registry = null;
    }
}

// ============================================================================
// Backend Synchronization
// ============================================================================

fn debugReportNanInputs(cgraph: *const ggml_root.ggml_cgraph) void {
    const n_leafs: usize = @intCast(cgraph.graph.n_leafs);
    for (cgraph.graph.leafs[0..n_leafs]) |leaf| {
        if ((leaf.flags & @backingInt(ggml_types.ggml_tensor_flag.INPUT)) == 0) continue;
        if (leaf.type_ != .F32) continue;
        const raw = leaf.data orelse continue;
        const n: usize = @intCast(leaf.nelements());
        if (n == 0) continue;
        const vals: [*]const f32 = @ptrCast(@alignCast(raw));
        var nan_count: usize = 0;
        var inf_count: usize = 0;
        var minv: f32 = std.math.inf(f32);
        var maxv: f32 = -std.math.inf(f32);
        for (0..n) |i| {
            const v = vals[i];
            if (std.math.isNan(v)) {
                nan_count += 1;
            } else if (v == std.math.inf(f32)) {
                // Ignore expected -inf mask values; only +inf signals overflow.
                inf_count += 1;
            } else if (!std.math.isFinite(v)) {
                // -inf mask entries are expected in attention/mask tensors.
            } else {
                if (v < minv) minv = v;
                if (v > maxv) maxv = v;
            }
        }
        if (nan_count != 0 or inf_count != 0) {
            std.debug.print(
                "[NAN][input] dims=[{d},{d},{d},{d}] nan={d} inf={d} min={d:.6} max={d:.6} first=[{d:.6},{d:.6},{d:.6},{d:.6}]\n",
                .{ leaf.dims[0], leaf.dims[1], leaf.dims[2], leaf.dims[3], nan_count, inf_count, minv, maxv, vals[0], vals[@min(n - 1, 1)], vals[@min(n - 1, 2)], vals[@min(n - 1, 3)] },
            );
        }
    }
}

fn debugCheckNodeNan(t: *ggml_root.ggml_tensor_struct, node_idx: usize, n_nodes: usize) bool {
    if (t.type_ != .F32) return false;
    const buf_ctx = buffer_context.getGlobalContext() orelse return false;
    const buf = buf_ctx.getTensorBuffer(t) orelse return false;
    const offset = buf_ctx.getTensorOffset(t) + @as(u64, @intCast(t.view_offs));
    const n: usize = @intCast(t.nelements());
    if (n == 0 or n > 32 * 1024 * 1024) return false;
    const alloc = std.heap.page_allocator;
    const vals = alloc.alloc(f32, n) catch return false;
    defer alloc.free(vals);
    buffer.bufferRead(buf, offset, @ptrCast(vals.ptr), n * @sizeOf(f32)) catch return false;
    var nan_count: usize = 0;
    var inf_count: usize = 0;
    var minv: f32 = std.math.inf(f32);
    var maxv: f32 = -std.math.inf(f32);
    for (vals) |v| {
        if (std.math.isNan(v)) {
            nan_count += 1;
        } else if (v == std.math.inf(f32)) {
            // Ignore expected -inf mask values; only +inf signals overflow.
            inf_count += 1;
        } else if (!std.math.isFinite(v)) {
            // -inf mask entries are expected in attention/mask tensors.
        } else {
            if (v < minv) minv = v;
            if (v > maxv) maxv = v;
        }
    }
    if (nan_count == 0 and inf_count == 0) return false;
    std.debug.print(
        "[NAN][node] {d}/{d} op={s} dims=[{d},{d},{d},{d}] nan={d} inf={d} min={d:.6} max={d:.6} first=[{d:.6},{d:.6},{d:.6},{d:.6}]\n",
        .{ node_idx, n_nodes, @tagName(t.op), t.dims[0], t.dims[1], t.dims[2], t.dims[3], nan_count, inf_count, minv, maxv, vals[0], vals[@min(n - 1, 1)], vals[@min(n - 1, 2)], vals[@min(n - 1, 3)] },
    );
    for (t.src, 0..) |maybe_src, si| {
        const s = maybe_src orelse continue;
        std.debug.print(
            "  [NAN][src{d}] op={s} dims=[{d},{d},{d},{d}] type={any}\n",
            .{ si, @tagName(s.op), s.dims[0], s.dims[1], s.dims[2], s.dims[3], s.type_ },
        );
    }
    return true;
}

/// Compute a GGML computation graph on the Vulkan backend
pub fn backendGraphCompute(ctx: *VkBackendContext, cgraph_ptr: *anyopaque) BackendError!void {
    const ggml_mod = @import("../../ggml.zig");

    const vk_env = env.load();
    const cfg = vk_env.config;
    const tr = vk_env.trace;
    const trace_ops = cfg.trace_ops;
    const trace_every: usize = cfg.trace_every;
    // Debugging aid: force submit + queueWaitIdle frequently to pinpoint which node triggers DeviceLost.
    const trace_nan = cfg.trace_nan;
    const trace_nan_max_node: usize = cfg.trace_nan_max_node;
    var nan_trace_done = false;
    const sync_per_submit = cfg.sync_per_submit or trace_nan;
    const sync_log = cfg.sync_log;
    const fence_wait_timeout_ns: u64 = (cfg.fence_wait_timeout_ms orelse 10_000) * 1_000_000;
    // This backend synchronizes before returning, so the old almost-ready split
    // adds another submit/fence without overlapping caller work. Keep it opt-in
    // for experiments, but disable it by default on the synchronous path.
    const enable_almost_ready_split = cfg.enable_almost_ready_split;
    // Vendor uses fence-backed submits only for debug/per-submit sync or the special
    // almost-ready overlap point. Normal mid-graph submits stay unfenced to avoid
    // stalling CPU command generation on fence reuse.
    const submit_with_fence = sync_per_submit or cfg.submit_with_fence;

    ctx.trace_graph_perf = cfg.trace_graph_perf;
    ctx.trace_matmul_id_stats = tr.trace_matmul_id_stats;
    ctx.trace_matvec_scratch_stats = tr.trace_matvec_scratch_stats;
    ctx.trace_get_rows_scratch_stats = tr.trace_get_rows_scratch_stats;
    ctx.trace_repeat_scratch_stats = tr.trace_repeat_scratch_stats;
    if (ctx.compute_ctx) |compute_ctx| {
        compute_ctx.vk_config = cfg;
        compute_ctx.trace = tr;
        compute_ctx.trace_ops = trace_ops;
        compute_ctx.trace_perf = ctx.trace_graph_perf;
        if (compute_ctx.compute_ctx) |vkctx| {
            vkctx.trace_descriptor_updates = cfg.trace_descriptor_updates;
            vkctx.trace_dispatch = cfg.trace_dispatch;
        }
    }
    ctx.graph_perf_stats = .{};
    matmul_ops.resetMulMatIdRouteStats();
    matmul_ops.resetMatVecScratchStats();
    row_ops.resetGetRowsScratchStats();
    tensor_ops.resetRepeatScratchStats();
    const total_timer = startPerfTimer(ctx.trace_graph_perf or ctx.trace_matmul_id_stats or ctx.trace_matvec_scratch_stats or ctx.trace_get_rows_scratch_stats or ctx.trace_repeat_scratch_stats);

    // Cast opaque pointer to ggml_cgraph
    const cgraph: *ggml_mod.ggml_cgraph = @ptrCast(@alignCast(cgraph_ptr));
    if (trace_nan and !nan_trace_done) {
        debugReportNanInputs(cgraph);
    }
    if (hasUnresolvedErrorWork(ctx, buffer_context.hasAnyPendingDeviceWork())) {
        std.log.err(
            "vk graph: refusing new graph while device work is unresolved (device_idx={})",
            .{ctx.device_idx},
        );
        return BackendError.SyncFailed;
    }
    const dev = ctx.device orelse return BackendError.NotInitialized;
    const prev_async_pending = ctx.fence_pending or ctx.multi_device_fences_pending != 0 or blk: {
        const c = ctx.compute_ctx orelse break :blk false;
        break :blk c.almost_ready_fence_pending;
    };
    if (prev_async_pending) {
        try backendSynchronize(ctx);
    } else if (dev.async_compute_in_flight.load(.acquire) != 0) {
        buffer.waitForPendingAsyncCompute(dev) catch return BackendError.SyncFailed;
    }
    const graph_scratch = ctx.graph_scratch orelse return BackendError.NotInitialized;
    const enable_graph_optimize = cfg.enable_graph_optimize and !dev.disable_graph_optimize;
    const enable_additional_fusion = cfg.enable_fusion and !dev.disable_fusion;

    if (enable_graph_optimize) {
        const optimize_timer = startPerfTimer(ctx.trace_graph_perf);
        optimizeGraphOrder(graph_scratch, dev, cgraph) catch return BackendError.OutOfMemory;
        if (ctx.trace_graph_perf) {
            if (optimize_timer) |t| {
                ctx.graph_perf_stats.optimize_graph_ns += t.read();
            }
        }
    }

    // Detect whether the graph needs owner-aware scheduling. This covers tensors on
    // another device and Vulkan-owned nodes whose GGML buffer marker was lost.
    {
        const n_nodes_probe: usize = @as(usize, @intCast(cgraph.graph.n_nodes));
        var needs_owner_scheduling = false;
        var i_probe: usize = 0;
        while (i_probe < n_nodes_probe) : (i_probe += 1) {
            const t = cgraph.graph.nodes[i_probe];
            const t_owner = buffer_context.getTensorDeviceIdx(t);
            if (!shouldScheduleGraphNode(t, t_owner != null)) continue;

            // Probe the node tensor itself.
            if (nodeNeedsOwnerAwareScheduling(t, t_owner, ctx.device_idx)) {
                needs_owner_scheduling = true;
                break;
            }

            // Probe its inputs, since cross-device graphs often have outputs allocated
            // on the root device but inputs allocated elsewhere.
            for (t.src) |src_opt| {
                const src_t = src_opt orelse continue;
                if (hasZeroExtent(src_t)) continue;
                if (buffer_context.getTensorDeviceIdx(src_t)) |src_dev_idx| {
                    if (src_dev_idx != ctx.device_idx) {
                        needs_owner_scheduling = true;
                        break;
                    }
                }
            }

            if (needs_owner_scheduling) break;
        }

        if (needs_owner_scheduling) {
            // One-time note so users can confirm multi-device scheduling is engaged.
            // Detailed per-device submit/migration counters are available via:
            // `GGML_VK_MULTI_DEVICE_STATS_EVERY_GRAPH=1`.
            std.Io.Threaded.mutexLockUncancelable(&multi_device_log_mutex);
            const should_log = !multi_device_logged;
            if (should_log) multi_device_logged = true;
            std.Io.Threaded.mutexUnlock(&multi_device_log_mutex);
            if (should_log) {
                std.log.warn(
                    "vk multi-device: graph requires owner-aware scheduling (root_device_idx={}); enable GGML_VK_MULTI_DEVICE_STATS_EVERY_GRAPH=1 for per-device stats",
                    .{ctx.device_idx},
                );
            }
            const md_summary = try backendGraphComputeMultiDevice(ctx, cgraph);
            if (total_timer) |t| {
                ctx.graph_perf_stats.submit_calls = md_summary.submit_calls;
                ctx.graph_perf_stats.fence_submit_calls = md_summary.fence_submit_calls;
                ctx.graph_perf_stats.unfenced_submit_calls = md_summary.unfenced_submit_calls;
                ctx.graph_perf_stats.build_graph_ns = md_summary.build_graph_ns;
                logGraphTraceSummary(ctx, t.read(), n_nodes_probe, true, 0, md_summary.build_ops, md_summary.build_phases);
            }
            return;
        }
    }

    const vkd = dev.vkd orelse return BackendError.NotInitialized;
    const compute_ctx = ctx.compute_ctx orelse return BackendError.NotInitialized;
    const vkctx = compute_ctx.compute_ctx orelse return BackendError.NotInitialized;

    // Ensure the global BufferContext is aligned with the backend's device before
    // any op implementations query `buffer_context.getGlobalContext()`.
    buffer_context.initGlobalContext(compute_ctx.allocator, dev) catch |err| return logAndMapVulkanError("graph.initGlobalContext", ctx.device_idx, err);
    _ = buffer_context.setActiveDevice(ctx.device_idx);

    // Flush any deferred zero fills from model load (KV cache/intermediates).
    if (buffer_context.getGlobalContext()) |buf_ctx| {
        buf_ctx.flushDeferredZeros() catch |err| return logAndMapSyncError("graph.flushDeferredZeros", ctx.device_idx, err);
    }

    // Reset descriptor allocator usage for this graph.
    if (dev.descriptor_pool_initialized) {
        dev.descriptor_pool.reset();
    }

    // Begin a new submission for recording.
    context_mod.ctx_begin(vkctx, dev.device, vkd) catch |err| return logAndMapVulkanError("graph.ctx_begin", ctx.device_idx, err);

    // A graph-dispatch error must not leave a command buffer recording when the
    // caller retries with a smaller prefill chunk or a single token. Discard
    // unsubmitted work, then drain earlier submissions before returning.
    var graph_completed = false;
    var sync_failed = false;
    defer {
        if (!graph_completed) {
            context_mod.ctx_end(vkctx, vkd) catch |err| {
                std.log.err("failed to end Vulkan command buffer after graph error: {}", .{err});
            };
            context_mod.discardPending(vkctx);
            if (!sync_failed) {
                backendSynchronize(ctx) catch |err| {
                    std.log.err("failed to synchronize Vulkan work after graph error: {}", .{err});
                };
            }
        }
    }

    // CRITICAL: Insert a memory barrier to ensure all prior transfer queue writes
    // (e.g., token uploads via bufferWrite) are visible to compute shaders.
    // The transfer queue uses waitForFences internally, but that only ensures the
    // transfer completes - not that the data is visible across queues.
    if (vkctx.s) |submission| {
        const memory_barrier = vk.MemoryBarrier{
            .src_access_mask = .{ .transfer_write = true },
            .dst_access_mask = .{ .shader_read = true },
        };

        // DEBUG: Trace barrier insertion
        if (tr.trace_barrier) {
            std.debug.print("[BARRIER] Inserting transfer->compute barrier at start of graph\n", .{});
        }

        vkd.cmdPipelineBarrier(
            submission.buffer,
            .{ .transfer = true }, // srcStageMask
            .{ .compute_shader = true }, // dstStageMask
            .{}, // dependencyFlags
            &.{memory_barrier}, // pMemoryBarriers
            null, // pBufferMemoryBarriers
            null, // pImageMemoryBarriers
        );
    }

    // Initialize graph compute context if needed
    compute_ctx.reset(@as(usize, @intCast(cgraph.graph.n_nodes))) catch return BackendError.OutOfMemory;
    compute_ctx.active_buf_ctx = buffer_context.getGlobalContext();
    defer compute_ctx.active_buf_ctx = null;

    // Even on the synchronous backend, mid-graph submits let GPU execution overlap
    // with CPU command recording. Keep the vendor-like split heuristics as the
    // default path and use env overrides only for targeted debugging.
    const nodes_per_submit: usize = if (sync_per_submit)
        1
    else
        @max(@as(usize, 1), cfg.nodes_per_submit orelse 100);
    var submitted_nodes: usize = 0;
    var submit_count: u32 = 0;
    var mul_mat_bytes: u64 = 0;
    var total_mul_mat_bytes: u64 = 0;
    var mul_mat_bytes_per_submit: u64 = @min(@as(u64, 100 * 1000 * 1000), ctx.last_total_mul_mat_bytes / 40);
    var has_work: bool = false;
    var i: usize = 0;

    // Minimal fusion detection for the decode-side fused paths that currently have
    // working fused dispatch support.
    const Tensor = ggml_mod.ggml_tensor_struct;

    // We have fused multi-add variants for 2..8 chained ADD nodes.
    // `ctx.num_additional_fused_ops` stores the number of extra ADD nodes after the first,
    // so the maximum supported value here is 7 (8 ADD nodes total).
    const max_additional_fused_ops: i32 = 7;

    const n_nodes: usize = @as(usize, @intCast(cgraph.graph.n_nodes));
    const src_use_count = graph_scratch.prepareUseCounts();
    if (enable_additional_fusion) {
        buildTensorUseCountMap(src_use_count, cgraph, n_nodes) catch return BackendError.OutOfMemory;
    }

    const sameTensorLayout = struct {
        fn call(a: *const Tensor, b: *const Tensor) bool {
            return sameTensorLayoutTensor(a, b);
        }
    }.call;

    const tensorHasOtherUsers = struct {
        fn call(counts: *const TensorUseCountMap, needle: *const Tensor) bool {
            return tensorUserCount(counts, needle) > 1;
        }
    }.call;

    const detectMultiAdd = struct {
        fn call(cgraph_: *const ggml_mod.ggml_cgraph, start_idx: usize, n_nodes_: usize, counts: *const TensorUseCountMap) i32 {
            const first = cgraph_.graph.nodes[start_idx];
            if (first.op != .ADD) return 0;
            if (first.buffer == null) return 0;

            var prev: *const Tensor = first;
            var extra: i32 = 0;

            while (extra < max_additional_fused_ops) {
                const next_idx: usize = start_idx + @as(usize, @intCast(extra)) + 1;
                if (next_idx >= n_nodes_) break;

                const next = cgraph_.graph.nodes[next_idx];
                if (next.op != .ADD) break;
                if (next.buffer == null) break;

                const next_src0 = next.src[0] orelse break;
                _ = next.src[1] orelse break;

                // Only fuse strict chains: next.src0 must be the previous ADD result.
                if (next_src0 != prev) break;

                // Ensure the intermediate result isn't used elsewhere.
                if (tensorHasOtherUsers(counts, prev)) break;

                // Require compatible layouts between consecutive ADD results.
                if (!sameTensorLayout(prev, next)) break;

                extra += 1;
                prev = next;
            }

            return extra;
        }
    }.call;

    const detectRmsNormMul = struct {
        fn call(dev_: *const device_mod.VkDevice, cgraph_: *const ggml_mod.ggml_cgraph, start_idx: usize, n_nodes_: usize, counts: *const TensorUseCountMap) i32 {
            if (!canFuseRmsNormMulBase(cgraph_, start_idx, n_nodes_)) return 0;

            const rms = cgraph_.graph.nodes[start_idx];
            if (tensorHasOtherUsers(counts, rms)) return 0;

            const mul = cgraph_.graph.nodes[start_idx + 1];
            if (!tensorHasOtherUsers(counts, mul) and canFuseRmsNormMulRopeBase(dev_, cgraph_, start_idx, n_nodes_)) {
                return 2;
            }

            return 1;
        }
    }.call;

    const detectRopeSetRows = struct {
        fn call(cgraph_: *const ggml_mod.ggml_cgraph, start_idx: usize, n_nodes_: usize, counts: *const TensorUseCountMap) i32 {
            if (!canFuseRopeSetRowsBase(cgraph_, start_idx, n_nodes_)) return 0;

            const rope = cgraph_.graph.nodes[start_idx + 0];
            const view = cgraph_.graph.nodes[start_idx + 1];

            if (tensorHasOtherUsers(counts, rope)) return 0;
            if (tensorHasOtherUsers(counts, view)) return 0;

            return 2;
        }
    }.call;

    const detectAdditionalFusedOps = struct {
        fn call(
            cgraph_: *const ggml_mod.ggml_cgraph,
            start_idx: usize,
            n_nodes_: usize,
            dev_: *const device_mod.VkDevice,
            counts: *const TensorUseCountMap,
        ) i32 {
            const node = cgraph_.graph.nodes[start_idx];
            return switch (node.op) {
                .ADD => detectMultiAdd(cgraph_, start_idx, n_nodes_, counts),
                .MUL_MAT_ID => detectMulMatIdAdditionalFusedOps(cgraph_, start_idx, n_nodes_, counts),
                .RMS_NORM => detectRmsNormMul(dev_, cgraph_, start_idx, n_nodes_, counts),
                .ROPE => detectRopeSetRows(cgraph_, start_idx, n_nodes_, counts),
                .SOFT_MAX, .ARGSORT => detectTopkMoeAdditionalFusedOps(dev_, cgraph_, start_idx, n_nodes_, counts),
                else => 0,
            };
        }
    }.call;

    var build_ops: GraphBuildOpPerfStats = .{};
    while (i < n_nodes) : (i += 1) {
        const node_idx = i;
        const node = cgraph.graph.nodes[node_idx];
        if (isEmptyGraphNode(node)) continue;

        const node_mul_mat_bytes = trackedMulMatBytes(node);
        mul_mat_bytes += node_mul_mat_bytes;
        total_mul_mat_bytes += node_mul_mat_bytes;

        if (trace_ops) {
            const t = node;
            const should_trace = sync_per_submit or trace_every <= 1 or node_idx % trace_every == 0 or node_idx + 1 == n_nodes;
            if (should_trace) {
                // Print minimal, stable info to correlate with any subsequent DeviceLost.
                std.debug.print(
                    "vk node {d}/{d}: op={s} type={any} dims=[{d},{d},{d},{d}]\n",
                    .{
                        node_idx,
                        n_nodes,
                        @tagName(t.op),
                        t.type_,
                        t.dims[0],
                        t.dims[1],
                        t.dims[2],
                        t.dims[3],
                    },
                );

                if (t.op == .MUL_MAT or t.op == .SET_ROWS or t.op == .GET_ROWS) {
                    if (t.src[0]) |s0| {
                        std.debug.print(
                            "  src0: type={any} dims=[{d},{d},{d},{d}] view_offs={d}\n",
                            .{ s0.type_, s0.dims[0], s0.dims[1], s0.dims[2], s0.dims[3], s0.view_offs },
                        );
                    }
                    if (t.src[1]) |s1| {
                        std.debug.print(
                            "  src1: type={any} dims=[{d},{d},{d},{d}] view_offs={d}\n",
                            .{ s1.type_, s1.dims[0], s1.dims[1], s1.dims[2], s1.dims[3], s1.view_offs },
                        );
                    }
                }
            }
        }

        // Keep fused execution opt-in until the broader decode graph routes are
        // proven on real-model workloads.
        if (enable_additional_fusion) {
            const fusion_detect_timer = startPerfTimer(ctx.trace_graph_perf);
            compute_ctx.num_additional_fused_ops = detectAdditionalFusedOps(cgraph, node_idx, n_nodes, dev, src_use_count);
            if (ctx.trace_graph_perf) {
                if (fusion_detect_timer) |t| {
                    ctx.graph_perf_stats.fusion_detect_ns += t.read();
                }
            }
        } else {
            compute_ctx.num_additional_fused_ops = 0;
        }
        compute_ctx.fused_ops_write_mask = fusedWriteMaskForAdditionalOps(compute_ctx.num_additional_fused_ops);

        // Check if we should submit this batch boundary
        const last_fused_node_idx = node_idx + @as(usize, @intCast(@max(compute_ctx.num_additional_fused_ops, 0)));
        const is_end = (last_fused_node_idx + 1 >= n_nodes);
        const almost_ready = enable_almost_ready_split and (n_nodes - node_idx) < n_nodes / 5;
        // Include the node about to be dispatched. Checking only the already
        // submitted count delays a threshold of 1 until the second node.
        const reached_batch = batchReachedAfterNextNode(submitted_nodes, nodes_per_submit);
        const reached_mul_mat_budget = mul_mat_bytes_per_submit != 0 and mul_mat_bytes >= mul_mat_bytes_per_submit;
        const submit_due_to_almost_ready = almost_ready and !compute_ctx.almost_ready_fence_pending;
        const should_submit = reached_batch or reached_mul_mat_budget or is_end or submit_due_to_almost_ready;

        // Build/dispatch the node
        const build_timer = startPerfTimer(ctx.trace_graph_perf);
        const enqueued = graph.buildGraph(compute_ctx, cgraph, node_idx, cgraph.graph.nodes[0], // node_begin
            0, // node_idx_begin
            is_end, // last_node
            almost_ready, should_submit) catch |err| {
            std.debug.print("Graph build failed at node {}: {}\n", .{ i, err });
            return mapGraphComputeFailure(err);
        };
        if (ctx.trace_graph_perf) {
            if (build_timer) |t| {
                const elapsed_ns = t.read();
                ctx.graph_perf_stats.build_graph_ns += elapsed_ns;
                build_ops.record(node.op, elapsed_ns);
            }
        }

        if (enqueued) {
            submitted_nodes += 1;
            has_work = true;
        }

        if (sync_per_submit and enqueued) {
            // Debug mode: submit and synchronize immediately after a single node's commands
            // are recorded, so the last printed node identifies the failing dispatch.
            context_mod.ctx_end(vkctx, vkd) catch |err| return logAndMapVulkanError("graph.sync_per_submit.ctx_end", ctx.device_idx, err);
            executeStagingInputsWithPerf(ctx, vkctx);
            if (submit_with_fence and ctx.fence != .null_handle) {
                if (ctx.fence_pending) {
                    waitFenceWithTimeout(vkd, dev.device, ctx.fence, fence_wait_timeout_ns, sync_log, "before reuse") catch |err| {
                        sync_failed = true;
                        return err;
                    };
                    ctx.fence_pending = false;
                }
                if (sync_log) {
                    std.debug.print("vk reset sync_per_submit ctx.fence=0x{x} pending={} node={d}\n", .{ @backingInt(ctx.fence), ctx.fence_pending, node_idx });
                }
                vkd.resetFences(dev.device, &.{ctx.fence}) catch |err| return logAndMapVulkanError("graph.sync_per_submit.resetFences", ctx.device_idx, err);
                const submit_timer = startPerfTimer(ctx.trace_graph_perf);
                context_mod.submit(vkctx, ctx.fence, vkd, dev.compute_queue.queue) catch |err| {
                    if (err == error.DeviceLost) ctx.fence_pending = true;
                    return logAndMapVulkanError("graph.sync_per_submit.submit_fenced", ctx.device_idx, err);
                };
                recordGraphSubmit(ctx, .fence, submit_timer);
                ctx.fence_pending = true;
            } else {
                const submit_timer = startPerfTimer(ctx.trace_graph_perf);
                context_mod.submit(vkctx, .null_handle, vkd, dev.compute_queue.queue) catch |err| return logAndMapVulkanError("graph.sync_per_submit.submit_unfenced", ctx.device_idx, err);
                recordGraphSubmit(ctx, .unfenced, submit_timer);
            }

            if (sync_log) {
                std.debug.print("vk sync_per_submit: waiting after node {d}/{d}...\n", .{ node_idx, n_nodes });
            }
            backendSynchronize(ctx) catch |err| {
                sync_failed = true;
                return err;
            };

            if (trace_nan and !nan_trace_done and node_idx < trace_nan_max_node) {
                if (debugCheckNodeNan(node, node_idx, n_nodes)) {
                    nan_trace_done = true;
                    return BackendError.VulkanError;
                }
            }

            has_work = false;
            submitted_nodes = 0;

            if (!is_end) {
                context_mod.ctx_begin(vkctx, dev.device, vkd) catch |err| return logAndMapVulkanError("graph.sync_per_submit.ctx_begin", ctx.device_idx, err);
            }
        }

        // Submit at boundaries if any work recorded.
        if (!sync_per_submit and should_submit and has_work) {
            context_mod.ctx_end(vkctx, vkd) catch |err| return logAndMapVulkanError("graph.batch.ctx_end", ctx.device_idx, err);
            executeStagingInputsWithPerf(ctx, vkctx);
            // Always fence the final graph submit so backendSynchronize can drain
            // all work recorded after any earlier almost-ready split.
            if (is_end and ctx.fence != .null_handle) {
                if (ctx.fence_pending) {
                    waitFenceWithTimeout(vkd, dev.device, ctx.fence, fence_wait_timeout_ns, sync_log, "before reuse") catch |err| {
                        sync_failed = true;
                        return err;
                    };
                    ctx.fence_pending = false;
                }
                vkd.resetFences(dev.device, &.{ctx.fence}) catch |err| return logAndMapVulkanError("graph.batch.resetFences_end", ctx.device_idx, err);
                const submit_timer = startPerfTimer(ctx.trace_graph_perf);
                context_mod.submit(vkctx, ctx.fence, vkd, dev.compute_queue.queue) catch |err| {
                    if (err == error.DeviceLost) ctx.fence_pending = true;
                    return logAndMapVulkanError("graph.batch.submit_end", ctx.device_idx, err);
                };
                recordGraphSubmit(ctx, .fence, submit_timer);
                ctx.fence_pending = true;
            } else if (submit_due_to_almost_ready and ctx.almost_ready_fence != .null_handle) {
                vkd.resetFences(dev.device, &.{ctx.almost_ready_fence}) catch |err| return logAndMapVulkanError("graph.batch.resetFences_almost_ready", ctx.device_idx, err);
                const submit_timer = startPerfTimer(ctx.trace_graph_perf);
                context_mod.submit(vkctx, ctx.almost_ready_fence, vkd, dev.compute_queue.queue) catch |err| {
                    if (err == error.DeviceLost) compute_ctx.almost_ready_fence_pending = true;
                    return logAndMapVulkanError("graph.batch.submit_almost_ready", ctx.device_idx, err);
                };
                recordGraphSubmit(ctx, .almost_ready, submit_timer);
                compute_ctx.almost_ready_fence_pending = true;
            } else if (submit_with_fence and ctx.fence != .null_handle) {
                if (ctx.fence_pending) {
                    waitFenceWithTimeout(vkd, dev.device, ctx.fence, fence_wait_timeout_ns, sync_log, "before reuse") catch |err| {
                        sync_failed = true;
                        return err;
                    };
                    ctx.fence_pending = false;
                }
                vkd.resetFences(dev.device, &.{ctx.fence}) catch |err| return logAndMapVulkanError("graph.batch.resetFences", ctx.device_idx, err);
                const submit_timer = startPerfTimer(ctx.trace_graph_perf);
                context_mod.submit(vkctx, ctx.fence, vkd, dev.compute_queue.queue) catch |err| {
                    if (err == error.DeviceLost) ctx.fence_pending = true;
                    return logAndMapVulkanError("graph.batch.submit_fenced", ctx.device_idx, err);
                };
                recordGraphSubmit(ctx, .fence, submit_timer);
                ctx.fence_pending = true;
            } else {
                const submit_timer = startPerfTimer(ctx.trace_graph_perf);
                context_mod.submit(vkctx, .null_handle, vkd, dev.compute_queue.queue) catch |err| return logAndMapVulkanError("graph.batch.submit_unfenced", ctx.device_idx, err);
                recordGraphSubmit(ctx, .unfenced, submit_timer);
            }

            if (sync_log) {
                std.debug.print(
                    "vk submit batch: end_node={d}/{d} submitted_nodes={d} mul_mat_bytes={d} mul_mat_budget={d} reached_batch={} reached_mul_mat_budget={} almost_ready={} is_end={}...\n",
                    .{ node_idx, n_nodes, submitted_nodes, mul_mat_bytes, mul_mat_bytes_per_submit, reached_batch, reached_mul_mat_budget, submit_due_to_almost_ready, is_end },
                );
            }

            has_work = false;
            submitted_nodes = 0;
            mul_mat_bytes = 0;
            if (submit_count < 3) {
                mul_mat_bytes_per_submit *|= 2;
            }
            submit_count += 1;

            if (!is_end) {
                context_mod.ctx_begin(vkctx, dev.device, vkd) catch |err| return logAndMapVulkanError("graph.batch.ctx_begin", ctx.device_idx, err);
            }
        }

        // Skip additional fused ops (they're already processed)
        i += @intCast(compute_ctx.num_additional_fused_ops);
        compute_ctx.num_additional_fused_ops = 0;
        compute_ctx.fused_ops_write_mask = 0;
    }

    // End and submit any remaining recorded work (or a no-op buffer) so we don't leave
    // unsubmitted command buffers in the context.
    context_mod.ctx_end(vkctx, vkd) catch |err| return logAndMapVulkanError("graph.final.ctx_end", ctx.device_idx, err);
    if (vkctx.submission_count != 0) {
        executeStagingInputsWithPerf(ctx, vkctx);
        if (ctx.fence != .null_handle) {
            if (ctx.fence_pending) {
                waitFenceWithTimeout(vkd, dev.device, ctx.fence, fence_wait_timeout_ns, sync_log, "before reuse") catch |err| {
                    sync_failed = true;
                    return err;
                };
                ctx.fence_pending = false;
            }
            if (sync_log) {
                std.debug.print("vk reset post-loop ctx.fence=0x{x} pending={}\n", .{ @backingInt(ctx.fence), ctx.fence_pending });
            }
            vkd.resetFences(dev.device, &.{ctx.fence}) catch |err| return logAndMapVulkanError("graph.final.resetFences", ctx.device_idx, err);
            const submit_timer = startPerfTimer(ctx.trace_graph_perf);
            context_mod.submit(vkctx, ctx.fence, vkd, dev.compute_queue.queue) catch |err| {
                if (err == error.DeviceLost) ctx.fence_pending = true;
                return logAndMapVulkanError("graph.final.submit_fenced", ctx.device_idx, err);
            };
            recordGraphSubmit(ctx, .fence, submit_timer);
            ctx.fence_pending = true;
        } else {
            const submit_timer = startPerfTimer(ctx.trace_graph_perf);
            context_mod.submit(vkctx, .null_handle, vkd, dev.compute_queue.queue) catch |err| return logAndMapVulkanError("graph.final.submit_unfenced", ctx.device_idx, err);
            recordGraphSubmit(ctx, .unfenced, submit_timer);
        }
    }

    // Return asynchronously on single-device and multi-device graphs when supported;
    // bufferRead, bufferWriteWithSubmitInfo, the next backendGraphCompute,
    // backendSynchronize, and backendVkFree drain pending work before touching
    // buffers, fences, or command/descriptor pools.
    if (shouldRunGraphAsync(
        dev.support_async,
        sync_per_submit,
        trace_nan,
        tr.trace_graph_output,
        cfg.submit_with_fence,
        cfg.disable_async,
        ctx.fence != .null_handle,
        ctx.fence_pending,
        vkctx.out_memcpys.items.len != 0,
    )) {
        markAsyncComputePending(ctx, dev);
    } else {
        backendSynchronize(ctx) catch |err| {
            sync_failed = true;
            return err;
        };
    }
    graph_completed = true;
    ctx.last_total_mul_mat_bytes = total_mul_mat_bytes;
    if (total_timer) |t| {
        logGraphTraceSummary(ctx, t.read(), n_nodes, false, total_mul_mat_bytes, build_ops, compute_ctx.build_phase_stats);
    }

    // DEBUG: Trace outputs after graph compute
    const trace_graph_state = struct {
        var iter_count: u32 = 0;
    };
    if (tr.trace_graph_output) {
        trace_graph_state.iter_count += 1;

        // Only trace first few iterations
        if (trace_graph_state.iter_count <= 5) {
            std.debug.print("\n=== Graph iteration {d} ({d} nodes) ===\n", .{ trace_graph_state.iter_count, n_nodes });

            // Find and trace key ops: GET_ROWS, RMS_NORM, MUL_MAT (first and last)
            var first_mulmat_found = false;
            for (0..n_nodes) |node_idx| {
                const t = cgraph.graph.nodes[node_idx];

                // Skip empty tensors and structural view ops.
                if (isEmptyGraphNode(t)) continue;

                const should_trace = switch (t.op) {
                    .GET_ROWS => node_idx < 5, // First GET_ROWS only
                    .RMS_NORM => node_idx < 10, // First RMS_NORM only
                    .MUL => node_idx < 10, // First MUL only
                    .MUL_MAT => blk: {
                        if (!first_mulmat_found) {
                            first_mulmat_found = true;
                            break :blk true;
                        }
                        // Also trace last node
                        break :blk (node_idx == n_nodes - 1);
                    },
                    else => false,
                };

                if (should_trace) {
                    if (buffer_context.getGlobalContext()) |buf_ctx| {
                        if (buf_ctx.getTensorBuffer(t)) |buf| {
                            const offset = buf_ctx.getTensorOffset(t);
                            var readback: [16]u8 align(4) = undefined;
                            buffer.bufferRead(buf, offset, &readback, 16) catch {
                                std.debug.print("[{d}] op={any} - FAILED TO READ\n", .{ node_idx, t.op });
                                continue;
                            };
                            const floats: *const [4]f32 = @ptrCast(&readback);
                            std.debug.print("[{d}] op={any} dims=[{d},{d}] out=[{d:.4}, {d:.4}, {d:.4}, {d:.4}]\n", .{
                                node_idx, t.op, t.dims[0], t.dims[1], floats[0], floats[1], floats[2], floats[3],
                            });
                        }
                    }
                }
            }
        }
    }
}

fn backendGraphComputeMultiDevice(root_ctx: *VkBackendContext, cgraph: *const @import("../../ggml.zig").ggml_cgraph) BackendError!MultiDevicePerfSummary {
    const ggml_mod = @import("../../ggml.zig");
    const n_nodes: usize = @as(usize, @intCast(cgraph.graph.n_nodes));

    // Optional observability (opt-in logging). Reset at the start of a run.
    buffer_context.resetMultiDeviceStats();

    // Multi-device scheduler can block forever if a GPU submission never completes.
    // Allow opting into a finite fence wait timeout via `GGML_VK_FENCE_WAIT_TIMEOUT_MS`.
    const vk_env = env.load();
    const cfg = vk_env.config;
    const md_trace_perf = cfg.trace_graph_perf;
    var md_perf_summary: MultiDevicePerfSummary = .{};
    var md_total_timer = startPerfTimer(md_trace_perf);
    var md_prefetch_ns: [instance.GGML_VK_MAX_DEVICES]u64 = @splat(0);
    var md_prep_ns: [instance.GGML_VK_MAX_DEVICES]u64 = @splat(0);
    var md_build_ns: [instance.GGML_VK_MAX_DEVICES]u64 = @splat(0);
    var md_nodes: [instance.GGML_VK_MAX_DEVICES]u32 = @splat(0);
    const fence_wait_timeout_ns: u64 = if (cfg.fence_wait_timeout_ms) |ms|
        ms * 1_000_000
    else
        std.math.maxInt(u64);

    const sched_alloc: std.mem.Allocator = blk: {
        const compute_ctx = root_ctx.compute_ctx orelse break :blk std.heap.page_allocator;
        break :blk compute_ctx.allocator;
    };

    // Reuse a persistent arena for per-call scheduling containers (per_device, exec_state, owned).
    // Reset defer is declared before owned/exec_state defers so LIFO resets it last.
    if (root_ctx.multi_device_sched_arena == null) {
        root_ctx.multi_device_sched_arena = std.heap.ArenaAllocator.init(sched_alloc);
    }
    const sched_arena = &root_ctx.multi_device_sched_arena.?;
    defer _ = sched_arena.reset(.retain_capacity);
    const arena_alloc = sched_arena.allocator();

    // Map device_idx -> backend context. Reuse root_ctx and cached secondary contexts
    // across graph calls so decode tokens do not re-create contexts/fences every step.
    var per_device = std.AutoHashMap(usize, *VkBackendContext).init(arena_alloc);
    var runtime_uploaded = buffer_context.RuntimeInputSet.init(arena_alloc);

    var keep_backend_alive: [instance.GGML_VK_MAX_DEVICES]bool = @splat(false);
    defer {
        for (0..instance.GGML_VK_MAX_DEVICES) |dev_idx| {
            if (!keep_backend_alive[dev_idx]) continue;
            const bctx = root_ctx.multi_device_backends[dev_idx] orelse continue;
            const bctx_alloc = root_ctx.multi_device_backend_allocs[dev_idx] orelse sched_alloc;
            root_ctx.multi_device_backends[dev_idx] = null;
            root_ctx.multi_device_backend_allocs[dev_idx] = null;
            // A failed fence drain means this context may still own in-flight
            // command buffers. backendVkFree retries a device-wide drain and
            // preserves the context if the device remains unresolved.
            std.log.err(
                "vk multi-device: retaining device {} backend context because its queue is still pending",
                .{dev_idx},
            );
            backendVkFree(bctx_alloc, bctx);
        }
    }

    per_device.put(root_ctx.device_idx, root_ctx) catch return BackendError.OutOfMemory;

    const getBackend = struct {
        fn call(
            map: *std.AutoHashMap(usize, *VkBackendContext),
            device_idx: usize,
            root: *VkBackendContext,
            allocator: std.mem.Allocator,
        ) BackendError!*VkBackendContext {
            if (map.get(device_idx)) |existing| return existing;
            if (device_idx == root.device_idx) return root;
            if (device_idx < root.multi_device_backends.len) {
                if (root.multi_device_backends[device_idx]) |cached| {
                    map.put(device_idx, cached) catch return BackendError.OutOfMemory;
                    return cached;
                }
            }
            const bctx = try backendVkInit(allocator, device_idx);
            if (device_idx < root.multi_device_backends.len) {
                root.multi_device_backends[device_idx] = bctx;
                root.multi_device_backend_allocs[device_idx] = allocator;
            }
            map.put(device_idx, bctx) catch {
                if (device_idx < root.multi_device_backends.len) {
                    root.multi_device_backends[device_idx] = null;
                    root.multi_device_backend_allocs[device_idx] = null;
                }
                backendVkFree(allocator, bctx);
                return BackendError.OutOfMemory;
            };
            return bctx;
        }
    }.call;

    const Tensor = @import("../../ggml.zig").ggml_tensor_struct;
    const SubmittedNodeRange = struct {
        first: usize,
        last: usize,
    };

    const DeviceExecState = struct {
        fence: vk.Fence,
        fence_pending: bool = false,
        unfenced_pending: bool = false,
        pending_node_range: ?SubmittedNodeRange = null,
        pending_last_tensor: ?*Tensor = null,
        track_wait_ns: bool = false,
        wait_ns: u64 = 0,
    };

    var exec_state = std.AutoHashMap(usize, DeviceExecState).init(arena_alloc);
    defer {
        var it = exec_state.iterator();
        while (it.next()) |entry| {
            const dev_idx = entry.key_ptr.*;
            const state = entry.value_ptr;
            if (state.fence_pending or state.unfenced_pending) {
                // Keep pending fences alive and drop them from the reusable slot.
                if (dev_idx < root_ctx.multi_device_fences.len and root_ctx.multi_device_fences[dev_idx] == state.fence) {
                    root_ctx.multi_device_fences[dev_idx] = .null_handle;
                }
                std.log.err("vk multi-device: retaining pending device {} work during teardown", .{dev_idx});
            } else if (state.fence != .null_handle) {
                const is_cached = dev_idx < root_ctx.multi_device_fences.len and
                    root_ctx.multi_device_fences[dev_idx] == state.fence;
                if (!is_cached) {
                    if (per_device.get(dev_idx)) |dev_ctx| {
                        if (dev_ctx.device) |dev| {
                            if (dev.vkd) |vkd| {
                                if (dev.device != .null_handle) {
                                    vkd.destroyFence(dev.device, state.fence, null);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    const ensureDeviceFence = struct {
        fn call(
            states: *std.AutoHashMap(usize, DeviceExecState),
            root: *VkBackendContext,
            backend_ctx: *VkBackendContext,
        ) BackendError!*DeviceExecState {
            const dev = backend_ctx.device orelse return BackendError.NotInitialized;
            const vkd = dev.vkd orelse return BackendError.NotInitialized;

            const gop = states.getOrPut(backend_ctx.device_idx) catch return BackendError.OutOfMemory;
            if (!gop.found_existing) {
                const dev_idx = backend_ctx.device_idx;
                const fence = if (dev_idx < root.multi_device_fences.len and root.multi_device_fences[dev_idx] != .null_handle)
                    root.multi_device_fences[dev_idx]
                else blk: {
                    const created = vkd.createFence(dev.device, &vk.FenceCreateInfo{ .flags = .{} }, null) catch |err| return logAndMapVulkanError("multi_device.createFence", dev_idx, err);
                    if (dev_idx < root.multi_device_fences.len) {
                        root.multi_device_fences[dev_idx] = created;
                    }
                    break :blk created;
                };
                gop.value_ptr.* = .{
                    .fence = fence,
                    .fence_pending = false,
                    .track_wait_ns = root.trace_graph_perf,
                };
            }
            return gop.value_ptr;
        }
    }.call;

    const waitFenceIfPending = struct {
        fn logFailure(
            state: *const DeviceExecState,
            backend_ctx: *VkBackendContext,
            timeout_ns: u64,
            err: anyerror,
        ) void {
            if (state.pending_node_range) |node_range| {
                std.log.err(
                    "vk multi-device: fence wait failed (device_idx={} nodes=[{}..{}] timeout_ns={}): {}",
                    .{ backend_ctx.device_idx, node_range.first, node_range.last, timeout_ns, err },
                );
                if (state.pending_last_tensor) |last| {
                    const name_len = std.mem.indexOfScalar(u8, last.name[0..], 0) orelse last.name.len;
                    std.log.err(
                        "vk multi-device: failed submission ended at node={} op={s} tensor='{s}' type={s} dims={any}",
                        .{ node_range.last, @tagName(last.op), last.name[0..name_len], @tagName(last.type_), last.dims },
                    );
                    for (last.src, 0..) |src_opt, src_idx| {
                        const src = src_opt orelse continue;
                        const src_name_len = std.mem.indexOfScalar(u8, src.name[0..], 0) orelse src.name.len;
                        std.log.err(
                            "vk multi-device: failed submission source={} tensor='{s}' type={s} dims={any} strides={any} view_offs={}",
                            .{ src_idx, src.name[0..src_name_len], @tagName(src.type_), src.dims, src.strides, src.view_offs },
                        );
                    }
                }
            } else {
                std.log.err(
                    "vk multi-device: fence wait failed (device_idx={} nodes=unknown timeout_ns={}): {}",
                    .{ backend_ctx.device_idx, timeout_ns, err },
                );
            }
        }

        fn call(state: *DeviceExecState, backend_ctx: *VkBackendContext, timeout_ns: u64) BackendError!void {
            if (!state.fence_pending) return;
            const dev = backend_ctx.device orelse return BackendError.NotInitialized;
            const vkd = dev.vkd orelse return BackendError.NotInitialized;
            const wait_timer = startPerfTimer(state.track_wait_ns);
            const result = vkd.waitForFences(dev.device, &.{state.fence}, vk.Bool32.true, timeout_ns) catch |err| {
                if (err == error.Timeout) {
                    logFailure(state, backend_ctx, timeout_ns, err);
                    return BackendError.SyncFailed;
                }
                logFailure(state, backend_ctx, timeout_ns, err);
                if (err == error.DeviceLost) {
                    // Vulkan treats VK_ERROR_DEVICE_LOST as successful for the
                    // purpose of deciding whether submitted work still uses its
                    // command buffers and resources. Keep the graph failure fatal,
                    // but allow normal teardown instead of retaining dead handles.
                    state.fence_pending = false;
                    state.unfenced_pending = false;
                    state.pending_node_range = null;
                    state.pending_last_tensor = null;
                }
                return BackendError.VulkanError;
            };
            if (result == .timeout) {
                logFailure(state, backend_ctx, timeout_ns, error.Timeout);
                return BackendError.SyncFailed;
            }
            state.fence_pending = false;
            state.unfenced_pending = false;
            state.pending_node_range = null;
            state.pending_last_tensor = null;
            if (wait_timer) |*wt| state.wait_ns +|= wt.read();
            buffer_context.flushDeferredDestroys(dev.idx);
        }
    }.call;

    const submitUnfenced = struct {
        fn call(
            state: *DeviceExecState,
            backend_ctx: *VkBackendContext,
            node_range: SubmittedNodeRange,
            last_tensor: *Tensor,
        ) BackendError!void {
            const dev = backend_ctx.device orelse return BackendError.NotInitialized;
            const vkd = dev.vkd orelse return BackendError.NotInitialized;
            const compute_ctx = backend_ctx.compute_ctx orelse return BackendError.NotInitialized;
            const vkctx = compute_ctx.compute_ctx orelse return BackendError.NotInitialized;

            context_mod.execute_staging_inputs(vkctx);
            state.pending_node_range = node_range;
            state.pending_last_tensor = last_tensor;
            context_mod.submit(vkctx, .null_handle, vkd, dev.compute_queue.queue) catch |err| {
                if (err == error.DeviceLost) state.unfenced_pending = true;
                return logAndMapVulkanError("multi_device.submit_unfenced", backend_ctx.device_idx, err);
            };
            state.unfenced_pending = true;

            buffer_context.recordComputeSubmit(backend_ctx.device_idx);
        }
    }.call;

    const submitWithFence = struct {
        fn call(
            state: *DeviceExecState,
            backend_ctx: *VkBackendContext,
            timeout_ns: u64,
            node_range: SubmittedNodeRange,
            last_tensor: *Tensor,
        ) BackendError!void {
            const dev = backend_ctx.device orelse return BackendError.NotInitialized;
            const vkd = dev.vkd orelse return BackendError.NotInitialized;
            const compute_ctx = backend_ctx.compute_ctx orelse return BackendError.NotInitialized;
            const vkctx = compute_ctx.compute_ctx orelse return BackendError.NotInitialized;

            // Reuse the fence only after prior submission completes.
            try waitFenceIfPending(state, backend_ctx, timeout_ns);
            vkd.resetFences(dev.device, &.{state.fence}) catch |err| return logAndMapVulkanError("multi_device.resetFences", backend_ctx.device_idx, err);

            context_mod.execute_staging_inputs(vkctx);
            state.pending_node_range = node_range;
            state.pending_last_tensor = last_tensor;
            context_mod.submit(vkctx, state.fence, vkd, dev.compute_queue.queue) catch |err| {
                if (err == error.DeviceLost) {
                    state.fence_pending = true;
                    state.unfenced_pending = false;
                }
                return logAndMapVulkanError("multi_device.submit", backend_ctx.device_idx, err);
            };
            state.fence_pending = true;
            state.unfenced_pending = false;

            // Best-effort stats for multi-device scheduling.
            buffer_context.recordComputeSubmit(backend_ctx.device_idx);
        }
    }.call;

    var current_device: ?usize = null;
    var current_backend: ?*VkBackendContext = null;
    var submitted_nodes: usize = 0;
    var pending_node_first: ?usize = null;
    var pending_node_last: ?usize = null;
    var has_work: bool = false;
    var graph_completed = false;
    defer {
        if (!graph_completed) {
            // The active segment may contain commands recorded after its last
            // submission. End and discard those commands before the caller retries
            // the graph with a smaller prefill batch.
            if (current_backend) |active_backend| {
                if (active_backend.device) |active_dev| {
                    if (active_dev.vkd) |active_vkd| {
                        if (active_backend.compute_ctx) |active_compute| {
                            if (active_compute.compute_ctx) |active_vkctx| {
                                context_mod.ctx_end(active_vkctx, active_vkd) catch |err| {
                                    std.log.err("vk multi-device: failed to end command buffer after graph error: {}", .{err});
                                };
                                context_mod.discardPending(active_vkctx);
                            }
                            active_compute.num_additional_fused_ops = 0;
                            active_compute.fused_ops_write_mask = 0;
                        }
                    }
                }
            }

            var state_it = exec_state.iterator();
            while (state_it.next()) |entry| {
                const dev_idx = entry.key_ptr.*;
                if (!entry.value_ptr.fence_pending and entry.value_ptr.unfenced_pending) {
                    const dev_backend = per_device.get(dev_idx) orelse {
                        buffer_context.markDeviceWorkPending(dev_idx);
                        if (dev_idx < keep_backend_alive.len) keep_backend_alive[dev_idx] = true;
                        std.log.err(
                            "vk multi-device: cannot drain unfenced device {} after graph error; retaining pending resources",
                            .{dev_idx},
                        );
                        continue;
                    };
                    const dev = dev_backend.device orelse {
                        buffer_context.markDeviceWorkPending(dev_idx);
                        if (dev_idx < keep_backend_alive.len) keep_backend_alive[dev_idx] = true;
                        continue;
                    };
                    const vkd = dev.vkd orelse {
                        buffer_context.markDeviceWorkPending(dev_idx);
                        if (dev_idx < keep_backend_alive.len) keep_backend_alive[dev_idx] = true;
                        continue;
                    };
                    if (dev.compute_queue.queue == .null_handle) {
                        buffer_context.markDeviceWorkPending(dev_idx);
                        if (dev_idx < keep_backend_alive.len) keep_backend_alive[dev_idx] = true;
                        continue;
                    }
                    const pending_gen = buffer_context.pendingDeviceWorkGen(dev_idx);
                    queue_mod.waitIdleSerializedWithMutex(&dev.queue_api_mutex, vkd, dev.compute_queue.queue) catch |idle_err| {
                        if (idle_err == error.DeviceLost) {
                            entry.value_ptr.unfenced_pending = false;
                            entry.value_ptr.pending_node_range = null;
                            entry.value_ptr.pending_last_tensor = null;
                            _ = buffer_context.clearDeviceWorkPendingIfUnchanged(dev_idx, pending_gen);
                            continue;
                        }
                        buffer_context.markDeviceWorkPending(dev_idx);
                        if (dev_idx < keep_backend_alive.len) keep_backend_alive[dev_idx] = true;
                        std.log.err(
                            "vk multi-device: failed to drain unfenced device {} after graph error={}; retaining pending resources",
                            .{ dev_idx, idle_err },
                        );
                        continue;
                    };
                    entry.value_ptr.unfenced_pending = false;
                    entry.value_ptr.pending_node_range = null;
                    entry.value_ptr.pending_last_tensor = null;
                    if (buffer_context.clearDeviceWorkPendingIfUnchanged(dev_idx, pending_gen)) {
                        buffer_context.flushDeferredDestroys(dev_idx);
                    }
                    continue;
                }
                if (!entry.value_ptr.fence_pending) continue;
                const dev_backend = per_device.get(dev_idx) orelse {
                    buffer_context.markDeviceWorkPending(dev_idx);
                    if (dev_idx < keep_backend_alive.len) keep_backend_alive[dev_idx] = true;
                    std.log.err(
                        "vk multi-device: cannot drain device {} after graph error; retaining pending resources",
                        .{dev_idx},
                    );
                    continue;
                };
                // A user-configured finite execution timeout is useful for surfacing
                // slow graphs, but it cannot justify freeing resources still in use.
                // Drain without a timeout before returning; a lost Vulkan device is
                // required to make this wait return in finite time as well.
                waitFenceIfPending(entry.value_ptr, dev_backend, std.math.maxInt(u64)) catch |err| {
                    // DeviceLost clears fence_pending in waitFenceIfPending because
                    // Vulkan permits destruction of resources after the device is
                    // lost. For other wait errors, try a device-wide drain before
                    // retaining the backend context and its in-flight resources.
                    if (!entry.value_ptr.fence_pending) continue;

                    const dev = dev_backend.device orelse {
                        buffer_context.markDeviceWorkPending(dev_idx);
                        if (dev_idx < keep_backend_alive.len) keep_backend_alive[dev_idx] = true;
                        std.log.err(
                            "vk multi-device: cannot drain device {} after fence wait error={}; retaining pending resources",
                            .{ dev_idx, err },
                        );
                        continue;
                    };
                    const vkd = dev.vkd orelse {
                        buffer_context.markDeviceWorkPending(dev_idx);
                        if (dev_idx < keep_backend_alive.len) keep_backend_alive[dev_idx] = true;
                        std.log.err(
                            "vk multi-device: cannot drain device {} after fence wait error={}; retaining pending resources",
                            .{ dev_idx, err },
                        );
                        continue;
                    };

                    const pending_gen = buffer_context.pendingDeviceWorkGen(dev_idx);
                    queue_mod.deviceWaitIdleSerializedWithMutex(&dev.queue_api_mutex, vkd, dev.device) catch |idle_err| {
                        if (idle_err == error.DeviceLost) {
                            // A lost device makes pending resources safe to release.
                            entry.value_ptr.fence_pending = false;
                            entry.value_ptr.pending_node_range = null;
                            entry.value_ptr.pending_last_tensor = null;
                            _ = buffer_context.clearDeviceWorkPendingIfUnchanged(dev_idx, pending_gen);
                            continue;
                        }
                        buffer_context.markDeviceWorkPending(dev_idx);
                        if (dev_idx < keep_backend_alive.len) keep_backend_alive[dev_idx] = true;
                        std.log.err(
                            "vk multi-device: failed to drain device {} after fence wait error={} and device-idle error={}; retaining pending resources",
                            .{ dev_idx, err, idle_err },
                        );
                        continue;
                    };

                    entry.value_ptr.fence_pending = false;
                    entry.value_ptr.pending_node_range = null;
                    entry.value_ptr.pending_last_tensor = null;
                    if (buffer_context.clearDeviceWorkPendingIfUnchanged(dev_idx, pending_gen)) {
                        buffer_context.flushDeferredDestroys(dev_idx);
                    }
                    std.log.warn(
                        "vk multi-device: drained device {} after fence wait error={}",
                        .{ dev_idx, err },
                    );
                };
            }

            // A fence left pending after both the fence wait and device-wide
            // drain failed must outlive this graph's temporary exec_state map.
            // Transfer it to the retained backend context so its eventual
            // backend free can destroy it after a successful shutdown drain.
            var pending_it = exec_state.iterator();
            while (pending_it.next()) |entry| {
                const state = entry.value_ptr;
                if (!state.fence_pending) continue;
                const dev_backend = per_device.get(entry.key_ptr.*) orelse continue;
                const dev_idx = entry.key_ptr.*;
                if (dev_idx < root_ctx.multi_device_fences.len and root_ctx.multi_device_fences[dev_idx] == state.fence) {
                    root_ctx.multi_device_fences[dev_idx] = .null_handle;
                }
                if (dev_backend.pending_exec_fence != .null_handle) {
                    std.log.err(
                        "vk multi-device: device {} already retains a pending graph fence; keeping the additional fence alive",
                        .{entry.key_ptr.*},
                    );
                    continue;
                }
                dev_backend.pending_exec_fence = state.fence;
                state.fence = .null_handle;
                state.fence_pending = false;
            }

            _ = buffer_context.setActiveDevice(root_ctx.device_idx);
        }
    }

    // Node batching for submission. Smaller batches keep large MoE prefill command
    // buffers bounded; callers can still override the threshold for profiling.
    //
    // In multi-device mode, mid-segment chunks stay unfenced (FIFO on the same
    // VkQueue) while segment switches and graph end submit a fence so CPU build
    // overlaps with GPU execution without per-chunk waitForFences stalls.
    //
    // Default behavior:
    // - If `GGML_VK_NODES_PER_SUBMIT` is set: honor it.
    // - Otherwise: use 1024 for very large graphs, 4096 for smaller graphs.
    const configured_nodes_per_submit: ?usize = cfg.nodes_per_submit;
    const nodes_per_submit = multiDeviceNodesPerSubmit(n_nodes, configured_nodes_per_submit);
    const log_device_switch = cfg.log_device_switch;
    var segment_count: u64 = 0;
    var switch_count: u64 = 0;

    // We have fused multi-add variants for 2..8 chained ADD nodes.
    // `ctx.num_additional_fused_ops` stores the number of extra ADD nodes after the first,
    // so the maximum supported value here is 7 (8 ADD nodes total).
    const max_additional_fused_ops: i32 = 7;

    // Precompute how many times each tensor is referenced as a source.
    // This avoids O(n^2) scans when checking whether an intermediate is used elsewhere.
    const graph_scratch = root_ctx.graph_scratch orelse return BackendError.NotInitialized;
    const src_use_count = graph_scratch.prepareUseCounts();
    const root_device = root_ctx.device orelse return BackendError.NotInitialized;
    const enable_additional_fusion = cfg.enable_fusion and !root_device.disable_fusion;
    if (enable_additional_fusion) {
        buildTensorUseCountMap(src_use_count, cgraph, n_nodes) catch return BackendError.OutOfMemory;
    }

    const sameTensorLayout = struct {
        fn call(a: *const Tensor, b: *const Tensor) bool {
            if (a.type_ != b.type_) return false;
            if (!std.mem.eql(i64, a.dims[0..], b.dims[0..])) return false;
            if (!std.mem.eql(usize, a.strides[0..], b.strides[0..])) return false;
            return true;
        }
    }.call;

    const tensorHasOtherUsers = struct {
        fn call(counts: *const TensorUseCountMap, needle: *const Tensor) bool {
            return tensorUserCount(counts, needle) > 1;
        }
    }.call;

    const detectMultiAdd = struct {
        fn call(
            cgraph_: *const @import("../../ggml.zig").ggml_cgraph,
            start_idx: usize,
            n_nodes_: usize,
            counts: *const TensorUseCountMap,
        ) i32 {
            const first = cgraph_.graph.nodes[start_idx];
            if (first.op != .ADD) return 0;
            if (first.buffer == null) return 0;

            var prev: *const Tensor = first;
            var extra: i32 = 0;

            while (extra < max_additional_fused_ops) {
                const next_idx: usize = start_idx + @as(usize, @intCast(extra)) + 1;
                if (next_idx >= n_nodes_) break;

                const next = cgraph_.graph.nodes[next_idx];
                if (next.op != .ADD) break;
                if (next.buffer == null) break;

                const next_src0 = next.src[0] orelse break;
                _ = next.src[1] orelse break;
                if (next_src0 != prev) break;
                if (tensorHasOtherUsers(counts, prev)) break;
                if (!sameTensorLayout(prev, next)) break;

                extra += 1;
                prev = next;
            }

            return extra;
        }
    }.call;

    const nodeRunsOnDevice = struct {
        fn call(
            cgraph_: *const @import("../../ggml.zig").ggml_cgraph,
            node_idx: usize,
            device_idx: usize,
            allocator: std.mem.Allocator,
        ) bool {
            const t = cgraph_.graph.nodes[node_idx];
            const t_dev = buffer_context.getTensorDeviceIdx(t) orelse
                buffer_context.predictDeviceForTensor(allocator, t) orelse
                device_idx;
            return t_dev == device_idx;
        }
    }.call;

    const detectRmsNormMul = struct {
        fn call(
            dev_: *const device_mod.VkDevice,
            cgraph_: *const @import("../../ggml.zig").ggml_cgraph,
            start_idx: usize,
            n_nodes_: usize,
            counts: *const TensorUseCountMap,
        ) i32 {
            if (!canFuseRmsNormMulBase(cgraph_, start_idx, n_nodes_)) return 0;

            const rms = cgraph_.graph.nodes[start_idx];
            if (tensorHasOtherUsers(counts, rms)) return 0;

            const mul = cgraph_.graph.nodes[start_idx + 1];
            if (!tensorHasOtherUsers(counts, mul) and canFuseRmsNormMulRopeBase(dev_, cgraph_, start_idx, n_nodes_)) {
                return 2;
            }

            return 1;
        }
    }.call;

    const detectRopeSetRowsSameDevice = struct {
        fn call(
            cgraph_: *const @import("../../ggml.zig").ggml_cgraph,
            start_idx: usize,
            n_nodes_: usize,
            device_idx: usize,
            allocator: std.mem.Allocator,
            counts: *const TensorUseCountMap,
        ) i32 {
            if (start_idx + 2 >= n_nodes_) return 0;
            if (!nodeRunsOnDevice(cgraph_, start_idx + 1, device_idx, allocator)) return 0;
            if (!nodeRunsOnDevice(cgraph_, start_idx + 2, device_idx, allocator)) return 0;
            if (!canFuseRopeSetRowsBase(cgraph_, start_idx, n_nodes_)) return 0;

            const rope = cgraph_.graph.nodes[start_idx + 0];
            const view = cgraph_.graph.nodes[start_idx + 1];
            if (tensorUserCount(counts, rope) != 1) return 0;
            if (tensorUserCount(counts, view) != 1) return 0;

            return 2;
        }
    }.call;

    const detectAdditionalFusedOpsSameDevice = struct {
        fn call(
            cgraph_: *const @import("../../ggml.zig").ggml_cgraph,
            start_idx: usize,
            n_nodes_: usize,
            device: *const device_mod.VkDevice,
            device_idx: usize,
            allocator: std.mem.Allocator,
            counts: *const TensorUseCountMap,
        ) i32 {
            const node = cgraph_.graph.nodes[start_idx];
            switch (node.op) {
                .ROPE => return detectRopeSetRowsSameDevice(cgraph_, start_idx, n_nodes_, device_idx, allocator, counts),
                else => {},
            }

            const base_extra: i32 = switch (node.op) {
                .ADD => detectMultiAdd(cgraph_, start_idx, n_nodes_, counts),
                .MUL_MAT_ID => detectMulMatIdAdditionalFusedOps(cgraph_, start_idx, n_nodes_, counts),
                .RMS_NORM => detectRmsNormMul(device, cgraph_, start_idx, n_nodes_, counts),
                .SOFT_MAX, .ARGSORT => detectTopkMoeAdditionalFusedOps(device, cgraph_, start_idx, n_nodes_, counts),
                else => 0,
            };

            if (base_extra <= 0) return 0;

            // Do not fuse across device boundaries.
            var allowed: i32 = 0;
            while (allowed < base_extra) : (allowed += 1) {
                const idx: usize = start_idx + 1 + @as(usize, @intCast(allowed));
                if (idx >= n_nodes_) break;
                if (!nodeRunsOnDevice(cgraph_, idx, device_idx, allocator)) break;
            }

            if (compute_ops.numAdditionalOpsToTopkMoeMode(@intCast(base_extra)) != null and allowed != base_extra) {
                return 0;
            }

            return allowed;
        }
    }.call;

    const pickLargestSourceDevice = struct {
        fn call(node: *const ggml_mod.ggml_tensor_struct, reader_slot: ?*?buffer_context.OwnerReader) ?usize {
            var best_idx: ?usize = null;
            var best_bytes: u64 = 0;

            for (node.src) |src_opt| {
                const src_t = src_opt orelse continue;
                const src_dev_idx = if (reader_slot) |slot| blk: {
                    if (slot.*) |*r| {
                        const base = if (src_t.view_src == null) src_t else buffer_context.tensorBaseGlobal(src_t);
                        break :blk r.getDeviceIdxBase(base);
                    }
                    break :blk buffer_context.getTensorDeviceIdx(src_t);
                } else buffer_context.getTensorDeviceIdx(src_t);
                const resolved_dev_idx = src_dev_idx orelse continue;

                const bytes: u64 = @as(u64, @intCast(src_t.nbytes()));
                if (bytes > best_bytes) {
                    best_bytes = bytes;
                    best_idx = resolved_dev_idx;
                }
            }
            return best_idx;
        }
    }.call;

    const guessDeviceForNode = struct {
        fn call(
            allocator: std.mem.Allocator,
            layer_cache: *std.AutoHashMap(u32, ?usize),
            node: *const ggml_mod.ggml_tensor_struct,
            current_dev: ?usize,
            root_dev: usize,
            reader_slot: ?*?buffer_context.OwnerReader,
        ) usize {
            const tensorNameSlice = struct {
                fn call(tensor: *const ggml_mod.ggml_tensor_struct) []const u8 {
                    const n = std.mem.indexOfScalar(u8, tensor.name[0..], 0) orelse tensor.name.len;
                    return tensor.name[0..n];
                }
            }.call;

            const resolveLayerDevice = struct {
                fn call(
                    inner_alloc: std.mem.Allocator,
                    inner_cache: *std.AutoHashMap(u32, ?usize),
                    layer_idx: u32,
                    slot_opt: ?*?buffer_context.OwnerReader,
                ) ?usize {
                    if (inner_cache.get(layer_idx)) |cached| return cached;
                    if (slot_opt) |slot| {
                        if (slot.*) |*r| {
                            if (r.getAssignedLayerDevice(layer_idx)) |assigned| {
                                inner_cache.put(layer_idx, assigned) catch {};
                                return assigned;
                            }
                            // Cold miss on first graph: release lock around auto-split assignment, then re-acquire.
                            r.end();
                            slot.* = null;
                            const predicted = buffer_context.predictDeviceForLayer(inner_alloc, layer_idx);
                            inner_cache.put(layer_idx, predicted) catch {};
                            slot.* = buffer_context.beginOwnerRead();
                            return predicted;
                        }
                    }
                    const predicted = buffer_context.predictDeviceForLayer(inner_alloc, layer_idx);
                    inner_cache.put(layer_idx, predicted) catch {};
                    return predicted;
                }
            }.call;

            // Default to staying on the current device to reduce ping-pong.
            const chosen: usize = current_dev orelse root_dev;
            // Prefer explicit layer assignment (by name) for pipeline-aware scheduling.
            // Use weight names when present to avoid being misled by residual tensors that
            // are still owned by the previous device.
            const pickLayerDeviceFromNames = struct {
                fn call(
                    inner_alloc: std.mem.Allocator,
                    inner_cache: *std.AutoHashMap(u32, ?usize),
                    n: *const ggml_mod.ggml_tensor_struct,
                    slot_opt: ?*?buffer_context.OwnerReader,
                ) ?usize {
                    // Single pass over sources: return immediately for `.weight` layer hints,
                    // while remembering non-weight hints so we preserve priority order
                    // (weight sources -> destination -> non-weight sources) without re-slicing.
                    var non_weight_layers: [ggml_mod.GGML_MAX_SRC]u32 = undefined;
                    var non_weight_count: usize = 0;

                    for (n.src) |src_opt| {
                        const src_t = src_opt orelse continue;
                        if (src_t.name[0] == 0) continue;
                        const src_name = tensorNameSlice(src_t);
                        const layer_idx = layer_split.parseLayerIndexFromTensorName(src_name) orelse continue;
                        if (std.mem.endsWith(u8, src_name, ".weight")) {
                            if (resolveLayerDevice(inner_alloc, inner_cache, layer_idx, slot_opt)) |idx| return idx;
                        } else {
                            non_weight_layers[non_weight_count] = layer_idx;
                            non_weight_count += 1;
                        }
                    }

                    // Fall back to destination name.
                    if (n.name[0] != 0) {
                        if (layer_split.parseLayerIndexFromTensorName(tensorNameSlice(n))) |layer_idx| {
                            if (resolveLayerDevice(inner_alloc, inner_cache, layer_idx, slot_opt)) |idx| return idx;
                        }
                    }

                    // Finally, try any non-weight source hints collected above.
                    for (non_weight_layers[0..non_weight_count]) |layer_idx| {
                        if (resolveLayerDevice(inner_alloc, inner_cache, layer_idx, slot_opt)) |idx| return idx;
                    }

                    return null;
                }
            }.call;

            // Weight-dominated ops: prefer executing where the largest operand (usually the weight)
            // already lives, unless layer hints say otherwise.
            if (node.op == .MUL_MAT or node.op == .GET_ROWS) {
                if (pickLayerDeviceFromNames(allocator, layer_cache, node, reader_slot)) |idx| return idx;
                if (pickLargestSourceDevice(node, reader_slot)) |idx| return idx;
                return chosen;
            }

            if (pickLayerDeviceFromNames(allocator, layer_cache, node, reader_slot)) |idx| return idx;

            // Without a layer hint, avoid switching devices once we have started a segment.
            // This keeps whole compute "islands" together and relies on migration to bring
            // the needed sources to the active device.
            if (current_dev == null) {
                if (reader_slot) |slot| {
                    if (slot.*) |*r| {
                        const node_base = if (node.view_src == null) @constCast(node) else buffer_context.tensorBaseGlobal(@constCast(node));
                        if (r.getDeviceIdxBase(node_base)) |idx| return idx;
                        for (node.src) |src_opt| {
                            const src_t = src_opt orelse continue;
                            const src_base = if (src_t.view_src == null) src_t else buffer_context.tensorBaseGlobal(src_t);
                            if (r.getDeviceIdxBase(src_base)) |src_idx| return src_idx;
                        }
                        return chosen;
                    }
                }
                if (buffer_context.getTensorDeviceIdx(@constCast(node))) |idx| return idx;
                for (node.src) |src_opt| {
                    const src_t = src_opt orelse continue;
                    if (buffer_context.getTensorDeviceIdx(src_t)) |src_idx| return src_idx;
                }
            }

            return chosen;
        }
    }.call;

    var to_ensure = std.ArrayList(*Tensor).empty;
    var seg_prefetch = std.ArrayList(*Tensor).empty;
    var deferred_migrations: buffer_context.DeferredMigrationBatch = .{};
    defer deferred_migrations.deinit(arena_alloc);
    var deferred_producer_wait_mask: u16 = 0;
    var seg_seen = std.AutoHashMap(*Tensor, void).init(arena_alloc);
    var seg_produced = std.AutoHashMap(*Tensor, void).init(arena_alloc);
    var layer_dev_cache = std.AutoHashMap(u32, ?usize).init(arena_alloc);
    var current_buf_ctx: ?*buffer_context.BufferContext = null;
    defer if (current_backend) |last_b| {
        if (last_b.compute_ctx) |last_c| last_c.active_buf_ctx = null;
    };
    var seg_end: usize = 0;
    var pending_transfer_barrier = false;

    const pollProducerMaskReady = struct {
        fn call(
            states: *std.AutoHashMap(usize, DeviceExecState),
            devs: *const std.AutoHashMap(usize, *VkBackendContext),
            mask: *u16,
        ) bool {
            var remaining = mask.*;
            while (remaining != 0) {
                const src_dev: usize = @ctz(remaining);
                const bit = @as(u16, 1) << @intCast(src_dev);
                remaining &= remaining - 1;
                const st = states.getPtr(src_dev) orelse {
                    mask.* &= ~bit;
                    continue;
                };
                if (!st.fence_pending) {
                    mask.* &= ~bit;
                    continue;
                }
                const producer_backend = devs.get(src_dev) orelse continue;
                const producer_dev = producer_backend.device orelse continue;
                const producer_vkd = producer_dev.vkd orelse continue;
                const status = producer_vkd.getFenceStatus(producer_dev.device, st.fence) catch return true;
                if (status == .success) {
                    st.fence_pending = false;
                    st.unfenced_pending = false;
                    st.pending_node_range = null;
                    st.pending_last_tensor = null;
                    buffer_context.flushDeferredDestroys(producer_dev.idx);
                    mask.* &= ~bit;
                } else if (status == .not_ready) {
                    return false;
                } else {
                    return true;
                }
            }
            return mask.* == 0;
        }
    }.call;

    const flushDeferredProducers = struct {
        fn call(
            alloc: std.mem.Allocator,
            states: *std.AutoHashMap(usize, DeviceExecState),
            devs: *const std.AutoHashMap(usize, *VkBackendContext),
            root: *VkBackendContext,
            timeout_ns: u64,
            mask: *u16,
            batch: *buffer_context.DeferredMigrationBatch,
        ) BackendError!void {
            var m = mask.*;
            while (m != 0) {
                const src_dev: usize = @ctz(m);
                m &= m - 1;
                if (devs.get(src_dev)) |producer_backend| {
                    const producer_state = try ensureDeviceFence(states, root, producer_backend);
                    try waitFenceIfPending(producer_state, producer_backend, timeout_ns);
                }
            }
            mask.* = 0;
            if (!batch.isEmpty()) {
                _ = buffer_context.executeDeferredMigrations(alloc, batch) catch |err| {
                    std.log.err("vk multi-device: deferred migration failed error={s}", .{@errorName(err)});
                    return mapMultiDeviceFailure(err);
                };
            }
        }
    }.call;

    var i: usize = 0;
    while (i < n_nodes) : (i += 1) {
        const t = cgraph.graph.nodes[i];
        if (!isSchedulableGraphNode(t)) continue;

        const node_device_idx: usize = if (current_device != null and i < seg_end)
            current_device.?
        else
            guessDeviceForNode(sched_alloc, &layer_dev_cache, t, current_device, root_ctx.device_idx, null);
        const backend_ctx = try getBackend(&per_device, node_device_idx, root_ctx, sched_alloc);

        var need_prefetch = false;
        // Switch device segment if needed.
        if (current_device == null or current_device.? != node_device_idx) {
            need_prefetch = true;
            seg_seen.clearRetainingCapacity();
            seg_produced.clearRetainingCapacity();
            if (current_device == null) {
                if (log_device_switch) {
                    std.log.info(
                        "vk multi-device: begin device {} at node_idx={} op={s}",
                        .{ node_device_idx, i, @tagName(t.op) },
                    );
                }
                segment_count +|= 1;
            } else {
                if (log_device_switch) {
                    std.log.info(
                        "vk multi-device: switch device {} -> {} at node_idx={} op={s}",
                        .{ current_device.?, node_device_idx, i, @tagName(t.op) },
                    );
                }
                segment_count +|= 1;
                switch_count +|= 1;
            }

            // Flush previous device submission (without queue idle).
            if (current_backend) |prev_backend| {
                if (deferred_producer_wait_mask != 0 or !deferred_migrations.isEmpty()) {
                    try flushDeferredProducers(arena_alloc, &exec_state, &per_device, root_ctx, fence_wait_timeout_ns, &deferred_producer_wait_mask, &deferred_migrations);
                }
                if (prev_backend.compute_ctx) |prev_compute| {
                    if (md_trace_perf) {
                        addBuildPhaseStats(&md_perf_summary.build_phases, prev_compute.build_phase_stats);
                        prev_compute.build_phase_stats = .{};
                    }
                }
                const prev_has_unfenced = if (exec_state.getPtr(prev_backend.device_idx)) |st| st.unfenced_pending else false;
                if (has_work or prev_has_unfenced) {
                    const prev_dev = prev_backend.device orelse return BackendError.NotInitialized;
                    const prev_vkd = prev_dev.vkd orelse return BackendError.NotInitialized;
                    const prev_compute = prev_backend.compute_ctx orelse return BackendError.NotInitialized;
                    const prev_vkctx = prev_compute.compute_ctx orelse return BackendError.NotInitialized;

                    context_mod.ctx_end(prev_vkctx, prev_vkd) catch |err| return logAndMapVulkanError("multi_device.switch.ctx_end", prev_backend.device_idx, err);
                    if (prev_vkctx.submission_count != 0 or prev_has_unfenced) {
                        const prev_state = try ensureDeviceFence(&exec_state, root_ctx, prev_backend);
                        const fallback_idx = if (i > 0) i - 1 else 0;
                        const node_range = SubmittedNodeRange{
                            .first = pending_node_first orelse fallback_idx,
                            .last = pending_node_last orelse fallback_idx,
                        };
                        try submitWithFence(prev_state, prev_backend, fence_wait_timeout_ns, node_range, cgraph.graph.nodes[node_range.last]);
                        if (md_trace_perf) {
                            md_perf_summary.submit_calls +|= 1;
                            md_perf_summary.fence_submit_calls +|= 1;
                        }
                    }
                }
            }

            current_device = node_device_idx;
            current_backend = backend_ctx;
            has_work = false;
            submitted_nodes = 0;
            pending_node_first = null;
            pending_node_last = null;

            // Ensure the global BufferContext exists for this device before selecting it
            // as active. Registry init seeds device 0; multi-device scheduling can
            // create additional device backends lazily.
            const init_dev = backend_ctx.device orelse return BackendError.NotInitialized;
            buffer_context.initGlobalContext(sched_alloc, init_dev) catch |err| return logAndMapVulkanError("multi_device.initGlobalContext", node_device_idx, err);

            if (!buffer_context.setActiveDevice(node_device_idx)) {
                return BackendError.DeviceNotFound;
            }

            // Flush any deferred zero fills queued on this device during model load.
            current_buf_ctx = buffer_context.getGlobalContext();
            if (current_buf_ctx) |buf_ctx| {
                buf_ctx.flushDeferredZeros() catch |err| return logAndMapSyncError("multi_device.flushDeferredZeros", node_device_idx, err);
            }

            const dev = backend_ctx.device orelse return BackendError.NotInitialized;
            const vkd = dev.vkd orelse return BackendError.NotInitialized;
            const compute_ctx = backend_ctx.compute_ctx orelse return BackendError.NotInitialized;
            const vkctx = compute_ctx.compute_ctx orelse return BackendError.NotInitialized;

            // A previous segment on this device may still be using descriptor sets
            // from this allocator. The allocator reset only rewinds its host-side
            // cursor, so updating those sets before the segment's fence signals
            // violates Vulkan's descriptor-set in-use rules.
            if (exec_state.getPtr(node_device_idx)) |state| {
                try waitFenceIfPending(state, backend_ctx, fence_wait_timeout_ns);
            }

            if (dev.descriptor_pool_initialized) {
                dev.descriptor_pool.reset();
            }

            context_mod.ctx_begin(vkctx, dev.device, vkd) catch |err| return logAndMapVulkanError("multi_device.switch.ctx_begin", node_device_idx, err);
            compute_ctx.reset(n_nodes) catch return BackendError.OutOfMemory;
            compute_ctx.vk_config = cfg;
            compute_ctx.trace = vk_env.trace;
            compute_ctx.trace_perf = md_trace_perf;
            compute_ctx.active_buf_ctx = current_buf_ctx;
            vkctx.trace_descriptor_updates = cfg.trace_descriptor_updates;
            vkctx.trace_dispatch = cfg.trace_dispatch;
            pending_transfer_barrier = false;
        }

        // Re-extend segment prefetch if an earlier lookahead broke early (e.g. before a
        // mid-segment migration/allocation changed a node's predicted owner) while execution
        // actually stayed on `node_device_idx`.
        if (!need_prefetch and i >= seg_end) {
            need_prefetch = true;
        }

        if (need_prefetch) {
            const active_for_prefetch = current_backend orelse return BackendError.NotInitialized;
            const prefetch_compute = active_for_prefetch.compute_ctx orelse return BackendError.NotInitialized;

            // Prefetch and batch all external inputs for this contiguous device segment
            // so cross-device migrations execute in one submit per source device instead of
            // one synchronous round-trip per node.
            const prefetch_timer = startPerfTimer(md_trace_perf);
            var seg_producer_wait_ns: u64 = 0;
            var seg_producer_wait_mask: u16 = 0;
            seg_prefetch.clearRetainingCapacity();
            var seg_j: usize = i;
            // Hold one owner-reader lock across the whole segment scan instead of
            // locking/unlocking global_mutex once per node.
            var seg_reader = buffer_context.beginOwnerRead();
            defer if (seg_reader) |*r| r.end();
            while (seg_j < n_nodes) : (seg_j += 1) {
                const seg_t = cgraph.graph.nodes[seg_j];
                if (seg_j != i) {
                    if (!isSchedulableGraphNode(seg_t)) continue;
                    const seg_dev_idx = guessDeviceForNode(sched_alloc, &layer_dev_cache, seg_t, node_device_idx, root_ctx.device_idx, &seg_reader);
                    if (seg_dev_idx != node_device_idx) break;
                }

                if (seg_reader) |*reader| {
                    for (seg_t.src) |src_opt| {
                        const src_t = src_opt orelse continue;
                        if (hasZeroExtent(src_t)) continue;
                        const src_base = if (src_t.view_src == null) src_t else buffer_context.tensorBaseGlobal(src_t);
                        if (seg_produced.contains(src_t) or (src_base != src_t and seg_produced.contains(src_base))) continue;
                        if (seg_seen.contains(src_base)) continue;
                        const src_dev_idx = reader.getDeviceIdxBase(src_base);
                        if (!shouldPrepareGraphInput(src_t, src_dev_idx != null)) continue;

                        if (src_dev_idx) |src_dev| {
                            if (src_dev == node_device_idx) {
                                // Already resident on this device; only runtime host inputs need re-check.
                                const is_runtime_host = src_base.data != null and
                                    (((src_base.flags & @backingInt(ggml_mod.ggml_tensor_flag.INPUT)) != 0) or src_base.type_ == .I32);
                                if (!is_runtime_host) {
                                    seg_seen.put(src_base, {}) catch return BackendError.OutOfMemory;
                                    continue;
                                }
                            } else if (src_base.data == null and src_dev < @bitSizeOf(u16)) {
                                seg_producer_wait_mask |= @as(u16, 1) << @intCast(src_dev);
                            }
                        }
                        seg_seen.put(src_base, {}) catch return BackendError.OutOfMemory;
                        seg_prefetch.append(arena_alloc, src_base) catch return BackendError.OutOfMemory;
                    }
                }
                seg_produced.put(seg_t, {}) catch return BackendError.OutOfMemory;
            }
            if (seg_reader) |*r| {
                r.end();
                seg_reader = null;
            }
            seg_end = seg_j;
            const active_for_policy = active_for_prefetch.device orelse return BackendError.NotInitialized;
            const allow_record_ahead = active_for_policy.support_async and !cfg.sync_per_submit and !cfg.submit_with_fence;
            if (seg_producer_wait_mask != 0) {
                if (allow_record_ahead) {
                    deferred_producer_wait_mask |= seg_producer_wait_mask;
                } else {
                    const producer_wait_timer = startPerfTimer(md_trace_perf);
                    while (seg_producer_wait_mask != 0) {
                        const src_dev: usize = @ctz(seg_producer_wait_mask);
                        seg_producer_wait_mask &= seg_producer_wait_mask - 1;
                        if (per_device.get(src_dev)) |producer_backend| {
                            const producer_state = try ensureDeviceFence(&exec_state, root_ctx, producer_backend);
                            try waitFenceIfPending(producer_state, producer_backend, fence_wait_timeout_ns);
                        }
                    }
                    if (producer_wait_timer) |*wt| seg_producer_wait_ns = wt.read();
                }
            }
            if (seg_prefetch.items.len != 0) {
                if (allow_record_ahead and deferred_producer_wait_mask != 0) {
                    const deferred_before = deferred_migrations.entries.items.len;
                    const seg_did_transfer = buffer_context.ensureTensorsOnDeviceBatchDeferred(prefetch_compute.allocator, arena_alloc, seg_prefetch.items, node_device_idx, &runtime_uploaded, &deferred_migrations) catch |err| {
                        std.log.err(
                            "vk multi-device: segment input prefetch failed at node={} device={} inputs={} error={s}",
                            .{ i, node_device_idx, seg_prefetch.items.len, @errorName(err) },
                        );
                        return mapMultiDeviceFailure(err);
                    };
                    if (seg_did_transfer or deferred_migrations.entries.items.len > deferred_before) {
                        pending_transfer_barrier = true;
                    }
                } else {
                    const seg_did_transfer = buffer_context.ensureTensorsOnDeviceBatch(prefetch_compute.allocator, seg_prefetch.items, node_device_idx, &runtime_uploaded) catch |err| {
                        std.log.err(
                            "vk multi-device: segment input prefetch failed at node={} device={} inputs={} error={s}",
                            .{ i, node_device_idx, seg_prefetch.items.len, @errorName(err) },
                        );
                        return mapMultiDeviceFailure(err);
                    };
                    if (seg_did_transfer) pending_transfer_barrier = true;
                }
            }
            if (prefetch_timer) |*pt| {
                // Fence waits are already accounted under `wait_ns` on each producer device.
                const prefetch_cpu_ns = pt.read() -| seg_producer_wait_ns;
                if (node_device_idx < md_prefetch_ns.len) md_prefetch_ns[node_device_idx] +|= prefetch_cpu_ns;
            }
        }

        const active_backend = current_backend orelse return BackendError.NotInitialized;
        const dev = active_backend.device orelse return BackendError.NotInitialized;
        const vkd = dev.vkd orelse return BackendError.NotInitialized;
        const compute_ctx = active_backend.compute_ctx orelse return BackendError.NotInitialized;
        const vkctx = compute_ctx.compute_ctx orelse return BackendError.NotInitialized;

        // Keep fused execution opt-in until the broader decode graph routes are
        // proven on real-model workloads.
        compute_ctx.num_additional_fused_ops = if (enable_additional_fusion)
            detectAdditionalFusedOpsSameDevice(cgraph, i, n_nodes, dev, current_device.?, sched_alloc, src_use_count)
        else
            0;
        compute_ctx.fused_ops_write_mask = fusedWriteMaskForAdditionalOps(compute_ctx.num_additional_fused_ops);

        const fused_extra: usize = if (compute_ctx.num_additional_fused_ops <= 0)
            0
        else
            @as(usize, @intCast(compute_ctx.num_additional_fused_ops));

        const prep_timer = startPerfTimer(md_trace_perf);
        // If a node writes in-place to a tensor whose cross-device migration is
        // still deferred, drain producers and copy first so owner tracking stays exact.
        if (!deferred_migrations.isEmpty()) {
            var needs_flush = deferred_migrations.containsBase(buffer_context.tensorBaseGlobal(t));
            if (!needs_flush and fused_extra > 0) {
                var extra_chk: usize = 0;
                while (extra_chk < fused_extra and (i + 1 + extra_chk) < n_nodes) : (extra_chk += 1) {
                    const extra_t = cgraph.graph.nodes[i + 1 + extra_chk];
                    if (hasZeroExtent(extra_t)) continue;
                    if (deferred_migrations.containsBase(buffer_context.tensorBaseGlobal(extra_t))) {
                        needs_flush = true;
                        break;
                    }
                }
            }
            if (needs_flush) {
                try flushDeferredProducers(arena_alloc, &exec_state, &per_device, root_ctx, fence_wait_timeout_ns, &deferred_producer_wait_mask, &deferred_migrations);
            }
        }
        // Ensure destination buffers exist on the active device for this fused group.
        // Without this, `getBufferInfo()` can return `.null_handle` and the graph
        // builder/dispatch path can fail with InvalidTensor.
        const dst_did_transfer = (if (current_buf_ctx) |bctx|
            buffer_context.ensureTensorAllocatedOnDeviceForWriteWithCtx(compute_ctx.allocator, bctx, t, current_device.?)
        else
            buffer_context.ensureTensorAllocatedOnDeviceForWrite(compute_ctx.allocator, t, current_device.?)) catch |err| {
            const name_len = std.mem.indexOfScalar(u8, t.name[0..], 0) orelse t.name.len;
            const src0 = t.src[0];
            const src0_type = if (src0) |src| @tagName(src.type_) else "none";
            const src0_dims = if (src0) |src| src.dims else .{ 0, 0, 0, 0 };
            std.log.err(
                "vk multi-device: output preparation failed node={} device={} op={s} tensor='{s}' type={s} dims={any} bytes={} src0_type={s} src0_dims={any} error={s}",
                .{ i, current_device.?, @tagName(t.op), t.name[0..name_len], @tagName(t.type_), t.dims, t.nbytes(), src0_type, src0_dims, @errorName(err) },
            );
            return mapMultiDeviceFailure(err);
        };
        if (dst_did_transfer) pending_transfer_barrier = true;
        if (fused_extra > 0) {
            var extra_idx: usize = 0;
            while (extra_idx < fused_extra and (i + 1 + extra_idx) < n_nodes) : (extra_idx += 1) {
                const extra_t = cgraph.graph.nodes[i + 1 + extra_idx];
                if (hasZeroExtent(extra_t)) continue;
                const extra_did_transfer = (if (current_buf_ctx) |bctx|
                    buffer_context.ensureTensorAllocatedOnDeviceForWriteWithCtx(compute_ctx.allocator, bctx, extra_t, current_device.?)
                else
                    buffer_context.ensureTensorAllocatedOnDeviceForWrite(compute_ctx.allocator, extra_t, current_device.?)) catch |err| {
                    const name_len = std.mem.indexOfScalar(u8, extra_t.name[0..], 0) orelse extra_t.name.len;
                    const src0 = extra_t.src[0];
                    const src0_type = if (src0) |src| @tagName(src.type_) else "none";
                    const src0_dims = if (src0) |src| src.dims else .{ 0, 0, 0, 0 };
                    std.log.err(
                        "vk multi-device: fused output preparation failed node={} device={} op={s} tensor='{s}' type={s} dims={any} bytes={} src0_type={s} src0_dims={any} error={s}",
                        .{ i + 1 + extra_idx, current_device.?, @tagName(extra_t.op), extra_t.name[0..name_len], @tagName(extra_t.type_), extra_t.dims, extra_t.nbytes(), src0_type, src0_dims, @errorName(err) },
                    );
                    return mapMultiDeviceFailure(err);
                };
                if (extra_did_transfer) pending_transfer_barrier = true;
            }
        }

        // Ensure *all* source tensors needed by this fused group exist on the active device.
        // Note: additional fused ops (e.g. multi-add chain, rms_norm+mul) can reference
        // extra sources not present in the base node's `t.src`.
        to_ensure.clearRetainingCapacity();
        if (fused_extra > 0 or i >= seg_end) {
            var fuse_node_idx: usize = 0;
            while (fuse_node_idx <= fused_extra and (i + fuse_node_idx) < n_nodes) : (fuse_node_idx += 1) {
                const node_t = cgraph.graph.nodes[i + fuse_node_idx];
                if (fuse_node_idx != 0 and !isSchedulableGraphNode(node_t)) continue;

                for (node_t.src) |src_opt| {
                    const src_t = src_opt orelse continue;
                    if (hasZeroExtent(src_t)) continue;
                    const src_base = buffer_context.tensorBaseGlobal(src_t);
                    // Already ensured at segment prefetch or produced earlier in this segment.
                    if (seg_seen.contains(src_base) or seg_produced.contains(src_t) or seg_produced.contains(src_base)) continue;
                    const src_dev_idx = buffer_context.getTensorDeviceIdx(src_t);
                    // Structural views are not dispatched as graph nodes, but their
                    // backing allocation still must be present on the active device.
                    // Also include device-only temporaries with no GGML buffer marker
                    // or host pointer when BufferContext already owns their allocation.
                    if (!shouldPrepareGraphInput(src_t, src_dev_idx != null)) continue;

                    if (src_dev_idx) |src_dev| {
                        if (src_dev != current_device.?) {
                            // If we're about to read data produced on another device, ensure its
                            // most recent submission has completed before host-staged migration.
                            if (per_device.get(src_dev)) |producer_backend| {
                                const producer_state = try ensureDeviceFence(&exec_state, root_ctx, producer_backend);
                                try waitFenceIfPending(producer_state, producer_backend, fence_wait_timeout_ns);
                            }
                        }
                    }
                    // De-dup within the fused group (small N, linear scan).
                    var seen: bool = false;
                    for (to_ensure.items) |existing| {
                        if (existing == src_t) {
                            seen = true;
                            break;
                        }
                    }
                    if (!seen) to_ensure.append(arena_alloc, src_t) catch return BackendError.OutOfMemory;
                }
            }
        }

        // Batch host->device uploads for this fused group (weights, small constants).
        // Tensors already prefetched at segment start or already uploaded as runtime inputs
        // during this graph return immediately with no GPU submit or barrier.
        const node_did_transfer = if (to_ensure.items.len == 0)
            false
        else
            buffer_context.ensureTensorsOnDeviceBatch(compute_ctx.allocator, to_ensure.items, current_device.?, &runtime_uploaded) catch |err| {
                if (exec_state.get(current_device.?)) |state| {
                    if (state.fence_pending) {
                        if (state.pending_node_range) |pending_range| {
                            std.log.err(
                                "vk multi-device: input transfer failed while prior submission is pending device={} nodes=[{}..{}]",
                                .{ current_device.?, pending_range.first, pending_range.last },
                            );
                        }
                    }
                }
                std.log.err(
                    "vk multi-device: input preparation failed at node={} device={} op={s} inputs={} error={s}",
                    .{ i, current_device.?, @tagName(t.op), to_ensure.items.len, @errorName(err) },
                );
                for (to_ensure.items, 0..) |input, input_idx| {
                    const input_name_len = std.mem.indexOfScalar(u8, input.name[0..], 0) orelse input.name.len;
                    std.log.err(
                        "vk multi-device: failed input {} tensor='{s}' type={s} dims={any} bytes={} owner={any} buffer_marker={} host_ptr={}",
                        .{ input_idx, input.name[0..input_name_len], @tagName(input.type_), input.dims, input.nbytes(), buffer_context.getTensorDeviceIdx(input), input.buffer != null, input.data != null },
                    );
                }
                return mapMultiDeviceFailure(err);
            };
        if (node_did_transfer) pending_transfer_barrier = true;

        // Insert a memory barrier only when a transfer queue write actually happened
        // since the previous compute dispatch on this command buffer.
        if (pending_transfer_barrier) {
            if (vkctx.s) |submission| {
                const memory_barrier = vk.MemoryBarrier{
                    .src_access_mask = .{ .transfer_write = true },
                    .dst_access_mask = .{ .shader_read = true },
                };
                vkd.cmdPipelineBarrier(
                    submission.buffer,
                    .{ .transfer = true }, // srcStageMask
                    .{ .compute_shader = true }, // dstStageMask
                    .{}, // dependencyFlags
                    &.{memory_barrier}, // pMemoryBarriers
                    null, // pBufferMemoryBarriers
                    null, // pImageMemoryBarriers
                );
                pending_transfer_barrier = false;
            }
        }

        const is_end = (i + 1 >= n_nodes);
        // This node is about to be appended to the current submission. Include it
        // in the threshold so GGML_VK_NODES_PER_SUBMIT=1 submits each dispatched
        // node by itself instead of batching the current node with the previous one.
        const reached_batch = batchReachedAfterNextNode(submitted_nodes, nodes_per_submit);
        if (prep_timer) |*pt| {
            if (current_device.? < md_prep_ns.len) md_prep_ns[current_device.?] +|= pt.read();
        }

        const build_timer = startPerfTimer(md_trace_perf);
        const enqueued = graph.buildGraph(
            compute_ctx,
            cgraph,
            i,
            cgraph.graph.nodes[0],
            0,
            is_end,
            false,
            reached_batch or is_end,
        ) catch |err| {
            const name_len = std.mem.indexOfScalar(u8, t.name[0..], 0) orelse t.name.len;
            std.log.err(
                "vk multi-device: dispatch failed node={} device={} op={s} tensor='{s}' type={s} dims={any} error={s}",
                .{ i, current_device.?, @tagName(t.op), t.name[0..name_len], @tagName(t.type_), t.dims, @errorName(err) },
            );
            return mapGraphComputeFailure(err);
        };
        if (build_timer) |*bt| {
            const elapsed_ns = bt.read();
            if (current_device.? < md_build_ns.len) md_build_ns[current_device.?] +|= elapsed_ns;
            md_perf_summary.build_graph_ns +|= elapsed_ns;
            md_perf_summary.build_ops.record(t.op, elapsed_ns);
        }
        if (current_device.? < md_nodes.len) md_nodes[current_device.?] +|= 1;

        if (enqueued) {
            // Best-effort: mark the *written* tensor as produced on the active device.
            //
            // For fused groups (e.g. multi-add, rms_norm+mul), we only consider the last op
            // output as "written" (see `fused_ops_write_mask`). Marking the wrong tensor as
            // authoritative can cause `getTensorDeviceIdx()` to prefer a stale copy on another
            // device, which then leads to incorrect host-staged migrations and wrong logits.
            var write_mask = compute_ctx.fused_ops_write_mask;
            while (write_mask != 0) : (write_mask &= write_mask - 1) {
                const write_rel_idx: usize = @ctz(write_mask);
                const out_idx = i + write_rel_idx;
                const out_t = if (out_idx < n_nodes) cgraph.graph.nodes[out_idx] else t;
                // For non-fused nodes, `ensureTensorAllocatedOnDeviceForWrite*` already ensured `t`'s owner.
                if (fused_extra != 0 or out_t != t) {
                    buffer_context.setTensorOwner(out_t, current_device.?) catch |err| {
                        std.log.err(
                            "vk multi-device: failed to record tensor owner node={} device={} error={s}",
                            .{ out_idx, current_device.?, @errorName(err) },
                        );
                        return mapMultiDeviceFailure(err);
                    };
                }
                // Note: do not remove `{current_device, out_base}` from `runtime_uploaded`
                // on GPU writes, otherwise a later read re-uploads stale host `out_base.data`.
            }
            submitted_nodes += 1;
            has_work = true;
            if (pending_node_first == null) pending_node_first = i;
            pending_node_last = i + fused_extra;
        }

        if ((reached_batch or is_end) and has_work) {
            if (!is_end and (deferred_producer_wait_mask != 0 or !deferred_migrations.isEmpty())) {
                if (!pollProducerMaskReady(&exec_state, &per_device, &deferred_producer_wait_mask)) {
                    // Producer device is still executing: keep recording the next chunk
                    // into the same VkContext so all recorded command buffers submit
                    // back-to-back once the producer signals.
                    context_mod.ctx_begin(vkctx, dev.device, vkd) catch |err| return logAndMapVulkanError("multi_device.batch.ctx_begin_deferred", active_backend.device_idx, err);
                    submitted_nodes = 0;
                    i += @intCast(compute_ctx.num_additional_fused_ops);
                    compute_ctx.num_additional_fused_ops = 0;
                    compute_ctx.fused_ops_write_mask = 0;
                    continue;
                }
                if (!deferred_migrations.isEmpty()) {
                    try flushDeferredProducers(arena_alloc, &exec_state, &per_device, root_ctx, fence_wait_timeout_ns, &deferred_producer_wait_mask, &deferred_migrations);
                }
            } else if (deferred_producer_wait_mask != 0 or !deferred_migrations.isEmpty()) {
                try flushDeferredProducers(arena_alloc, &exec_state, &per_device, root_ctx, fence_wait_timeout_ns, &deferred_producer_wait_mask, &deferred_migrations);
            }
            context_mod.ctx_end(vkctx, vkd) catch |err| return logAndMapVulkanError("multi_device.batch.ctx_end", active_backend.device_idx, err);
            const st = try ensureDeviceFence(&exec_state, root_ctx, active_backend);
            const node_range = SubmittedNodeRange{
                .first = pending_node_first orelse i,
                .last = pending_node_last orelse i,
            };
            const use_fence = shouldFenceMultiDeviceSubmit(is_end, cfg.sync_per_submit, cfg.submit_with_fence, dev.support_async);
            if (use_fence) {
                try submitWithFence(st, active_backend, fence_wait_timeout_ns, node_range, cgraph.graph.nodes[node_range.last]);
            } else {
                try submitUnfenced(st, active_backend, node_range, cgraph.graph.nodes[node_range.last]);
            }
            if (md_trace_perf) {
                md_perf_summary.submit_calls +|= 1;
                if (use_fence) {
                    md_perf_summary.fence_submit_calls +|= 1;
                } else {
                    md_perf_summary.unfenced_submit_calls +|= 1;
                }
            }

            has_work = false;
            submitted_nodes = 0;
            pending_node_first = null;
            pending_node_last = null;

            if (!is_end) {
                context_mod.ctx_begin(vkctx, dev.device, vkd) catch |err| return logAndMapVulkanError("multi_device.batch.ctx_begin", active_backend.device_idx, err);
            }
        }

        // Skip additional fused ops (they're already processed)
        i += @intCast(compute_ctx.num_additional_fused_ops);
        compute_ctx.num_additional_fused_ops = 0;
        compute_ctx.fused_ops_write_mask = 0;
    }

    // Flush any remaining recorded or unfenced work on the final segment (e.g. when the
    // trailing graph nodes are non-schedulable views or empty ops).
    if (deferred_producer_wait_mask != 0 or !deferred_migrations.isEmpty()) {
        try flushDeferredProducers(arena_alloc, &exec_state, &per_device, root_ctx, fence_wait_timeout_ns, &deferred_producer_wait_mask, &deferred_migrations);
    }
    if (current_backend) |last_backend| {
        const last_has_unfenced = if (exec_state.getPtr(last_backend.device_idx)) |st| st.unfenced_pending else false;
        if (has_work or last_has_unfenced) {
            const last_dev = last_backend.device orelse return BackendError.NotInitialized;
            const last_vkd = last_dev.vkd orelse return BackendError.NotInitialized;
            const last_compute = last_backend.compute_ctx orelse return BackendError.NotInitialized;
            const last_vkctx = last_compute.compute_ctx orelse return BackendError.NotInitialized;

            context_mod.ctx_end(last_vkctx, last_vkd) catch |err| return logAndMapVulkanError("multi_device.final.ctx_end", last_backend.device_idx, err);
            if (last_vkctx.submission_count != 0 or last_has_unfenced) {
                const st = try ensureDeviceFence(&exec_state, root_ctx, last_backend);
                const fallback_idx = if (n_nodes > 0) n_nodes - 1 else 0;
                const node_range = SubmittedNodeRange{
                    .first = pending_node_first orelse fallback_idx,
                    .last = pending_node_last orelse fallback_idx,
                };
                try submitWithFence(st, last_backend, fence_wait_timeout_ns, node_range, cgraph.graph.nodes[node_range.last]);
                if (md_trace_perf) {
                    md_perf_summary.submit_calls +|= 1;
                    md_perf_summary.fence_submit_calls +|= 1;
                }
            }
            has_work = false;
            submitted_nodes = 0;
            pending_node_first = null;
            pending_node_last = null;
        }
    }

    if (md_trace_perf) {
        if (current_backend) |last_backend| {
            if (last_backend.compute_ctx) |last_compute| {
                addBuildPhaseStats(&md_perf_summary.build_phases, last_compute.build_phase_stats);
                last_compute.build_phase_stats = .{};
            }
        }
    }

    // Either hand fenced multi-device submissions to `root_ctx.multi_device_fences_pending`
    // for cross-graph async overlap, or drain synchronously when disabled / tracing outputs.
    const md_run_async = shouldRunMultiDeviceAsync(
        cfg.sync_per_submit,
        cfg.submit_with_fence,
        cfg.disable_async,
        cfg.trace_nan,
        env.trace().trace_graph_output,
    );
    var md_returned_async = false;
    {
        var it = exec_state.iterator();
        while (it.next()) |entry| {
            const dev_idx = entry.key_ptr.*;
            const st = entry.value_ptr;
            const bctx = per_device.get(dev_idx) orelse continue;
            const dev = bctx.device orelse return BackendError.NotInitialized;
            if (st.fence_pending) {
                if (md_run_async and dev.support_async and dev_idx < @bitSizeOf(u16)) {
                    root_ctx.multi_device_fences_pending |= @as(u16, 1) << @intCast(dev_idx);
                    markAsyncComputePending(bctx, dev);
                    st.fence_pending = false;
                    st.unfenced_pending = false;
                    st.pending_node_range = null;
                    st.pending_last_tensor = null;
                    md_returned_async = true;
                } else {
                    try waitFenceIfPending(st, bctx, fence_wait_timeout_ns);
                }
            } else if (st.unfenced_pending) {
                const vkd = dev.vkd orelse return BackendError.NotInitialized;
                if (dev.compute_queue.queue == .null_handle) return BackendError.NotInitialized;
                const wait_timer = startPerfTimer(st.track_wait_ns);
                queue_mod.waitIdleSerializedWithMutex(&dev.queue_api_mutex, vkd, dev.compute_queue.queue) catch |err| return logAndMapSyncError("multi_device.final_unfenced_wait", dev_idx, err);
                st.unfenced_pending = false;
                st.pending_node_range = null;
                st.pending_last_tensor = null;
                if (wait_timer) |*wt| st.wait_ns +|= wt.read();
                buffer_context.flushDeferredDestroys(dev.idx);
            }
        }
    }

    // Command pools can accumulate command buffers across large graphs; reset after all
    // in-flight work completes (pending async devices clean up in `drainMultiDeviceFences`).
    {
        var it = per_device.iterator();
        while (it.next()) |entry| {
            const dev_idx = entry.key_ptr.*;
            if (dev_idx < @bitSizeOf(u16) and (root_ctx.multi_device_fences_pending & (@as(u16, 1) << @intCast(dev_idx))) != 0) {
                continue;
            }
            const bctx = entry.value_ptr.*;
            const dev = bctx.device orelse continue;
            const vkd = dev.vkd orelse continue;
            context_mod.queue_command_pools_cleanup(dev, vkd) catch |err| return logAndMapSyncError("multi_device.pool_cleanup", bctx.device_idx, err);
        }
    }

    if (log_device_switch) {
        std.log.info("vk multi-device: segments={} device_switches={}", .{ segment_count, switch_count });
    }

    if (md_trace_perf) {
        const total_ns: u64 = if (md_total_timer) |*tt| tt.read() else 0;
        std.log.info("vk multi-device perf: total_ms={d:.2} nodes_per_submit={} segments={} switches={} async={}", .{
            @as(f64, @floatFromInt(total_ns)) / 1_000_000.0,
            nodes_per_submit,
            segment_count,
            switch_count,
            md_returned_async,
        });
        for (0..instance.GGML_VK_MAX_DEVICES) |dev_idx| {
            const wait_ns: u64 = if (exec_state.get(dev_idx)) |st| st.wait_ns else 0;
            if (md_nodes[dev_idx] == 0 and md_prefetch_ns[dev_idx] == 0 and wait_ns == 0) continue;
            std.log.info(
                "vk multi-device perf: dev={} nodes={} prefetch_ms={d:.2} prep_ms={d:.2} build_ms={d:.2} wait_ms={d:.2}",
                .{
                    dev_idx,
                    md_nodes[dev_idx],
                    @as(f64, @floatFromInt(md_prefetch_ns[dev_idx])) / 1_000_000.0,
                    @as(f64, @floatFromInt(md_prep_ns[dev_idx])) / 1_000_000.0,
                    @as(f64, @floatFromInt(md_build_ns[dev_idx])) / 1_000_000.0,
                    @as(f64, @floatFromInt(wait_ns)) / 1_000_000.0,
                },
            );
        }
    }

    // Emit summary stats if enabled.
    // Default-on in tests; opt-in for normal runs to avoid spamming benchmarks.
    if (cfg.multi_device_stats_every_graph) {
        buffer_context.logMultiDeviceStatsIfEnabled();
    }

    // Restore the root device as active to keep legacy callers stable.
    _ = buffer_context.setActiveDevice(root_ctx.device_idx);
    graph_completed = true;
    return md_perf_summary;
}

/// Synchronize backend - wait for all pending operations
pub fn backendSynchronize(ctx: *VkBackendContext) BackendError!void {
    const dev = ctx.device orelse return BackendError.NotInitialized;

    const vkd = dev.vkd orelse return BackendError.NotInitialized;

    var synchronize_completed = false;
    defer if (!synchronize_completed) buffer_context.markDeviceWorkPending(ctx.device_idx);

    const sync_timer = startPerfTimer(ctx.trace_graph_perf);
    defer if (ctx.trace_graph_perf) {
        if (sync_timer) |t| {
            ctx.graph_perf_stats.synchronize_ns += t.read();
        }
    };

    const cfg_sync = env.config();
    const sync_log = cfg_sync.sync_log;
    const maybe_vkctx: ?*context_mod.VkContext = blk: {
        if (ctx.compute_ctx) |compute_ctx| break :blk compute_ctx.compute_ctx;
        break :blk null;
    };
    var waited_almost_ready_fence = false;
    var waited_main_fence = false;
    var waited_multi_device_fences = false;

    if (ctx.multi_device_fences_pending != 0) {
        const md_fence_timeout_ns: u64 = (cfg_sync.fence_wait_timeout_ms orelse 10_000) * 1_000_000;
        const wait_timer = startPerfTimer(ctx.trace_graph_perf);
        try drainMultiDeviceFences(ctx, md_fence_timeout_ns);
        waited_multi_device_fences = true;
        if (ctx.trace_graph_perf) {
            if (wait_timer) |t| {
                ctx.graph_perf_stats.wait_fence_ns += t.read();
            }
        }
    }

    if (ctx.compute_ctx) |compute_ctx| {
        if (ctx.almost_ready_fence != .null_handle and compute_ctx.almost_ready_fence_pending) {
            const wait_timer = startPerfTimer(ctx.trace_graph_perf);
            if (sync_log) {
                std.debug.print("vk waitForFences(almost_ready): begin\n", .{});
            }
            const almost_ready_result = vkd.waitForFences(dev.device, &.{ctx.almost_ready_fence}, vk.Bool32.true, std.math.maxInt(u64)) catch |err| {
                if (err == error.DeviceLost) compute_ctx.almost_ready_fence_pending = false;
                if (sync_log) {
                    std.debug.print("vk waitForFences(almost_ready): failed {any}\n", .{err});
                }
                return BackendError.SyncFailed;
            };
            if (almost_ready_result == .timeout) {
                if (sync_log) {
                    std.debug.print("vk waitForFences(almost_ready): timed out\n", .{});
                }
                return BackendError.SyncFailed;
            }
            vkd.resetFences(dev.device, &.{ctx.almost_ready_fence}) catch |err| return logAndMapVulkanError("sync.resetFences_almost_ready", ctx.device_idx, err);
            compute_ctx.almost_ready_fence_pending = false;
            waited_almost_ready_fence = true;
            if (ctx.trace_graph_perf) {
                if (wait_timer) |t| {
                    ctx.graph_perf_stats.wait_almost_ready_fence_ns += t.read();
                }
            }
            if (sync_log) {
                std.debug.print("vk waitForFences(almost_ready): done\n", .{});
            }
        }
    }

    // Prefer fence waits when we have an in-flight submission tracked by `ctx.fence`.
    // This avoids vkQueueWaitIdle, which can hang indefinitely when a dispatch wedges.
    if (ctx.fence != .null_handle and ctx.fence_pending) {
        const fence_wait_timeout_ns: u64 = (cfg_sync.fence_wait_timeout_ms orelse 10_000) * 1_000_000;
        const wait_timer = startPerfTimer(ctx.trace_graph_perf);
        if (sync_log) {
            std.debug.print("vk waitForFences: begin timeout_ms={d}\n", .{fence_wait_timeout_ns / 1_000_000});
        }
        const wait_result = vkd.waitForFences(dev.device, &.{ctx.fence}, vk.Bool32.true, fence_wait_timeout_ns) catch |err| {
            if (err == error.DeviceLost) {
                ctx.fence_pending = false;
                clearAsyncComputePending(ctx, dev);
            }
            std.log.err("vk waitForFences failed: {any}", .{err});
            return BackendError.SyncFailed;
        };
        if (wait_result == .timeout) {
            std.log.err("vk waitForFences timed out after {d} ms", .{fence_wait_timeout_ns / 1_000_000});
            return BackendError.SyncFailed;
        }
        ctx.fence_pending = false;
        waited_main_fence = true;
        if (ctx.trace_graph_perf) {
            if (wait_timer) |t| {
                ctx.graph_perf_stats.wait_fence_ns += t.read();
            }
        }
        if (sync_log) {
            std.debug.print("vk waitForFences: done\n", .{});
        }
    }

    if (waited_main_fence) {
        if (maybe_vkctx) |vkctx| {
            const staging_timer = startPerfTimer(ctx.trace_graph_perf);
            context_mod.execute_staging_output_memcpys(vkctx);
            if (ctx.trace_graph_perf) {
                if (staging_timer) |t| {
                    ctx.graph_perf_stats.staging_output_ns += t.read();
                }
            }
        }
        try finishSynchronizeCleanup(ctx, dev, vkd);
        clearAsyncComputePending(ctx, dev);
        synchronize_completed = true;
        return;
    }

    if (waited_multi_device_fences and !waited_main_fence and !waited_almost_ready_fence and !(ctx.fence != .null_handle and ctx.fence_pending)) {
        try finishSynchronizeCleanup(ctx, dev, vkd);
        clearAsyncComputePending(ctx, dev);
        synchronize_completed = true;
        return;
    }

    // Waiting the early almost-ready fence only guarantees completion up to that
    // submission. Later unfenced tail work can still be in flight, so fall
    // through to the queue-scoped wait before running staging output or cleanup.
    if (waited_almost_ready_fence and sync_log) {
        std.debug.print("vk synchronize: draining unfenced tail after almost_ready fence\n", .{});
    }

    // Prefer queue-scoped waits (narrower than vkDeviceWaitIdle).
    if (dev.compute_queue.queue != .null_handle) {
        const compute_wait_timer = startPerfTimer(ctx.trace_graph_perf);
        if (sync_log) {
            std.debug.print("vk queueWaitIdle(compute): begin\n", .{});
        }
        queue_mod.waitIdleSerializedWithMutex(&dev.queue_api_mutex, vkd, dev.compute_queue.queue) catch |err| return logAndMapSyncError("sync.waitIdle_compute", ctx.device_idx, err);
        if (ctx.trace_graph_perf) {
            if (compute_wait_timer) |t| {
                ctx.graph_perf_stats.wait_queue_compute_ns += t.read();
            }
        }
        if (sync_log) {
            std.debug.print("vk queueWaitIdle(compute): done\n", .{});
        }
        if (!dev.single_queue and dev.transfer_queue.queue != .null_handle) {
            const transfer_wait_timer = startPerfTimer(ctx.trace_graph_perf);
            if (sync_log) {
                std.debug.print("vk queueWaitIdle(transfer): begin\n", .{});
            }
            queue_mod.waitIdleSerializedWithMutex(&dev.queue_api_mutex, vkd, dev.transfer_queue.queue) catch |err| return logAndMapSyncError("sync.waitIdle_transfer", ctx.device_idx, err);
            if (ctx.trace_graph_perf) {
                if (transfer_wait_timer) |t| {
                    ctx.graph_perf_stats.wait_queue_transfer_ns += t.read();
                }
            }
            if (sync_log) {
                std.debug.print("vk queueWaitIdle(transfer): done\n", .{});
            }
        }
        if (maybe_vkctx) |vkctx| {
            const staging_timer = startPerfTimer(ctx.trace_graph_perf);
            context_mod.execute_staging_output_memcpys(vkctx);
            if (ctx.trace_graph_perf) {
                if (staging_timer) |t| {
                    ctx.graph_perf_stats.staging_output_ns += t.read();
                }
            }
        }
        try finishSynchronizeCleanup(ctx, dev, vkd);
        clearAsyncComputePending(ctx, dev);
        synchronize_completed = true;
        return;
    }

    // No usable queues means we can't provide a meaningful synchronize.
    std.log.warn("backendSynchronize: missing compute queue; cannot synchronize", .{});
    return BackendError.NotInitialized;
}

/// Reset backend state for new computation
pub fn backendReset(ctx: *VkBackendContext) void {
    ctx.semaphore_idx = 0;
    ctx.event_idx = 0;
}

// ============================================================================
// Tests
// ============================================================================

test "VkDeviceContext name handling" {
    var ctx = VkDeviceContext{
        .device_idx = 0,
        .name = undefined,
        .name_len = 0,
        .description = undefined,
        .desc_len = 0,
        .is_integrated_gpu = false,
        .pci_bus_id = undefined,
        .pci_bus_id_len = 0,
    };

    // Set name
    const name = "Vulkan0";
    @memcpy(ctx.name[0..name.len], name);
    ctx.name_len = name.len;

    try std.testing.expectEqualStrings("Vulkan0", ctx.getName());
}

test "backend: device-owned structural views are prepared as graph inputs" {
    var view: ggml_tensor = std.mem.zeroes(ggml_tensor);
    view.op = .VIEW;
    view.dims = .{ 15, 8192, 1, 1 };

    try std.testing.expect(isEmptyGraphNode(&view));
    try std.testing.expect(!shouldScheduleGraphNode(&view, true));
    try std.testing.expect(!shouldPrepareGraphInput(&view, false));
    try std.testing.expect(shouldPrepareGraphInput(&view, true));

    view.dims[2] = 0;
    try std.testing.expect(!shouldPrepareGraphInput(&view, true));
}

test "backend: graph nodes with owner records run without a GGML buffer marker" {
    var node: ggml_tensor = std.mem.zeroes(ggml_tensor);
    node.op = .ADD;
    node.dims = .{ 16, 8, 1, 1 };

    try std.testing.expect(!shouldScheduleGraphNode(&node, false));
    try std.testing.expect(shouldScheduleGraphNode(&node, true));
    try std.testing.expect(nodeNeedsOwnerAwareScheduling(&node, 0, 0));
    try std.testing.expect(nodeNeedsOwnerAwareScheduling(&node, 1, 0));
    try std.testing.expect(!nodeNeedsOwnerAwareScheduling(&node, null, 0));
}

test "backend: migration transfer failures stop prefill retry" {
    try std.testing.expect(mapMultiDeviceFailure(error.TransferFailed) == BackendError.VulkanError);
    try std.testing.expect(mapMultiDeviceFailure(error.DeviceLost) == BackendError.VulkanError);
    try std.testing.expect(mapMultiDeviceFailure(error.OutOfMemory) == BackendError.OutOfMemory);
    try std.testing.expect(mapMultiDeviceFailure(error.AllocationFailed) == BackendError.GraphComputeFailed);
}

test "backend: async_compute_in_flight refcount isolates contexts on one device" {
    var dev: device_mod.VkDevice = undefined;
    dev.async_compute_in_flight = .init(0);
    var ctx_a: VkBackendContext = .{};
    var ctx_b: VkBackendContext = .{};

    markAsyncComputePending(&ctx_a, &dev);
    try std.testing.expectEqual(@as(u32, 1), dev.async_compute_in_flight.load(.acquire));
    markAsyncComputePending(&ctx_a, &dev);
    try std.testing.expectEqual(@as(u32, 1), dev.async_compute_in_flight.load(.acquire));

    markAsyncComputePending(&ctx_b, &dev);
    try std.testing.expectEqual(@as(u32, 2), dev.async_compute_in_flight.load(.acquire));

    clearAsyncComputePending(&ctx_a, &dev);
    try std.testing.expectEqual(@as(u32, 1), dev.async_compute_in_flight.load(.acquire));
    clearAsyncComputePending(&ctx_a, &dev);
    try std.testing.expectEqual(@as(u32, 1), dev.async_compute_in_flight.load(.acquire));

    clearAsyncComputePending(&ctx_b, &dev);
    try std.testing.expectEqual(@as(u32, 0), dev.async_compute_in_flight.load(.acquire));
}

test "backend: shouldRunMultiDeviceAsync honors sync and trace guards" {
    try std.testing.expect(shouldRunMultiDeviceAsync(false, false, false, false, false));
    try std.testing.expect(!shouldRunMultiDeviceAsync(true, false, false, false, false));
    try std.testing.expect(!shouldRunMultiDeviceAsync(false, true, false, false, false));
    try std.testing.expect(!shouldRunMultiDeviceAsync(false, false, true, false, false));
    try std.testing.expect(!shouldRunMultiDeviceAsync(false, false, false, true, false));
    try std.testing.expect(!shouldRunMultiDeviceAsync(false, false, false, false, true));

    var ctx: VkBackendContext = .{};
    try std.testing.expect(!hasUnresolvedBackendWork(&ctx, false));
    ctx.multi_device_fences_pending = 1 << 1;
    try std.testing.expect(hasUnresolvedBackendWork(&ctx, false));
}

test "backend: shouldRunGraphAsync enables cross-graph async when safe" {
    try std.testing.expect(shouldRunGraphAsync(true, false, false, false, false, false, true, true, false));
    try std.testing.expect(!shouldRunGraphAsync(false, false, false, false, false, false, true, true, false));
    try std.testing.expect(!shouldRunGraphAsync(true, true, false, false, false, false, true, true, false));
    try std.testing.expect(!shouldRunGraphAsync(true, false, true, false, false, false, true, true, false));
    try std.testing.expect(!shouldRunGraphAsync(true, false, false, true, false, false, true, true, false));
    try std.testing.expect(!shouldRunGraphAsync(true, false, false, false, true, false, true, true, false));
    try std.testing.expect(!shouldRunGraphAsync(true, false, false, false, false, true, true, true, false));
    try std.testing.expect(!shouldRunGraphAsync(true, false, false, false, false, false, false, true, false));
    try std.testing.expect(!shouldRunGraphAsync(true, false, false, false, false, false, true, false, false));
    try std.testing.expect(!shouldRunGraphAsync(true, false, false, false, false, false, true, true, true));
}

test "backend: shouldFenceMultiDeviceSubmit leaves mid-segment async chunks unfenced" {
    try std.testing.expect(!shouldFenceMultiDeviceSubmit(false, false, false, true));
    try std.testing.expect(shouldFenceMultiDeviceSubmit(true, false, false, true));
    try std.testing.expect(shouldFenceMultiDeviceSubmit(false, true, false, true));
    try std.testing.expect(shouldFenceMultiDeviceSubmit(false, false, true, true));
    try std.testing.expect(shouldFenceMultiDeviceSubmit(false, false, false, false));
}

test "backend: graph synchronization failures stop prefill retry" {
    try std.testing.expect(mapGraphComputeFailure(error.SyncFailed) == BackendError.SyncFailed);
    try std.testing.expect(mapGraphComputeFailure(error.DispatchFailed) == BackendError.GraphComputeFailed);
}

test "backend: feature probes propagate fatal Vulkan errors" {
    try std.testing.expect(isFatalSelfTestError(error.DeviceLost));
    try std.testing.expect(isFatalSelfTestError(BackendError.VulkanError));
    try std.testing.expect(isFatalSelfTestError(BackendError.SyncFailed));
    try std.testing.expect(!isFatalSelfTestError(BackendError.GraphComputeFailed));
}

test "backend: graph source counts include structural view uses" {
    var base: ggml_tensor = std.mem.zeroes(ggml_tensor);
    var view: ggml_tensor = std.mem.zeroes(ggml_tensor);
    var consumer: ggml_tensor = std.mem.zeroes(ggml_tensor);
    base.dims = .{ 16, 8, 1, 1 };
    view.dims = .{ 8, 8, 1, 1 };
    consumer.dims = .{ 8, 8, 1, 1 };
    view.op = .VIEW;
    consumer.op = .ADD;
    view.src[0] = &base;
    view.view_src = &base;
    consumer.src[0] = &view;

    var cgraph = try ggml_root.ggml_cgraph.init(std.testing.allocator, 2);
    defer cgraph.deinit(std.testing.allocator);
    cgraph.graph.nodes[0] = &view;
    cgraph.graph.nodes[1] = &consumer;
    cgraph.graph.n_nodes = 2;

    var counts = TensorUseCountMap.init(std.testing.allocator);
    defer counts.deinit();
    try buildTensorUseCountMap(&counts, &cgraph, 2);

    try std.testing.expectEqual(@as(u32, 1), tensorUserCount(&counts, &base));
    try std.testing.expectEqual(@as(u32, 1), tensorUserCount(&counts, &view));
}

test "backend: graph scheduling follows chained view dependencies" {
    var base: ggml_tensor = std.mem.zeroes(ggml_tensor);
    var view1: ggml_tensor = std.mem.zeroes(ggml_tensor);
    var view2: ggml_tensor = std.mem.zeroes(ggml_tensor);
    base.dims = .{ 16, 8, 1, 1 };
    view1.dims = .{ 8, 8, 1, 1 };
    view2.dims = .{ 4, 8, 1, 1 };
    view1.op = .VIEW;
    view2.op = .VIEW;
    view1.view_src = &base;
    view2.view_src = &view1;

    try std.testing.expect(isSrcOfNode(&view2, &base));
}

test "backend: device context description and pci bus id helpers" {
    var ctx = VkDeviceContext{
        .device_idx = 0,
        .name = undefined,
        .name_len = 0,
        .description = undefined,
        .desc_len = 0,
        .is_integrated_gpu = true,
        .pci_bus_id = undefined,
        .pci_bus_id_len = 0,
    };

    const desc = "Integrated test device";
    const pci = "0000:01:00.0";
    @memcpy(ctx.description[0..desc.len], desc);
    ctx.desc_len = desc.len;
    @memcpy(ctx.pci_bus_id[0..pci.len], pci);
    ctx.pci_bus_id_len = pci.len;

    try std.testing.expectEqualStrings(desc, ctx.getDescription());
    try std.testing.expectEqualStrings(pci, ctx.getPciBusId().?);
    try std.testing.expectEqual(BackendDevType.igpu, deviceGetType(&ctx));

    const props = deviceGetProps(&ctx);
    try std.testing.expectEqualStrings(desc, props.description);
    try std.testing.expectEqual(BackendDevType.igpu, props.dev_type);
    try std.testing.expectEqualStrings(pci, props.device_id.?);
    try std.testing.expectEqual(@as(u64, 0), props.memory_free);
    try std.testing.expectEqual(@as(u64, 0), props.memory_total);
    try std.testing.expect(props.caps.host_buffer);
}

test "backend: opFromOpaque decodes aligned tensors and rejects misaligned pointers" {
    var tensor = std.mem.zeroes(ggml_tensor);
    tensor.op = .ADD;
    tensor.dims = .{ 8, 4, 2, 1 };

    const parsed = opFromOpaque(@ptrCast(&tensor)) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(GgmlOp.add, parsed.op);
    try std.testing.expectEqual(@as(i64, 4), parsed.ne1);
    try std.testing.expectEqual(@as(i64, 2), parsed.ne2);

    // Regression: `types.ggml_op` numeric values diverge from `backend.GgmlOp` after ADD.
    tensor.op = .MUL_MAT;
    try std.testing.expectEqual(GgmlOp.mul_mat, (opFromOpaque(@ptrCast(&tensor)) orelse return error.TestUnexpectedResult).op);
    tensor.op = .RMS_NORM;
    try std.testing.expectEqual(GgmlOp.rms_norm, (opFromOpaque(@ptrCast(&tensor)) orelse return error.TestUnexpectedResult).op);

    const misaligned_ptr: *anyopaque = @ptrFromInt(@intFromPtr(&tensor) + 1);
    try std.testing.expect(opFromOpaque(misaligned_ptr) == null);
}

test "backend: setName truncates and backendReset clears indices" {
    var ctx = VkBackendContext{};
    const long_name = "Vulkan0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZoverflow";
    ctx.setName(long_name);

    try std.testing.expectEqual(@as(usize, ctx.name.len), ctx.name_len);
    try std.testing.expect(std.mem.eql(u8, ctx.getName(), long_name[0..ctx.name.len]));
    try std.testing.expect(isVkBackend(&ctx));

    ctx.semaphore_idx = 11;
    ctx.event_idx = 7;
    backendReset(&ctx);
    try std.testing.expectEqual(@as(u32, 0), ctx.semaphore_idx);
    try std.testing.expectEqual(@as(u32, 0), ctx.event_idx);
}

test "backend: graph scratch retains capacities across prepare" {
    var scratch = GraphScratch.init(std.testing.allocator);
    defer scratch.deinit();

    try scratch.prepareOrder(4);

    var node = std.mem.zeroes(ggml_tensor);
    try scratch.appendCurrentSet(1);
    try scratch.scheduled_nodes.put(&node, {});

    const order_capacity = scratch.new_order.capacity;
    const used_capacity = scratch.used.capacity;
    const current_set_capacity = scratch.current_set.capacity;
    const current_set_flags_capacity = scratch.current_set_flags.capacity;

    const counts = scratch.prepareUseCounts();
    try counts.put(&node, 3);
    try std.testing.expectEqual(@as(usize, 1), counts.count());

    try scratch.prepareOrder(2);
    try std.testing.expectEqual(@as(usize, 2), scratch.new_order.items.len);
    try std.testing.expectEqual(@as(usize, 2), scratch.used.items.len);
    try std.testing.expectEqual(@as(usize, 0), scratch.current_set.items.len);
    try std.testing.expectEqual(@as(usize, 0), scratch.scheduled_nodes.count());
    try std.testing.expect(scratch.new_order.capacity >= order_capacity);
    try std.testing.expect(scratch.used.capacity >= used_capacity);
    try std.testing.expect(scratch.current_set.capacity >= current_set_capacity);
    try std.testing.expect(scratch.current_set_flags.capacity >= current_set_flags_capacity);

    const reset_counts = scratch.prepareUseCounts();
    try std.testing.expectEqual(@as(usize, 0), reset_counts.count());
}

test "backend: graph scratch current set flags reset across reuse" {
    var scratch = GraphScratch.init(std.testing.allocator);
    defer scratch.deinit();

    try scratch.prepareOrder(6);
    try scratch.appendCurrentSet(1);
    try scratch.appendCurrentSet(4);
    try std.testing.expect(scratch.currentSetContains(1));
    try std.testing.expect(scratch.currentSetContains(4));

    scratch.resetCurrentSet();
    try std.testing.expectEqual(@as(usize, 0), scratch.current_set.items.len);
    try std.testing.expect(!scratch.currentSetContains(1));
    try std.testing.expect(!scratch.currentSetContains(4));

    try scratch.appendCurrentSet(4);
    try std.testing.expectEqual(@as(usize, 1), scratch.current_set.items.len);
    try std.testing.expect(scratch.currentSetContains(4));
}

test "backend: pending backend cleanup retains contexts without allocation" {
    try std.testing.expect(!hasPendingBackendFrees());

    var first = VkBackendContext{};
    var second = VkBackendContext{};
    retainPendingBackendFree(std.testing.allocator, &first);
    retainPendingBackendFree(std.testing.allocator, &second);

    var pending = takePendingBackendFrees();
    try std.testing.expectEqual(@as(?*VkBackendContext, &second), pending);
    try std.testing.expectEqual(@as(?*VkBackendContext, &first), second.pending_free_next);
    try std.testing.expect(first.pending_free_queued);
    try std.testing.expect(second.pending_free_queued);

    pending = second.pending_free_next;
    second.pending_free_next = null;
    second.pending_free_queued = false;
    try std.testing.expectEqual(@as(?*VkBackendContext, &first), pending);
    first.pending_free_next = null;
    first.pending_free_queued = false;
    try std.testing.expect(!hasPendingBackendFrees());
}

test "backend: unresolved-work guard sees pending local and global work" {
    var ctx = VkBackendContext{ .fence_pending = true };
    try std.testing.expect(hasUnresolvedBackendWork(&ctx, false));
    ctx.fence_pending = false;
    try std.testing.expect(!hasUnresolvedBackendWork(&ctx, false));
    try std.testing.expect(hasUnresolvedBackendWork(&ctx, true));
}

test "backend: large multi-device graphs use bounded submit batches" {
    try std.testing.expectEqual(@as(usize, 4096), multiDeviceNodesPerSubmit(8192, null));
    try std.testing.expectEqual(@as(usize, 1024), multiDeviceNodesPerSubmit(9942, null));
    try std.testing.expectEqual(@as(usize, 7), multiDeviceNodesPerSubmit(9942, 7));
    try std.testing.expectEqual(@as(usize, 1), multiDeviceNodesPerSubmit(9942, 0));
    try std.testing.expect(batchReachedAfterNextNode(0, 1));
    try std.testing.expect(!batchReachedAfterNextNode(0, 2));
    try std.testing.expect(batchReachedAfterNextNode(1, 2));
}

test "BackendDevType values" {
    try std.testing.expectEqual(@as(u32, 0), @backingInt(BackendDevType.cpu));
    try std.testing.expectEqual(@as(u32, 1), @backingInt(BackendDevType.gpu));
    try std.testing.expectEqual(@as(u32, 2), @backingInt(BackendDevType.igpu));
}

test "deviceSupportsOp basic ops" {
    // Should support basic math
    try std.testing.expect(deviceSupportsOp(0, .add));
    try std.testing.expect(deviceSupportsOp(0, .mul));
    try std.testing.expect(deviceSupportsOp(0, .mul_mat));
    try std.testing.expect(deviceSupportsOp(0, .arange));
    try std.testing.expect(deviceSupportsOp(0, .fill));
    try std.testing.expect(deviceSupportsOp(0, .tri));

    // Should not support certain ops
    try std.testing.expect(!deviceSupportsOp(0, .out_prod));
    try std.testing.expect(!deviceSupportsOp(0, .flash_attn_back));
    try std.testing.expect(!deviceSupportsOp(0, .rwkv_wkv6));
    try std.testing.expect(!deviceSupportsOp(0, .rwkv_wkv7));
    try std.testing.expect(!deviceSupportsOp(0, .ssm_conv));
    try std.testing.expect(!deviceSupportsOp(0, .ssm_scan));
}

test "shouldOffloadOp batch size check" {
    // Small batch - don't offload
    try std.testing.expect(!shouldOffloadOp(.add, 16, 1));

    // Large batch - offload
    try std.testing.expect(shouldOffloadOp(.add, 64, 1));

    // GET_ROWS never offloaded by this simple check
    try std.testing.expect(!shouldOffloadOp(.get_rows, 100, 1));
}

test "getDeviceMemory uses memory budget when available" {
    const allocator = std.testing.allocator;

    // Require instance initialized (may skip on systems without Vulkan)
    instance_mod.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance_mod.instanceDeinit();

    // Ensure there is at least one visible device
    if (instance_mod.getDeviceCount() == 0) return error.SkipZigTest;

    // Create a fake device and register it at index 0 (tests run single-device)
    const dev = try allocator.create(device_mod.VkDevice);
    dev.* = device_mod.VkDevice.init(allocator, 0);

    // Mark budget supported and set a device-local heap budget/usage
    dev.memory_budget_supported = true;
    dev.memory_heap_count = 2;
    dev.memory_heap_device_local[0] = true;
    dev.memory_heap_device_local[1] = false;
    dev.memory_heap_budget[0] = 1024;
    dev.memory_heap_usage[0] = 256;

    // Register the fake device
    device_mod.setDevice(0, dev);

    var free: u64 = 0;
    var total: u64 = 0;
    getDeviceMemory(0, &free, &total);

    try std.testing.expectEqual(@as(u64, 1024), total);
    try std.testing.expectEqual(@as(u64, 768), free);

    // Clean up
    device_mod.deinitAllDevices(allocator);
}

test "fusedWriteMaskForAdditionalOps guards out-of-range shift counts" {
    try std.testing.expectEqual(@as(u32, 0), fusedWriteMaskForAdditionalOps(-1));
    try std.testing.expectEqual(@as(u32, 0), fusedWriteMaskForAdditionalOps(32));
    try std.testing.expectEqual(@as(u32, 0), fusedWriteMaskForAdditionalOps(100));
    try std.testing.expectEqual(@as(u32, 1), fusedWriteMaskForAdditionalOps(0));
    try std.testing.expectEqual(@as(u32, (1 << 4) | (1 << 3)), fusedWriteMaskForAdditionalOps(4));
    try std.testing.expectEqual(@as(u32, (1 << 5) | (1 << 1)), fusedWriteMaskForAdditionalOps(5));
}

test "canFuseRmsNormMulRopeBase validates device caps, types, and pipeline readiness" {
    const allocator = std.testing.allocator;
    const makeTensor = struct {
        fn call(op: ggml_types.ggml_op, type_: ggml_type, dims: [4]i64) ggml_tensor {
            var t = std.mem.zeroes(ggml_tensor);
            t.op = op;
            t.type_ = type_;
            t.dims = dims;
            t.buffer = @ptrFromInt(0x1000);
            const elem_size: usize = @intCast(type_.type_size());
            t.strides[0] = elem_size;
            t.strides[1] = t.strides[0] * @as(usize, @intCast(dims[0]));
            t.strides[2] = t.strides[1] * @as(usize, @intCast(dims[1]));
            t.strides[3] = t.strides[2] * @as(usize, @intCast(dims[2]));
            return t;
        }
    }.call;

    var x = makeTensor(.NONE, .F32, .{ 64, 4, 1, 1 });
    var scale = makeTensor(.NONE, .F32, .{ 64, 4, 1, 1 });
    var pos = makeTensor(.NONE, .I32, .{ 4, 1, 1, 1 });
    var rms = makeTensor(.RMS_NORM, .F32, .{ 64, 4, 1, 1 });
    rms.src[0] = &x;
    var mul = makeTensor(.MUL, .F32, .{ 64, 4, 1, 1 });
    mul.src[0] = &rms;
    mul.src[1] = &scale;
    var rope = makeTensor(.ROPE, .F32, .{ 64, 4, 1, 1 });
    rope.src[0] = &mul;
    rope.src[1] = &pos;
    rope.op_params[2] = 0; // NORMAL

    var nodes = [_]*ggml_tensor{ &rms, &mul, &rope };
    const cgraph = ggml_root.ggml_cgraph{
        .graph = .{
            .size = nodes.len,
            .n_nodes = nodes.len,
            .n_leafs = 0,
            .nodes = &nodes,
            .leafs = &.{},
            .use_counts = &.{},
            .visited_hash_set = std.AutoHashMap(*ggml_tensor, usize).init(allocator),
            .order = .left_to_right,
        },
        .grads = &.{},
        .grad_accs = &.{},
    };

    var dev = device_mod.VkDevice.init(allocator, 0);
    dev.pipeline_registry = pipeline_registry.PipelineRegistry.init(allocator, &dev);
    defer {
        dev.pipeline_registry.pipelines.pipeline_rms_norm_mul_rope_norm = null;
        dev.pipeline_registry.deinit();
    }
    dev.pipeline_registry_initialized = true;
    var fake_pip = @import("pipeline/pipeline.zig").VkPipeline{
        .name = "rms_norm_mul_rope_f32_f32",
        .push_constant_size = @sizeOf(push_constants.OpRmsNormMulRopePushConstants),
        .parameter_count = 7,
        .wg_denoms = .{ 1, 1, 1 },
        .alignment = 1,
    };
    fake_pip.compiled.store(true, .release);
    dev.pipeline_registry.pipelines.pipeline_rms_norm_mul_rope_norm = &fake_pip;

    dev.disable_fusion = true;
    dev.properties.limits.max_push_constants_size = 256;
    try std.testing.expect(!canFuseRmsNormMulRopeBase(&dev, &cgraph, 0, nodes.len));

    dev.disable_fusion = false;
    dev.properties.limits.max_push_constants_size = 128;
    try std.testing.expect(!canFuseRmsNormMulRopeBase(&dev, &cgraph, 0, nodes.len));

    dev.properties.limits.max_push_constants_size = 256;
    try std.testing.expect(canFuseRmsNormMulRopeBase(&dev, &cgraph, 0, nodes.len));

    fake_pip.compiled.store(false, .release);
    try std.testing.expect(!canFuseRmsNormMulRopeBase(&dev, &cgraph, 0, nodes.len));

    fake_pip.compiled.store(true, .release);
    rope.type_ = .BF16;
    try std.testing.expect(!canFuseRmsNormMulRopeBase(&dev, &cgraph, 0, nodes.len));
    rope.type_ = .F32;

    rope.op_params[2] = 2; // NEOX, pipeline not populated
    try std.testing.expect(!canFuseRmsNormMulRopeBase(&dev, &cgraph, 0, nodes.len));

    // Broadcast 1D scale ([64, 1, 1, 1]) is accepted; incompatible/strided scale is rejected.
    rope.op_params[2] = 0;
    scale = makeTensor(.NONE, .F32, .{ 64, 1, 1, 1 });
    try std.testing.expect(canFuseRmsNormMulRopeBase(&dev, &cgraph, 0, nodes.len));

    scale.dims[0] = 63;
    try std.testing.expect(!canFuseRmsNormMulRopeBase(&dev, &cgraph, 0, nodes.len));

    scale = makeTensor(.NONE, .F32, .{ 64, 1, 1, 1 });
    scale.strides[0] = 8;
    try std.testing.expect(!canFuseRmsNormMulRopeBase(&dev, &cgraph, 0, nodes.len));
}
