// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp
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
const instance_mod = @import("device/instance.zig");
const buffer = @import("memory/buffer.zig");
const buffer_type = @import("memory/buffer_type.zig");
const buffer_context = @import("memory/buffer_context.zig");
const graph = @import("compute/graph.zig");
const context_mod = @import("core/context.zig");
const env = @import("env.zig");
const pipeline_registry = @import("pipeline/pipeline_registry.zig");
const autotune_mul_mat = @import("pipeline/autotune_mul_mat.zig");
const tensor_mod = @import("../../tensor.zig");

// GGML type imports from parent module
const ggml_types = @import("../../types.zig");
const ggml_type = ggml_types.ggml_type;

const ggml_tensor = tensor_mod.Tensor(
    ggml_types.GGML_MAX_DIMS,
    ggml_types.GGML_MAX_SRC,
    ggml_types.GGML_MAX_OP_PARAMS,
    ggml_types.GGML_MAX_NAME,
);

fn opFromOpaque(op_ptr: *anyopaque) ?struct { op: GgmlOp, ne1: i64, ne2: i64 } {
    // Vendor API passes a `ggml_tensor *` here. Avoid pointer-tagging (non-portable).
    const addr = @intFromPtr(op_ptr);
    if ((addr & (@alignOf(ggml_tensor) - 1)) != 0) return null;

    const t: *const ggml_tensor = @ptrCast(@alignCast(op_ptr));
    const op_u32: u32 = @intCast(@intFromEnum(t.op));
    const op: GgmlOp = @enumFromInt(op_u32);
    return .{ .op = op, .ne1 = t.dims[1], .ne2 = t.dims[2] };
}

/// Backend device type classification
/// Ported from vendor/llama.cpp/ggml/include/ggml-backend.h: `enum ggml_backend_dev_type`
pub const BackendDevType = enum(u32) {
    cpu = 0,
    gpu = 1,
    igpu = 2, // Integrated GPU
    accel = 3, // Accelerator (NPU, etc.)
};

/// Backend capabilities
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: line 13675
pub const BackendCaps = struct {
    async_ops: bool = false,
    host_buffer: bool = true,
    buffer_from_host_ptr: bool = false,
    events: bool = false,
};

/// Backend device properties
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `ggml_backend_dev_props`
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
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `struct ggml_backend_vk_device_context` (line 13619)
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
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `struct ggml_backend_vk_context` (line 1046)
pub const VkBackendContext = struct {
    name: [64]u8 = undefined,
    name_len: usize = 0,
    device_idx: usize = 0,

    // Device reference
    device: ?*device_mod.VkDevice = null,

    // Synchronization
    fence: vk.Fence = .null_handle,
    fence_pending: bool = false,
    semaphore_idx: u32 = 0,
    event_idx: u32 = 0,

    // Compute state
    compute_ctx: ?*graph.GraphComputeContext = null,

    // Statistics
    disable_gpu: bool = false,
    submit_count: u64 = 0,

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
/// Ported from vendor/llama.cpp/ggml/include/ggml-backend.h: `struct ggml_backend_i`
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
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `struct ggml_backend_device_i` (line 14190)
pub const DeviceInterface = struct {
    get_name: ?*const fn (*VkDeviceContext) []const u8 = null,
    get_description: ?*const fn (*VkDeviceContext) []const u8 = null,
    get_memory: ?*const fn (*VkDeviceContext, *u64, *u64) void = null,
    get_type: ?*const fn (*VkDeviceContext) BackendDevType = null,
    get_props: ?*const fn (*VkDeviceContext) BackendDevProps = null,
    init_backend: ?*const fn (*VkDeviceContext, ?[]const u8) BackendError!*VkBackendContext = null,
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

/// GGML Backend API version
pub const BACKEND_API_VERSION: u32 = 1;

/// Vulkan backend name prefix
pub const VK_NAME_PREFIX = "Vulkan";

// ============================================================================
// Backend Initialization
// ============================================================================

/// Initialize Vulkan backend for a specific device
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `ggml_backend_vk_init` (line 13501)
pub fn backendVkInit(allocator: std.mem.Allocator, dev_num: usize) BackendError!*VkBackendContext {
    // Ensure instance is initialized
    if (!instance_mod.isInitialized()) {
        instance_mod.instanceInit(allocator) catch return BackendError.NotInitialized;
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

    // Set backend name
    var name_buf: [64]u8 = undefined;
    const name_slice = std.fmt.bufPrint(&name_buf, "{s}{d}", .{ VK_NAME_PREFIX, dev_num }) catch "Vulkan";
    ctx.setName(name_slice);

    // Get or create device reference
    const dev = device_init.getDevice(allocator, dev_num) catch |err| {
        std.log.err("Failed to initialize device {}: {}", .{ dev_num, err });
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
        dev.pipeline_registry.loadShaders() catch return BackendError.VulkanError;
        dev.pipeline_registry_initialized = true;
    }

    // Create a Vulkan submission context for graph compute.
    if (compute_ctx.compute_ctx == null) {
        const vkctx = context_mod.create_temporary_context(allocator, &dev.compute_queue.cmd_pool) catch return BackendError.OutOfMemory;
        compute_ctx.compute_ctx = vkctx;
        compute_ctx.owns_compute_ctx = true;
    }

    // Create a reusable fence for queue submissions so we can synchronize without
    // vkQueueWaitIdle (which can hang indefinitely on some drivers when a dispatch wedges).
    if (ctx.device) |d| {
        if (d.vkd) |vkd| {
            ctx.fence = vkd.createFence(d.device, &vk.FenceCreateInfo{ .flags = .{} }, null) catch return BackendError.VulkanError;
            ctx.fence_pending = false;
        }
    }

    // Always-on correctness guard for Q6_K quant mat-vec.
    //
    // Some driver/device combinations can produce incorrect results for subgroup-based
    // mat-vec kernels (manifesting as nonsensical logits / bad text output). We run a
    // tiny probe once per device and fall back to the base (non-subgroup) shader when
    // a mismatch is detected.
    applyMatVecQ6KGuard(ctx, allocator);

    // Optional correctness probes (self-tests).
    // These run a tiny GPU computation and compare against a CPU reference.
    // If the result is wrong, we warn and (best-effort) disable the feature for this run.
    if (env.getBool(env.Vars.FEATURE_SELF_TEST)) {
        const strict = env.getBool(env.Vars.FEATURE_SELF_TEST_STRICT);
        if (!runFeatureSelfTests(ctx, allocator)) {
            if (strict) {
                return BackendError.VulkanError;
            }
        }
    }

    // Optional runtime autotuning (best-effort; never fails init).
    // Run this *after* correctness probes so any failing self-test can disable
    // problematic features before we benchmark.
    autotune_mul_mat.autotuneMulMatThresholdsF32(dev, allocator);

    return ctx;
}

fn applyMatVecQ6KGuard(ctx: *VkBackendContext, allocator: std.mem.Allocator) void {
    const dev = ctx.device orelse return;
    if (dev.matvec_q6k_self_tested) return;
    if (env.getString("GGML_DISABLE_Q6K_MATVEC_GUARD") != null) return;

    dev.matvec_q6k_self_tested = true;

    // Ensure the active BufferContext matches this device for the duration of the probe.
    const prev_active_device_idx: ?usize = blk: {
        if (buffer_context.getGlobalContext()) |prev_ctx| break :blk prev_ctx.device.idx;
        break :blk null;
    };

    buffer_context.initGlobalContext(allocator, dev) catch return;
    if (!buffer_context.setActiveDevice(dev.idx)) return;
    defer if (prev_active_device_idx) |idx| {
        _ = buffer_context.setActiveDevice(idx);
    };

    if (selfTestMulMatVecQ6_K(ctx, allocator)) return;

    if (!dev.force_matvec_base) {
        dev.force_matvec_base = true;
        if (dev.pipeline_registry_initialized) {
            dev.pipeline_registry.clearMulMatVecDynamic();
        }

        if (selfTestMulMatVecQ6_K(ctx, allocator)) {
            std.log.warn(
                "vk: q6_k matvec mismatch detected; forcing base mul_mat_vec shaders for this run (override with GGML_DISABLE_Q6K_MATVEC_GUARD=1)",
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

fn runFeatureSelfTests(ctx: *VkBackendContext, allocator: std.mem.Allocator) bool {
    // These probes aim to catch "feature advertised but wrong" and broader
    // shader/driver correctness issues that manifest as nonsensical inference.
    var ok = true;
    ok = selfTestMulMatVecQ4_0(ctx, allocator) and ok;
    ok = selfTestMulMatVecQ6_K(ctx, allocator) and ok;
    ok = selfTestRmsNormF32(ctx, allocator) and ok;
    ok = selfTestSoftmaxF32(ctx, allocator) and ok;
    return ok;
}

fn selfTestMulMatVecQ4_0(ctx: *VkBackendContext, allocator: std.mem.Allocator) bool {
    const dev = ctx.device orelse return false;

    buffer_context.initGlobalContext(allocator, dev) catch return true;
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

    const ggml_mod = @import("../../ggml.zig");

    const ggml_ctx = ggml_mod.ggml_init(allocator, .{ .mem_size = 8 * 1024 * 1024, .no_alloc = false, .pool_allocator = null }) catch return true;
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

    const host_w = allocator.alloc(u8, row_bytes * M) catch return true;
    defer allocator.free(host_w);
    const host_w_f32 = allocator.alloc(f32, K * M) catch return true;
    defer allocator.free(host_w_f32);
    const host_x = allocator.alloc(f32, K) catch return true;
    defer allocator.free(host_x);

    for (0..K) |k| {
        host_x[k] = @as(f32, @floatFromInt(k)) * 0.001;
    }

    // Ported from vendor/llama.cpp/ggml/src/ggml-common.h: `block_q4_0`
    const BlockQ40 = extern struct {
        d: f16,
        qs: [16]u8,
    };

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

    _ = buf_ctx.allocateAndUpload(w_q) catch return true;
    _ = buf_ctx.allocateAndUpload(w_f32) catch return true;
    _ = buf_ctx.allocateAndUpload(x) catch return true;
    _ = buf_ctx.allocateForTensor(y_q) catch return true;
    _ = buf_ctx.allocateForTensor(y_f) catch return true;
    _ = buf_ctx.allocateForTensor(y_sum) catch return true;

    var cgraph = ggml_mod.ggml_cgraph.init(allocator, 32) catch return true;
    defer cgraph.deinit(allocator);
    cgraph.build_forward_expand(y_sum) catch return true;

    backendGraphCompute(ctx, @ptrCast(&cgraph)) catch {
        std.log.warn("vk feature self-test: q4_0 matvec dispatch failed; leaving integer dot product enabled", .{});
        return true;
    };

    const got_q = readTensorF32AllocAny(allocator, y_q, buf_ctx) catch return true;
    defer allocator.free(got_q);
    const got_f = readTensorF32AllocAny(allocator, y_f, buf_ctx) catch return true;
    defer allocator.free(got_f);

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
                .{ max_abs_q, env.Vars.FORCE_INTEGER_DOT_PRODUCT, env.Vars.DISABLE_INTEGER_DOT_PRODUCT },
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

fn selfTestMulMatVecQ6_K(ctx: *VkBackendContext, allocator: std.mem.Allocator) bool {
    const dev = ctx.device orelse return false;

    buffer_context.initGlobalContext(allocator, dev) catch return true;
    const prev_active_device_idx: ?usize = blk: {
        if (buffer_context.getGlobalContext()) |prev_ctx| break :blk prev_ctx.device.idx;
        break :blk null;
    };
    if (!buffer_context.setActiveDevice(dev.idx)) return true;
    defer if (prev_active_device_idx) |idx| {
        _ = buffer_context.setActiveDevice(idx);
    };
    const buf_ctx = buffer_context.getGlobalContext() orelse return true;

    const ggml_mod = @import("../../ggml.zig");

    const ggml_ctx = ggml_mod.ggml_init(allocator, .{ .mem_size = 16 * 1024 * 1024, .no_alloc = false, .pool_allocator = null }) catch return true;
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

    const host_w = allocator.alloc(u8, row_bytes * M) catch return true;
    defer allocator.free(host_w);
    const host_x = allocator.alloc(f32, K) catch return true;
    defer allocator.free(host_x);

    for (0..K) |k| {
        host_x[k] = @as(f32, @floatFromInt(k)) * 0.001;
    }

    // Ported from vendor/llama.cpp/ggml/src/ggml-common.h: `block_q6_K`
    const BlockQ6K = extern struct {
        ql: [128]u8,
        qh: [64]u8,
        scales: [16]i8,
        d: f16,
    };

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

    _ = buf_ctx.allocateAndUpload(w) catch return true;
    _ = buf_ctx.allocateAndUpload(x) catch return true;
    _ = buf_ctx.allocateForTensor(y) catch return true;

    var cgraph = ggml_mod.ggml_cgraph.init(allocator, 32) catch return true;
    defer cgraph.deinit(allocator);
    cgraph.build_forward_expand(y) catch return true;

    backendGraphCompute(ctx, @ptrCast(&cgraph)) catch {
        std.log.warn("vk feature self-test: q6_k matvec dispatch failed", .{});
        return false;
    };

    const got = readTensorF32AllocAny(allocator, y, buf_ctx) catch return true;
    defer allocator.free(got);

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

fn selfTestRmsNormF32(ctx: *VkBackendContext, allocator: std.mem.Allocator) bool {
    const dev = ctx.device orelse return false;

    buffer_context.initGlobalContext(allocator, dev) catch return true;
    const prev_active_device_idx: ?usize = blk: {
        if (buffer_context.getGlobalContext()) |prev_ctx| break :blk prev_ctx.device.idx;
        break :blk null;
    };
    if (!buffer_context.setActiveDevice(dev.idx)) return true;
    defer if (prev_active_device_idx) |idx| {
        _ = buffer_context.setActiveDevice(idx);
    };
    const buf_ctx = buffer_context.getGlobalContext() orelse return true;

    const ggml_mod = @import("../../ggml.zig");

    const ggml_ctx = ggml_mod.ggml_init(allocator, .{ .mem_size = 2 * 1024 * 1024, .no_alloc = false, .pool_allocator = null }) catch return true;
    defer ggml_mod.ggml_free(ggml_ctx);

    const N: usize = 256;
    const eps: f32 = 1e-6;

    const x = ggml_mod.ggml_new_tensor_2d(ggml_ctx, .F32, @intCast(N), 1);
    const y = ggml_mod.ggml_rms_norm(ggml_ctx, x, eps);

    defer buf_ctx.freeTensorBuffer(y);
    defer buf_ctx.freeTensorBuffer(x);

    const host_x = allocator.alloc(f32, N) catch return true;
    defer allocator.free(host_x);
    for (0..N) |i| {
        host_x[i] = @as(f32, @floatFromInt(@as(i32, @intCast(i)) - 128)) * 0.01;
    }
    x.data = @ptrCast(host_x.ptr);

    _ = buf_ctx.allocateAndUpload(x) catch return true;
    _ = buf_ctx.allocateForTensor(y) catch return true;

    var cgraph = ggml_mod.ggml_cgraph.init(allocator, 32) catch return true;
    defer cgraph.deinit(allocator);
    cgraph.build_forward_expand(y) catch return true;

    backendGraphCompute(ctx, @ptrCast(&cgraph)) catch {
        std.log.warn("vk feature self-test: rms_norm dispatch failed", .{});
        return false;
    };

    const got = readTensorF32AllocAny(allocator, y, buf_ctx) catch return false;
    defer allocator.free(got);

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

fn selfTestSoftmaxF32(ctx: *VkBackendContext, allocator: std.mem.Allocator) bool {
    const dev = ctx.device orelse return false;

    buffer_context.initGlobalContext(allocator, dev) catch return true;
    const prev_active_device_idx: ?usize = blk: {
        if (buffer_context.getGlobalContext()) |prev_ctx| break :blk prev_ctx.device.idx;
        break :blk null;
    };
    if (!buffer_context.setActiveDevice(dev.idx)) return true;
    defer if (prev_active_device_idx) |idx| {
        _ = buffer_context.setActiveDevice(idx);
    };
    const buf_ctx = buffer_context.getGlobalContext() orelse return true;

    const ggml_mod = @import("../../ggml.zig");

    const ggml_ctx = ggml_mod.ggml_init(allocator, .{ .mem_size = 2 * 1024 * 1024, .no_alloc = false, .pool_allocator = null }) catch return true;
    defer ggml_mod.ggml_free(ggml_ctx);

    const N: usize = 128;

    const x = ggml_mod.ggml_new_tensor_2d(ggml_ctx, .F32, @intCast(N), 1);
    const y = ggml_mod.ggml_soft_max(ggml_ctx, x);

    defer buf_ctx.freeTensorBuffer(y);
    defer buf_ctx.freeTensorBuffer(x);

    const host_x = allocator.alloc(f32, N) catch return true;
    defer allocator.free(host_x);
    for (0..N) |i| {
        // A shaped pattern with both positive and negative values.
        host_x[i] = @as(f32, @floatFromInt(@as(i32, @intCast(i)) - 64)) * 0.07;
    }
    x.data = @ptrCast(host_x.ptr);

    _ = buf_ctx.allocateAndUpload(x) catch return true;
    _ = buf_ctx.allocateForTensor(y) catch return true;

    var cgraph = ggml_mod.ggml_cgraph.init(allocator, 32) catch return true;
    defer cgraph.deinit(allocator);
    cgraph.build_forward_expand(y) catch return true;

    backendGraphCompute(ctx, @ptrCast(&cgraph)) catch {
        std.log.warn("vk feature self-test: softmax dispatch failed", .{});
        return false;
    };

    const got = readTensorF32AllocAny(allocator, y, buf_ctx) catch return false;
    defer allocator.free(got);

    // CPU reference softmax.
    var max_v: f32 = host_x[0];
    for (host_x[1..]) |v| {
        if (v > max_v) max_v = v;
    }

    var sum: f32 = 0;
    var ref = allocator.alloc(f32, N) catch return false;
    defer allocator.free(ref);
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
    _ = buf_ctx.allocateAndUpload(x) catch return true;

    // Re-run the same graph.
    backendGraphCompute(ctx, @ptrCast(&cgraph)) catch {
        std.log.warn("vk feature self-test: softmax edge dispatch failed", .{});
        return false;
    };

    const got_edge = readTensorF32AllocAny(allocator, y, buf_ctx) catch return false;
    defer allocator.free(got_edge);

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
    const mapped = buf.getMappedSlice() orelse return error.MapFailed;
    const base_off: usize = @intCast(buf_ctx.getTensorOffset(tensor) + @as(u64, @intCast(tensor.view_offs)));
    if (mapped.len < base_off + data_size) return error.MapFailed;

    const src_bytes = mapped[base_off .. base_off + data_size];
    @memcpy(std.mem.sliceAsBytes(result), src_bytes);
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
        const mapped = buf.getMappedSlice() orelse return error.MapFailed;
        const base_off_usize: usize = @intCast(base_off);
        if (mapped.len < base_off_usize + data_size) return error.MapFailed;
        const src_bytes = mapped[base_off_usize .. base_off_usize + data_size];
        @memcpy(std.mem.sliceAsBytes(result), src_bytes);
        return result;
    }

    try buffer.bufferRead(buf, base_off, @ptrCast(result.ptr), @intCast(data_size));
    return result;
}

/// Check if a backend is Vulkan
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `ggml_backend_is_vk` (line 13521)
pub fn isVkBackend(ctx: *const VkBackendContext) bool {
    // Check by name prefix
    const name = ctx.getName();
    return name.len >= VK_NAME_PREFIX.len and
        std.mem.eql(u8, name[0..VK_NAME_PREFIX.len], VK_NAME_PREFIX);
}

/// Free Vulkan backend
pub fn backendVkFree(allocator: std.mem.Allocator, ctx: *VkBackendContext) void {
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

    // Cleanup compute context
    if (ctx.compute_ctx) |cc| {
        cc.deinit();
        allocator.destroy(cc);
    }

    // Cleanup device reference (device is cached globally, not owned by backend)
    ctx.device = null;

    allocator.destroy(ctx);
}

// ============================================================================
// Device Enumeration
// ============================================================================

/// Get the number of available Vulkan devices
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `ggml_backend_vk_get_device_count` (line 13525)
pub fn getDeviceCount() usize {
    if (!instance.isInitialized()) {
        return 0;
    }
    return instance.getDeviceCount();
}

/// Get device description string
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `ggml_backend_vk_get_device_description` (line 13529)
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
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `ggml_backend_vk_get_device_memory` (line 13535)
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
                if (!heap.flags.device_local_bit) continue;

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
        if (heap.flags.device_local_bit) {
            total.* += heap.size;
            // Without VK_EXT_memory_budget, assume all is free
            free.* += heap.size;
        }
    }
}

/// Get device type (discrete/integrated)
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `ggml_backend_vk_get_device_type` (line 13571)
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
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `ggml_backend_vk_device_get_name` (line 13627)
fn deviceGetName(ctx: *VkDeviceContext) []const u8 {
    return ctx.getName();
}

/// Get device description
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `ggml_backend_vk_device_get_description` (line 13632)
fn deviceGetDescription(ctx: *VkDeviceContext) []const u8 {
    return ctx.getDescription();
}

/// Get device memory
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `ggml_backend_vk_device_get_memory` (line 13637)
fn deviceGetMemory(ctx: *VkDeviceContext, free: *u64, total: *u64) void {
    getDeviceMemory(ctx.device_idx, free, total);
}

/// Get device type
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `ggml_backend_vk_device_get_type` (line 13652)
fn deviceGetType(ctx: *VkDeviceContext) BackendDevType {
    if (ctx.is_integrated_gpu) {
        return .igpu;
    }
    return .gpu;
}

/// Get device properties
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `ggml_backend_vk_device_get_props` (line 13658)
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
            .async_ops = false,
            .host_buffer = true,
            .buffer_from_host_ptr = false,
            .events = false,
        },
    };
}

/// Initialize backend from device
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `ggml_backend_vk_device_init` (line 13679)
fn deviceInitBackend(ctx: *VkDeviceContext, _: ?[]const u8, allocator: std.mem.Allocator) BackendError!*VkBackendContext {
    return backendVkInit(allocator, ctx.device_idx);
}

/// Get buffer type for device
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `ggml_backend_vk_device_get_buffer_type` (line 13684)
fn deviceGetBufferType(ctx: *VkDeviceContext) ?*buffer_type.VkBufferTypeContext {
    return buffer_type.ggml_backend_vk_buffer_type(ctx.device_idx);
}

/// Get host buffer type for device
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `ggml_backend_vk_device_get_host_buffer_type` (line 13689)
fn deviceGetHostBufferType(_: *VkDeviceContext) ?*buffer_type.VkBufferTypeContext {
    return buffer_type.ggml_backend_vk_host_buffer_type();
}

/// Check if device supports a specific operation
fn deviceSupportsOpFn(ctx: *VkDeviceContext, op_ptr: *anyopaque) bool {
    const info = opFromOpaque(op_ptr) orelse return false;
    return deviceSupportsOp(ctx.device_idx, info.op);
}

/// Check if device supports a buffer type
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `ggml_backend_vk_device_supports_buft` (line 13693)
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
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `ggml_backend_vk_device_offload_op` (line 14181)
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
    .init_backend = @ptrCast(&deviceInitBackend),
    .get_buffer_type = @ptrCast(&deviceGetBufferType),
    .get_host_buffer_type = @ptrCast(&deviceGetHostBufferType),
    .supports_op = deviceSupportsOpFn,
    .supports_buft = deviceSupportsBuft,
    .offload_op = deviceOffloadOp,
};

// ============================================================================
// Operation Support
// ============================================================================

/// Unary operation types for support checking
/// Ported from vendor/llama.cpp/ggml/include/ggml.h: `enum ggml_unary_op`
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
/// Ported from vendor/llama.cpp/ggml/include/ggml.h: `enum ggml_op`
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
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `ggml_backend_vk_device_supports_op` (line 13683)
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
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `ggml_backend_vk_device_offload_op` (line 14181)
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
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: line 14255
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
    /// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `ggml_backend_vk_reg_get_name` (line 14213)
    pub fn getName(_: *const BackendRegistry) []const u8 {
        return VK_NAME_PREFIX;
    }

    /// Get device count
    /// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `ggml_backend_vk_reg_get_device_count` (line 14218)
    pub fn getDeviceCount(self: *const BackendRegistry) usize {
        if (!self.initialized) {
            return 0;
        }
        return self.devices.items.len;
    }

    /// Get device by index
    /// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `ggml_backend_vk_reg_get_device` (line 14223)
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

var multi_device_log_mutex: std.Io.Mutex = .init;
var multi_device_logged: bool = false;

/// Get or create the global Vulkan backend registry
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `ggml_backend_vk_reg` (line 14255)
pub fn getRegistry(allocator: std.mem.Allocator) !*BackendRegistry {
    std.Io.Threaded.mutexLock(&registry_mutex);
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
    std.Io.Threaded.mutexLock(&registry_mutex);
    defer std.Io.Threaded.mutexUnlock(&registry_mutex);

    if (global_registry) |reg| {
        buffer.deinitGlobalPipelinedWriteCache();
        buffer.deinitGlobalPipelinedCopyCache();
        buffer.deinitGlobalSyncTransferCache();
        buffer.deinitGlobalSyncStagingCache();
        buffer_context.deinitGlobalContext(reg.allocator);
        reg.deinit();
        global_registry = null;
    }
}

// ============================================================================
// Backend Synchronization
// ============================================================================

/// Compute a GGML computation graph on the Vulkan backend
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `ggml_backend_vk_graph_compute` (line 13025-13240)
pub fn backendGraphCompute(ctx: *VkBackendContext, cgraph_ptr: *anyopaque) BackendError!void {
    const ggml_mod = @import("../../ggml.zig");

    const trace_ops = env.getBoolValue("GGML_VK_TRACE_OPS", false);
    const trace_every: usize = env.getUsizeValue("GGML_VK_TRACE_EVERY", 1);
    // Debugging aid: force submit + queueWaitIdle frequently to pinpoint which node triggers DeviceLost.
    const sync_per_submit = env.getBoolValue("GGML_VK_SYNC_PER_SUBMIT", false);
    const sync_log = env.getBoolValue("GGML_VK_SYNC_LOG", false);
    const fence_wait_timeout_ns: u64 = env.getU64("GGML_VK_FENCE_WAIT_TIMEOUT_MS", 10_000) * 1_000_000;
    const submit_with_fence = sync_per_submit or env.getBoolValue("GGML_VK_SUBMIT_WITH_FENCE", false);

    if (ctx.compute_ctx) |compute_ctx| {
        compute_ctx.trace_ops = trace_ops;
    }

    // Cast opaque pointer to ggml_cgraph
    const cgraph: *ggml_mod.ggml_cgraph = @ptrCast(@alignCast(cgraph_ptr));

    // Detect whether the graph's tensors are distributed across multiple Vulkan devices.
    // If so, use a conservative multi-device scheduler that migrates cross-device inputs.
    {
        const n_nodes_probe: usize = @as(usize, @intCast(cgraph.graph.n_nodes));
        var saw_other_device = false;
        var i_probe: usize = 0;
        while (i_probe < n_nodes_probe) : (i_probe += 1) {
            const t = cgraph.graph.nodes[i_probe];
            if (t.op == .NONE or t.op == .VIEW or t.op == .RESHAPE) continue;
            if (t.buffer == null) continue;

            // Probe the node tensor itself.
            if (buffer_context.getTensorDeviceIdx(t)) |dev_idx| {
                if (dev_idx != ctx.device_idx) {
                    saw_other_device = true;
                    break;
                }
            }

            // Probe its inputs, since cross-device graphs often have outputs allocated
            // on the root device but inputs allocated elsewhere.
            for (t.src) |src_opt| {
                const src_t = src_opt orelse continue;
                if (src_t.buffer == null) continue;
                if (buffer_context.getTensorDeviceIdx(src_t)) |src_dev_idx| {
                    if (src_dev_idx != ctx.device_idx) {
                        saw_other_device = true;
                        break;
                    }
                }
            }

            if (saw_other_device) break;
        }

        if (saw_other_device) {
            // One-time note so users can confirm multi-device scheduling is engaged.
            // Detailed per-device submit/migration counters are available via:
            // `GGML_VK_MULTI_DEVICE_STATS_EVERY_GRAPH=1`.
            std.Io.Threaded.mutexLock(&multi_device_log_mutex);
            const should_log = !multi_device_logged;
            if (should_log) multi_device_logged = true;
            std.Io.Threaded.mutexUnlock(&multi_device_log_mutex);
            if (should_log) {
                std.log.warn(
                    "vk multi-device: graph spans multiple devices (root_device_idx={}); enable GGML_VK_MULTI_DEVICE_STATS_EVERY_GRAPH=1 for per-device stats",
                    .{ctx.device_idx},
                );
            }
            return backendGraphComputeMultiDevice(ctx, cgraph);
        }
    }

    const dev = ctx.device orelse return BackendError.NotInitialized;
    const vkd = dev.vkd orelse return BackendError.NotInitialized;
    const compute_ctx = ctx.compute_ctx orelse return BackendError.NotInitialized;
    const vkctx = compute_ctx.compute_ctx orelse return BackendError.NotInitialized;

    // Ensure the global BufferContext is aligned with the backend's device before
    // any op implementations query `buffer_context.getGlobalContext()`.
    buffer_context.initGlobalContext(compute_ctx.allocator, dev) catch return BackendError.OutOfMemory;
    _ = buffer_context.setActiveDevice(ctx.device_idx);

    // Flush any deferred zero fills from model load (KV cache/intermediates).
    if (buffer_context.getGlobalContext()) |buf_ctx| {
        buf_ctx.flushDeferredZeros() catch return BackendError.SyncFailed;
    }

    // CRITICAL: Full device sync to ensure all prior operations are complete.
    // On Intel iGPU (Mesa), cross-queue visibility requires explicit device-wide sync.
    // This is heavy but ensures correctness - can be optimized later with semaphores.
    if (env.getString("GGML_TRACE_BARRIER") != null) {
        std.debug.print("[SYNC] deviceWaitIdle at start of graph compute\n", .{});
    }
    vkd.deviceWaitIdle(dev.device) catch return BackendError.SyncFailed;

    // Reset descriptor allocator usage for this graph.
    if (dev.descriptor_pool_initialized) {
        dev.descriptor_pool.reset();
    }

    // Begin a new submission for recording.
    context_mod.ctx_begin(vkctx, dev.device, vkd) catch return BackendError.VulkanError;

    // CRITICAL: Insert a memory barrier to ensure all prior transfer queue writes
    // (e.g., token uploads via bufferWrite) are visible to compute shaders.
    // The transfer queue uses waitForFences internally, but that only ensures the
    // transfer completes - not that the data is visible across queues.
    if (vkctx.s) |submission| {
        const memory_barrier = vk.MemoryBarrier{
            .src_access_mask = .{ .transfer_write_bit = true },
            .dst_access_mask = .{ .shader_read_bit = true },
        };

        // DEBUG: Trace barrier insertion
        if (env.getString("GGML_TRACE_BARRIER") != null) {
            std.debug.print("[BARRIER] Inserting transfer->compute barrier at start of graph\n", .{});
        }

        vkd.cmdPipelineBarrier(
            submission.buffer,
            .{ .transfer_bit = true }, // srcStageMask
            .{ .compute_shader_bit = true }, // dstStageMask
            .{}, // dependencyFlags
            &.{memory_barrier}, // pMemoryBarriers
            null, // pBufferMemoryBarriers
            null, // pImageMemoryBarriers
        );
    }

    // Initialize graph compute context if needed
    compute_ctx.reset(@as(usize, @intCast(cgraph.graph.n_nodes))) catch return BackendError.OutOfMemory;

    // Node batching for submission (vendor uses 100 nodes or based on matmul bytes)
    // Debug aid: allow reducing batch size without forcing per-node synchronization.
    const nodes_per_submit: usize = if (sync_per_submit)
        1
    else
        @max(@as(usize, 1), env.getUsizeValue("GGML_VK_NODES_PER_SUBMIT", 100));
    var submitted_nodes: usize = 0;
    var has_work: bool = false;
    var i: usize = 0;

    // Minimal fusion detection (currently only multi-add).
    // Ported intent from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: fusion scanning before dispatch.
    const Tensor = ggml_mod.ggml_tensor_struct;

    // We have fused multi-add variants for 2..8 chained ADD nodes.
    // `ctx.num_additional_fused_ops` stores the number of extra ADD nodes after the first,
    // so the maximum supported value here is 7 (8 ADD nodes total).
    const max_additional_fused_ops: i32 = 7;

    const sameTensorLayout = struct {
        fn call(a: *const Tensor, b: *const Tensor) bool {
            if (a.type_ != b.type_) return false;
            if (!std.mem.eql(i64, a.dims[0..], b.dims[0..])) return false;
            if (!std.mem.eql(usize, a.strides[0..], b.strides[0..])) return false;
            return true;
        }
    }.call;

    const tensorIsUsedByOtherNode = struct {
        fn call(cgraph_: *const ggml_mod.ggml_cgraph, needle: *const Tensor, only_user_idx: usize, n_nodes_: usize) bool {
            var j: usize = 0;
            while (j < n_nodes_) : (j += 1) {
                if (j == only_user_idx) continue;
                const t = cgraph_.graph.nodes[j];
                // Ignore nodes that aren't part of compute.
                if (t.op == .NONE or t.op == .VIEW or t.op == .RESHAPE) continue;
                for (t.src) |maybe_src| {
                    if (maybe_src) |src_t| {
                        if (src_t == needle) return true;
                    }
                }
            }
            return false;
        }
    }.call;

    const detectMultiAdd = struct {
        fn call(cgraph_: *const ggml_mod.ggml_cgraph, start_idx: usize, n_nodes_: usize) i32 {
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
                if (tensorIsUsedByOtherNode(cgraph_, prev, next_idx, n_nodes_)) break;

                // Require compatible layouts between consecutive ADD results.
                if (!sameTensorLayout(prev, next)) break;

                extra += 1;
                prev = next;
            }

            return extra;
        }
    }.call;

    const detectRmsNormMul = struct {
        fn call(cgraph_: *const ggml_mod.ggml_cgraph, start_idx: usize, n_nodes_: usize) i32 {
            if (start_idx + 1 >= n_nodes_) return 0;

            const rms = cgraph_.graph.nodes[start_idx];
            if (rms.op != .RMS_NORM) return 0;
            if (rms.buffer == null) return 0;
            const rms_src0 = rms.src[0] orelse return 0;
            if (rms_src0.buffer == null) return 0;

            const mul = cgraph_.graph.nodes[start_idx + 1];
            if (mul.op != .MUL) return 0;
            if (mul.buffer == null) return 0;
            const mul_src0 = mul.src[0] orelse return 0;
            const mul_src1 = mul.src[1] orelse return 0;

            // MUL must consume the RMS_NORM output.
            if (mul_src0 != rms and mul_src1 != rms) return 0;

            // Scale tensor must exist and be backed.
            const scale = if (mul_src0 == rms) mul_src1 else mul_src0;
            if (scale.buffer == null) return 0;

            // Ensure the RMS_NORM output isn't used elsewhere.
            if (tensorIsUsedByOtherNode(cgraph_, rms, start_idx + 1, n_nodes_)) return 0;

            // Require compatible layouts between RMS and MUL output.
            if (!sameTensorLayout(rms, mul)) return 0;

            // Also require the scale tensor matches the mul output layout.
            if (!sameTensorLayout(scale, mul)) return 0;

            return 1;
        }
    }.call;

    const detectAdditionalFusedOps = struct {
        fn call(cgraph_: *const ggml_mod.ggml_cgraph, start_idx: usize, n_nodes_: usize) i32 {
            const node = cgraph_.graph.nodes[start_idx];
            return switch (node.op) {
                .ADD => detectMultiAdd(cgraph_, start_idx, n_nodes_),
                .RMS_NORM => detectRmsNormMul(cgraph_, start_idx, n_nodes_),
                else => 0,
            };
        }
    }.call;

    const n_nodes: usize = @as(usize, @intCast(cgraph.graph.n_nodes));
    while (i < n_nodes) : (i += 1) {
        const node_idx = i;

        if (trace_ops) {
            const t = cgraph.graph.nodes[node_idx];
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

        // Detect multi-add fusion opportunities for this node.
        compute_ctx.num_additional_fused_ops = detectAdditionalFusedOps(cgraph, node_idx, n_nodes);
        compute_ctx.fused_ops_write_mask = @as(u32, 1) << @as(u5, @intCast(compute_ctx.num_additional_fused_ops));

        // Check if we should submit this batch boundary
        const is_end = (i + 1 >= n_nodes);
        const reached_batch = (submitted_nodes >= nodes_per_submit);

        // Build/dispatch the node
        const enqueued = graph.buildGraph(compute_ctx, cgraph, node_idx, cgraph.graph.nodes[0], // node_begin
            0, // node_idx_begin
            is_end, // last_node
            false, // almost_ready
            reached_batch or is_end) catch |err| {
            std.debug.print("Graph build failed at node {}: {}\n", .{ i, err });
            return BackendError.GraphComputeFailed;
        };

        if (enqueued) {
            submitted_nodes += 1;
            has_work = true;
        }

        if (sync_per_submit and enqueued) {
            // Debug mode: submit and synchronize immediately after a single node's commands
            // are recorded, so the last printed node identifies the failing dispatch.
            context_mod.ctx_end(vkctx, vkd) catch return BackendError.VulkanError;
            context_mod.execute_staging_inputs(vkctx);
            if (submit_with_fence and ctx.fence != .null_handle) {
                if (ctx.fence_pending) {
                    _ = vkd.waitForFences(dev.device, &.{ctx.fence}, vk.Bool32.true, fence_wait_timeout_ns) catch |err| {
                        if (sync_log) std.debug.print("vk fence wait before reuse: {any}\n", .{err});
                        return BackendError.SyncFailed;
                    };
                    ctx.fence_pending = false;
                }
                vkd.resetFences(dev.device, &.{ctx.fence}) catch return BackendError.VulkanError;
                context_mod.submit(vkctx, ctx.fence, vkd, dev.compute_queue.queue) catch return BackendError.VulkanError;
                ctx.fence_pending = true;
            } else {
                context_mod.submit(vkctx, .null_handle, vkd, dev.compute_queue.queue) catch return BackendError.VulkanError;
            }

            if (sync_log) {
                std.debug.print("vk sync_per_submit: waiting after node {d}/{d}...\n", .{ node_idx, n_nodes });
            }
            try backendSynchronize(ctx);

            has_work = false;
            submitted_nodes = 0;

            if (!is_end) {
                context_mod.ctx_begin(vkctx, dev.device, vkd) catch return BackendError.VulkanError;
            }
        }

        // Submit at boundaries if any work recorded.
        if (!sync_per_submit and (reached_batch or is_end) and has_work) {
            context_mod.ctx_end(vkctx, vkd) catch return BackendError.VulkanError;
            context_mod.execute_staging_inputs(vkctx);
            if (submit_with_fence and ctx.fence != .null_handle) {
                if (ctx.fence_pending) {
                    _ = vkd.waitForFences(dev.device, &.{ctx.fence}, vk.Bool32.true, fence_wait_timeout_ns) catch |err| {
                        if (sync_log) std.debug.print("vk fence wait before reuse: {any}\n", .{err});
                        return BackendError.SyncFailed;
                    };
                    ctx.fence_pending = false;
                }
                vkd.resetFences(dev.device, &.{ctx.fence}) catch return BackendError.VulkanError;
                context_mod.submit(vkctx, ctx.fence, vkd, dev.compute_queue.queue) catch return BackendError.VulkanError;
                ctx.fence_pending = true;
            } else {
                context_mod.submit(vkctx, .null_handle, vkd, dev.compute_queue.queue) catch return BackendError.VulkanError;
            }

            if (sync_log) {
                std.debug.print(
                    "vk submit batch: end_node={d}/{d} submitted_nodes={d} reached_batch={} is_end={}...\n",
                    .{ node_idx, n_nodes, submitted_nodes, reached_batch, is_end },
                );
            }

            has_work = false;
            submitted_nodes = 0;

            if (!is_end) {
                context_mod.ctx_begin(vkctx, dev.device, vkd) catch return BackendError.VulkanError;
            }
        }

        // Skip additional fused ops (they're already processed)
        i += @intCast(compute_ctx.num_additional_fused_ops);
        compute_ctx.num_additional_fused_ops = 0;
        compute_ctx.fused_ops_write_mask = 0;
    }

    // End and submit any remaining recorded work (or a no-op buffer) so we don't leave
    // unsubmitted command buffers in the context.
    context_mod.ctx_end(vkctx, vkd) catch return BackendError.VulkanError;
    if (vkctx.seqs.items.len != 0) {
        context_mod.execute_staging_inputs(vkctx);
        if (submit_with_fence and ctx.fence != .null_handle) {
            if (ctx.fence_pending) {
                _ = vkd.waitForFences(dev.device, &.{ctx.fence}, vk.Bool32.true, fence_wait_timeout_ns) catch |err| {
                    if (sync_log) std.debug.print("vk fence wait before reuse: {any}\n", .{err});
                    return BackendError.SyncFailed;
                };
                ctx.fence_pending = false;
            }
            vkd.resetFences(dev.device, &.{ctx.fence}) catch return BackendError.VulkanError;
            context_mod.submit(vkctx, ctx.fence, vkd, dev.compute_queue.queue) catch return BackendError.VulkanError;
            ctx.fence_pending = true;
        } else {
            context_mod.submit(vkctx, .null_handle, vkd, dev.compute_queue.queue) catch return BackendError.VulkanError;
        }
    }

    // Final synchronization
    try backendSynchronize(ctx);

    // DEBUG: Trace outputs after graph compute
    const trace_graph_state = struct {
        var iter_count: u32 = 0;
    };
    if (env.getString("GGML_TRACE_GRAPH_OUTPUT") != null) {
        trace_graph_state.iter_count += 1;

        // Only trace first few iterations
        if (trace_graph_state.iter_count <= 5) {
            std.debug.print("\n=== Graph iteration {d} ({d} nodes) ===\n", .{ trace_graph_state.iter_count, n_nodes });

            // Find and trace key ops: GET_ROWS, RMS_NORM, MUL_MAT (first and last)
            var first_mulmat_found = false;
            for (0..n_nodes) |node_idx| {
                const t = cgraph.graph.nodes[node_idx];

                // Skip VIEW/RESHAPE ops
                if (t.op == .VIEW or t.op == .RESHAPE or t.op == .NONE) continue;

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

fn backendGraphComputeMultiDevice(root_ctx: *VkBackendContext, cgraph: *const @import("../../ggml.zig").ggml_cgraph) BackendError!void {
    const ggml_mod = @import("../../ggml.zig");
    const n_nodes: usize = @as(usize, @intCast(cgraph.graph.n_nodes));

    // Optional observability (opt-in logging). Reset at the start of a run.
    buffer_context.resetMultiDeviceStats();

    // Multi-device scheduler can block forever if a GPU submission never completes.
    // Allow opting into a finite fence wait timeout via `GGML_VK_FENCE_WAIT_TIMEOUT_MS`.
    const fence_wait_timeout_ns: u64 = blk: {
        const raw = env.getString("GGML_VK_FENCE_WAIT_TIMEOUT_MS") orelse break :blk std.math.maxInt(u64);
        const ms = std.fmt.parseInt(u64, raw[0..raw.len], 10) catch break :blk std.math.maxInt(u64);
        break :blk ms * 1_000_000;
    };

    const sched_alloc: std.mem.Allocator = blk: {
        const compute_ctx = root_ctx.compute_ctx orelse break :blk std.heap.page_allocator;
        break :blk compute_ctx.allocator;
    };

    // Map device_idx -> backend context. We reuse the provided context for its device.
    var per_device = std.AutoHashMap(usize, *VkBackendContext).init(sched_alloc);
    defer per_device.deinit();

    // Track contexts we created so we can free them.
    var owned = std.ArrayList(*VkBackendContext).empty;
    defer {
        for (owned.items) |bctx| {
            // Free any auxiliary device contexts created for this multi-device run.
            backendVkFree(sched_alloc, bctx);
        }
        owned.deinit(sched_alloc);
    }

    per_device.put(root_ctx.device_idx, root_ctx) catch return BackendError.OutOfMemory;

    const getBackend = struct {
        fn call(
            map: *std.AutoHashMap(usize, *VkBackendContext),
            owned_list: *std.ArrayList(*VkBackendContext),
            device_idx: usize,
            root: *VkBackendContext,
            allocator: std.mem.Allocator,
        ) BackendError!*VkBackendContext {
            if (map.get(device_idx)) |existing| return existing;
            if (device_idx == root.device_idx) return root;
            const bctx = try backendVkInit(allocator, device_idx);
            map.put(device_idx, bctx) catch {
                backendVkFree(allocator, bctx);
                return BackendError.OutOfMemory;
            };
            owned_list.append(allocator, bctx) catch {
                _ = map.remove(device_idx);
                backendVkFree(allocator, bctx);
                return BackendError.OutOfMemory;
            };
            return bctx;
        }
    }.call;

    const DeviceExecState = struct {
        fence: vk.Fence,
        fence_pending: bool = false,
    };

    var exec_state = std.AutoHashMap(usize, DeviceExecState).init(sched_alloc);
    defer {
        var it = exec_state.iterator();
        while (it.next()) |entry| {
            const dev_idx = entry.key_ptr.*;
            const fence = entry.value_ptr.fence;
            if (fence == .null_handle) continue;
            const dev_ctx = per_device.get(dev_idx) orelse continue;
            const dev = dev_ctx.device orelse continue;
            const vkd = dev.vkd orelse continue;
            if (dev.device != .null_handle) {
                vkd.destroyFence(dev.device, fence, null);
            }
        }
        exec_state.deinit();
    }

    const ensureDeviceFence = struct {
        fn call(states: *std.AutoHashMap(usize, DeviceExecState), backend_ctx: *VkBackendContext) BackendError!*DeviceExecState {
            const dev = backend_ctx.device orelse return BackendError.NotInitialized;
            const vkd = dev.vkd orelse return BackendError.NotInitialized;

            const gop = states.getOrPut(backend_ctx.device_idx) catch return BackendError.OutOfMemory;
            if (!gop.found_existing) {
                const fence = vkd.createFence(dev.device, &vk.FenceCreateInfo{ .flags = .{} }, null) catch return BackendError.VulkanError;
                gop.value_ptr.* = .{ .fence = fence, .fence_pending = false };
            }
            return gop.value_ptr;
        }
    }.call;

    const waitFenceIfPending = struct {
        fn call(state: *DeviceExecState, backend_ctx: *VkBackendContext, timeout_ns: u64) BackendError!void {
            if (!state.fence_pending) return;
            const dev = backend_ctx.device orelse return BackendError.NotInitialized;
            const vkd = dev.vkd orelse return BackendError.NotInitialized;
            _ = vkd.waitForFences(dev.device, &.{state.fence}, vk.Bool32.true, timeout_ns) catch |err| {
                if (err == error.Timeout) {
                    std.log.err(
                        "vk multi-device: fence wait timeout (device_idx={} timeout_ns={})",
                        .{ backend_ctx.device_idx, timeout_ns },
                    );
                    return BackendError.SyncFailed;
                }
                std.log.err(
                    "vk multi-device: fence wait failed (device_idx={} timeout_ns={}): {}",
                    .{ backend_ctx.device_idx, timeout_ns, err },
                );
                return BackendError.VulkanError;
            };
            state.fence_pending = false;
            buffer_context.flushDeferredDestroys(dev.idx);
        }
    }.call;

    const submitWithFence = struct {
        fn call(state: *DeviceExecState, backend_ctx: *VkBackendContext, timeout_ns: u64) BackendError!void {
            const dev = backend_ctx.device orelse return BackendError.NotInitialized;
            const vkd = dev.vkd orelse return BackendError.NotInitialized;
            const compute_ctx = backend_ctx.compute_ctx orelse return BackendError.NotInitialized;
            const vkctx = compute_ctx.compute_ctx orelse return BackendError.NotInitialized;

            // Reuse the fence only after prior submission completes.
            try waitFenceIfPending(state, backend_ctx, timeout_ns);
            vkd.resetFences(dev.device, &.{state.fence}) catch return BackendError.VulkanError;

            context_mod.execute_staging_inputs(vkctx);
            context_mod.submit(vkctx, state.fence, vkd, dev.compute_queue.queue) catch return BackendError.VulkanError;
            state.fence_pending = true;

            // Best-effort stats for multi-device scheduling.
            buffer_context.recordComputeSubmit(backend_ctx.device_idx);
        }
    }.call;

    var current_device: ?usize = null;
    var current_backend: ?*VkBackendContext = null;
    var submitted_nodes: usize = 0;
    var has_work: bool = false;

    // Node batching for submission (vendor uses 100 nodes or based on matmul bytes).
    //
    // In multi-device mode we currently reuse a single fence per device, so each submit
    // induces a fence wait before the next submit on that device. A small submit batch
    // size can therefore amplify CPU-side synchronization overhead and look like a
    // "hang" (very slow progress).
    //
    // Default behavior:
    // - If `GGML_VK_NODES_PER_SUBMIT` is set: honor it.
    // - Otherwise: use a large batch so typical graphs submit once per device segment.
    const nodes_per_submit: usize = blk: {
        if (env.getString("GGML_VK_NODES_PER_SUBMIT") != null) {
            break :blk @max(@as(usize, 1), env.getUsizeValue("GGML_VK_NODES_PER_SUBMIT", 100));
        }
        break :blk 4096;
    };
    const log_device_switch = env.getString("GGML_VK_LOG_DEVICE_SWITCH") != null;
    var segment_count: u64 = 0;
    var switch_count: u64 = 0;

    const Tensor = @import("../../ggml.zig").ggml_tensor_struct;
    // We have fused multi-add variants for 2..8 chained ADD nodes.
    // `ctx.num_additional_fused_ops` stores the number of extra ADD nodes after the first,
    // so the maximum supported value here is 7 (8 ADD nodes total).
    const max_additional_fused_ops: i32 = 7;

    // Precompute how many times each tensor is referenced as a source.
    // This avoids O(n^2) scans when checking whether an intermediate is used elsewhere.
    var src_use_count = std.AutoHashMap(*const Tensor, u32).init(sched_alloc);
    defer src_use_count.deinit();
    {
        var j: usize = 0;
        while (j < n_nodes) : (j += 1) {
            const node = cgraph.graph.nodes[j];
            if (node.op == .NONE or node.op == .VIEW or node.op == .RESHAPE) continue;
            for (node.src) |maybe_src| {
                const src_t = maybe_src orelse continue;
                if (src_t.buffer == null) continue;
                const gop = src_use_count.getOrPut(src_t) catch return BackendError.OutOfMemory;
                if (!gop.found_existing) gop.value_ptr.* = 0;
                gop.value_ptr.* += 1;
            }
        }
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
        fn call(counts: *const std.AutoHashMap(*const Tensor, u32), needle: *const Tensor) bool {
            return (counts.get(needle) orelse 0) > 1;
        }
    }.call;

    const detectMultiAdd = struct {
        fn call(
            cgraph_: *const @import("../../ggml.zig").ggml_cgraph,
            start_idx: usize,
            n_nodes_: usize,
            counts: *const std.AutoHashMap(*const Tensor, u32),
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

    const detectRmsNormMul = struct {
        fn call(
            cgraph_: *const @import("../../ggml.zig").ggml_cgraph,
            start_idx: usize,
            n_nodes_: usize,
            counts: *const std.AutoHashMap(*const Tensor, u32),
        ) i32 {
            if (start_idx + 1 >= n_nodes_) return 0;

            const rms = cgraph_.graph.nodes[start_idx];
            if (rms.op != .RMS_NORM) return 0;
            if (rms.buffer == null) return 0;
            const rms_src0 = rms.src[0] orelse return 0;
            if (rms_src0.buffer == null) return 0;

            const mul = cgraph_.graph.nodes[start_idx + 1];
            if (mul.op != .MUL) return 0;
            if (mul.buffer == null) return 0;
            const mul_src0 = mul.src[0] orelse return 0;
            const mul_src1 = mul.src[1] orelse return 0;

            if (mul_src0 != rms and mul_src1 != rms) return 0;

            const scale = if (mul_src0 == rms) mul_src1 else mul_src0;
            if (scale.buffer == null) return 0;
            if (tensorHasOtherUsers(counts, rms)) return 0;
            if (!sameTensorLayout(rms, mul)) return 0;
            if (!sameTensorLayout(scale, mul)) return 0;

            return 1;
        }
    }.call;

    const detectAdditionalFusedOpsSameDevice = struct {
        fn call(
            cgraph_: *const @import("../../ggml.zig").ggml_cgraph,
            start_idx: usize,
            n_nodes_: usize,
            device_idx: usize,
            allocator: std.mem.Allocator,
            counts: *const std.AutoHashMap(*const Tensor, u32),
        ) i32 {
            const node = cgraph_.graph.nodes[start_idx];
            const base_extra: i32 = switch (node.op) {
                .ADD => detectMultiAdd(cgraph_, start_idx, n_nodes_, counts),
                .RMS_NORM => detectRmsNormMul(cgraph_, start_idx, n_nodes_, counts),
                else => 0,
            };

            if (base_extra <= 0) return 0;

            // Do not fuse across device boundaries.
            var allowed: i32 = 0;
            while (allowed < base_extra) : (allowed += 1) {
                const idx: usize = start_idx + 1 + @as(usize, @intCast(allowed));
                if (idx >= n_nodes_) break;
                const t = cgraph_.graph.nodes[idx];
                const t_dev = buffer_context.getTensorDeviceIdx(t) orelse
                    buffer_context.predictDeviceForTensor(allocator, t) orelse
                    device_idx;
                if (t_dev != device_idx) break;
            }
            return allowed;
        }
    }.call;

    var i: usize = 0;
    while (i < n_nodes) : (i += 1) {
        const t = cgraph.graph.nodes[i];
        if (t.op == .NONE or t.op == .VIEW or t.op == .RESHAPE) continue;
        if (t.buffer == null) continue;

        // Device choice for the node's execution.
        //
        // Key goal (Strategy 3: Pipeline-Aware Split):
        // - prefer executing large "weight-dominated" ops (MUL_MAT/GET_ROWS) on the
        //   device that already holds the largest operand (typically a weight tensor).
        //
        // This prevents a common pathological case:
        // - graph buffers for intermediates are pre-allocated on the root device,
        //   so naively picking `dst`'s current buffer device forces us to migrate
        //   huge weight tensors cross-device every step, leaving the second GPU idle.
        //
        // Heuristic order:
        // 1) For weight-dominated ops, pick the device of the largest source buffer.
        // 2) Otherwise, if we have a known layer/name prediction, use it.
        // 3) Otherwise, prefer the first source tensor's device (reduces ping-pong).
        // 4) Otherwise, fall back to the root device.
        const pickLargestSourceDevice = struct {
            fn call(node: *const ggml_mod.ggml_tensor_struct) ?usize {
                var best_idx: ?usize = null;
                var best_bytes: u64 = 0;

                for (node.src) |src_opt| {
                    const src_t = src_opt orelse continue;
                    if (src_t.buffer == null) continue;
                    const src_dev_idx = buffer_context.getTensorDeviceIdx(src_t) orelse continue;

                    const bytes: u64 = @as(u64, @intCast(src_t.nbytes()));
                    if (bytes > best_bytes) {
                        best_bytes = bytes;
                        best_idx = src_dev_idx;
                    }
                }
                return best_idx;
            }
        }.call;

        const guessDeviceForNode = struct {
            fn call(
                allocator: std.mem.Allocator,
                node: *const ggml_mod.ggml_tensor_struct,
                current_dev: ?usize,
                root_dev: usize,
            ) usize {
                const tensorNameSlice = struct {
                    fn call(tensor: *const ggml_mod.ggml_tensor_struct) []const u8 {
                        const n = std.mem.indexOfScalar(u8, tensor.name[0..], 0) orelse tensor.name.len;
                        return tensor.name[0..n];
                    }
                }.call;

                // Default to staying on the current device to reduce ping-pong.
                const chosen: usize = current_dev orelse root_dev;

                // Prefer explicit layer assignment (by name) for pipeline-aware scheduling.
                // Use weight names when present to avoid being misled by residual tensors that
                // are still owned by the previous device.
                const pickLayerDeviceFromNames = struct {
                    fn call(inner_alloc: std.mem.Allocator, n: *const ggml_mod.ggml_tensor_struct) ?usize {
                        // 1) Prefer weights (best proxy for the layer boundary and placement).
                        for (n.src) |src_opt| {
                            const src_t = src_opt orelse continue;
                            if (src_t.buffer == null) continue;
                            const src_name = tensorNameSlice(src_t);
                            if (!std.mem.endsWith(u8, src_name, ".weight")) continue;
                            if (buffer_context.predictDeviceForTensorByName(inner_alloc, src_t)) |idx| return idx;
                        }

                        // 2) Fall back to destination name.
                        if (buffer_context.predictDeviceForTensorByName(inner_alloc, n)) |idx| return idx;

                        // 3) Finally, try any source name.
                        for (n.src) |src_opt| {
                            const src_t = src_opt orelse continue;
                            if (src_t.buffer == null) continue;
                            if (buffer_context.predictDeviceForTensorByName(inner_alloc, src_t)) |idx| return idx;
                        }

                        return null;
                    }
                }.call;

                // Weight-dominated ops: prefer executing where the largest operand (usually the weight)
                // already lives, unless layer hints say otherwise.
                if (node.op == .MUL_MAT or node.op == .GET_ROWS) {
                    if (pickLayerDeviceFromNames(allocator, node)) |idx| return idx;
                    if (pickLargestSourceDevice(node)) |idx| return idx;
                    return chosen;
                }

                if (pickLayerDeviceFromNames(allocator, node)) |idx| return idx;

                // Without a layer hint, avoid switching devices once we have started a segment.
                // This keeps whole compute "islands" together and relies on migration to bring
                // the needed sources to the active device.
                if (current_dev == null) {
                    if (buffer_context.getTensorDeviceIdx(@constCast(node))) |idx| return idx;
                    for (node.src) |src_opt| {
                        const src_t = src_opt orelse continue;
                        if (src_t.buffer == null) continue;
                        if (buffer_context.getTensorDeviceIdx(src_t)) |src_idx| return src_idx;
                    }
                }

                return chosen;
            }
        }.call;

        const node_device_idx: usize = guessDeviceForNode(sched_alloc, t, current_device, root_ctx.device_idx);
        const backend_ctx = try getBackend(&per_device, &owned, node_device_idx, root_ctx, sched_alloc);

        // Switch device segment if needed.
        if (current_device == null or current_device.? != node_device_idx) {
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
                if (has_work) {
                    const prev_dev = prev_backend.device orelse return BackendError.NotInitialized;
                    const prev_vkd = prev_dev.vkd orelse return BackendError.NotInitialized;
                    const prev_compute = prev_backend.compute_ctx orelse return BackendError.NotInitialized;
                    const prev_vkctx = prev_compute.compute_ctx orelse return BackendError.NotInitialized;

                    context_mod.ctx_end(prev_vkctx, prev_vkd) catch return BackendError.VulkanError;
                    if (prev_vkctx.seqs.items.len != 0) {
                        const prev_state = try ensureDeviceFence(&exec_state, prev_backend);
                        try submitWithFence(prev_state, prev_backend, fence_wait_timeout_ns);
                    }
                }
            }

            current_device = node_device_idx;
            current_backend = backend_ctx;
            has_work = false;
            submitted_nodes = 0;

            // Ensure the global BufferContext exists for this device before selecting it
            // as active. Registry init seeds device 0; multi-device scheduling can
            // create additional device backends lazily.
            const init_dev = backend_ctx.device orelse return BackendError.NotInitialized;
            buffer_context.initGlobalContext(sched_alloc, init_dev) catch return BackendError.OutOfMemory;

            if (!buffer_context.setActiveDevice(node_device_idx)) {
                return BackendError.DeviceNotFound;
            }

            // Flush any deferred zero fills queued on this device during model load.
            if (buffer_context.getGlobalContext()) |buf_ctx| {
                buf_ctx.flushDeferredZeros() catch return BackendError.SyncFailed;
            }

            const dev = backend_ctx.device orelse return BackendError.NotInitialized;
            const vkd = dev.vkd orelse return BackendError.NotInitialized;
            const compute_ctx = backend_ctx.compute_ctx orelse return BackendError.NotInitialized;
            const vkctx = compute_ctx.compute_ctx orelse return BackendError.NotInitialized;

            if (dev.descriptor_pool_initialized) {
                dev.descriptor_pool.reset();
            }

            context_mod.ctx_begin(vkctx, dev.device, vkd) catch return BackendError.VulkanError;
            compute_ctx.reset(n_nodes) catch return BackendError.OutOfMemory;
        }

        const active_backend = current_backend orelse return BackendError.NotInitialized;
        const dev = active_backend.device orelse return BackendError.NotInitialized;
        const vkd = dev.vkd orelse return BackendError.NotInitialized;
        const compute_ctx = active_backend.compute_ctx orelse return BackendError.NotInitialized;
        const vkctx = compute_ctx.compute_ctx orelse return BackendError.NotInitialized;

        // Enable fusion within a single-device segment only.
        compute_ctx.num_additional_fused_ops = detectAdditionalFusedOpsSameDevice(cgraph, i, n_nodes, current_device.?, sched_alloc, &src_use_count);
        compute_ctx.fused_ops_write_mask = @as(u32, 1) << @as(u5, @intCast(compute_ctx.num_additional_fused_ops));

        const fused_extra: usize = if (compute_ctx.num_additional_fused_ops <= 0)
            0
        else
            @as(usize, @intCast(compute_ctx.num_additional_fused_ops));

        // Ensure destination buffers exist on the active device for this fused group.
        // Without this, `getBufferInfo()` can return `.null_handle` and the graph
        // builder/dispatch path can fail with InvalidTensor.
        buffer_context.ensureTensorAllocatedOnDevice(compute_ctx.allocator, t, current_device.?) catch return BackendError.GraphComputeFailed;
        if (fused_extra > 0) {
            var extra_idx: usize = 0;
            while (extra_idx < fused_extra and (i + 1 + extra_idx) < n_nodes) : (extra_idx += 1) {
                const extra_t = cgraph.graph.nodes[i + 1 + extra_idx];
                if (extra_t.buffer == null) continue;
                buffer_context.ensureTensorAllocatedOnDevice(compute_ctx.allocator, extra_t, current_device.?) catch return BackendError.GraphComputeFailed;
            }
        }

        // Ensure *all* source tensors needed by this fused group exist on the active device.
        // Note: additional fused ops (e.g. multi-add chain, rms_norm+mul) can reference
        // extra sources not present in the base node's `t.src`.
        var to_ensure = std.ArrayList(*Tensor).empty;
        defer to_ensure.deinit(sched_alloc);

        var fuse_node_idx: usize = 0;
        while (fuse_node_idx <= fused_extra and (i + fuse_node_idx) < n_nodes) : (fuse_node_idx += 1) {
            const node_t = cgraph.graph.nodes[i + fuse_node_idx];
            if (node_t.buffer == null) continue;

            for (node_t.src) |src_opt| {
                const src_t = src_opt orelse continue;
                // Some graph inputs are still CPU-backed (`buffer == null`) but have a
                // host pointer (`data != null`) and must be uploaded before use.
                if (src_t.buffer == null and src_t.data == null) continue;

                if (buffer_context.getTensorDeviceIdx(src_t)) |src_dev_idx| {
                    if (src_dev_idx != current_device.?) {
                        // If we're about to read data produced on another device, ensure its
                        // most recent submission has completed before host-staged migration.
                        if (per_device.get(src_dev_idx)) |producer_backend| {
                            const producer_state = try ensureDeviceFence(&exec_state, producer_backend);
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
                if (!seen) to_ensure.append(sched_alloc, src_t) catch return BackendError.OutOfMemory;
            }
        }

        // Batch host->device uploads for this fused group (weights, small constants).
        // Tensors without host pointers are migrated individually (device->host->device).
        buffer_context.ensureTensorsOnDeviceBatch(compute_ctx.allocator, to_ensure.items, current_device.?) catch return BackendError.GraphComputeFailed;

        // CRITICAL: Insert a memory barrier after tensor uploads to ensure all transfer
        // queue writes are visible to compute shaders. This is needed because
        // ensureTensorOnDevice uses the transfer queue, but compute dispatches use
        // the compute queue.
        if (vkctx.s) |submission| {
            const memory_barrier = vk.MemoryBarrier{
                .src_access_mask = .{ .transfer_write_bit = true },
                .dst_access_mask = .{ .shader_read_bit = true },
            };
            vkd.cmdPipelineBarrier(
                submission.buffer,
                .{ .transfer_bit = true }, // srcStageMask
                .{ .compute_shader_bit = true }, // dstStageMask
                .{}, // dependencyFlags
                &.{memory_barrier}, // pMemoryBarriers
                null, // pBufferMemoryBarriers
                null, // pImageMemoryBarriers
            );
        }

        const is_end = (i + 1 >= n_nodes);
        const reached_batch = (submitted_nodes >= nodes_per_submit);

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
            std.debug.print("Multi-device graph build failed at node {}: {}\n", .{ i, err });
            return BackendError.GraphComputeFailed;
        };

        if (enqueued) {
            // Best-effort: mark the *written* tensor as produced on the active device.
            //
            // For fused groups (e.g. multi-add, rms_norm+mul), we only consider the last op
            // output as "written" (see `fused_ops_write_mask`). Marking the wrong tensor as
            // authoritative can cause `getTensorDeviceIdx()` to prefer a stale copy on another
            // device, which then leads to incorrect host-staged migrations and wrong logits.
            const write_mask = compute_ctx.fused_ops_write_mask;
            const write_rel_idx: usize = if (write_mask != 0) @intCast(@ctz(write_mask)) else 0;
            const out_idx = i + write_rel_idx;
            const out_t = if (out_idx < n_nodes) cgraph.graph.nodes[out_idx] else t;
            buffer_context.setTensorOwner(out_t, current_device.?);
            submitted_nodes += 1;
            has_work = true;
        }

        if ((reached_batch or is_end) and has_work) {
            context_mod.ctx_end(vkctx, vkd) catch return BackendError.VulkanError;
            const st = try ensureDeviceFence(&exec_state, active_backend);
            try submitWithFence(st, active_backend, fence_wait_timeout_ns);

            has_work = false;
            submitted_nodes = 0;

            if (!is_end) {
                context_mod.ctx_begin(vkctx, dev.device, vkd) catch return BackendError.VulkanError;
            }
        }

        // Skip additional fused ops (they're already processed)
        i += @intCast(compute_ctx.num_additional_fused_ops);
        compute_ctx.num_additional_fused_ops = 0;
        compute_ctx.fused_ops_write_mask = 0;
    }

    // Wait for all devices' last submissions to complete (no queue-idle).
    {
        var it = exec_state.iterator();
        while (it.next()) |entry| {
            const dev_idx = entry.key_ptr.*;
            const st = entry.value_ptr;
            if (!st.fence_pending) continue;
            const bctx = per_device.get(dev_idx) orelse continue;
            try waitFenceIfPending(st, bctx, fence_wait_timeout_ns);
        }
    }

    // Command pools can accumulate command buffers across large graphs; reset after all
    // in-flight work completes to avoid unbounded growth.
    {
        var it = per_device.iterator();
        while (it.next()) |entry| {
            const bctx = entry.value_ptr.*;
            const dev = bctx.device orelse continue;
            const vkd = dev.vkd orelse continue;
            context_mod.queue_command_pools_cleanup(dev, vkd) catch return BackendError.SyncFailed;
        }
    }

    if (log_device_switch) {
        std.log.info("vk multi-device: segments={} device_switches={}", .{ segment_count, switch_count });
    }

    // Emit summary stats if enabled.
    // Default-on in tests; opt-in for normal runs to avoid spamming benchmarks.
    if (env.getBoolValue("GGML_VK_MULTI_DEVICE_STATS_EVERY_GRAPH", builtin.is_test)) {
        buffer_context.logMultiDeviceStatsIfEnabled();
    }

    // Restore the root device as active to keep legacy callers stable.
    _ = buffer_context.setActiveDevice(root_ctx.device_idx);
}

/// Synchronize backend - wait for all pending operations
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `ggml_backend_vk_synchronize` (line 13461)
pub fn backendSynchronize(ctx: *VkBackendContext) BackendError!void {
    const dev = ctx.device orelse return BackendError.NotInitialized;

    const vkd = dev.vkd orelse return BackendError.NotInitialized;

    const sync_log = env.getBoolValue("GGML_VK_SYNC_LOG", false);
    const maybe_vkctx: ?*context_mod.VkContext = blk: {
        if (ctx.compute_ctx) |compute_ctx| break :blk compute_ctx.compute_ctx;
        break :blk null;
    };

    // Prefer fence waits when we have an in-flight submission tracked by `ctx.fence`.
    // This avoids vkQueueWaitIdle, which can hang indefinitely when a dispatch wedges.
    if (ctx.fence != .null_handle and ctx.fence_pending) {
        const fence_wait_timeout_ns: u64 = env.getU64("GGML_VK_FENCE_WAIT_TIMEOUT_MS", 10_000) * 1_000_000;
        if (sync_log) {
            std.debug.print("vk waitForFences: begin timeout_ms={d}\n", .{fence_wait_timeout_ns / 1_000_000});
        }
        _ = vkd.waitForFences(dev.device, &.{ctx.fence}, vk.Bool32.true, fence_wait_timeout_ns) catch |err| {
            if (sync_log) {
                std.debug.print("vk waitForFences: failed {any}\n", .{err});
            }
            return BackendError.SyncFailed;
        };
        ctx.fence_pending = false;
        if (sync_log) {
            std.debug.print("vk waitForFences: done\n", .{});
        }
        if (maybe_vkctx) |vkctx| {
            context_mod.execute_staging_output_memcpys(vkctx);
        }
        buffer_context.flushDeferredDestroys(dev.idx);
        context_mod.queue_command_pools_cleanup(dev, vkd) catch return BackendError.SyncFailed;
        return;
    }

    // Prefer queue-scoped waits (narrower than vkDeviceWaitIdle).
    if (dev.compute_queue.queue != .null_handle) {
        if (sync_log) {
            std.debug.print("vk queueWaitIdle(compute): begin\n", .{});
        }
        vkd.queueWaitIdle(dev.compute_queue.queue) catch return BackendError.SyncFailed;
        if (sync_log) {
            std.debug.print("vk queueWaitIdle(compute): done\n", .{});
        }
        if (!dev.single_queue and dev.transfer_queue.queue != .null_handle) {
            if (sync_log) {
                std.debug.print("vk queueWaitIdle(transfer): begin\n", .{});
            }
            vkd.queueWaitIdle(dev.transfer_queue.queue) catch return BackendError.SyncFailed;
            if (sync_log) {
                std.debug.print("vk queueWaitIdle(transfer): done\n", .{});
            }
        }
        if (maybe_vkctx) |vkctx| {
            context_mod.execute_staging_output_memcpys(vkctx);
        }
        buffer_context.flushDeferredDestroys(dev.idx);
        context_mod.queue_command_pools_cleanup(dev, vkd) catch return BackendError.SyncFailed;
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

test "BackendDevType values" {
    try std.testing.expectEqual(@as(u32, 0), @intFromEnum(BackendDevType.cpu));
    try std.testing.expectEqual(@as(u32, 1), @intFromEnum(BackendDevType.gpu));
    try std.testing.expectEqual(@as(u32, 2), @intFromEnum(BackendDevType.igpu));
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
