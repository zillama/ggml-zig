const std = @import("std");
const backend_mod = @import("../backend.zig");

// =============================================================================
// Public Module Exports - DDD Structure
// =============================================================================
// Organized by domain: core, device, memory, pipeline, compute
// Access types via namespace: e.g., vulkan.device.device, vulkan.memory.buffer

// Core domain - fundamental types & bindings
pub const constants = @import("vulkan/core/constants.zig");
pub const context = @import("vulkan/core/context.zig");
pub const vk = @import("vulkan/core/vk.zig");
pub const env = @import("vulkan/env.zig");

// Device management domain
pub const instance = @import("vulkan/device/instance.zig");
pub const device = @import("vulkan/device/device.zig");
pub const device_init = @import("vulkan/device/device_init.zig");
pub const queue = @import("vulkan/device/queue.zig");

// Memory management domain
pub const buffer = @import("vulkan/memory/buffer.zig");
pub const buffer_type = @import("vulkan/memory/buffer_type.zig");
pub const buffer_context = @import("vulkan/memory/buffer_context.zig");
pub const memory = @import("vulkan/memory/memory.zig");
pub const transfer = @import("vulkan/memory/transfer.zig");

// Pipeline & shader domain
pub const pipeline = @import("vulkan/pipeline/pipeline.zig");
pub const pipeline_registry = @import("vulkan/pipeline/pipeline_registry.zig");
pub const shader = @import("vulkan/pipeline/shader.zig");
pub const descriptor = @import("vulkan/pipeline/descriptor.zig");
pub const push_constants = @import("vulkan/pipeline/push_constants.zig");

// Compute domain
pub const graph = @import("vulkan/compute/graph.zig");
pub const dispatch = @import("vulkan/compute/dispatch.zig");
pub const fusion = @import("vulkan/compute/fusion.zig");
pub const ops = @import("vulkan/compute/ops.zig");
pub const op_impl = @import("vulkan/compute/ops/index.zig"); // Re-exports all operations and helpers

// Backend initialization and device management
pub const backend = @import("vulkan/backend.zig");

// Utilities
pub const utils = @import("vulkan/utils.zig");

// =============================================================================
// Backend Registration
// =============================================================================

// Ported from vendor/llama.cpp/ggml/src/ggml-backend-impl.h: struct ggml_backend_reg_i
const LocalBackendRegIface = struct {
    get_name: fn (reg: *LocalBackendReg) []const u8,
    get_device_count: fn (reg: *LocalBackendReg) usize,
    get_device: fn (reg: *LocalBackendReg, device: usize) ?*anyopaque,
    get_proc_address: ?fn (reg: *LocalBackendReg, name: [*c]const u8) ?*anyopaque,
};

// Ported from vendor/llama.cpp/ggml/src/ggml-backend-impl.h: struct ggml_backend_reg
const LocalBackendReg = struct {
    api_version: i32,
    iface: LocalBackendRegIface,
    context: ?*anyopaque,
};

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: static ggml_backend_reg reg
const VK_REG = LocalBackendReg{
    .api_version = constants.API_VERSION,
    .iface = LocalBackendRegIface{
        .get_name = ggml_backend_vk_reg_get_name,
        .get_device_count = ggml_backend_vk_reg_get_device_count,
        .get_device = ggml_backend_vk_reg_get_device,
        .get_proc_address = null,
    },
    .context = null,
};

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: ggml_backend_vk_reg_get_name
fn ggml_backend_vk_reg_get_name(reg: *LocalBackendReg) []const u8 {
    _ = reg;
    return constants.VK_NAME;
}

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: ggml_backend_vk_reg_get_device_count
fn ggml_backend_vk_reg_get_device_count(reg: *LocalBackendReg) usize {
    _ = reg;
    return device.getDeviceCount();
}

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: ggml_backend_vk_reg_get_device
fn ggml_backend_vk_reg_get_device(reg: *LocalBackendReg, device_idx: usize) ?*anyopaque {
    _ = reg;
    if (device.getDevice(device_idx)) |dev| {
        return @ptrCast(dev);
    }
    return null;
}

pub fn backend_name() []const u8 {
    return constants.VK_NAME;
}

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: ggml_backend_vk_reg
pub fn ggml_backend_vk_reg() *const LocalBackendReg {
    return &VK_REG;
}

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: registration logic
pub fn register(allocator: std.mem.Allocator) !void {
    _ = allocator;
    const reg_ptr = @constCast(ggml_backend_vk_reg());
    const handle: *anyopaque = @ptrCast(reg_ptr);
    try backend_mod.registerBackend("vulkan", handle);
}

// =============================================================================
// Backend API for Graph Execution
// =============================================================================

const BackendContext = backend.VkBackendContext;
const BackendError = backend.BackendError;
const ComputeStatus = enum { success, failure };

var global_backend: ?*BackendContext = null;

/// Backend wrapper for graph execution
pub const VulkanBackend = struct {
    ctx: *BackendContext,

    pub fn alloc_graph(self: *VulkanBackend, cgraph: *anyopaque) !bool {
        // For now, assume allocation succeeds
        // In a full implementation, this would allocate device buffers for all tensors in the graph
        _ = self;
        _ = cgraph;
        return true;
    }

    pub fn graph_compute(self: *VulkanBackend, cgraph: *anyopaque) !ComputeStatus {
        try backend.backendGraphCompute(self.ctx, cgraph);
        return .success;
    }

    pub fn synchronize(self: *VulkanBackend) !void {
        // Wait for all GPU operations to complete
        _ = self;
        // TODO: Implement device synchronization
    }
};

pub fn getBackend() !*VulkanBackend {
    if (global_backend) |backend_ctx| {
        // Create wrapper
        const allocator = std.heap.page_allocator;
        const wrapper = try allocator.create(VulkanBackend);
        wrapper.* = VulkanBackend{ .ctx = backend_ctx };
        return wrapper;
    }

    // Create backend context
    const allocator = std.heap.page_allocator;
    const backend_ctx = try backend.backendVkInit(allocator, 0); // Use device 0
    global_backend = backend_ctx;

    // Create wrapper
    const wrapper = try allocator.create(VulkanBackend);
    wrapper.* = VulkanBackend{ .ctx = backend_ctx };
    return wrapper;
}

pub fn freeBackend() void {
    if (global_backend) |b| {
        const allocator = std.heap.page_allocator;
        allocator.destroy(b);
        global_backend = null;
    }
}
