const std = @import("std");
const bt = @import("../../../backend_types.zig");
const constants = @import("../core/constants.zig");
const buffer = @import("buffer.zig");
const device_mod = @import("../device/device.zig");
const env = @import("../env.zig");
const vk_mod = @import("../core/vk.zig");
const vk = vk_mod.vk;

// =============================================================================
// Buffer Context
// =============================================================================

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: struct ggml_backend_vk_buffer_context (lines 1782-1795)
// Holds the GPU buffer and device reference for a GGML buffer.
pub const VkBufferContext = struct {
    device: *device_mod.VkDevice, // Device that owns this buffer
    dev_buffer: *buffer.VkBuffer, // The actual Vulkan buffer
    name: []const u8, // Buffer name for debugging
    allocator: std.mem.Allocator, // Allocator used to create this context

    pub fn deinit(self: *VkBufferContext) void {
        buffer.destroyBuffer(self.allocator, self.dev_buffer);
        self.allocator.destroy(self);
    }
};

// =============================================================================
// Buffer Type Context
// =============================================================================

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: struct ggml_backend_vk_buffer_type_context (lines 175-178)
// Diff: device is ?*device_mod.VkDevice instead of vk_device (C++ shared_ptr)
pub const VkBufferTypeContext = struct {
    name: []const u8, // std::string name in C++
    device: ?*device_mod.VkDevice, // vk_device in C++ (shared_ptr<vk_device_struct>)
};

pub var device_buffer_type_context = VkBufferTypeContext{ .name = "Vulkan", .device = null };
pub var host_buffer_type_context = VkBufferTypeContext{ .name = "Vulkan_Host", .device = null };

// =============================================================================
// Buffer Type Interface Functions
// =============================================================================

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: ggml_backend_vk_buffer_type_name (line 12352)
pub fn ggml_backend_vk_buffer_type_name(buft: bt.ggml_backend_buffer_type_t) []const u8 {
    _ = buft;
    return device_buffer_type_context.name;
}

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: ggml_backend_vk_buffer_type_alloc_buffer (lines 12358-12372)
// Allocates a device-local Vulkan buffer for GGML tensor storage.
pub fn ggml_backend_vk_buffer_type_alloc_buffer(buft: bt.ggml_backend_buffer_type_t, size: usize) ?*VkBufferContext {
    _ = buft;

    const dev = device_buffer_type_context.device orelse {
        std.log.warn("ggml_backend_vk_buffer_type_alloc_buffer: No device set in buffer type context", .{});
        return null;
    };

    // Allocate the device buffer
    const dev_buffer = buffer.createBufferDevice(dev.allocator, dev, @intCast(size)) catch |err| {
        std.log.warn("ggml_backend_vk_buffer_type_alloc_buffer: Failed to create buffer: {}", .{err});
        return null;
    };

    // Correctness: Vulkan does not guarantee freshly allocated memory is zeroed.
    // Several graph paths (notably sparse KV-cache writes) rely on unwritten regions behaving
    // as zero; ensure deterministic behavior by clearing buffers on allocation.
    //
    // Opt-out: set `GGML_VK_DISABLE_ALLOC_ZERO=1` for performance experiments.
    if (env.getString("GGML_VK_DISABLE_ALLOC_ZERO") == null) {
        buffer.bufferMemset(dev_buffer, 0, 0, @intCast(size)) catch {};
    }

    // Allocate the buffer context
    const ctx = dev.allocator.create(VkBufferContext) catch {
        buffer.destroyBuffer(dev.allocator, dev_buffer);
        std.log.warn("ggml_backend_vk_buffer_type_alloc_buffer: Failed to allocate buffer context", .{});
        return null;
    };

    ctx.* = VkBufferContext{
        .device = dev,
        .dev_buffer = dev_buffer,
        .name = device_buffer_type_context.name,
        .allocator = dev.allocator,
    };

    return ctx;
}

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: ggml_backend_vk_buffer_type_get_alignment (line 12374)
// Returns the minimum storage buffer offset alignment from device properties.
pub fn ggml_backend_vk_buffer_type_get_alignment(buft: bt.ggml_backend_buffer_type_t) usize {
    _ = buft;
    const dev = device_buffer_type_context.device orelse return 1;
    return @intCast(dev.properties.limits.min_storage_buffer_offset_alignment);
}

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: ggml_backend_vk_buffer_type_get_max_size (line 12379)
// Returns the maximum suballocation block size.
pub fn ggml_backend_vk_buffer_type_get_max_size(buft: bt.ggml_backend_buffer_type_t) usize {
    _ = buft;
    const dev = device_buffer_type_context.device orelse return constants.GGML_VK_MAX_NODES;
    return @intCast(dev.suballocation_block_size);
}

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: ggml_backend_vk_buffer_type_get_alloc_size
pub fn ggml_backend_vk_buffer_type_get_alloc_size(buft: bt.ggml_backend_buffer_type_t, tensor: ?*const u8) usize {
    _ = buft;
    const raw_tensor = tensor orelse return 0;

    const ggml_types = @import("../../../types.zig");
    const tensor_mod = @import("../../../tensor.zig");
    const ggml_tensor = tensor_mod.Tensor(
        ggml_types.GGML_MAX_DIMS,
        ggml_types.GGML_MAX_SRC,
        ggml_types.GGML_MAX_OP_PARAMS,
        ggml_types.GGML_MAX_NAME,
    );

    const t: *const ggml_tensor = @ptrCast(@alignCast(raw_tensor));
    return @constCast(t).nbytes();
}

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: host buffer helpers (stubs)
pub fn ggml_backend_vk_host_buffer_type_name(buft: bt.ggml_backend_buffer_type_t) []const u8 {
    _ = buft;
    return host_buffer_type_context.name;
}

pub fn ggml_backend_vk_host_buffer_name(buf: bt.ggml_backend_buffer_t) []const u8 {
    _ = buf;
    return "Vulkan_Host";
}

pub fn ggml_backend_vk_host_buffer_free_buffer(buf: bt.ggml_backend_buffer_t) void {
    if (buf == null) return;
    const ctx = @as(*VkHostBufferContext, @ptrCast(buf));
    ctx.deinit();
}

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: ggml_backend_vk_host_buffer_type_alloc_buffer (lines 12419-12438)
// Allocates a host-visible Vulkan buffer for CPU-GPU data transfer.
pub fn ggml_backend_vk_host_buffer_type_alloc_buffer(buft: bt.ggml_backend_buffer_type_t, size: usize) ?*VkHostBufferContext {
    _ = buft;

    const dev = host_buffer_type_context.device orelse device_buffer_type_context.device orelse {
        std.log.warn("ggml_backend_vk_host_buffer_type_alloc_buffer: No device set in buffer type context", .{});
        return null;
    };

    // Add 32 bytes padding like CPU buffer type does
    const padded_size = size + 32;

    // Create host-visible buffer with coherent memory
    const host_buffer = buffer.createStagingBuffer(dev.allocator, dev, @intCast(padded_size)) catch |err| {
        std.log.warn("ggml_vulkan: Failed to allocate pinned memory: {}", .{err});
        // Fallback to CPU allocation (best-effort)
        const cpu_ptr = std.heap.page_allocator.alloc(u8, padded_size) catch |alloc_err| {
            std.log.warn("ggml_vulkan: CPU fallback alloc failed: {}", .{alloc_err});
            return null;
        };

        const ctx_cpu = dev.allocator.create(VkHostBufferContext) catch {
            std.heap.page_allocator.free(cpu_ptr);
            std.log.warn("ggml_backend_vk_host_buffer_type_alloc_buffer: Failed to allocate context", .{});
            return null;
        };

        ctx_cpu.* = VkHostBufferContext{
            .device = dev,
            .host_buffer = null,
            .ptr = cpu_ptr.ptr,
            .size = padded_size,
            .allocator = std.heap.page_allocator,
        };

        return ctx_cpu;
    };

    // Ensure we got host-visible memory
    if (!host_buffer.isHostVisible()) {
        std.log.warn("ggml_vulkan: Failed to allocate {} bytes of pinned memory (not host visible)", .{padded_size});
        buffer.destroyBuffer(dev.allocator, host_buffer);
        return null;
    }

    // Allocate context
    const ctx = dev.allocator.create(VkHostBufferContext) catch {
        buffer.destroyBuffer(dev.allocator, host_buffer);
        std.log.warn("ggml_backend_vk_host_buffer_type_alloc_buffer: Failed to allocate context", .{});
        return null;
    };

    ctx.* = VkHostBufferContext{
        .device = dev,
        .host_buffer = host_buffer,
        .ptr = host_buffer.ptr,
        .size = padded_size,
        .allocator = dev.allocator,
    };

    return ctx;
}

// Host buffer context - holds a pinned memory buffer
pub const VkHostBufferContext = struct {
    device: *device_mod.VkDevice,
    host_buffer: ?*buffer.VkBuffer,
    ptr: ?[*]u8,
    size: usize,
    allocator: std.mem.Allocator,

    pub fn deinit(self: *VkHostBufferContext) void {
        if (self.host_buffer) |hb| {
            buffer.destroyBuffer(self.allocator, hb);
        } else if (self.ptr) |p| {
            // Freed via allocator used to allocate CPU fallback
            self.allocator.free(p[0..self.size]);
        }
        self.allocator.destroy(self);
    }
};

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: ggml_backend_vk_host_buffer_type_get_alignment (line 12445)
// Returns the minimum memory map alignment from device properties.
pub fn ggml_backend_vk_host_buffer_type_get_alignment(buft: bt.ggml_backend_buffer_type_t) usize {
    _ = buft;
    const dev = host_buffer_type_context.device orelse device_buffer_type_context.device orelse return 1;
    return @intCast(dev.properties.limits.min_memory_map_alignment);
}

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: ggml_backend_vk_host_buffer_type_get_max_size (line 12450)
// Returns the maximum suballocation block size.
pub fn ggml_backend_vk_host_buffer_type_get_max_size(buft: bt.ggml_backend_buffer_type_t) usize {
    _ = buft;
    const dev = host_buffer_type_context.device orelse device_buffer_type_context.device orelse return constants.GGML_VK_MAX_NODES;
    return @intCast(dev.suballocation_block_size);
}

// =============================================================================
// Buffer Type Getters
// =============================================================================

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: ggml_backend_vk_buffer_type (line 12385)
// Returns the buffer type for a given device index.
// Note: In vendor code, this returns &dev->buffer_type which is stored in device.
// This implementation returns the global device buffer type context if a device is set.
pub fn ggml_backend_vk_buffer_type(dev_num: usize) ?*VkBufferTypeContext {
    // Prefer device-specific context when the device exists.
    const dev = device_mod.getDevice(dev_num) orelse return null;

    // If the global context wasn't initialized for this device, point it at the device.
    if (device_buffer_type_context.device == null or device_buffer_type_context.device != dev) {
        device_buffer_type_context.device = dev;
    }

    return &device_buffer_type_context;
}

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: ggml_backend_vk_host_buffer_type (line 12456)
// Returns the host buffer type (shared across all devices).
pub fn ggml_backend_vk_host_buffer_type() ?*VkBufferTypeContext {
    if (host_buffer_type_context.device != null or device_buffer_type_context.device != null) {
        return &host_buffer_type_context;
    }
    return null;
}

// =============================================================================
// Device Context Initialization
// =============================================================================

/// Set the device for buffer type contexts. Call this after device initialization.
pub fn setDevice(dev: *device_mod.VkDevice) void {
    device_buffer_type_context.device = dev;
    host_buffer_type_context.device = dev;
}

// =============================================================================
// Buffer Interface Functions
// =============================================================================

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: ggml_backend_vk_buffer_free_buffer (line 12270)
// Frees a Vulkan buffer and its context.
pub fn ggml_backend_vk_buffer_free_buffer(ctx: *VkBufferContext) void {
    ctx.deinit();
}

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: ggml_backend_vk_buffer_get_tensor (line 12307)
// Reads tensor data from GPU buffer to host memory.
// Parameters:
//   ctx: Buffer context
//   tensor_offset: Byte offset of tensor data in buffer (from vk_tensor_offset + view_offs)
//   data: Destination host pointer
//   offset: Additional byte offset within tensor data
//   size: Number of bytes to read
pub fn ggml_backend_vk_buffer_get_tensor(
    ctx: *VkBufferContext,
    tensor_offset: u64,
    data: [*]u8,
    offset: u64,
    size: u64,
) !void {
    try buffer.bufferRead(ctx.dev_buffer, tensor_offset + offset, data, size);
}

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: ggml_backend_vk_buffer_set_tensor (line 12298)
// Writes tensor data from host memory to GPU buffer.
// Parameters:
//   ctx: Buffer context
//   tensor_offset: Byte offset of tensor data in buffer (from vk_tensor_offset + view_offs)
//   data: Source host pointer
//   offset: Additional byte offset within tensor data
//   size: Number of bytes to write
pub fn ggml_backend_vk_buffer_set_tensor(
    ctx: *VkBufferContext,
    tensor_offset: u64,
    data: [*]const u8,
    offset: u64,
    size: u64,
) !void {
    try buffer.bufferWrite(ctx.dev_buffer, tensor_offset + offset, data, size);
}

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: ggml_backend_vk_buffer_memset_tensor (line 12289)
// Sets tensor memory to a specific byte value.
// Parameters:
//   ctx: Buffer context
//   tensor_offset: Byte offset of tensor data in buffer
//   value: Byte value to set
//   offset: Additional byte offset within tensor data
//   size: Number of bytes to set
pub fn ggml_backend_vk_buffer_memset_tensor(
    ctx: *VkBufferContext,
    tensor_offset: u64,
    value: u8,
    offset: u64,
    size: u64,
) !void {
    // Expand byte value to u32 pattern (0x01010101 * value)
    const val32: u32 = @as(u32, value) * 0x01010101;
    try buffer.bufferMemset(ctx.dev_buffer, tensor_offset + offset, val32, size);
}

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: ggml_backend_vk_buffer_clear (line 12332)
// Clears entire buffer to a specific byte value.
pub fn ggml_backend_vk_buffer_clear(ctx: *VkBufferContext, value: u8) !void {
    const val32: u32 = @as(u32, value) * 0x01010101;
    try buffer.bufferMemset(ctx.dev_buffer, 0, val32, ctx.dev_buffer.size);
}

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: ggml_backend_vk_buffer_cpy_tensor (line 12317)
// Copies tensor data between two Vulkan buffers.
// Returns true if copy was performed, false if source is not a Vulkan buffer.
pub fn ggml_backend_vk_buffer_cpy_tensor(
    dst_ctx: *VkBufferContext,
    dst_offset: u64,
    src_ctx: *VkBufferContext,
    src_offset: u64,
    size: u64,
) !void {
    try buffer.bufferCopy(dst_ctx.dev_buffer, dst_offset, src_ctx.dev_buffer, src_offset, size);
}

// ============================================================================
// Tests
// ============================================================================

fn resetBufferTypeContexts() void {
    device_buffer_type_context = .{ .name = "Vulkan", .device = null };
    host_buffer_type_context = .{ .name = "Vulkan_Host", .device = null };
}

fn makeTestDevice() device_mod.VkDevice {
    var dev = device_mod.VkDevice.init(std.testing.allocator, 0);
    dev.properties = std.mem.zeroes(vk.PhysicalDeviceProperties);
    dev.properties.limits.min_storage_buffer_offset_alignment = 256;
    dev.properties.limits.min_memory_map_alignment = 64;
    dev.suballocation_block_size = 4096;
    return dev;
}

test "buffer_type: context names stay stable" {
    try std.testing.expectEqualStrings("Vulkan", device_buffer_type_context.name);
    try std.testing.expectEqualStrings("Vulkan_Host", host_buffer_type_context.name);
}

test "buffer_type: host buffer name is static" {
    // This function should return a static string regardless of input
    try std.testing.expectEqualStrings("Vulkan_Host", ggml_backend_vk_host_buffer_name(@ptrFromInt(0x1000)));
}

test "buffer_type: helpers fall back without device" {
    resetBufferTypeContexts();
    defer resetBufferTypeContexts();

    const dummy_buft: bt.ggml_backend_buffer_type_t = @ptrFromInt(0x1);
    const ggml = @import("../../../ggml.zig");

    var tensor = ggml.ggml_tensor_struct{
        .type_ = .F32,
        .buffer = null,
        .dims = .{ 4, 2, 1, 1 },
        .strides = .{ 4, 16, 32, 32 },
        .op = .NONE,
        .op_params = std.mem.zeroes([ggml.GGML_MAX_OP_PARAMS / @sizeOf(i32)]i32),
        .flags = 0,
        .src = std.mem.zeroes([ggml.GGML_MAX_SRC]?*ggml.ggml_tensor_struct),
        .view_src = null,
        .view_offs = 0,
        .data = null,
        .name = std.mem.zeroes([ggml.GGML_MAX_NAME]u8),
        .extra = null,
        .padding = std.mem.zeroes([8]u8),
    };

    try std.testing.expectEqual(@as(usize, 1), ggml_backend_vk_buffer_type_get_alignment(dummy_buft));
    try std.testing.expectEqual(@as(usize, constants.GGML_VK_MAX_NODES), ggml_backend_vk_buffer_type_get_max_size(dummy_buft));
    try std.testing.expectEqual(@as(usize, 1), ggml_backend_vk_host_buffer_type_get_alignment(dummy_buft));
    try std.testing.expectEqual(@as(usize, constants.GGML_VK_MAX_NODES), ggml_backend_vk_host_buffer_type_get_max_size(dummy_buft));
    try std.testing.expectEqual(@as(usize, 0), ggml_backend_vk_buffer_type_get_alloc_size(dummy_buft, null));
    try std.testing.expectEqual(tensor.nbytes(), ggml_backend_vk_buffer_type_get_alloc_size(dummy_buft, @ptrCast(&tensor)));
    try std.testing.expect(ggml_backend_vk_host_buffer_type() == null);
    try std.testing.expect(ggml_backend_vk_buffer_type_alloc_buffer(dummy_buft, 128) == null);
    try std.testing.expect(ggml_backend_vk_host_buffer_type_alloc_buffer(dummy_buft, 128) == null);
}

test "buffer_type: setDevice updates shared contexts and limits" {
    resetBufferTypeContexts();
    defer resetBufferTypeContexts();

    const dummy_buft: bt.ggml_backend_buffer_type_t = @ptrFromInt(0x1);
    var dev = makeTestDevice();

    setDevice(&dev);

    try std.testing.expect(device_buffer_type_context.device == &dev);
    try std.testing.expect(host_buffer_type_context.device == &dev);
    try std.testing.expect(ggml_backend_vk_host_buffer_type().? == &host_buffer_type_context);
    try std.testing.expectEqual(@as(usize, 256), ggml_backend_vk_buffer_type_get_alignment(dummy_buft));
    try std.testing.expectEqual(@as(usize, 4096), ggml_backend_vk_buffer_type_get_max_size(dummy_buft));
    try std.testing.expectEqual(@as(usize, 64), ggml_backend_vk_host_buffer_type_get_alignment(dummy_buft));
    try std.testing.expectEqual(@as(usize, 4096), ggml_backend_vk_host_buffer_type_get_max_size(dummy_buft));
}
