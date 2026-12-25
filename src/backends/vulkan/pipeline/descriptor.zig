// Vulkan descriptor set management for compute shaders

const std = @import("std");
const buffer = @import("../memory/buffer.zig");
const vk_mod = @import("../core/vk.zig");
const vk = vk_mod.vk;

// =============================================================================
// Constants
// =============================================================================

pub const VK_DEVICE_DESCRIPTOR_POOL_SIZE: u32 = 256;

pub const MAX_PARAMETER_COUNT: u32 = 12;

// Max number of adds that can be fused without exceeding MAX_PARAMETER_COUNT
pub const MAX_FUSED_ADDS: u32 = MAX_PARAMETER_COUNT - 3;

// =============================================================================
// Descriptor Type (re-export from vulkan-zig)
// =============================================================================

// Use vulkan-zig's DescriptorType directly
pub const DescriptorType = vk.DescriptorType;

// =============================================================================
// Shader Stage Flags (re-export from vulkan-zig)
// =============================================================================

// Use vulkan-zig's ShaderStageFlags directly
pub const ShaderStageFlags = vk.ShaderStageFlags;

// =============================================================================
// Descriptor Set Layout Binding (re-export from vulkan-zig)
// =============================================================================

// Use vulkan-zig's DescriptorSetLayoutBinding directly
pub const DescriptorSetLayoutBinding = vk.DescriptorSetLayoutBinding;

// =============================================================================
// Descriptor Set Layout
// =============================================================================

// Represents a descriptor set layout for compute shaders.
// ggml uses a fixed layout with MAX_PARAMETER_COUNT storage buffer bindings.
pub const DescriptorSetLayout = struct {
    // Vulkan handle
    layout: vk.DescriptorSetLayout = .null_handle,

    // Bindings (fixed for ggml)
    bindings: [MAX_PARAMETER_COUNT]vk.DescriptorSetLayoutBinding = undefined,
    binding_count: u32 = 0,

    // Initialize with default ggml layout (all storage buffers for compute)
    pub fn initGgmlDefault() DescriptorSetLayout {
        var dsl = DescriptorSetLayout{};
        for (0..MAX_PARAMETER_COUNT) |i| {
            dsl.bindings[i] = .{
                .binding = @intCast(i),
                .descriptor_type = .storage_buffer,
                .descriptor_count = 1,
                .stage_flags = .{ .compute = true },
                .p_immutable_samplers = null,
            };
        }
        dsl.binding_count = MAX_PARAMETER_COUNT;
        return dsl;
    }

    // Create with specific binding count
    pub fn initWithCount(count: u32) DescriptorSetLayout {
        var dsl = DescriptorSetLayout{};
        const actual_count = @min(count, MAX_PARAMETER_COUNT);
        for (0..actual_count) |i| {
            dsl.bindings[i] = .{
                .binding = @intCast(i),
                .descriptor_type = .storage_buffer,
                .descriptor_count = 1,
                .stage_flags = .{ .compute = true },
                .p_immutable_samplers = null,
            };
        }
        dsl.binding_count = actual_count;
        return dsl;
    }

    // Create the Vulkan descriptor set layout object
    pub fn create(self: *DescriptorSetLayout, vkd: vk.DeviceWrapper, device: vk.Device) !void {
        const create_info = vk.DescriptorSetLayoutCreateInfo{
            .flags = .{},
            .binding_count = self.binding_count,
            .p_bindings = &self.bindings,
        };
        self.layout = try vkd.createDescriptorSetLayout(device, &create_info, null);
    }

    // Destroy the Vulkan descriptor set layout object
    pub fn destroy(self: *DescriptorSetLayout, vkd: vk.DeviceWrapper, device: vk.Device) void {
        if (self.layout != .null_handle) {
            vkd.destroyDescriptorSetLayout(device, self.layout, null);
            self.layout = .null_handle;
        }
    }
};

// =============================================================================
// Descriptor Pool Size (re-export from vulkan-zig)
// =============================================================================

pub const DescriptorPoolSize = vk.DescriptorPoolSize;

// =============================================================================
// Descriptor Pool
// =============================================================================

// Manages a pool of descriptor sets for allocation.
pub const DescriptorPool = struct {
    // Vulkan handle
    pool: vk.DescriptorPool = .null_handle,

    // Pool capacity
    max_sets: u32 = VK_DEVICE_DESCRIPTOR_POOL_SIZE,
    allocated_sets: u32 = 0,

    // Check if pool has capacity for more sets
    pub fn hasCapacity(self: *const DescriptorPool, count: u32) bool {
        return self.allocated_sets + count <= self.max_sets;
    }

    // Get remaining capacity
    pub fn remainingCapacity(self: *const DescriptorPool) u32 {
        return self.max_sets - self.allocated_sets;
    }

    // Create the Vulkan descriptor pool
    pub fn create(vkd: vk.DeviceWrapper, device: vk.Device) !DescriptorPool {
        const pool_size = vk.DescriptorPoolSize{
            .type = .storage_buffer,
            .descriptor_count = MAX_PARAMETER_COUNT * VK_DEVICE_DESCRIPTOR_POOL_SIZE,
        };
        const create_info = vk.DescriptorPoolCreateInfo{
            .flags = .{},
            .max_sets = VK_DEVICE_DESCRIPTOR_POOL_SIZE,
            .pool_size_count = 1,
            .p_pool_sizes = @ptrCast(&pool_size),
        };
        const pool = try vkd.createDescriptorPool(device, &create_info, null);
        return DescriptorPool{
            .pool = pool,
            .max_sets = VK_DEVICE_DESCRIPTOR_POOL_SIZE,
            .allocated_sets = 0,
        };
    }

    // Destroy the Vulkan descriptor pool
    pub fn destroy(self: *DescriptorPool, vkd: vk.DeviceWrapper, device: vk.Device) void {
        if (self.pool != .null_handle) {
            vkd.destroyDescriptorPool(device, self.pool, null);
            self.pool = .null_handle;
        }
    }
};

// =============================================================================
// Descriptor Buffer Info (re-export from vulkan-zig)
// =============================================================================

pub const DescriptorBufferInfo = vk.DescriptorBufferInfo;

const dummy_descriptor_image_info = [_]vk.DescriptorImageInfo{std.mem.zeroes(vk.DescriptorImageInfo)};
const dummy_descriptor_texel_view = [_]vk.BufferView{.null_handle};

// Helper functions for creating DescriptorBufferInfo
pub fn bufferInfoFromVkBuffer(buf: vk.Buffer, offset: u64, size: u64) DescriptorBufferInfo {
    return DescriptorBufferInfo{
        .buffer = buf,
        .offset = offset,
        .range = if (size == 0) vk.WHOLE_SIZE else size,
    };
}

pub fn bufferInfoFromSubbuffer(sub: *const buffer.VkSubbuffer) DescriptorBufferInfo {
    return DescriptorBufferInfo{
        .buffer = if (sub.buffer) |b| b.buffer else .null_handle,
        .offset = sub.offset,
        .range = sub.size,
    };
}

// =============================================================================
// Write Descriptor Set (re-export from vulkan-zig)
// =============================================================================

pub const WriteDescriptorSet = vk.WriteDescriptorSet;

// =============================================================================
// Descriptor Set Allocator
// =============================================================================

// Manages multiple descriptor pools for dynamic allocation.
pub const DescriptorSetAllocator = struct {
    // Pool management
    pools: std.ArrayList(DescriptorPool),

    // Allocated descriptor sets (handles)
    sets: std.ArrayList(vk.DescriptorSet),

    // Current allocation index for dispatch
    set_idx: usize = 0,

    // Layout for all sets (Vulkan handle)
    dsl: vk.DescriptorSetLayout = .null_handle,

    // Whether the allocator owns `dsl` and should destroy it in deinit.
    owns_dsl: bool = true,

    // Device dispatch table for Vulkan calls
    vkd: ?vk.DeviceWrapper = null,

    // Device handle
    device: vk.Device = .null_handle,

    allocator: std.mem.Allocator,

    pub fn init(alloc: std.mem.Allocator, vkd: vk.DeviceWrapper, device: vk.Device) !DescriptorSetAllocator {
        var dsa = DescriptorSetAllocator{
            .pools = std.ArrayList(DescriptorPool).empty,
            .sets = std.ArrayList(vk.DescriptorSet).empty,
            .vkd = vkd,
            .device = device,
            .allocator = alloc,
        };
        // Create default descriptor set layout
        var layout = DescriptorSetLayout.initGgmlDefault();
        try layout.create(vkd, device);
        dsa.dsl = layout.layout;
        dsa.owns_dsl = true;
        return dsa;
    }

    /// Initialize allocator using an externally-owned descriptor set layout.
    /// This matches vendor behavior where all pipelines share one fixed layout.
    pub fn initWithLayout(
        alloc: std.mem.Allocator,
        vkd: vk.DeviceWrapper,
        device: vk.Device,
        dsl: vk.DescriptorSetLayout,
    ) !DescriptorSetAllocator {
        return DescriptorSetAllocator{
            .pools = std.ArrayList(DescriptorPool).empty,
            .sets = std.ArrayList(vk.DescriptorSet).empty,
            .vkd = vkd,
            .device = device,
            .dsl = dsl,
            .owns_dsl = false,
            .allocator = alloc,
        };
    }

    pub fn deinit(self: *DescriptorSetAllocator) void {
        if (self.vkd) |vkd| {
            // Destroy all descriptor pools (this frees all allocated sets)
            for (self.pools.items) |*pool| {
                pool.destroy(vkd, self.device);
            }
            // Destroy the descriptor set layout
            if (self.owns_dsl and self.dsl != .null_handle) {
                vkd.destroyDescriptorSetLayout(self.device, self.dsl, null);
                self.dsl = .null_handle;
            }
        }
        self.pools.deinit(self.allocator);
        self.sets.deinit(self.allocator);
    }

    // Ensures at least `count` descriptor sets are available.
    pub fn ensureCapacity(self: *DescriptorSetAllocator, count: u32) !void {
        const vkd = self.vkd orelse return error.DeviceNotInitialized;
        const current_count: u32 = @intCast(self.sets.items.len);
        if (current_count >= count) {
            return; // Already have enough
        }

        // Reserve host bookkeeping before allocating any Vulkan descriptor sets.
        // Otherwise an ArrayList OOM after vkAllocateDescriptorSets succeeds leaves
        // live sets in a pool that the allocator no longer accounts for.
        try self.sets.ensureTotalCapacity(self.allocator, count);

        var to_alloc = count - current_count;
        var pool_remaining = VK_DEVICE_DESCRIPTOR_POOL_SIZE - (current_count % VK_DEVICE_DESCRIPTOR_POOL_SIZE);
        var pool_idx = current_count / VK_DEVICE_DESCRIPTOR_POOL_SIZE;

        while (to_alloc > 0) {
            const alloc_count = @min(pool_remaining, to_alloc);
            to_alloc -= alloc_count;
            pool_remaining = VK_DEVICE_DESCRIPTOR_POOL_SIZE;

            // Create new pool if needed
            if (pool_idx >= self.pools.items.len) {
                // Reserve before vkCreateDescriptorPool so OOM cannot orphan a pool.
                try self.pools.ensureUnusedCapacity(self.allocator, 1);
                const new_pool = try DescriptorPool.create(vkd, self.device);
                self.pools.appendAssumeCapacity(new_pool);
            }

            // Allocate descriptor sets from pool
            const pool = self.pools.items[pool_idx];

            // Create layouts array - all using the same layout
            var layouts: [VK_DEVICE_DESCRIPTOR_POOL_SIZE]vk.DescriptorSetLayout = undefined;
            for (0..alloc_count) |i| {
                layouts[i] = self.dsl;
            }

            const alloc_info = vk.DescriptorSetAllocateInfo{
                .descriptor_pool = pool.pool,
                .descriptor_set_count = alloc_count,
                .p_set_layouts = &layouts,
            };

            // Allocate sets in batches
            var new_sets: [VK_DEVICE_DESCRIPTOR_POOL_SIZE]vk.DescriptorSet = undefined;
            try vkd.allocateDescriptorSets(self.device, &alloc_info, &new_sets);

            // Append allocated sets
            for (0..alloc_count) |i| {
                self.sets.appendAssumeCapacity(new_sets[i]);
            }

            // Update pool allocation count
            self.pools.items[pool_idx].allocated_sets += alloc_count;

            pool_idx += 1;
        }
    }

    // Get next descriptor set for dispatch
    pub fn getNext(self: *DescriptorSetAllocator) !vk.DescriptorSet {
        if (self.set_idx >= self.sets.items.len) {
            // Need more sets - grow by 50% as in vendor
            const needed = @max(3 * self.sets.items.len / 2, self.set_idx + 1);
            try self.ensureCapacity(@intCast(needed));
        }

        const set = self.sets.items[self.set_idx];
        self.set_idx += 1;
        return set;
    }

    // Reset for new frame/graph
    pub fn reset(self: *DescriptorSetAllocator) void {
        self.set_idx = 0;
    }

    // Get total allocated count
    pub fn getAllocatedCount(self: *const DescriptorSetAllocator) usize {
        return self.sets.items.len;
    }

    // Get current usage count
    pub fn getUsageCount(self: *const DescriptorSetAllocator) usize {
        return self.set_idx;
    }
};

// =============================================================================
// Descriptor Set Update Helper
// =============================================================================

// Helper to build and execute descriptor set updates.
pub const DescriptorSetUpdater = struct {
    buffer_infos: [MAX_PARAMETER_COUNT]vk.DescriptorBufferInfo = undefined,
    buffer_count: u32 = 0,
    vkd: ?vk.DeviceWrapper = null,
    device: vk.Device = .null_handle,

    pub fn init(vkd: vk.DeviceWrapper, device: vk.Device) DescriptorSetUpdater {
        return DescriptorSetUpdater{ .vkd = vkd, .device = device };
    }

    pub fn reset(self: *DescriptorSetUpdater) void {
        self.buffer_count = 0;
    }

    // Add a buffer binding with vk.Buffer handle
    pub fn addBuffer(self: *DescriptorSetUpdater, buf: vk.Buffer, offset: u64, size: u64) !void {
        if (self.buffer_count >= MAX_PARAMETER_COUNT) {
            return error.TooManyBindings;
        }
        self.buffer_infos[self.buffer_count] = bufferInfoFromVkBuffer(buf, offset, size);
        self.buffer_count += 1;
    }

    // Add a subbuffer binding
    pub fn addSubbuffer(self: *DescriptorSetUpdater, sub: *const buffer.VkSubbuffer) !void {
        if (self.buffer_count >= MAX_PARAMETER_COUNT) {
            return error.TooManyBindings;
        }
        self.buffer_infos[self.buffer_count] = bufferInfoFromSubbuffer(sub);
        self.buffer_count += 1;
    }

    // Build WriteDescriptorSet for update
    pub fn buildWrite(self: *const DescriptorSetUpdater, dst_set: vk.DescriptorSet, parameter_count: u32) vk.WriteDescriptorSet {
        return vk.WriteDescriptorSet{
            .dst_set = dst_set,
            .dst_binding = 0,
            .dst_array_element = 0,
            .descriptor_count = parameter_count,
            .descriptor_type = .storage_buffer,
            .p_image_info = @ptrCast(&dummy_descriptor_image_info),
            .p_buffer_info = &self.buffer_infos,
            .p_texel_buffer_view = @ptrCast(&dummy_descriptor_texel_view),
        };
    }

    // Execute update
    pub fn update(self: *const DescriptorSetUpdater, dst_set: vk.DescriptorSet, parameter_count: u32) !void {
        const vkd = self.vkd orelse return error.DeviceNotInitialized;
        if (self.device == .null_handle) return error.DeviceNotInitialized;
        try validateDescriptorSetUpdate(dst_set, self.buffer_count, parameter_count);
        if (parameter_count == 0) return;
        const write = self.buildWrite(dst_set, parameter_count);
        vkd.updateDescriptorSets(self.device, &.{write}, null);
    }
};

fn validateDescriptorSetUpdate(
    dst_set: vk.DescriptorSet,
    buffer_count: u32,
    parameter_count: u32,
) error{ InvalidDescriptorSet, DescriptorCountMismatch, TooManyBindings }!void {
    if (dst_set == .null_handle) return error.InvalidDescriptorSet;
    if (buffer_count > MAX_PARAMETER_COUNT or parameter_count > MAX_PARAMETER_COUNT) return error.TooManyBindings;
    if (buffer_count != parameter_count) return error.DescriptorCountMismatch;
}

// =============================================================================
// Pipeline Bind Point (re-export from vulkan-zig)
// =============================================================================

pub const PipelineBindPoint = vk.PipelineBindPoint;

// =============================================================================
// Command Buffer Helpers
// =============================================================================

// Record bindDescriptorSets command
pub fn cmdBindDescriptorSets(
    cmd_buf: vk.CommandBuffer,
    vkd: vk.DeviceWrapper,
    bind_point: vk.PipelineBindPoint,
    pipeline_layout: vk.PipelineLayout,
    first_set: u32,
    descriptor_sets: []const vk.DescriptorSet,
) void {
    vkd.cmdBindDescriptorSets(
        cmd_buf,
        bind_point,
        pipeline_layout,
        first_set,
        descriptor_sets,
        null,
    );
}

// =============================================================================
// Tests
// =============================================================================

test "DescriptorSetLayout.initGgmlDefault" {
    const layout = DescriptorSetLayout.initGgmlDefault();
    try std.testing.expectEqual(MAX_PARAMETER_COUNT, layout.binding_count);

    // Check first binding
    try std.testing.expectEqual(@as(u32, 0), layout.bindings[0].binding);
    try std.testing.expectEqual(DescriptorType.storage_buffer, layout.bindings[0].descriptor_type);
    try std.testing.expect(layout.bindings[0].stage_flags.compute);

    // Check last binding
    try std.testing.expectEqual(MAX_PARAMETER_COUNT - 1, layout.bindings[MAX_PARAMETER_COUNT - 1].binding);
}

test "descriptor: initWithCount clamps requested binding count" {
    const layout = DescriptorSetLayout.initWithCount(MAX_PARAMETER_COUNT + 5);

    try std.testing.expectEqual(MAX_PARAMETER_COUNT, layout.binding_count);
    try std.testing.expectEqual(@as(u32, 0), layout.bindings[0].binding);
    try std.testing.expectEqual(MAX_PARAMETER_COUNT - 1, layout.bindings[MAX_PARAMETER_COUNT - 1].binding);
    try std.testing.expect(layout.bindings[MAX_PARAMETER_COUNT - 1].stage_flags.compute);
}

test "DescriptorPool capacity" {
    var pool = DescriptorPool{
        .pool = .null_handle,
        .max_sets = VK_DEVICE_DESCRIPTOR_POOL_SIZE,
        .allocated_sets = 0,
    };
    try std.testing.expectEqual(VK_DEVICE_DESCRIPTOR_POOL_SIZE, pool.max_sets);
    try std.testing.expectEqual(@as(u32, 0), pool.allocated_sets);
    try std.testing.expect(pool.hasCapacity(100));
    try std.testing.expectEqual(VK_DEVICE_DESCRIPTOR_POOL_SIZE, pool.remainingCapacity());
}

test "DescriptorBufferInfo helper" {
    const info = bufferInfoFromVkBuffer(.null_handle, 100, 512);
    try std.testing.expectEqual(@as(u64, 100), info.offset);
    try std.testing.expectEqual(@as(u64, 512), info.range);
}

test "DescriptorBufferInfo helper uses WHOLE_SIZE for zero range" {
    const info = bufferInfoFromVkBuffer(@fromBackingInt(@intCast(1)), 24, 0);
    try std.testing.expectEqual(@as(u64, 24), info.offset);
    try std.testing.expectEqual(vk.WHOLE_SIZE, info.range);
}

test "DescriptorSetUpdater" {
    // Can't fully test without Vulkan device, just test structure
    const updater = DescriptorSetUpdater{};
    try std.testing.expectEqual(@as(u32, 0), updater.buffer_count);
}

test "DescriptorSetUpdater tracks bindings and reset" {
    var updater = DescriptorSetUpdater{};

    const fake_buffer: vk.Buffer = @fromBackingInt(@intCast(1));
    try updater.addBuffer(fake_buffer, 64, 0);

    var backing = buffer.VkBuffer{
        .buffer = @fromBackingInt(@intCast(2)),
        .size = 4096,
    };
    const sub = buffer.VkSubbuffer{
        .buffer = &backing,
        .offset = 96,
        .size = 128,
    };
    try updater.addSubbuffer(&sub);

    try std.testing.expectEqual(@as(u32, 2), updater.buffer_count);
    try std.testing.expectEqual(fake_buffer, updater.buffer_infos[0].buffer);
    try std.testing.expectEqual(@as(u64, 64), updater.buffer_infos[0].offset);
    try std.testing.expectEqual(vk.WHOLE_SIZE, updater.buffer_infos[0].range);
    try std.testing.expectEqual(backing.buffer, updater.buffer_infos[1].buffer);
    try std.testing.expectEqual(@as(u64, 96), updater.buffer_infos[1].offset);
    try std.testing.expectEqual(@as(u64, 128), updater.buffer_infos[1].range);

    const write = updater.buildWrite(@fromBackingInt(@intCast(3)), updater.buffer_count);
    try std.testing.expectEqual(@as(u32, 2), write.descriptor_count);
    try std.testing.expectEqual(vk.DescriptorType.storage_buffer, write.descriptor_type);

    updater.reset();
    try std.testing.expectEqual(@as(u32, 0), updater.buffer_count);
}

test "DescriptorSetUpdater rejects overflow" {
    var updater = DescriptorSetUpdater{};

    for (0..MAX_PARAMETER_COUNT) |i| {
        try updater.addBuffer(@fromBackingInt(@intCast(i + 1)), 0, 16);
    }

    try std.testing.expectEqual(MAX_PARAMETER_COUNT, updater.buffer_count);
    try std.testing.expectError(error.TooManyBindings, updater.addBuffer(@fromBackingInt(@intCast(255)), 0, 16));
}

test "descriptor: updater validates set and binding count" {
    const valid_set: vk.DescriptorSet = @fromBackingInt(@intCast(5));
    try std.testing.expectError(
        error.InvalidDescriptorSet,
        validateDescriptorSetUpdate(.null_handle, 0, 0),
    );
    try std.testing.expectError(
        error.DescriptorCountMismatch,
        validateDescriptorSetUpdate(valid_set, 1, 2),
    );
    try std.testing.expectError(
        error.TooManyBindings,
        validateDescriptorSetUpdate(valid_set, MAX_PARAMETER_COUNT + 1, MAX_PARAMETER_COUNT + 1),
    );
    try validateDescriptorSetUpdate(valid_set, 2, 2);
}

test "DescriptorSetUpdater update rejects an uninitialized wrapper" {
    const updater = DescriptorSetUpdater{};
    try std.testing.expectError(error.DeviceNotInitialized, updater.update(.null_handle, 0));
}

test "DescriptorSetAllocator requires initialized device wrapper" {
    const allocator = std.testing.allocator;

    var dsa = DescriptorSetAllocator{
        .pools = std.ArrayList(DescriptorPool).empty,
        .sets = std.ArrayList(vk.DescriptorSet).empty,
        .allocator = allocator,
    };
    defer dsa.deinit();

    try std.testing.expectError(error.DeviceNotInitialized, dsa.ensureCapacity(1));
    try std.testing.expectError(error.DeviceNotInitialized, dsa.getNext());
}

test "descriptor: allocator usage counters reset with cursor" {
    const allocator = std.testing.allocator;

    var dsa = DescriptorSetAllocator{
        .pools = std.ArrayList(DescriptorPool).empty,
        .sets = std.ArrayList(vk.DescriptorSet).empty,
        .allocator = allocator,
    };
    defer dsa.deinit();

    try dsa.sets.append(allocator, @fromBackingInt(@intCast(11)));
    try dsa.sets.append(allocator, @fromBackingInt(@intCast(12)));

    try std.testing.expectEqual(@as(usize, 2), dsa.getAllocatedCount());
    try std.testing.expectEqual(@as(usize, 0), dsa.getUsageCount());

    try std.testing.expectEqual(@as(vk.DescriptorSet, @fromBackingInt(@intCast(11))), try dsa.getNext());
    try std.testing.expectEqual(@as(usize, 1), dsa.getUsageCount());

    dsa.reset();
    try std.testing.expectEqual(@as(usize, 0), dsa.getUsageCount());
    try std.testing.expectEqual(@as(vk.DescriptorSet, @fromBackingInt(@intCast(11))), try dsa.getNext());
}
