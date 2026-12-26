// Per-device slab sub-allocator for Vulkan VkBuffer memory.
// Reduces vkAllocateMemory calls, avoids maxMemoryAllocationCount exhaustion,
// and keeps host-visible mappings persistent per slab while coalescing frees.

const std = @import("std");
const vk_mod = @import("../core/vk.zig");
const vk = vk_mod.vk;

pub const FreeRange = struct {
    offset: u64,
    size: u64,
};

/// Sorted, coalescing byte-range allocator (pure Zig, no Vulkan handles).
pub const RangePool = struct {
    ranges: std.ArrayList(FreeRange) = .empty,

    pub fn init(allocator: std.mem.Allocator, total_size: u64) !RangePool {
        var pool = RangePool{};
        if (total_size > 0) {
            try pool.ranges.append(allocator, .{ .offset = 0, .size = total_size });
        }
        return pool;
    }

    pub fn deinit(self: *RangePool, allocator: std.mem.Allocator) void {
        self.ranges.deinit(allocator);
    }

    pub fn allocate(self: *RangePool, allocator: std.mem.Allocator, size: u64, alignment: u64) !?u64 {
        if (size == 0) return null;
        const align_val: u64 = @max(1, alignment);

        for (self.ranges.items, 0..) |r, idx| {
            const aligned_off = alignUp(r.offset, align_val) orelse continue;
            const pad = aligned_off - r.offset;
            if (pad >= r.size) continue;
            const avail = r.size - pad;
            if (avail < size) continue;

            const alloc_end = std.math.add(u64, aligned_off, size) catch continue;
            const range_end = r.offset + r.size;
            const suffix_size = range_end - alloc_end;

            if (pad > 0 and suffix_size > 0) {
                self.ranges.items[idx] = .{ .offset = r.offset, .size = pad };
                try self.ranges.insert(allocator, idx + 1, .{ .offset = alloc_end, .size = suffix_size });
            } else if (pad > 0) {
                self.ranges.items[idx] = .{ .offset = r.offset, .size = pad };
            } else if (suffix_size > 0) {
                self.ranges.items[idx] = .{ .offset = alloc_end, .size = suffix_size };
            } else {
                _ = self.ranges.orderedRemove(idx);
            }
            return aligned_off;
        }
        return null;
    }

    pub fn free(self: *RangePool, allocator: std.mem.Allocator, offset: u64, size: u64) !void {
        if (size == 0) return;
        const end = std.math.add(u64, offset, size) catch return error.Overflow;

        var insert_idx: usize = 0;
        while (insert_idx < self.ranges.items.len and self.ranges.items[insert_idx].offset < offset) : (insert_idx += 1) {}

        var merged_off = offset;
        var merged_end = end;
        var merged_prev = false;

        if (insert_idx > 0) {
            const prev = &self.ranges.items[insert_idx - 1];
            const prev_end = prev.offset + prev.size;
            if (prev_end == merged_off) {
                merged_off = prev.offset;
                prev.size = merged_end - merged_off;
                insert_idx -= 1;
                merged_prev = true;
            }
        }

        if (!merged_prev) {
            try self.ranges.insert(allocator, insert_idx, .{ .offset = merged_off, .size = merged_end - merged_off });
        }

        while (insert_idx + 1 < self.ranges.items.len) {
            const next = self.ranges.items[insert_idx + 1];
            if (merged_end == next.offset) {
                merged_end = next.offset + next.size;
                self.ranges.items[insert_idx].size = merged_end - merged_off;
                _ = self.ranges.orderedRemove(insert_idx + 1);
            } else {
                break;
            }
        }
    }
};

pub const Allocation = struct {
    slab_id: u64,
    device_memory: vk.DeviceMemory,
    offset: u64,
    size: u64,
    mapped_ptr: ?[*]u8,
};

pub const Slab = struct {
    id: u64,
    memory_type_index: u32,
    host_visible: bool,
    device_memory: vk.DeviceMemory,
    size: u64,
    mapped_ptr: ?[*]u8,
    free_list: RangePool,
    live_allocs: usize,
};

pub const SuballocError = error{
    DeviceLost,
};

const default_initial_slab_bytes: u64 = 16 * 1024 * 1024;
const min_retry_slab_bytes: u64 = 4 * 1024 * 1024;
pub const HeapBudgetSource = struct {
    vki: ?vk_mod.InstanceWrapper = null,
    physical_device: vk.PhysicalDevice = .null_handle,
    memory_budget_supported: bool = false,
    heap_index: u32 = 0,

    fn queryFreeBytes(self: HeapBudgetSource) ?u64 {
        if (!self.memory_budget_supported or self.physical_device == .null_handle) return null;
        const vki = self.vki orelse return null;

        var mem_props2: vk.PhysicalDeviceMemoryProperties2 = std.mem.zeroes(vk.PhysicalDeviceMemoryProperties2);
        mem_props2.s_type = .physical_device_memory_properties_2;
        var membudget_props: vk.PhysicalDeviceMemoryBudgetPropertiesEXT = std.mem.zeroes(vk.PhysicalDeviceMemoryBudgetPropertiesEXT);
        membudget_props.s_type = .physical_device_memory_budget_properties_ext;
        mem_props2.p_next = &membudget_props;

        if (vki.dispatch.vkGetPhysicalDeviceMemoryProperties2) |f| {
            f(self.physical_device, &mem_props2);
        } else if (vki.dispatch.vkGetPhysicalDeviceMemoryProperties2KHR) |f| {
            f(self.physical_device, &mem_props2);
        } else {
            return null;
        }

        const idx: usize = @intCast(self.heap_index);
        if (idx >= mem_props2.memory_properties.memory_heap_count or idx >= membudget_props.heap_budget.len) {
            return null;
        }
        const budget = membudget_props.heap_budget[idx];
        const usage = membudget_props.heap_usage[idx];
        return if (budget > usage) budget - usage else 0;
    }
};

fn clampSlabSizeToBudget(slab_size: u64, min_slab_size: u64, eff_align: u64, heap_free_bytes: ?u64) ?u64 {
    const free_bytes = heap_free_bytes orelse return slab_size;
    if (free_bytes < min_slab_size) return null;
    if (free_bytes >= slab_size) return slab_size;
    const align_val: u64 = @max(1, eff_align);
    const aligned_free = free_bytes - (free_bytes % align_val);
    if (aligned_free < min_slab_size) return null;
    return aligned_free;
}

pub fn alignUp(value: u64, alignment: u64) ?u64 {
    if (alignment <= 1) return value;
    const rem = value % alignment;
    if (rem == 0) return value;
    return std.math.add(u64, value, alignment - rem) catch null;
}

pub fn shouldSuballocate(size: u64, max_slab_bytes: u64) bool {
    return size > 0 and max_slab_bytes >= 4096 and size <= max_slab_bytes / 2;
}

fn progressiveSlabSize(existing_slabs_for_pool: usize, required_size: u64, max_slab_bytes: u64) u64 {
    const shift: u6 = @intCast(@min(existing_slabs_for_pool, 6));
    const target = std.math.shl(u64, default_initial_slab_bytes, shift);
    return @max(required_size, @min(target, max_slab_bytes));
}

pub const MemorySuballocator = struct {
    allocator: std.mem.Allocator,
    mutex: std.Io.Mutex = .init,
    slabs: std.ArrayList(Slab) = .empty,
    next_slab_id: u64 = 1,

    pub fn init(allocator: std.mem.Allocator) MemorySuballocator {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *MemorySuballocator, vkd: ?vk.DeviceWrapper, logical_dev: vk.Device) void {
        std.Io.Threaded.mutexLockUncancelable(&self.mutex);
        defer std.Io.Threaded.mutexUnlock(&self.mutex);

        if (vkd) |d| {
            if (logical_dev != .null_handle) {
                for (self.slabs.items) |*slab| {
                    if (slab.live_allocs > 0) {
                        std.log.warn(
                            "MemorySuballocator: destroying slab {} with {} live allocation(s) still outstanding",
                            .{ slab.id, slab.live_allocs },
                        );
                    }
                    if (slab.mapped_ptr != null and slab.device_memory != .null_handle) {
                        d.unmapMemory(logical_dev, slab.device_memory);
                    }
                    if (slab.device_memory != .null_handle) {
                        d.freeMemory(logical_dev, slab.device_memory, null);
                    }
                    slab.free_list.deinit(self.allocator);
                }
            } else {
                for (self.slabs.items) |*slab| {
                    slab.free_list.deinit(self.allocator);
                }
            }
        } else {
            for (self.slabs.items) |*slab| {
                slab.free_list.deinit(self.allocator);
            }
        }
        self.slabs.deinit(self.allocator);
    }

    /// Attempt to satisfy a buffer allocation from a shared slab.
    /// Returns `null` when the request is ineligible or when slab allocation fails
    /// (allowing callers to fall back cleanly to a dedicated `vkAllocateMemory`).
    pub fn tryAllocate(
        self: *MemorySuballocator,
        vkd: vk.DeviceWrapper,
        logical_dev: vk.Device,
        mem_type_index: u32,
        host_visible: bool,
        bda_enabled: bool,
        memory_priority: bool,
        mem_alloc_flags: vk.MemoryAllocateFlags,
        req_size: u64,
        req_alignment: u64,
        non_coherent_atom_size: u64,
        max_slab_bytes: u64,
        budget_source: HeapBudgetSource,
    ) SuballocError!?Allocation {
        if (!shouldSuballocate(req_size, max_slab_bytes)) return null;

        const base_align: u64 = @max(1, req_alignment);
        const eff_align: u64 = if (host_visible and non_coherent_atom_size > 1)
            @max(base_align, non_coherent_atom_size)
        else
            base_align;
        const aligned_size = alignUp(req_size, eff_align) orelse return null;
        if (!shouldSuballocate(aligned_size, max_slab_bytes)) return null;

        std.Io.Threaded.mutexLockUncancelable(&self.mutex);
        defer std.Io.Threaded.mutexUnlock(&self.mutex);

        var matching_slabs: usize = 0;
        for (self.slabs.items) |*slab| {
            if (slab.memory_type_index != mem_type_index or slab.host_visible != host_visible) continue;
            matching_slabs += 1;
            const offset_opt = slab.free_list.allocate(self.allocator, aligned_size, eff_align) catch return null;
            if (offset_opt) |offset| {
                slab.live_allocs += 1;
                return .{
                    .slab_id = slab.id,
                    .device_memory = slab.device_memory,
                    .offset = offset,
                    .size = aligned_size,
                    .mapped_ptr = if (slab.mapped_ptr) |p| p + @as(usize, @intCast(offset)) else null,
                };
            }
        }

        const min_retry = @min(min_retry_slab_bytes, max_slab_bytes);
        const min_slab_size = alignUp(@max(aligned_size *| 2, min_retry), eff_align) orelse return null;
        const target_slab_size = alignUp(progressiveSlabSize(matching_slabs, aligned_size, max_slab_bytes), eff_align) orelse return null;
        var slab_size = clampSlabSizeToBudget(target_slab_size, min_slab_size, eff_align, budget_source.queryFreeBytes()) orelse return null;

        const mem_priority_info = vk.MemoryPriorityAllocateInfoEXT{ .priority = 1.0 };
        var mem_flags_info = vk.MemoryAllocateFlagsInfo{
            .p_next = if (memory_priority) &mem_priority_info else null,
            .flags = mem_alloc_flags,
            .device_mask = 0,
        };
        const device_memory = blk: {
            while (true) {
                const alloc_info = vk.MemoryAllocateInfo{
                    .p_next = if (bda_enabled) &mem_flags_info else null,
                    .allocation_size = slab_size,
                    .memory_type_index = mem_type_index,
                };
                if (vkd.allocateMemory(logical_dev, &alloc_info, null)) |mem| {
                    break :blk mem;
                } else |err| {
                    if (err == error.DeviceLost) return SuballocError.DeviceLost;
                    if (slab_size > min_slab_size) {
                        const halved = @max(min_slab_size, slab_size / 2);
                        slab_size = alignUp(halved, eff_align) orelse return null;
                        continue;
                    }
                    std.log.debug(
                        "MemorySuballocator: slab alloc failed (mem_type={} slab_size={} req_size={}: {s}); falling back to dedicated",
                        .{ mem_type_index, slab_size, aligned_size, @errorName(err) },
                    );
                    return null;
                }
            }
        };
        var keep_memory = false;
        defer if (!keep_memory) {
            vkd.freeMemory(logical_dev, device_memory, null);
        };

        var mapped_ptr: ?[*]u8 = null;
        defer if (!keep_memory and mapped_ptr != null) {
            vkd.unmapMemory(logical_dev, device_memory);
        };
        if (host_visible) {
            const p = vkd.mapMemory(logical_dev, device_memory, 0, vk.WHOLE_SIZE, .{}) catch |err| {
                if (err == error.DeviceLost) return SuballocError.DeviceLost;
                std.log.debug(
                    "MemorySuballocator: slab mapMemory failed (mem_type={} slab_size={}: {s}); falling back to dedicated",
                    .{ mem_type_index, slab_size, @errorName(err) },
                );
                return null;
            };
            mapped_ptr = @ptrCast(p);
        }

        var free_list = RangePool.init(self.allocator, slab_size) catch return null;
        errdefer free_list.deinit(self.allocator);

        const offset = (free_list.allocate(self.allocator, aligned_size, eff_align) catch return null) orelse return null;
        const slab_id = self.next_slab_id;
        self.next_slab_id +%= 1;
        if (self.next_slab_id == 0) self.next_slab_id = 1;

        self.slabs.append(self.allocator, .{
            .id = slab_id,
            .memory_type_index = mem_type_index,
            .host_visible = host_visible,
            .device_memory = device_memory,
            .size = slab_size,
            .mapped_ptr = mapped_ptr,
            .free_list = free_list,
            .live_allocs = 1,
        }) catch return null;

        keep_memory = true;
        return .{
            .slab_id = slab_id,
            .device_memory = device_memory,
            .offset = offset,
            .size = aligned_size,
            .mapped_ptr = if (mapped_ptr) |p| p + @as(usize, @intCast(offset)) else null,
        };
    }

    pub fn free(self: *MemorySuballocator, vkd: vk.DeviceWrapper, logical_dev: vk.Device, slab_id: u64, offset: u64, size: u64) void {
        std.Io.Threaded.mutexLockUncancelable(&self.mutex);
        defer std.Io.Threaded.mutexUnlock(&self.mutex);

        for (self.slabs.items, 0..) |*slab, idx| {
            if (slab.id != slab_id) continue;
            slab.free_list.free(self.allocator, offset, size) catch |err| {
                std.log.warn("MemorySuballocator: failed to return range to slab {}: {s}", .{ slab_id, @errorName(err) });
            };
            if (slab.live_allocs > 0) {
                slab.live_allocs -= 1;
            }
            if (slab.live_allocs == 0) {
                if (slab.mapped_ptr != null and slab.device_memory != .null_handle) {
                    vkd.unmapMemory(logical_dev, slab.device_memory);
                }
                if (slab.device_memory != .null_handle) {
                    vkd.freeMemory(logical_dev, slab.device_memory, null);
                }
                slab.free_list.deinit(self.allocator);
                _ = self.slabs.swapRemove(idx);
            }
            return;
        }
        std.log.warn("MemorySuballocator: attempted to free unknown slab {}", .{slab_id});
    }
};

test "RangePool aligns, splits, and coalesces adjacent frees" {
    const allocator = std.testing.allocator;
    var pool = try RangePool.init(allocator, 1024);
    defer pool.deinit(allocator);

    const a = (try pool.allocate(allocator, 100, 64)) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(u64, 0), a);
    const b = (try pool.allocate(allocator, 64, 128)) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(u64, 128), b);
    // Padding gap [100..128) stays available for smaller allocations.
    const c = (try pool.allocate(allocator, 24, 4)) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(u64, 100), c);

    try pool.free(allocator, a, 100);
    try pool.free(allocator, b, 64);
    try pool.free(allocator, c, 24);
    try std.testing.expectEqual(@as(usize, 1), pool.ranges.items.len);
    try std.testing.expectEqual(@as(u64, 0), pool.ranges.items[0].offset);
    try std.testing.expectEqual(@as(u64, 1024), pool.ranges.items[0].size);
}

test "suballocation threshold and progressive slab sizing" {
    try std.testing.expect(!shouldSuballocate(0, 64 * 1024 * 1024));
    try std.testing.expect(shouldSuballocate(4096, 64 * 1024 * 1024));
    try std.testing.expect(!shouldSuballocate(40 * 1024 * 1024, 64 * 1024 * 1024));
    try std.testing.expectEqual(@as(u64, 16 * 1024 * 1024), progressiveSlabSize(0, 4096, 64 * 1024 * 1024));
    try std.testing.expectEqual(@as(u64, 32 * 1024 * 1024), progressiveSlabSize(1, 4096, 64 * 1024 * 1024));
    try std.testing.expectEqual(@as(u64, 64 * 1024 * 1024), progressiveSlabSize(2, 4096, 64 * 1024 * 1024));
    try std.testing.expectEqual(@as(u64, 64 * 1024 * 1024), progressiveSlabSize(5, 4096, 64 * 1024 * 1024));
    try std.testing.expectEqual(@as(u64, 128 * 1024 * 1024), progressiveSlabSize(3, 4096, 256 * 1024 * 1024));
    try std.testing.expectEqual(@as(u64, 8 * 1024 * 1024), progressiveSlabSize(0, 4096, 8 * 1024 * 1024));
}

test "clampSlabSizeToBudget respects free budget and alignment" {
    const mib: u64 = 1024 * 1024;
    try std.testing.expectEqual(@as(?u64, 16 * mib), clampSlabSizeToBudget(16 * mib, 4 * mib, 4096, null));
    try std.testing.expectEqual(@as(?u64, 16 * mib), clampSlabSizeToBudget(16 * mib, 4 * mib, 4096, 64 * mib));
    try std.testing.expectEqual(@as(?u64, 10 * mib), clampSlabSizeToBudget(16 * mib, 4 * mib, 4096, 10 * mib + 123));
    try std.testing.expectEqual(@as(?u64, null), clampSlabSizeToBudget(16 * mib, 4 * mib, 4096, 4 * mib - 1));
    try std.testing.expectEqual(@as(?u64, null), clampSlabSizeToBudget(16 * mib, 4 * mib, 4096, 0));
}
