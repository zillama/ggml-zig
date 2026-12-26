// Vulkan memory type selection and allocation

const std = @import("std");
const env = @import("../env.zig");
const vk_mod = @import("../core/vk.zig");
const vk = vk_mod.vk;

// =============================================================================
// Memory Property Flags - Using vulkan-zig
// =============================================================================

// Re-export vulkan-zig type for API compatibility
pub const MemoryPropertyFlags = vk.MemoryPropertyFlags;

// Common presets matching vendor patterns
pub const MemoryPropertyPresets = struct {
    pub const DeviceLocal = MemoryPropertyFlags{ .device_local = true };
    pub const HostVisible = MemoryPropertyFlags{ .host_visible = true };
    pub const HostCoherent = MemoryPropertyFlags{ .host_coherent = true };
    pub const HostVisibleCoherent = MemoryPropertyFlags{
        .host_visible = true,
        .host_coherent = true,
    };
    pub const DeviceLocalHostVisible = MemoryPropertyFlags{
        .device_local = true,
        .host_visible = true,
        .host_coherent = true,
    };
};

// =============================================================================
// Memory Type and Heap Structures - Using vulkan-zig
// =============================================================================

// Re-export vulkan-zig types for API compatibility
pub const MemoryType = vk.MemoryType;
pub const MemoryHeap = vk.MemoryHeap;
pub const PhysicalDeviceMemoryProperties = vk.PhysicalDeviceMemoryProperties;
pub const MemoryRequirements = vk.MemoryRequirements;

// Constants from vulkan-zig
pub const VK_MAX_MEMORY_TYPES: usize = vk.MAX_MEMORY_TYPES;
pub const VK_MAX_MEMORY_HEAPS: usize = vk.MAX_MEMORY_HEAPS;

// =============================================================================
// Device Capabilities
// =============================================================================

// Memory and allocation related device capabilities
pub const DeviceMemoryCapabilities = struct {
    // Core memory properties
    max_memory_allocation_size: u64 = 0,
    max_buffer_size: u64 = 0,
    suballocation_block_size: u64 = 0,

    // Memory type preferences
    uma: bool = false, // Unified Memory Architecture (integrated GPU)
    has_rebar: bool = true, // Full-size host-visible VRAM BAR detected on discrete GPU
    prefer_host_memory: bool = false, // Force host memory (env: GGML_VK_PREFER_HOST_MEMORY)
    disable_host_visible_vidmem: bool = false, // Disable rebar (env: GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM)
    allow_sysmem_fallback: bool = false, // Allow system memory fallback (env: GGML_VK_ALLOW_SYSMEM_FALLBACK)

    // Feature support
    memory_priority: bool = false, // VK_EXT_memory_priority support
    buffer_device_address: bool = false, // VK_KHR_buffer_device_address support

    // Device type detection
    pub fn isIntegratedGpu(self: *const DeviceMemoryCapabilities) bool {
        return self.uma;
    }

    pub fn isDiscreteGpu(self: *const DeviceMemoryCapabilities) bool {
        return !self.uma;
    }

    pub fn supportsRebar(self: *const DeviceMemoryCapabilities) bool {
        return !self.uma and !self.disable_host_visible_vidmem and self.has_rebar;
    }
};

pub const RebarInfo = struct {
    has_full_rebar: bool = false,
    bar_size_bytes: u64 = 0,
};

/// Inspect Vulkan memory heaps/types to measure the largest usable host-visible
/// VRAM BAR and distinguish full ReBAR from a small (e.g. 256 MiB) PCIe BAR.
pub fn detectRebar(mem_props: *const PhysicalDeviceMemoryProperties) RebarInfo {
    const type_count: usize = @min(@as(usize, mem_props.memory_type_count), mem_props.memory_types.len);
    const heap_count: usize = @min(@as(usize, mem_props.memory_heap_count), mem_props.memory_heaps.len);

    var vram_heap_idx: ?u32 = null;
    var vram_heap_size: u64 = 0;
    var bar_heap_idx: ?u32 = null;
    var bar_size_bytes: u64 = 0;

    for (mem_props.memory_types[0..type_count]) |mem_type| {
        const heap_idx = mem_type.heap_index;
        if (@as(usize, heap_idx) >= heap_count) continue;
        const heap_size = mem_props.memory_heaps[heap_idx].size;
        const flags = mem_type.property_flags;

        if (flags.device_local and heap_size > vram_heap_size) {
            vram_heap_idx = heap_idx;
            vram_heap_size = heap_size;
        }
        if (flags.device_local and flags.host_visible and flags.host_coherent and heap_size > bar_size_bytes) {
            bar_heap_idx = heap_idx;
            bar_size_bytes = heap_size;
        }
    }

    const has_full_rebar = if (vram_heap_idx != null and bar_heap_idx != null and vram_heap_size > 0)
        bar_heap_idx.? == vram_heap_idx.? or bar_size_bytes >= (vram_heap_size / 10) * 9
    else
        false;

    return .{
        .has_full_rebar = has_full_rebar,
        .bar_size_bytes = bar_size_bytes,
    };
}

// =============================================================================
// Memory Type Selection
// =============================================================================

// Find memory type indices that match the required flags and have sufficient heap size.
//
// Parameters:
//   mem_props: Physical device memory properties
//   mem_req: Memory requirements from buffer/image
//   flags: Required memory property flags
//
// Returns: ArrayList of suitable memory type indices (caller owns memory)
//
// Algorithm:
//   For each memory type i in [0, memoryTypeCount):
//     1. Check if bit i is set in memoryTypeBits (buffer/image supports this type)
//     2. Check if required flags are subset of type's propertyFlags
//     3. Check if heap has enough space for allocation
//     If all pass, add index i to result
pub fn findMemoryProperties(
    mem_props: *const PhysicalDeviceMemoryProperties,
    mem_req: *const MemoryRequirements,
    flags: MemoryPropertyFlags,
    allocator: std.mem.Allocator,
) !std.ArrayList(u32) {
    var indices = std.ArrayList(u32).empty;
    errdefer indices.deinit(allocator);

    const required_flags = flags.toInt();

    for (0..mem_props.memory_type_count) |i| {
        const idx: u32 = @intCast(i);
        const memory_type = mem_props.memory_types[i];
        const type_flags = memory_type.property_flags.toInt();
        const heap = mem_props.memory_heaps[memory_type.heap_index];

        // Check if this memory type is supported by the buffer/image
        const type_supported = (mem_req.memory_type_bits & (@as(u32, 1) << @intCast(idx))) != 0;

        // Check if required flags are subset of type's flags
        const flags_match = (required_flags & type_flags) == required_flags;

        // Check if heap has enough space
        const heap_sufficient = heap.size >= mem_req.size;

        if (type_supported and flags_match and heap_sufficient) {
            try indices.append(allocator, idx);
        }
    }

    return indices;
}

// =============================================================================
// Memory Allocation Strategy
// =============================================================================

// Determines the fallback chain of memory property flags based on device capabilities.
//
// The strategy implements the following priority:
//   1. prefer_host_memory: HostVisible+Coherent -> DeviceLocal
//   2. uma (integrated): DeviceLocal -> HostVisible+Coherent
//   3. disable_host_visible_vidmem: DeviceLocal only (or with sysmem fallback)
//   4. default (discrete with rebar): DeviceLocal+HostVisible -> DeviceLocal
//      optional sysmem fallback adds HostVisible+Coherent as the last choice
pub const MemoryAllocationStrategy = struct {
    flags: [4]MemoryPropertyFlags, // Up to 4 fallback options
    count: usize = 0,

    pub fn init() MemoryAllocationStrategy {
        return MemoryAllocationStrategy{
            .flags = [4]MemoryPropertyFlags{
                .{},
                .{},
                .{},
                .{},
            },
            .count = 0,
        };
    }

    pub fn add(self: *MemoryAllocationStrategy, f: MemoryPropertyFlags) void {
        if (self.count < 4) {
            self.flags[self.count] = f;
            self.count += 1;
        }
    }

    pub fn get(self: *const MemoryAllocationStrategy, index: usize) ?MemoryPropertyFlags {
        if (index < self.count) {
            return self.flags[index];
        }
        return null;
    }

    pub fn slice(self: *const MemoryAllocationStrategy) []const MemoryPropertyFlags {
        return self.flags[0..self.count];
    }
};

// Build memory allocation strategy based on device capabilities
pub fn buildDeviceMemoryStrategy(caps: *const DeviceMemoryCapabilities) MemoryAllocationStrategy {
    var strategy = MemoryAllocationStrategy.init();

    if (caps.prefer_host_memory) {
        // Prefer host memory (for debugging/specific use cases)
        strategy.add(MemoryPropertyPresets.HostVisibleCoherent);
        strategy.add(MemoryPropertyPresets.DeviceLocal);
    } else if (caps.uma) {
        // UMA: prefer device local, fall back to host visible
        strategy.add(MemoryPropertyPresets.DeviceLocal);
        strategy.add(MemoryPropertyPresets.HostVisibleCoherent);
    } else if (caps.disable_host_visible_vidmem or !caps.has_rebar) {
        // Discrete GPU without full ReBAR (or BAR disabled): prefer full VRAM first.
        strategy.add(MemoryPropertyPresets.DeviceLocal);
        if (caps.allow_sysmem_fallback) {
            strategy.add(MemoryPropertyPresets.HostVisibleCoherent);
        }
    } else {
        // Discrete GPU with rebar support (default)
        // CRITICAL FIX (Bug #24): Only add system memory fallback when allow_sysmem_fallback=true
        // Vendor: adds HostVisibleCoherent ONLY when allow_sysmem_fallback is true (line 2452-2457)
        strategy.add(MemoryPropertyPresets.DeviceLocalHostVisible);
        strategy.add(MemoryPropertyPresets.DeviceLocal);
        if (caps.allow_sysmem_fallback) {
            strategy.add(MemoryPropertyPresets.HostVisibleCoherent);
        }
    }

    return strategy;
}

// =============================================================================
// Memory Mapping
// =============================================================================

// Check if buffer memory is host visible and can be mapped
pub fn isHostVisible(memory_flags: u32) bool {
    const flags = MemoryPropertyFlags.fromInt(memory_flags);
    return flags.host_visible;
}

// Check if buffer memory is device local
pub fn isDeviceLocal(memory_flags: u32) bool {
    const flags = MemoryPropertyFlags.fromInt(memory_flags);
    return flags.device_local;
}

// Check if buffer memory is coherent (no flush needed)
pub fn isHostCoherent(memory_flags: u32) bool {
    const flags = MemoryPropertyFlags.fromInt(memory_flags);
    return flags.host_coherent;
}

// =============================================================================
// UMA Optimization Checks
// =============================================================================

// Check if direct host write is efficient for this buffer
// Takes memory_property_flags directly to avoid circular dependency with buffer.zig
pub fn canUseDirectHostWrite(memory_flags: u32, caps: *const DeviceMemoryCapabilities) bool {
    // Direct writes are only efficient on UMA devices with host-visible memory
    // On discrete GPUs with rebar, staging buffers may be faster
    const is_host_visible = isHostVisible(memory_flags);
    return is_host_visible and caps.uma;
}

// Check if direct host read is efficient for this buffer
pub fn canUseDirectHostRead(memory_flags: u32, caps: *const DeviceMemoryCapabilities) bool {
    const is_host_visible = isHostVisible(memory_flags);
    return is_host_visible and caps.uma;
}

// =============================================================================
// Environment Variable Configuration
// =============================================================================

// Load memory configuration from environment variables
pub fn loadMemoryConfigFromEnv(caps: *DeviceMemoryCapabilities) void {
    // GGML_VK_PREFER_HOST_MEMORY - Force host memory allocation
    if (env.getString("GGML_VK_PREFER_HOST_MEMORY")) |_| {
        caps.prefer_host_memory = true;
    }

    // GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM - Disable rebar
    if (env.getString("GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM")) |_| {
        caps.disable_host_visible_vidmem = true;
    }

    // GGML_VK_ALLOW_SYSMEM_FALLBACK - Allow system memory fallback
    if (env.getString("GGML_VK_ALLOW_SYSMEM_FALLBACK")) |_| {
        caps.allow_sysmem_fallback = true;
    }
}

// =============================================================================
// Tests
// =============================================================================

test "memory: property flag presets" {
    const device_local = MemoryPropertyPresets.DeviceLocal;
    try std.testing.expect(device_local.device_local);
    try std.testing.expect(!device_local.host_visible);
    try std.testing.expectEqual(@as(u32, 0x00000001), device_local.toInt());

    const host_visible = MemoryPropertyPresets.HostVisibleCoherent;
    try std.testing.expect(host_visible.host_visible);
    try std.testing.expect(host_visible.host_coherent);
    try std.testing.expectEqual(@as(u32, 0x00000006), host_visible.toInt());

    const rebar = MemoryPropertyPresets.DeviceLocalHostVisible;
    try std.testing.expect(rebar.device_local);
    try std.testing.expect(rebar.host_visible);
    try std.testing.expect(rebar.host_coherent);
}

test "memory: findMemoryProperties selects matching types" {
    const allocator = std.testing.allocator;

    var mem_props: PhysicalDeviceMemoryProperties = std.mem.zeroes(PhysicalDeviceMemoryProperties);
    mem_props.memory_type_count = 2;
    mem_props.memory_types[0] = .{
        .property_flags = MemoryPropertyPresets.DeviceLocal,
        .heap_index = 0,
    };
    mem_props.memory_types[1] = .{
        .property_flags = MemoryPropertyPresets.HostVisibleCoherent,
        .heap_index = 1,
    };
    mem_props.memory_heap_count = 2;
    mem_props.memory_heaps[0] = .{ .size = 1024 * 1024 * 1024, .flags = .{} }; // 1GB
    mem_props.memory_heaps[1] = .{ .size = 16 * 1024 * 1024 * 1024, .flags = .{} }; // 16GB

    const mem_req = MemoryRequirements{
        .size = 1024,
        .alignment = 256,
        .memory_type_bits = 0x3, // Both types supported
    };

    // Find device local
    var device_local = try findMemoryProperties(&mem_props, &mem_req, MemoryPropertyPresets.DeviceLocal, allocator);
    defer device_local.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 1), device_local.items.len);
    try std.testing.expectEqual(@as(u32, 0), device_local.items[0]);

    // Find host visible
    var host_visible = try findMemoryProperties(&mem_props, &mem_req, MemoryPropertyPresets.HostVisibleCoherent, allocator);
    defer host_visible.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 1), host_visible.items.len);
    try std.testing.expectEqual(@as(u32, 1), host_visible.items[0]);
}

test "memory: buildDeviceMemoryStrategy follows fallback order" {
    // Test discrete GPU with rebar
    var discrete_caps = DeviceMemoryCapabilities{
        .uma = false,
        .prefer_host_memory = false,
        .disable_host_visible_vidmem = false,
        .allow_sysmem_fallback = false,
    };
    const discrete_strategy = buildDeviceMemoryStrategy(&discrete_caps);
    try std.testing.expectEqual(@as(usize, 2), discrete_strategy.count);
    try std.testing.expect(discrete_strategy.flags[0].device_local);
    try std.testing.expect(discrete_strategy.flags[0].host_visible);
    try std.testing.expect(discrete_strategy.flags[1].device_local);
    try std.testing.expect(!discrete_strategy.flags[1].host_visible);

    // Test discrete GPU with explicit system memory fallback enabled
    var discrete_fallback_caps = DeviceMemoryCapabilities{
        .uma = false,
        .prefer_host_memory = false,
        .disable_host_visible_vidmem = false,
        .allow_sysmem_fallback = true,
    };
    const discrete_fallback_strategy = buildDeviceMemoryStrategy(&discrete_fallback_caps);
    try std.testing.expectEqual(@as(usize, 3), discrete_fallback_strategy.count);
    try std.testing.expect(discrete_fallback_strategy.flags[2].host_visible);
    try std.testing.expect(discrete_fallback_strategy.flags[2].host_coherent);

    // Test UMA (integrated GPU)
    var uma_caps = DeviceMemoryCapabilities{
        .uma = true,
        .prefer_host_memory = false,
        .disable_host_visible_vidmem = false,
        .allow_sysmem_fallback = false,
    };
    const uma_strategy = buildDeviceMemoryStrategy(&uma_caps);
    try std.testing.expectEqual(@as(usize, 2), uma_strategy.count);
    try std.testing.expect(uma_strategy.flags[0].device_local);
    try std.testing.expect(uma_strategy.flags[1].host_visible);

    // Test prefer host memory
    var host_caps = DeviceMemoryCapabilities{
        .uma = false,
        .prefer_host_memory = true,
        .disable_host_visible_vidmem = false,
        .allow_sysmem_fallback = false,
    };
    const host_strategy = buildDeviceMemoryStrategy(&host_caps);
    try std.testing.expectEqual(@as(usize, 2), host_strategy.count);
    try std.testing.expect(host_strategy.flags[0].host_visible);
    try std.testing.expect(host_strategy.flags[1].device_local);
}

test "memory: isHostVisible detects mapped memory" {
    try std.testing.expect(isHostVisible(0x00000002));
    try std.testing.expect(isHostVisible(0x00000006));
    try std.testing.expect(!isHostVisible(0x00000001));
}

test "memory: isDeviceLocal detects local memory" {
    try std.testing.expect(isDeviceLocal(0x00000001));
    try std.testing.expect(isDeviceLocal(0x00000007));
    try std.testing.expect(!isDeviceLocal(0x00000002));
}

test "memory: helper predicates reflect caps and access paths" {
    var caps = DeviceMemoryCapabilities{
        .uma = true,
        .disable_host_visible_vidmem = false,
    };

    try std.testing.expect(caps.isIntegratedGpu());
    try std.testing.expect(!caps.isDiscreteGpu());
    try std.testing.expect(!caps.supportsRebar());

    caps.uma = false;
    try std.testing.expect(!caps.isIntegratedGpu());
    try std.testing.expect(caps.isDiscreteGpu());
    try std.testing.expect(caps.supportsRebar());

    caps.disable_host_visible_vidmem = true;
    try std.testing.expect(!caps.supportsRebar());

    caps.disable_host_visible_vidmem = false;
    caps.has_rebar = false;
    try std.testing.expect(!caps.supportsRebar());
    const small_bar_strategy = buildDeviceMemoryStrategy(&caps);
    try std.testing.expectEqual(@as(usize, 1), small_bar_strategy.count);
    try std.testing.expect(small_bar_strategy.flags[0].device_local);
    try std.testing.expect(!small_bar_strategy.flags[0].host_visible);

    const host_visible = MemoryPropertyPresets.HostVisibleCoherent.toInt();
    const device_local = MemoryPropertyPresets.DeviceLocal.toInt();

    try std.testing.expect(canUseDirectHostWrite(host_visible, &DeviceMemoryCapabilities{ .uma = true }));
    try std.testing.expect(canUseDirectHostRead(host_visible, &DeviceMemoryCapabilities{ .uma = true }));
    try std.testing.expect(!canUseDirectHostWrite(host_visible, &DeviceMemoryCapabilities{ .uma = false }));
    try std.testing.expect(!canUseDirectHostRead(device_local, &DeviceMemoryCapabilities{ .uma = true }));
}

test "memory: strategy helpers preserve order and empty matches" {
    var strategy = MemoryAllocationStrategy.init();
    strategy.add(MemoryPropertyPresets.HostVisibleCoherent);
    strategy.add(MemoryPropertyPresets.DeviceLocal);

    try std.testing.expectEqual(@as(usize, 2), strategy.count);
    try std.testing.expect(strategy.get(0).?.host_visible);
    try std.testing.expect(strategy.get(1).?.device_local);
    try std.testing.expect(strategy.get(2) == null);
    try std.testing.expectEqual(@as(usize, 2), strategy.slice().len);

    const allocator = std.testing.allocator;
    var mem_props: PhysicalDeviceMemoryProperties = std.mem.zeroes(PhysicalDeviceMemoryProperties);
    mem_props.memory_type_count = 1;
    mem_props.memory_types[0] = .{
        .property_flags = MemoryPropertyPresets.DeviceLocal,
        .heap_index = 0,
    };
    mem_props.memory_heap_count = 1;
    mem_props.memory_heaps[0] = .{ .size = 256, .flags = .{} };

    const mem_req = MemoryRequirements{
        .size = 1024,
        .alignment = 256,
        .memory_type_bits = 0x1,
    };

    var matches = try findMemoryProperties(&mem_props, &mem_req, MemoryPropertyPresets.DeviceLocal, allocator);
    defer matches.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 0), matches.items.len);
}

test "memory: detectRebar distinguishes small PCIe BAR from full ReBAR" {
    const gib: u64 = 1024 * 1024 * 1024;
    const mib: u64 = 1024 * 1024;

    // Small 256 MiB BAR listed FIRST before 8 GiB VRAM must NOT report full ReBAR.
    var small_bar: PhysicalDeviceMemoryProperties = std.mem.zeroes(PhysicalDeviceMemoryProperties);
    small_bar.memory_heap_count = 2;
    small_bar.memory_heaps[0] = .{ .size = 8 * gib, .flags = .{ .device_local = true } };
    small_bar.memory_heaps[1] = .{ .size = 256 * mib, .flags = .{ .device_local = true } };
    small_bar.memory_type_count = 2;
    small_bar.memory_types[0] = .{ .property_flags = MemoryPropertyPresets.DeviceLocalHostVisible, .heap_index = 1 };
    small_bar.memory_types[1] = .{ .property_flags = MemoryPropertyPresets.DeviceLocal, .heap_index = 0 };
    const small_info = detectRebar(&small_bar);
    try std.testing.expect(!small_info.has_full_rebar);
    try std.testing.expectEqual(@as(u64, 256 * mib), small_info.bar_size_bytes);

    // Shared 16 GiB VRAM heap exposes full ReBAR.
    var shared_rebar: PhysicalDeviceMemoryProperties = std.mem.zeroes(PhysicalDeviceMemoryProperties);
    shared_rebar.memory_heap_count = 1;
    shared_rebar.memory_heaps[0] = .{ .size = 16 * gib, .flags = .{ .device_local = true } };
    shared_rebar.memory_type_count = 2;
    shared_rebar.memory_types[0] = .{ .property_flags = MemoryPropertyPresets.DeviceLocal, .heap_index = 0 };
    shared_rebar.memory_types[1] = .{ .property_flags = MemoryPropertyPresets.DeviceLocalHostVisible, .heap_index = 0 };
    const shared_info = detectRebar(&shared_rebar);
    try std.testing.expect(shared_info.has_full_rebar);
    try std.testing.expectEqual(@as(u64, 16 * gib), shared_info.bar_size_bytes);

    // Separate BAR heap >= 90% of largest VRAM heap still counts as full ReBAR.
    var separate_rebar: PhysicalDeviceMemoryProperties = std.mem.zeroes(PhysicalDeviceMemoryProperties);
    separate_rebar.memory_heap_count = 2;
    separate_rebar.memory_heaps[0] = .{ .size = 16 * gib, .flags = .{ .device_local = true } };
    separate_rebar.memory_heaps[1] = .{ .size = 15 * gib, .flags = .{ .device_local = true } };
    separate_rebar.memory_type_count = 2;
    separate_rebar.memory_types[0] = .{ .property_flags = MemoryPropertyPresets.DeviceLocal, .heap_index = 0 };
    separate_rebar.memory_types[1] = .{ .property_flags = MemoryPropertyPresets.DeviceLocalHostVisible, .heap_index = 1 };
    const separate_info = detectRebar(&separate_rebar);
    try std.testing.expect(separate_info.has_full_rebar);
    try std.testing.expectEqual(@as(u64, 15 * gib), separate_info.bar_size_bytes);

    // Host-only heaps report no ReBAR and 0 BAR size.
    var no_vram: PhysicalDeviceMemoryProperties = std.mem.zeroes(PhysicalDeviceMemoryProperties);
    no_vram.memory_heap_count = 1;
    no_vram.memory_heaps[0] = .{ .size = 16 * gib, .flags = .{} };
    no_vram.memory_type_count = 1;
    no_vram.memory_types[0] = .{ .property_flags = MemoryPropertyPresets.HostVisibleCoherent, .heap_index = 0 };
    const no_vram_info = detectRebar(&no_vram);
    try std.testing.expect(!no_vram_info.has_full_rebar);
    try std.testing.expectEqual(@as(u64, 0), no_vram_info.bar_size_bytes);
}
