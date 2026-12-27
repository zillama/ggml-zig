const std = @import("std");
const queue = @import("queue.zig");
const vk_mod = @import("../core/vk.zig");
const vk = vk_mod.vk;
const ggml = @import("../../../ggml.zig");
const pipeline_registry = @import("../pipeline/registry.zig");
const descriptor = @import("../pipeline/descriptor.zig");
const vendored_shaders = @import("../pipeline/shaders/embedded_vendored.zig");
const shader = @import("../pipeline/shader.zig");
const suballocator_mod = @import("../memory/suballocator.zig");
const env = @import("../env.zig");
const device_profiles = @import("profiles.zig");
const disk_cache = @import("../pipeline/cache.zig");

// Refactor: Full port of vk_device_struct with Zig-native types.
// TODO: The original struct has ~300 fields including all pipeline variants.
// This port includes core device properties and capabilities; pipeline arrays use slices.
pub const VkDevice = struct {
    // -- Identity and handles --
    idx: usize, // size_t idx - device index in vk_instance.devices[]
    name: [256]u8 = std.mem.zeroes([256]u8), // std::string name ("VulkanX")
    name_len: usize = 0,
    physical_device: vk.PhysicalDevice = .null_handle, // vk::PhysicalDevice
    device: vk.Device = .null_handle, // vk::Device (logical device)
    vkd: ?vk.DeviceWrapper = null, // Device-level function dispatch
    vki: ?vk.InstanceWrapper = null, // Instance-level function dispatch (for physical device queries)

    // -- Device properties --
    properties: vk.PhysicalDeviceProperties = undefined, // vk::PhysicalDeviceProperties
    vendor_id: u32 = 0, // VK_VENDOR_ID_*
    // Use 0 as "unknown/unset" since VK_DRIVER_ID values start at 1
    driver_id: vk.DriverId = @fromBackingInt(@intCast(0)), // vk::DriverId (default=unknown)
    driver_name: [vk.MAX_DRIVER_NAME_SIZE]u8 = @as([vk.MAX_DRIVER_NAME_SIZE]u8, @splat(0)),
    driver_name_len: usize = 0,
    driver_info: [vk.MAX_DRIVER_INFO_SIZE]u8 = @as([vk.MAX_DRIVER_INFO_SIZE]u8, @splat(0)),
    driver_info_len: usize = 0,
    driver_conformance_version: vk.ConformanceVersion = std.mem.zeroes(vk.ConformanceVersion),

    // -- Stable identity (for comparisons across runs) --
    // (queried via vkGetPhysicalDeviceProperties2 pNext chain).
    has_device_uuid: bool = false,
    device_uuid: [16]u8 = @as([16]u8, @splat(0)),
    has_pci_bus_info: bool = false,
    pci_domain: u32 = 0,
    pci_bus: u32 = 0,
    pci_device: u32 = 0,
    pci_function: u32 = 0,

    // -- Memory limits --
    max_memory_allocation_size: u64 = 0, // from Maintenance3/4 properties
    max_buffer_size: u64 = 0, // from Maintenance4 properties
    suballocation_block_size: u64 = 1024 * 1024 * 1024, // default 1GB (also used by buffer_type max_size)
    suballoc_slab_max_bytes: u64 = 64 * 1024 * 1024, // default 64MB progressive slab cap (overridden by GGML_VK_SUBALLOCATION_BLOCK_SIZE)
    // -- Memory budgeting (VK_EXT_memory_budget)
    memory_budget_supported: bool = false,
    memory_heap_count: u32 = 0,
    memory_heap_budget: [vk.MAX_MEMORY_HEAPS]u64 = @as([vk.MAX_MEMORY_HEAPS]u64, @splat(0)),
    memory_heap_usage: [vk.MAX_MEMORY_HEAPS]u64 = @as([vk.MAX_MEMORY_HEAPS]u64, @splat(0)),
    memory_heap_device_local: [vk.MAX_MEMORY_HEAPS]bool = @as([vk.MAX_MEMORY_HEAPS]bool, @splat(false)),

    // -- Feature flags --
    fp16: bool = false, // VK_KHR_16bit_storage + VK_KHR_shader_float16_int8
    bf16: bool = false, // VK_KHR_shader_bfloat16 (if available)
    pipeline_robustness: bool = false, // VK_EXT_pipeline_robustness
    memory_priority: bool = false, // VK_EXT_memory_priority (if GGML_VK_ENABLE_MEMORY_PRIORITY set)

    // -- Queues --
    compute_queue: queue.VkQueue = undefined, // vk_queue compute_queue
    transfer_queue: queue.VkQueue = undefined, // vk_queue transfer_queue
    single_queue: bool = true, // true if compute == transfer and only 1 queue
    support_async: bool = true, // async execution support (disabled on some Intel)
    async_compute_in_flight: std.atomic.Value(u32) = .init(0),

    // -- Subgroup properties --
    subgroup_size: u32 = 32, // from PhysicalDeviceSubgroupProperties
    subgroup_size_log2: u32 = 5, // floor(log2(subgroup_size))
    shader_core_count: u32 = 0, // from SM builtins or AMD shader core props
    uma: bool = false, // unified memory architecture (integrated GPU)
    rebar: bool = false, // discrete GPU with full-size host-visible VRAM BAR
    bar_size_bytes: u64 = 0, // largest DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT heap
    prefer_host_memory: bool = false, // GGML_VK_PREFER_HOST_MEMORY
    float_controls_rte_fp16: bool = false, // shaderRoundingModeRTEFloat16

    // -- Subgroup feature flags --
    subgroup_arithmetic: bool = false,
    subgroup_shuffle: bool = false,
    subgroup_ballot: bool = false,
    subgroup_clustered: bool = false,
    subgroup_vote: bool = false,

    // -- Subgroup size control --
    subgroup_size_control: bool = false, // VK_EXT_subgroup_size_control
    subgroup_min_size: u32 = 1,
    subgroup_max_size: u32 = 128,
    max_compute_workgroup_subgroups: u32 = 0, // 0 = unknown/unset
    subgroup_required_size_stages_compute: bool = false,
    subgroup_require_full_support: bool = false, // computeFullSubgroups

    // -- Storage and scalar shader features --
    storage_buffer_8bit_access: bool = false,
    storage_buffer_16bit_access: bool = false,
    shader_int8: bool = false,
    shader_float16: bool = false,

    // -- Additional features --
    multi_add: bool = false, // RTE fp16 + push constants size check
    shader_int64: bool = false, // shaderInt64
    buffer_device_address: bool = false, // bufferDeviceAddress (Vulkan 1.2)
    vulkan_memory_model: bool = false, // vulkanMemoryModel (Vulkan 1.2)

    // -- Fusion and optimization --
    partials_binding_alignment: u32 = 4, // max(4, minStorageBufferOffsetAlignment)
    disable_fusion: bool = false, // GGML_VK_DISABLE_FUSION
    disable_host_visible_vidmem: bool = false, // GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM
    allow_sysmem_fallback: bool = false, // GGML_VK_ALLOW_SYSMEM_FALLBACK
    disable_graph_optimize: bool = false, // GGML_VK_DISABLE_GRAPH_OPTIMIZE
    disable_suballocation: bool = false, // GGML_VK_DISABLE_SUBALLOCATION
    disable_split_k: bool = false, // GGML_VK_DISABLE_SPLIT_K
    force_split_k: u32 = 0, // GGML_VK_FORCE_SPLIT_K (0 = heuristic)
    trace_buffers: bool = false, // GGML_TRACE_BUFFERS (cached at device init)

    // If set, disable the permuted-0213 fastpath (mul_mat_vec_p021*). This is a
    // correctness fallback: on some stacks the p021 kernel can miscompile or
    // produce incorrect results; the generic mat-vec path should still be correct.
    disable_p021: bool = false,

    // -- Integer dot product --
    integer_dot_product: bool = false, // VK_KHR_shader_integer_dot_product
    integer_dot_product_4x8_signed_accelerated: bool = false,
    integer_dot_product_4x8_unsigned_accelerated: bool = false,
    integer_dot_product_4x8_mixed_accelerated: bool = false,

    // -- Workgroup and dispatch limits (0 = unknown/unset for unit-test mocks) --
    max_workgroup_size_log2: u32 = 10, // floor(log2(maxComputeWorkGroupInvocations))
    max_compute_work_group_invocations: u32 = 0,
    max_compute_work_group_size: [3]u32 = .{ 0, 0, 0 },
    max_compute_work_group_count: [3]u32 = .{ 0, 0, 0 },
    max_compute_shared_memory_size: u32 = 0,
    max_push_constants_size: u32 = 0,
    max_storage_buffer_range: u32 = 0,

    // -- Cached memory properties (avoids querying driver on every buffer alloc) --
    memory_properties: vk.PhysicalDeviceMemoryProperties = std.mem.zeroes(vk.PhysicalDeviceMemoryProperties),
    has_memory_properties: bool = false,

    // -- Per-device host synchronization, slab sub-allocator, and shared pipeline cache --
    queue_api_mutex: std.Io.Mutex = .init,
    suballocator: suballocator_mod.MemorySuballocator = undefined,
    pipeline_cache: vk.PipelineCache = .null_handle,
    pipeline_cache_dirty: bool = false,
    pipeline_cache_generation: u64 = 0,
    // String fields borrow the process environment, never the profile decode buffer.
    tuning: device_profiles.DeviceConfig = .{},
    kernel: device_profiles.Kernel = .{},
    pipeline_cache_mutex: std.Io.Mutex = .init,

    // -- Cooperative matrix support --
    coopmat_support: bool = false, // VK_KHR_cooperative_matrix
    coopmat_acc_f32_support: bool = false,
    coopmat_acc_f16_support: bool = false,
    coopmat_bf16_support: bool = false,
    coopmat_support_16x16x16_f16acc: bool = false,
    coopmat_support_16x16x16_f32acc: bool = false,
    coopmat1_fa_support: bool = false,
    coopmat_m: u32 = 0,
    coopmat_n: u32 = 0,
    coopmat_k: u32 = 0,

    coopmat_int_support: bool = false,
    coopmat_int_m: u32 = 0,
    coopmat_int_n: u32 = 0,
    coopmat_int_k: u32 = 0,

    coopmat2: bool = false, // VK_NV_cooperative_matrix2
    coopmat2_bf16_support: bool = false,

    // -- Pipeline executable properties --
    pipeline_executable_properties_support: bool = false,

    // -- Mul mat tile size flags (indexed by GGML_TYPE) --
    // These track which quantization types support L/M/S tile sizes for matmul
    mul_mat_l: [ggml.GGML_TYPE_COUNT]bool = std.mem.zeroes([ggml.GGML_TYPE_COUNT]bool),
    mul_mat_m: [ggml.GGML_TYPE_COUNT]bool = std.mem.zeroes([ggml.GGML_TYPE_COUNT]bool),
    mul_mat_s: [ggml.GGML_TYPE_COUNT]bool = std.mem.zeroes([ggml.GGML_TYPE_COUNT]bool),
    mul_mat_id_l: [ggml.GGML_TYPE_COUNT]bool = std.mem.zeroes([ggml.GGML_TYPE_COUNT]bool),
    mul_mat_id_m: [ggml.GGML_TYPE_COUNT]bool = std.mem.zeroes([ggml.GGML_TYPE_COUNT]bool),
    mul_mat_id_s: [ggml.GGML_TYPE_COUNT]bool = std.mem.zeroes([ggml.GGML_TYPE_COUNT]bool),

    // -- Descriptor set layout (shared by all pipelines) --
    dsl: vk.DescriptorSetLayout = .null_handle,
    push_dsl: vk.DescriptorSetLayout = .null_handle,
    push_descriptor: bool = false,
    max_push_descriptors: u32 = 0,

    // -- Synchronization --
    fence: vk.Fence = .null_handle,

    // -- Pipeline registry and descriptor pool --
    pipeline_registry: pipeline_registry.PipelineRegistry = undefined,
    descriptor_pool: descriptor.DescriptorSetAllocator = undefined,
    pipeline_registry_initialized: bool = false,
    descriptor_pool_initialized: bool = false,

    // Vendored shader registry (global process-wide cache, shared across devices).
    shader_registry: ?*const vendored_shaders.VendoredShaderRegistry = null,
    shader_registry_initialized: bool = false,
    external_shaders: std.StringHashMapUnmanaged(shader.ShaderData) = .empty,
    profile_shaders_loaded: bool = false,

    // NOTE: Pipeline storage, sync_staging buffer, buffer_type, pinned_memory vectors
    // are omitted for now - will be added as pipeline/buffer modules are ported.

    // Allocator for dynamic allocations
    allocator: std.mem.Allocator,

    /// Initialize with default values
    pub fn init(allocator: std.mem.Allocator, device_idx: usize) VkDevice {
        const dev = VkDevice{
            .idx = device_idx,
            .allocator = allocator,
            .suballocator = suballocator_mod.MemorySuballocator.init(allocator),
            .shader_registry = null,
            .shader_registry_initialized = false,
            .compute_queue = queue.VkQueue{
                .queue_family_index = 0,
                .queue = .null_handle,
                .cmd_pool = queue.VkCommandPool{
                    .pool_handle = null,
                    .cmd_buffer_idx = 0,
                    .cmd_buffers = std.ArrayList(vk.CommandBuffer).empty,
                    .queue_ptr = null,
                    .allocator = allocator,
                    .initialized = false,
                },
                .stage_flags = 0,
                .transfer_only = false,
            },
            .transfer_queue = queue.VkQueue{
                .queue_family_index = 0,
                .queue = .null_handle,
                .cmd_pool = queue.VkCommandPool{
                    .pool_handle = null,
                    .cmd_buffer_idx = 0,
                    .cmd_buffers = std.ArrayList(vk.CommandBuffer).empty,
                    .queue_ptr = null,
                    .allocator = allocator,
                    .initialized = false,
                },
                .stage_flags = 0,
                .transfer_only = false,
            },
        };
        return dev;
    }

    /// Set the device name (copies into fixed buffer)
    pub fn setName(self: *VkDevice, name: []const u8) void {
        const len = @min(name.len, self.name.len - 1);
        @memcpy(self.name[0..len], name[0..len]);
        self.name[len] = 0;
        self.name_len = len;
    }

    /// Get the device name as a slice
    pub fn getName(self: *const VkDevice) []const u8 {
        return self.name[0..self.name_len];
    }

    pub fn getDriverName(self: *const VkDevice) []const u8 {
        return self.driver_name[0..self.driver_name_len];
    }

    pub fn getDriverInfo(self: *const VkDevice) []const u8 {
        return self.driver_info[0..self.driver_info_len];
    }

    /// True when the driver explicitly allows pinning `required` subgroup size in compute shaders.
    pub fn canRequireSubgroupSize(self: *const VkDevice, required: u32) bool {
        return required > 0 and
            self.subgroup_size_control and
            self.subgroup_required_size_stages_compute and
            self.subgroup_min_size > 0 and
            required >= self.subgroup_min_size and
            required <= self.subgroup_max_size;
    }

    /// Effective 1D compute workgroup limit considering invocation, X-axis, and subgroup-count caps.
    pub fn maxComputeWorkgroupSizeX(self: *const VkDevice, subgroup_size: u32) u32 {
        var limit: u32 = @as(u32, 1) << @intCast(@min(self.max_workgroup_size_log2, 30));
        if (self.max_compute_work_group_invocations > 0) {
            limit = @min(limit, self.max_compute_work_group_invocations);
        }
        if (self.max_compute_work_group_size[0] > 0) {
            limit = @min(limit, self.max_compute_work_group_size[0]);
        }
        if (subgroup_size > 0 and self.max_compute_workgroup_subgroups > 0) {
            const max_by_subgroups = std.math.mul(u32, self.max_compute_workgroup_subgroups, subgroup_size) catch std.math.maxInt(u32);
            limit = @min(limit, max_by_subgroups);
        }
        return @max(1, limit);
    }

    /// Check whether a 1D compute workgroup of `wg_x` invocations fits device limits.
    pub fn fitsComputeWorkgroupX(self: *const VkDevice, wg_x: u32, required_subgroup_size: u32) bool {
        if (wg_x == 0) return false;
        return wg_x <= self.maxComputeWorkgroupSizeX(required_subgroup_size);
    }

    /// Format a stable identity tag into `buf`.
    ///
    /// Output is intended for logs/tests and is stable across reordering/remapping.
    /// Always includes vendor/device ids; optionally includes PCI BDF and a short UUID prefix.
    pub fn formatIdentityTag(self: *const VkDevice, buf: []u8) []const u8 {
        var idx: usize = 0;
        const slice = buf;

        const Append = struct {
            fn append(b: []u8, i: *usize, comptime fmt: []const u8, args: anytype) void {
                if (i.* >= b.len) return;
                const written = std.fmt.bufPrint(b[i.*..], fmt, args) catch return;
                i.* += written.len;
            }
        };

        Append.append(
            slice,
            &idx,
            "vid=0x{X:0>4} did=0x{X:0>4}",
            .{ self.properties.vendor_id, self.properties.device_id },
        );

        if (self.has_pci_bus_info) {
            Append.append(
                slice,
                &idx,
                " pci={X:0>4}:{X:0>2}:{X:0>2}.{X}",
                .{ self.pci_domain, self.pci_bus, self.pci_device, self.pci_function },
            );
        }

        if (self.has_device_uuid) {
            Append.append(slice, &idx, " uuid=", .{});
            // Short prefix is enough for human comparison.
            for (self.device_uuid[0..8]) |b| {
                Append.append(slice, &idx, "{X:0>2}", .{b});
            }
        }

        return slice[0..@min(idx, slice.len)];
    }

    /// Cleanup device resources
    pub fn deinit(self: *VkDevice) void {
        // Cleanup pipeline registry if initialized
        if (self.pipeline_registry_initialized) {
            self.pipeline_registry.deinit();
            self.pipeline_registry_initialized = false;
        }

        if (self.vkd) |vkd| {
            // Descriptor pool + shared layout
            if (self.descriptor_pool_initialized) {
                self.descriptor_pool.deinit();
                self.descriptor_pool_initialized = false;
            }
            if (self.push_dsl != .null_handle) {
                vkd.destroyDescriptorSetLayout(self.device, self.push_dsl, null);
                self.push_dsl = .null_handle;
            }

            // Command pools
            if (self.compute_queue.cmd_pool.pool_handle) |pool| {
                vkd.destroyCommandPool(self.device, pool, null);
                self.compute_queue.cmd_pool.pool_handle = null;
            }
            self.compute_queue.cmd_pool.deinit();

            if (!self.single_queue) {
                if (self.transfer_queue.cmd_pool.pool_handle) |pool| {
                    vkd.destroyCommandPool(self.device, pool, null);
                    self.transfer_queue.cmd_pool.pool_handle = null;
                }
                self.transfer_queue.cmd_pool.deinit();
            }

            if (self.pipeline_cache != .null_handle) {
                self.savePipelineCacheToDisk(vkd);
                vkd.destroyPipelineCache(self.device, self.pipeline_cache, null);
                self.pipeline_cache = .null_handle;
            }
            if (self.fence != .null_handle) {
                vkd.destroyFence(self.device, self.fence, null);
            }
            if (self.dsl != .null_handle) {
                vkd.destroyDescriptorSetLayout(self.device, self.dsl, null);
            }
            self.suballocator.deinit(vkd, self.device);
            // Note: Command pools and pipelines are cleaned up via their respective
            // registry/allocator deinit calls. Pipeline registry handles shader module
            // and pipeline destruction. Descriptor pool handles vkDestroyDescriptorPool.
            if (self.device != .null_handle) {
                vkd.destroyDevice(self.device, null);
            }
        } else {
            self.suballocator.deinit(null, .null_handle);
        }
        var external = self.external_shaders.iterator();
        while (external.next()) |entry| {
            self.allocator.free(entry.key_ptr.*);
            self.allocator.free(entry.value_ptr.data);
        }
        self.external_shaders.deinit(self.allocator);
        self.* = undefined;
    }

    fn savePipelineCacheToDisk(self: *VkDevice, vkd: vk.DeviceWrapper) void {
        if (self.pipeline_cache == .null_handle) return;
        if (self.tuning.disable_pipeline_cache_disk) return;
        std.Io.Threaded.mutexLockUncancelable(&self.pipeline_cache_mutex);
        if (!self.pipeline_cache_dirty) {
            std.Io.Threaded.mutexUnlock(&self.pipeline_cache_mutex);
            return;
        }
        const cache_dir = disk_cache.resolveCacheDir(self.allocator, null) orelse {
            std.Io.Threaded.mutexUnlock(&self.pipeline_cache_mutex);
            return;
        };
        defer self.allocator.free(cache_dir);

        var key_buf: [96]u8 = undefined;
        const key = disk_cache.formatDeviceCacheKey(&key_buf, .{
            .vendor_id = self.vendor_id,
            .device_id = self.properties.device_id,
            .driver_version = self.properties.driver_version,
            .has_device_uuid = self.has_device_uuid,
            .device_uuid = self.device_uuid,
        });
        if (key.len == 0) {
            std.Io.Threaded.mutexUnlock(&self.pipeline_cache_mutex);
            return;
        }

        var name_buf: [128]u8 = undefined;
        const filename = std.fmt.bufPrint(&name_buf, "vk_pipe_{s}.bin", .{key}) catch {
            std.Io.Threaded.mutexUnlock(&self.pipeline_cache_mutex);
            return;
        };

        const cache_generation = self.pipeline_cache_generation;
        const data = vkd.getPipelineCacheDataAlloc(self.device, self.pipeline_cache, self.allocator) catch |err| {
            std.Io.Threaded.mutexUnlock(&self.pipeline_cache_mutex);
            std.log.debug("ggml_vulkan: getPipelineCacheDataAlloc failed for {s}: {s}", .{ filename, @errorName(err) });
            return;
        };
        std.Io.Threaded.mutexUnlock(&self.pipeline_cache_mutex);
        defer self.allocator.free(data);

        if (data.len == 0 or data.len > disk_cache.max_pipeline_bytes) {
            std.log.debug("ggml_vulkan: skipping pipeline cache persist for {s}: size={d}", .{ filename, data.len });
            return;
        }
        disk_cache.writeCacheFileAtomic(cache_dir, filename, data) catch |err| {
            std.log.debug("ggml_vulkan: failed to persist pipeline cache {s}: {s}", .{ filename, @errorName(err) });
            return;
        };
        std.Io.Threaded.mutexLockUncancelable(&self.pipeline_cache_mutex);
        if (self.pipeline_cache_generation == cache_generation) {
            self.pipeline_cache_dirty = false;
        }
        std.Io.Threaded.mutexUnlock(&self.pipeline_cache_mutex);
    }

    /// Initialize the compile-time embedded vendored shader registry for this device.
    pub fn loadVendoredShaders(self: *VkDevice) !void {
        // This can be called from multiple init paths (device init + backend init).
        // Make it idempotent.
        if (self.shader_registry_initialized) return;

        self.shader_registry = try vendored_shaders.getOrLoadGlobalVendoredShaders(self.allocator);
        self.shader_registry_initialized = true;
    }

    /// Load profile-selected SPIR-V files before pipeline construction.
    /// Overrides must preserve the selected pipeline's descriptor, push-constant,
    /// and specialization ABI. SPIR-V structure is validated here; Vulkan validates capabilities.
    pub fn loadProfileShaderPaths(self: *VkDevice) !void {
        if (self.profile_shaders_loaded) return;
        var threaded: std.Io.Threaded = .init_single_threaded;
        const io = threaded.io();
        for (self.kernel.shader_paths[0..self.kernel.shader_path_count]) |entry| {
            if (entry.path_len == 0) continue;
            const name = entry.key[0..entry.key_len];
            const path = entry.path[0..entry.path_len];
            const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, self.allocator, .limited(disk_cache.max_pipeline_bytes));
            errdefer self.allocator.free(bytes);
            const data = shader.ShaderData{ .name = name, .data = bytes };
            try data.isValidSpirV();
            const owned_name = try self.allocator.dupe(u8, name);
            errdefer self.allocator.free(owned_name);
            try self.external_shaders.put(self.allocator, owned_name, .{ .name = owned_name, .data = bytes });
        }
        self.profile_shaders_loaded = true;
    }

    /// Get a shader by name from vendored shader registry
    /// Returns shader.ShaderData compatible with pipeline creation
    pub fn getShader(self: *const VkDevice, name: []const u8) ?shader.ShaderData {
        if (self.external_shaders.get(name)) |external| return external;
        const shader_data = vendored_shaders.getShader(self.shader_registry, name) orelse return null;

        // Convert vendored_shaders.ShaderData -> pipeline/shader.zig ShaderData
        // (drops .source, which pipeline code doesn't need)
        return shader.ShaderData{
            .name = shader_data.name,
            .data = shader_data.data,
            .entrypoint = shader_data.entrypoint,
        };
    }

    /// MMVQ uses packed signed 4x8 integer dot products. Keep the fast path
    /// disabled unless Vulkan reports an accelerated signed or mixed mode.
    pub fn supportsMmvqIntegerDot(self: *const VkDevice) bool {
        return self.integer_dot_product and
            (self.integer_dot_product_4x8_signed_accelerated or self.integer_dot_product_4x8_mixed_accelerated);
    }
};

// Helper to create a default-initialized VkQueue
fn defaultQueue() queue.VkQueue {
    return queue.VkQueue{
        .queue_family_index = 0,
        .queue = null,
        .cmd_pool = queue.VkCommandPool{
            .pool_handle = null,
            .cmd_buffer_idx = 0,
            .cmd_buffers = null,
            .queue_ptr = null,
        },
        .stage_flags = 0,
        .transfer_only = false,
    };
}

// Discovers queue families from physical device and populates compute/transfer queues.
// Parameters:
//   - device: VkDevice to initialize
//   - queue_family_props: Queue family properties from vkGetPhysicalDeviceQueueFamilyProperties
pub fn discoverAndInitQueues(
    device: *VkDevice,
    queue_family_props: []const vk.vk.QueueFamilyProperties,
) !void {
    // Find compute queue family: requires COMPUTE, avoid GRAPHICS if possible, prefer independent family
    const compute_queue_family_index = try queue.find_queue_family_index(
        queue_family_props,
        .{ .compute = true },
        .{ .graphics = true },
        -1,
        1,
    );

    // Find transfer queue family: requires TRANSFER, avoid COMPUTE|GRAPHICS if possible, don't reuse compute
    const transfer_queue_family_index = try queue.find_queue_family_index(
        queue_family_props,
        .{ .transfer = true },
        .{ .compute = true, .graphics = true },
        @as(i32, @intCast(compute_queue_family_index)),
        1,
    );

    // Determine if using single queue (compute == transfer AND only 1 queue in family)
    device.single_queue = (compute_queue_family_index == transfer_queue_family_index) and
        queue_family_props[compute_queue_family_index].queue_count == 1;

    // Initialize compute queue
    const compute_stage_flags = if (transfer_queue_family_index == compute_queue_family_index)
        queue.StageFlags.ComputeAndTransfer
    else
        queue.StageFlags.ComputeShader;

    queue.create(
        &device.compute_queue,
        compute_queue_family_index,
        compute_stage_flags,
        false,
        null, // Handle populated later by real device creation
    );

    // Initialize transfer queue
    const transfer_stage_flags = if (device.single_queue)
        queue.StageFlags.ComputeAndTransfer
    else
        queue.StageFlags.Transfer;

    if (device.single_queue) {
        // Single queue mode: copy compute queue descriptor but keep separate command pool
        queue.copy_from(&device.transfer_queue, &device.compute_queue);
        queue.init_command_pool(&device.transfer_queue.cmd_pool, &device.transfer_queue);
    } else {
        // Dual queue mode: independent transfer queue
        queue.create(
            &device.transfer_queue,
            transfer_queue_family_index,
            transfer_stage_flags,
            true, // transfer_only = true for dedicated transfer queue
            null,
        );
    }
}

pub fn cleanupQueueCommandPools(device: *VkDevice) void {
    queue.maybe_cleanup_command_pool(&device.compute_queue.cmd_pool);
    queue.maybe_cleanup_command_pool(&device.transfer_queue.cmd_pool);
}

/// Global device storage
pub const MAX_DEVICES: usize = 16;
var vk_devices_storage: [MAX_DEVICES]?*VkDevice = @as([MAX_DEVICES]?*VkDevice, @splat(null));
var vk_devices_count: usize = 0;

/// Get a device by index
pub fn getDevice(idx: usize) ?*VkDevice {
    if (idx >= MAX_DEVICES) return null;
    return vk_devices_storage[idx];
}

/// Store a device at the given index
pub fn setDevice(idx: usize, device: *VkDevice) void {
    if (idx >= MAX_DEVICES) return;
    vk_devices_storage[idx] = device;
    if (idx >= vk_devices_count) {
        vk_devices_count = idx + 1;
    }
}

/// Get the number of initialized devices
pub fn getDeviceCount() usize {
    return vk_devices_count;
}

/// Cleanup all cached devices
pub fn deinitAllDevices(allocator: std.mem.Allocator) void {
    for (0..vk_devices_count) |i| {
        if (vk_devices_storage[i]) |dev| {
            dev.deinit();
            allocator.destroy(dev);
            vk_devices_storage[i] = null;
        }
    }
    vk_devices_count = 0;
}
