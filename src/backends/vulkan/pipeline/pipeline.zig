// Vulkan compute pipeline management, shader loading, and dispatch

const std = @import("std");
const shader = @import("shader.zig");
const vk_mod = @import("../core/vk.zig");
const vk = vk_mod.vk;
const device_mod = @import("../device/device.zig");
const context_mod = @import("../core/context.zig");
const utils = @import("../utils.zig");
const env = @import("../env.zig");
const descriptor = @import("descriptor.zig");

fn validateDispatchDescriptorCount(parameter_count: u32, binding_count: usize) error{TooManyDescriptorBindings}!void {
    if (parameter_count > descriptor.MAX_PARAMETER_COUNT or binding_count > descriptor.MAX_PARAMETER_COUNT) {
        return error.TooManyDescriptorBindings;
    }
}

fn validatePushConstantSize(max_push_constants_size: u32, push_constant_size: u32) error{PushConstantSizeExceeded}!void {
    if (max_push_constants_size > 0 and push_constant_size > max_push_constants_size) {
        return error.PushConstantSizeExceeded;
    }
}

fn validateWorkgroupCount(max_work_group_count: [3]u32, wg: [3]usize) error{WorkgroupCountExceeded}!void {
    for (0..3) |axis| {
        if (wg[axis] > std.math.maxInt(u32)) return error.WorkgroupCountExceeded;
        if (max_work_group_count[axis] > 0 and wg[axis] > max_work_group_count[axis]) {
            return error.WorkgroupCountExceeded;
        }
    }
}

// =============================================================================
// Descriptor Pool Management
// =============================================================================

// Descriptor set pool for reusing descriptor sets across submissions.
// Manages allocation and cycling through pre-allocated descriptor sets.
// Refactor: Uses typed vk.DescriptorPool and vk.DescriptorSet instead of *anyopaque
pub const VkDescriptorPool = struct {
    pool: vk.DescriptorPool = .null_handle,
    sets: std.ArrayList(vk.DescriptorSet),
    set_idx: usize = 0, // Current descriptor set index (cycles through sets)
    device: vk.Device = .null_handle,
    allocator: std.mem.Allocator,

    pub fn init(allocator: std.mem.Allocator) VkDescriptorPool {
        return VkDescriptorPool{
            .pool = .null_handle,
            .sets = std.ArrayList(vk.DescriptorSet).empty,
            .set_idx = 0,
            .device = .null_handle,
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *VkDescriptorPool, vkd: ?vk.DeviceWrapper) void {
        if (vkd) |d| {
            if (self.pool != .null_handle) {
                d.destroyDescriptorPool(self.device, self.pool, null);
            }
        }
        self.sets.deinit(self.allocator);
        self.pool = .null_handle;
        self.set_idx = 0;
        self.device = .null_handle;
    }

    pub fn next_set(self: *VkDescriptorPool) ?vk.DescriptorSet {
        if (self.set_idx >= self.sets.items.len) {
            return null;
        }
        const set = self.sets.items[self.set_idx];
        self.set_idx += 1;
        return set;
    }

    pub fn reset(self: *VkDescriptorPool, vkd: ?vk.DeviceWrapper) !void {
        if (self.pool != .null_handle) {
            const d = vkd orelse return error.NoDeviceWrapper;
            try d.resetDescriptorPool(self.device, self.pool, .{});
        }
        // Keep descriptor sets unavailable if Vulkan failed to reset the pool.
        self.set_idx = 0;
    }

    // Create descriptor pool with specified size
    pub fn create(self: *VkDescriptorPool, dev: *device_mod.VkDevice, max_sets: u32, bindings_per_set: u32) !void {
        const vkd = dev.vkd orelse return error.NoDeviceWrapper;

        const pool_size = vk.DescriptorPoolSize{
            .type = .storage_buffer,
            .descriptor_count = max_sets * bindings_per_set,
        };

        const pool_info = vk.DescriptorPoolCreateInfo{
            .flags = .{ .free_descriptor_set = true },
            .max_sets = max_sets,
            .pool_size_count = 1,
            .p_pool_sizes = @ptrCast(&pool_size),
        };

        self.pool = vkd.createDescriptorPool(dev.device, &pool_info, null) catch |err| {
            std.log.err("Failed to create descriptor pool: {}", .{err});
            return error.DescriptorPoolCreationFailed;
        };
        self.device = dev.device;
    }
};

// Generic helpers to calculate push constant size and get data pointer
// These are template functions in vendor code, here implemented as concept docs

// push_constant_size(const T& t) -> size_t
// Returns sizeof(T) for any struct T
// Usage: For push_constant of type MyStruct, returns @sizeOf(MyStruct)

// push_constant_data(const T& t) -> const void*
// Returns &t (address of push constant struct)
// Usage: To get bytes to copy into command buffer

// Represents a compiled compute pipeline with shader module, layout, and metadata.
// Refactor: Uses typed vk.ShaderModule, vk.PipelineLayout, vk.Pipeline instead of *anyopaque
//
// Fields:
//   name: Pipeline identifier for logging
//   shader_module: vk::ShaderModule loaded from SPIR-V bytecode
//   layout: vk::PipelineLayout with descriptor sets and push constant ranges
//   pipeline: vk::Pipeline (computed pipeline object)
//   push_constant_size: Total size of push constants in bytes
//   parameter_count: Number of descriptor buffer bindings (MAX_PARAMETER_COUNT = 16)
//   wg_denoms: [3] Work group denominator for each dimension (optimization dividing factors)
//   alignment: Memory alignment requirement (e.g., for push constants or buffer offsets)
//   initialized: True if fields populated by create_pipeline (not compiled yet)
//   needed: Atomic flag set by ggml_compute to request compilation
//   compiled: Atomic flag set true when shader successfully compiled
//   register_count: GPU register usage (extracted from executable properties)
// Refactor: Renamed from VkPipelineStruct, removed pointer alias VkPipeline (was = *VkPipeline)
pub const VkPipeline = struct {
    name: []const u8,
    shader_module: vk.ShaderModule = .null_handle,
    layout: vk.PipelineLayout = .null_handle,
    pipeline: vk.Pipeline = .null_handle,
    dsl: vk.DescriptorSetLayout = .null_handle, // Descriptor set layout
    owns_dsl: bool = true,
    push_descriptor: bool = false,
    push_constant_size: u32,
    parameter_count: u32,
    wg_denoms: [3]u32, // Work group denominator for [x, y, z] dimensions
    max_work_group_count: [3]u32 = .{ 0, 0, 0 }, // Cached from VkDevice (0 = unknown/unset)
    alignment: u32, // Renamed from 'align' (reserved keyword in Zig)
    initialized: bool = false,
    is_cm1: bool = false, // Compiled from a VK_KHR_cooperative_matrix (*_cm1) shader
    is_cm2: bool = false, // Compiled from a VK_NV_cooperative_matrix2 (*_cm2) shader
    needed: std.atomic.Value(bool) = std.atomic.Value(bool).init(false), // Request compilation
    compiled: std.atomic.Value(bool) = std.atomic.Value(bool).init(false), // Compilation complete
    register_count: u32 = 0,

    pub fn deinit(self: *VkPipeline, dev: ?*device_mod.VkDevice, allocator: std.mem.Allocator) void {
        if (dev) |device| {
            destroy_pipeline(device, self);
        }
        allocator.free(self.name);
        allocator.destroy(self);
    }
};

fn allocOwnedPipeline(
    allocator: std.mem.Allocator,
    name: []const u8,
    push_constant_size: u32,
    parameter_count: u32,
    wg_denoms: [3]u32,
    alignment: u32,
) !*VkPipeline {
    const name_owned = try allocator.dupe(u8, name);
    errdefer allocator.free(name_owned);

    const pipeline_ptr = try allocator.create(VkPipeline);
    errdefer allocator.destroy(pipeline_ptr);

    pipeline_ptr.* = .{
        .name = name_owned,
        .push_constant_size = push_constant_size,
        .parameter_count = parameter_count,
        .wg_denoms = wg_denoms,
        .alignment = alignment,
    };

    return pipeline_ptr;
}

// Groups three pipeline variants for matrix multiplication (large, medium, small).
// Each variant optimizes for different problem sizes.
//
// Variants:
//   l (large): For large matrices (prefer throughput)
//   m (medium): For medium matrices (balanced)
//   s (small): For small matrices (prefer latency)
//   a_l, a_m, a_s: Aligned variants (memory-aligned buffer optimization)
//
// The is_empty() check returns true if all unaligned variants are null
// (at least one unaligned variant must exist, aligned variants are optional).
// Refactor: Renamed from VkMatmulPipelineStruct, removed pointer alias VkMatmulPipeline (was = *VkMatmulPipeline)
pub const VkMatmulPipeline = struct {
    l: ?*VkPipeline = null,
    m: ?*VkPipeline = null,
    s: ?*VkPipeline = null,
    a_l: ?*VkPipeline = null, // Aligned variants
    a_m: ?*VkPipeline = null,
    a_s: ?*VkPipeline = null,

    pub fn is_empty(self: *const VkMatmulPipeline) bool {
        return self.l == null and self.m == null and self.s == null;
    }

    pub fn deinit(self: *VkMatmulPipeline, dev: ?*device_mod.VkDevice, allocator: std.mem.Allocator) void {
        inline for (.{ "l", "m", "s", "a_l", "a_m", "a_s" }) |field_name| {
            if (@field(self, field_name)) |pipeline_ptr| {
                pipeline_ptr.deinit(dev, allocator);
                @field(self, field_name) = null;
            }
        }
    }
};

// Holds both FP32 accumulation and FP16 accumulation pipeline groups.
// Enables type-specific optimization (e.g., faster FP16 ops on some hardware).
pub const VkMatmulPipeline2 = struct {
    f32acc: VkMatmulPipeline, // FP32 accumulation variants
    f16acc: VkMatmulPipeline, // FP16 accumulation variants

    pub fn init(allocator: std.mem.Allocator) !VkMatmulPipeline2 {
        const f32_pipelines = try allocator.create(VkMatmulPipeline);
        f32_pipelines.* = VkMatmulPipeline{};

        const f16_pipelines = try allocator.create(VkMatmulPipeline);
        f16_pipelines.* = VkMatmulPipeline{};

        return VkMatmulPipeline2{
            .f32acc = f32_pipelines,
            .f16acc = f16_pipelines,
        };
    }

    pub fn deinit(self: *VkMatmulPipeline2, allocator: std.mem.Allocator) void {
        allocator.destroy(self.f32acc);
        allocator.destroy(self.f16acc);
    }
};

// Creates a compute pipeline from SPIR-V bytecode with specialization constants and robustness control.
// Refactor: Now uses typed Vulkan FFI instead of placeholders
//
// Parameters:
//   dev: Target Vulkan device for pipeline compilation
//   p: Output pipeline structure (shader_module, layout, pipeline fields populated)
//   spv_data: SPIR-V bytecode (binary shader) as u32 slice
//   entrypoint: Shader entry point name (e.g., "main")
//   parameter_count: Number of descriptor buffer bindings in shader
//   push_constant_size: Size of push constants in bytes
//   wg_denoms: [3] Work group denominator (optimization dividing factors)
//   spec_constants: Specialization constants for shader compilation
//   disable_robustness: If true, disable pipeline robustness checks (faster, less safe)
//   require_full_subgroups: If true, require full subgroup execution (wavefront optimization)
//   required_subgroup_size: If > 0, force specific subgroup size (vendor extension)
pub fn create_pipeline(
    dev: *device_mod.VkDevice,
    p: *VkPipeline,
    spv_data: []const u32,
    entrypoint: [*:0]const u8,
    parameter_count: u32,
    push_constant_size: u32,
    wg_denoms: [3]u32,
    spec_constants: []const u32,
    disable_robustness: bool,
    require_full_subgroups: bool,
    required_subgroup_size: u32,
    allocator: std.mem.Allocator,
) !void {
    const vkd = dev.vkd orelse return error.NoDeviceWrapper;
    _ = allocator;

    validatePushConstantSize(dev.max_push_constants_size, push_constant_size) catch |err| {
        std.log.err(
            "Pipeline '{s}' push constant size ({d}) exceeds device limit ({d})",
            .{ p.name, push_constant_size, dev.max_push_constants_size },
        );
        return err;
    };

    // 1. Create shader module from SPIR-V
    const shader_module_info = vk.ShaderModuleCreateInfo{
        .flags = .{},
        .code_size = spv_data.len * @sizeOf(u32),
        .p_code = spv_data.ptr,
    };

    const shader_module = vkd.createShaderModule(dev.device, &shader_module_info, null) catch |err| {
        std.log.err("Failed to create shader module for '{s}': {}", .{ p.name, err });
        return error.ShaderModuleCreationFailed;
    };
    errdefer vkd.destroyShaderModule(dev.device, shader_module, null);

    // 2. Use the device shared descriptor set layout (preferring push-descriptor layout when available).
    // Vendor uses a single fixed layout (MAX_PARAMETER_COUNT storage buffers) across all pipelines.
    const use_push_desc = dev.push_descriptor and dev.push_dsl != .null_handle;
    const dsl = if (use_push_desc) dev.push_dsl else dev.dsl;
    if (dsl == .null_handle) {
        return error.DescriptorSetLayoutCreationFailed;
    }

    // 3. Create pipeline layout with push constant range
    const pcr = vk.PushConstantRange{
        .stage_flags = .{ .compute = true },
        .offset = 0,
        .size = push_constant_size,
    };

    const layout_info = vk.PipelineLayoutCreateInfo{
        .flags = .{},
        .set_layout_count = 1,
        .p_set_layouts = @ptrCast(&dsl),
        .push_constant_range_count = if (push_constant_size > 0) 1 else 0,
        .p_push_constant_ranges = if (push_constant_size > 0) @ptrCast(&pcr) else null,
    };

    const pipeline_layout = vkd.createPipelineLayout(dev.device, &layout_info, null) catch |err| {
        std.log.err("Failed to create pipeline layout: {}", .{err});
        return error.PipelineLayoutCreationFailed;
    };
    errdefer vkd.destroyPipelineLayout(dev.device, pipeline_layout, null);

    // 4. Build specialization info if constants provided
    var spec_map_entries: [32]vk.SpecializationMapEntry = undefined;
    var spec_info: ?vk.SpecializationInfo = null;

    if (spec_constants.len > 0) {
        for (0..@min(spec_constants.len, 32)) |i| {
            spec_map_entries[i] = vk.SpecializationMapEntry{
                .constant_id = @intCast(i),
                .offset = @intCast(i * @sizeOf(u32)),
                .size = @sizeOf(u32),
            };
        }

        spec_info = vk.SpecializationInfo{
            .map_entry_count = @intCast(@min(spec_constants.len, 32)),
            .p_map_entries = &spec_map_entries,
            .data_size = @min(spec_constants.len, 32) * @sizeOf(u32),
            .p_data = @ptrCast(spec_constants.ptr),
        };
    }

    // 5. Build pipeline stage flags for subgroup size control
    // VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT = 0x2
    // VK_PIPELINE_SHADER_STAGE_CREATE_ALLOW_VARYING_SUBGROUP_SIZE_BIT = 0x1
    var stage_flags: vk.PipelineShaderStageCreateFlags = .{};
    if (require_full_subgroups and dev.subgroup_require_full_support) {
        stage_flags.require_full_subgroups = true;
    }

    // 6. Build subgroup size create info if required (VK_EXT_subgroup_size_control)
    var subgroup_size_info: ?vk.PipelineShaderStageRequiredSubgroupSizeCreateInfo = null;
    if (required_subgroup_size > 0) {
        if (dev.canRequireSubgroupSize(required_subgroup_size)) {
            subgroup_size_info = vk.PipelineShaderStageRequiredSubgroupSizeCreateInfo{
                .required_subgroup_size = required_subgroup_size,
            };
        } else {
            std.log.warn(
                "Pipeline '{s}' requested subgroup_size={d}, but driver cannot pin it (ctrl={} req_compute={} range=[{d},{d}])",
                .{ p.name, required_subgroup_size, dev.subgroup_size_control, dev.subgroup_required_size_stages_compute, dev.subgroup_min_size, dev.subgroup_max_size },
            );
        }
    }

    // 7. Build robustness create info if disabling robustness (VK_EXT_pipeline_robustness)
    var robustness_info: ?vk.PipelineRobustnessCreateInfoEXT = null;
    if (disable_robustness and dev.pipeline_robustness) {
        robustness_info = vk.PipelineRobustnessCreateInfoEXT{
            .storage_buffers = .disabled_ext,
            .uniform_buffers = .disabled_ext,
            .vertex_inputs = .disabled_ext,
            .images = .disabled_ext,
        };
    }

    // 8. Create compute pipeline with stage info
    const stage_info = vk.PipelineShaderStageCreateInfo{
        .p_next = if (subgroup_size_info != null) @ptrCast(&subgroup_size_info.?) else null,
        .flags = stage_flags,
        .stage = .{ .compute = true },
        .module = shader_module,
        .p_name = entrypoint,
        .p_specialization_info = if (spec_info != null) &spec_info.? else null,
    };

    const pipeline_info = vk.ComputePipelineCreateInfo{
        .p_next = if (robustness_info != null) @ptrCast(&robustness_info.?) else null,
        .flags = .{},
        .stage = stage_info,
        .layout = pipeline_layout,
        .base_pipeline_handle = .null_handle,
        .base_pipeline_index = -1,
    };

    var pipelines: [1]vk.Pipeline = undefined;
    const infos = [1]vk.ComputePipelineCreateInfo{pipeline_info};
    const create_result = blk: {
        if (dev.pipeline_cache != .null_handle) {
            std.Io.Threaded.mutexLockUncancelable(&dev.pipeline_cache_mutex);
            defer std.Io.Threaded.mutexUnlock(&dev.pipeline_cache_mutex);
            const res = vkd.createComputePipelines(dev.device, dev.pipeline_cache, &infos, null, &pipelines);
            if (res) |_| {
                dev.pipeline_cache_dirty = true;
                dev.pipeline_cache_generation +%= 1;
            } else |_| {}
            break :blk res;
        }
        break :blk vkd.createComputePipelines(dev.device, .null_handle, &infos, null, &pipelines);
    };
    _ = create_result catch |err| {
        std.log.err("Failed to create compute pipeline '{s}': {}", .{ p.name, err });
        return error.ComputePipelineCreationFailed;
    };

    // Store handles in pipeline struct
    p.shader_module = shader_module;
    p.dsl = dsl;
    p.owns_dsl = false;
    p.push_descriptor = use_push_desc;
    p.layout = pipeline_layout;
    p.pipeline = pipelines[0];
    p.parameter_count = parameter_count;
    p.push_constant_size = push_constant_size;
    p.wg_denoms = wg_denoms;
    p.max_work_group_count = dev.max_compute_work_group_count;
    p.initialized = true;
    p.compiled.store(true, .release);

    std.log.debug("Created pipeline '{s}' with {} parameters", .{ p.name, parameter_count });
}

// Records a compute dispatch command into the current command buffer with pipeline binding and descriptor updates.
//
// Template signature (C++):
//   template <typename T>
//   static void ggml_vk_dispatch_pipeline(ggml_backend_vk_context* ctx, vk_context& subctx,
//       vk_pipeline& pipeline, std::initializer_list<vk::DescriptorBufferInfo> const& descriptor_buffer_infos,
//       const T &push_constants, std::array<uint32_t, 3> elements)
//
// Parameters:
//   ctx: Backend context (nullptr allowed, used for logging and descriptor set management)
//   subctx: Context with active command buffer for dispatch recording
//   pipeline: Compiled compute pipeline to bind
//   descriptor_buffer_infos: ArrayList of buffer descriptors (storage buffers for shader access)
//   push_constants: Struct instance (generic T) with push constant data
//   push_constants_size: Size in bytes of push_constants struct (use @sizeOf(T))
//   elements: [3] Problem size elements in each dimension (before dividing by workgroup denoms)
//
// Process:
//   1. Calculate workgroup counts: wg[i] = ceil_div(elements[i], pipeline->wg_denoms[i])
//   2. Validate descriptor count matches pipeline->parameter_count (GGML_ASSERT)
//   3. Get next descriptor set from context pool (ctx->descriptor_set_idx++)
//   4. Update descriptor set with buffer bindings via device.updateDescriptorSets()
//      - Each buffer binding is vk::DescriptorBufferInfo with buffer handle, offset, range
//      - Write to descriptor set as vk::DescriptorType::eStorageBuffer
//   5. Push push_constants into pipeline layout at offset 0
//      - Stage: vk::ShaderStageFlagBits::eCompute
//      - Data size: push_constants_size bytes
//   6. Bind pipeline to compute pipeline point (vk::PipelineBindPoint::eCompute)
//   7. Bind descriptor set[0] to pipeline layout
//   8. Record dispatch command (vkCmdDispatch) with calculated workgroup counts
//
// Key Design:
//   - Descriptor sets pre-allocated from context pool (ctx->descriptor_sets)
//   - Workgroup denominator allows optimization specialization (block size tuning)
//   - Generic push_constants parameter (caller passes @sizeOf and &constant_struct)
//   - All recorded to current submission's command buffer (subctx->s->buffer)
//   - Buffer barriers (sync_buffers) should be called before first dispatch
//
// Example usage (from vendor line 6395):
//   ggml_vk_dispatch_pipeline(ctx, subctx, pipeline,
//       {descriptor_a, descriptor_b, descriptor_d},
//       push_constants_struct,
//       {matrix_m, matrix_n, batch_size});
// Records a compute dispatch command into the current command buffer with pipeline binding and descriptor updates.
// Refactor: Now uses typed Vulkan FFI instead of placeholders
//
// Parameters:
//   subctx: Context with active command buffer for dispatch recording
//   p: Compiled compute pipeline to bind
//   descriptor_buffer_infos: Slice of buffer descriptors (storage buffers for shader access)
//   push_constants_data: Push constant data bytes
//   elements: [3] Problem size elements in each dimension (before dividing by workgroup denoms)
//   descriptor_set: Pre-allocated descriptor set to update and bind
//   vkd: Device wrapper for Vulkan calls
pub fn dispatch_pipeline(
    subctx: *context_mod.VkContext,
    p: *VkPipeline,
    descriptor_buffer_infos: []const vk.DescriptorBufferInfo,
    push_constants_data: []const u8,
    elements: [3]u32,
    descriptor_set: vk.DescriptorSet,
    vkd: vk.DeviceWrapper,
    device: vk.Device,
) !void {
    // Reject placeholder/uncompiled pipelines early.
    if (p.pipeline == .null_handle or p.layout == .null_handle or p.dsl == .null_handle) {
        return error.PipelineNotReady;
    }
    if (!p.compiled.load(.acquire)) {
        return error.PipelineNotReady;
    }

    // Validate context has active submission
    if (subctx.s == null) {
        return error.NoActiveSubmission;
    }

    const cmd_buf = subctx.s.?.buffer;

    try validateDispatchDescriptorCount(p.parameter_count, descriptor_buffer_infos.len);

    // Validate inputs
    if (descriptor_buffer_infos.len != p.parameter_count) {
        std.log.warn(
            "Vulkan dispatch descriptor count mismatch for pipeline '{s}': got {}, expected {}",
            .{ p.name, descriptor_buffer_infos.len, p.parameter_count },
        );
        return error.DescriptorCountMismatch;
    }

    if (!p.push_descriptor and descriptor_set == .null_handle) {
        std.log.err("Vulkan dispatch for pipeline '{s}' received a null descriptor set", .{p.name});
        return error.InvalidDescriptorSet;
    }
    if (p.push_descriptor and vkd.dispatch.vkCmdPushDescriptorSetKHR == null) {
        return error.PipelineNotReady;
    }
    for (descriptor_buffer_infos, 0..) |info, i| {
        if (info.buffer == .null_handle or info.range == 0) {
            std.log.err(
                "Vulkan dispatch for pipeline '{s}' received an invalid buffer descriptor at slot {} (buffer={x} offset={} range={})",
                .{ p.name, i, @backingInt(info.buffer), info.offset, info.range },
            );
            return error.InvalidDescriptorBuffer;
        }
    }

    if (subctx.trace_descriptor_updates) {
        std.debug.print(
            "vk descriptor update: pipeline='{s}' device={x} set={x} bindings={}\n",
            .{ p.name, @backingInt(device), @backingInt(descriptor_set), descriptor_buffer_infos.len },
        );
        for (descriptor_buffer_infos, 0..) |info, i| {
            std.debug.print("  binding {}: buffer={x} offset={} range={}\n", .{
                i, @backingInt(info.buffer), info.offset, info.range,
            });
        }
    }

    // Calculate workgroup counts by dividing problem size by denominators
    const wg0 = utils.ceil_div(elements[0], p.wg_denoms[0]);
    const wg1 = utils.ceil_div(elements[1], p.wg_denoms[1]);
    const wg2 = utils.ceil_div(elements[2], p.wg_denoms[2]);
    validateWorkgroupCount(p.max_work_group_count, .{ wg0, wg1, wg2 }) catch |err| {
        std.log.err(
            "Vulkan dispatch for pipeline '{s}' exceeds max_compute_work_group_count: wg=[{d},{d},{d}] max=[{d},{d},{d}]",
            .{ p.name, wg0, wg1, wg2, p.max_work_group_count[0], p.max_work_group_count[1], p.max_work_group_count[2] },
        );
        return err;
    };

    // Prepare contiguous storage buffer bindings as a single descriptor write.
    // The Vulkan struct fields for non-buffer descriptor info pointers are not optional in
    // our bindings, but they are ignored for `.storage_buffer`. Provide stable dummy
    // pointers to avoid passing `undefined` pointers into the driver.
    var dummy_image_info: vk.DescriptorImageInfo = std.mem.zeroes(vk.DescriptorImageInfo);
    var dummy_texel_view: vk.BufferView = .null_handle;
    const write = if (descriptor_buffer_infos.len > 0) vk.WriteDescriptorSet{
        .dst_set = if (p.push_descriptor) .null_handle else descriptor_set,
        .dst_binding = 0,
        .dst_array_element = 0,
        .descriptor_count = @intCast(descriptor_buffer_infos.len),
        .descriptor_type = .storage_buffer,
        .p_image_info = @ptrCast(&dummy_image_info), // Not used for storage buffers
        .p_buffer_info = descriptor_buffer_infos.ptr,
        .p_texel_buffer_view = @ptrCast(&dummy_texel_view), // Not used for storage buffers
    } else undefined;
    if (!p.push_descriptor and descriptor_buffer_infos.len > 0) {
        vkd.updateDescriptorSets(device, &.{write}, null);
    }

    // Record commands into command buffer
    // 1. Push push constants
    if (push_constants_data.len > 0 and p.push_constant_size > 0) {
        if (subctx.trace_dispatch) {
            // Print minimal dispatch info for triage (device crashes may follow this)
            std.debug.print("vk dispatch: pipeline={s} elements=[{d},{d},{d}] wg_denoms=[{d},{d},{d}] pc_size={d} bytes_all=", .{ p.name, elements[0], elements[1], elements[2], p.wg_denoms[0], p.wg_denoms[1], p.wg_denoms[2], push_constants_data.len });
            // Show ALL bytes with proper hex formatting
            for (push_constants_data) |b| {
                std.debug.print("{x:0>2} ", .{b});
            }
            std.debug.print("\n", .{});
            // Also print descriptor buffer handles
            var _dbi_idx: usize = 0;
            for (descriptor_buffer_infos) |di| {
                std.debug.print("  desc[{d}] buffer={x} offset={d} range={d}\n", .{ _dbi_idx, di.buffer, di.offset, di.range });
                _dbi_idx += 1;
            }
        }

        vkd.cmdPushConstants(
            cmd_buf,
            p.layout,
            .{ .compute = true },
            0,
            @intCast(push_constants_data.len),
            push_constants_data.ptr,
        );
    }

    // 2. Bind compute pipeline
    vkd.cmdBindPipeline(cmd_buf, .compute, p.pipeline);

    // 3. Push or bind descriptor set
    if (p.push_descriptor) {
        if (descriptor_buffer_infos.len > 0) {
            vkd.cmdPushDescriptorSetKHR(cmd_buf, .compute, p.layout, 0, &.{write});
        }
    } else {
        const desc_sets = [_]vk.DescriptorSet{descriptor_set};
        vkd.cmdBindDescriptorSets(
            cmd_buf,
            .compute,
            p.layout,
            0, // first set
            &desc_sets,
            null, // no dynamic offsets
        );
    }

    // 4. Record dispatch
    vkd.cmdDispatch(cmd_buf, @intCast(wg0), @intCast(wg1), @intCast(wg2));
}

// Helper: Cleanup pipeline resources
// Refactor: Now uses typed Vulkan FFI
pub fn destroy_pipeline(
    dev: *device_mod.VkDevice,
    p: *VkPipeline,
) void {
    const vkd = dev.vkd orelse return;

    if (p.pipeline != .null_handle) {
        vkd.destroyPipeline(dev.device, p.pipeline, null);
        p.pipeline = .null_handle;
    }
    if (p.layout != .null_handle) {
        vkd.destroyPipelineLayout(dev.device, p.layout, null);
        p.layout = .null_handle;
    }
    if (p.owns_dsl and p.dsl != .null_handle) {
        vkd.destroyDescriptorSetLayout(dev.device, p.dsl, null);
        p.dsl = .null_handle;
    }
    if (p.shader_module != .null_handle) {
        vkd.destroyShaderModule(dev.device, p.shader_module, null);
        p.shader_module = .null_handle;
    }

    p.compiled.store(false, .release);
    p.initialized = false;
}

// =============================================================================
// Higher-level Pipeline Creation API (using shader module)
// =============================================================================

// Higher-level pipeline creation that uses ShaderData and SpecializationConstants.
//
// This wraps create_pipeline with a cleaner API using typed shader data.
//
// Parameters:
//   dev: Target Vulkan device
//   pipeline: Output pipeline (will be populated)
//   name: Pipeline name for logging/debugging
//   shader_data: ShaderData containing SPIR-V bytecode
//   parameter_count: Number of descriptor bindings
//   push_constant_size: Size of push constants struct
//   wg_denoms: Workgroup denominators for dispatch calculation
//   spec_constants: Specialization constants for shader compilation
//   alignment: Alignment requirement for memory operations
//   disable_robustness: Disable pipeline robustness (faster, less safe)
//   require_full_subgroups: Require full subgroup execution
//   required_subgroup_size: Force specific subgroup size (0 = auto)
pub fn create_pipeline_from_shader(
    dev: *device_mod.VkDevice,
    p: *VkPipeline,
    name: []const u8,
    shader_data: shader.ShaderData,
    parameter_count: u32,
    push_constant_size: u32,
    wg_denoms: [3]u32,
    spec_constants: shader.SpecializationConstants,
    alignment_value: u32,
    disable_robustness: bool,
    require_full_subgroups: bool,
    required_subgroup_size: u32,
    allocator: std.mem.Allocator,
) !void {
    // Validate shader data
    shader_data.isValidSpirV() catch |err| {
        std.log.warn("Invalid SPIR-V shader data for '{s}': {s}", .{ shader_data.name, @errorName(err) });
        return error.InvalidShaderData;
    };

    if (shader_data.data.len % @sizeOf(u32) != 0) {
        return error.InvalidShaderData;
    }

    const u32_count: usize = shader_data.data.len / @sizeOf(u32);
    var tmp_u32: ?[]u32 = null;
    const spv_u32: []const u32 = blk: {
        if (std.mem.isAligned(@intFromPtr(shader_data.data.ptr), @alignOf(u32))) {
            const ptr: [*]const u32 = @ptrCast(@alignCast(shader_data.data.ptr));
            break :blk ptr[0..u32_count];
        }

        const owned = try allocator.alignedAlloc(
            u32,
            comptime std.mem.Alignment.fromByteUnits(@alignOf(u32)),
            u32_count,
        );
        tmp_u32 = owned;
        @memcpy(std.mem.sliceAsBytes(owned), shader_data.data);
        break :blk owned;
    };
    defer if (tmp_u32) |owned| allocator.free(owned);

    // Initialize pipeline struct metadata
    // Preserve p.name if already set (e.g., for variant names like "matmul_f16_s")
    if (p.name.len == 0) p.name = name;
    p.parameter_count = parameter_count;
    p.push_constant_size = push_constant_size;
    p.wg_denoms = wg_denoms;
    p.alignment = alignment_value;
    p.initialized = true;

    // Call low-level create_pipeline with shader bytecode
    try create_pipeline(
        dev,
        p,
        spv_u32,
        "main",
        parameter_count,
        push_constant_size,
        wg_denoms,
        spec_constants.data(),
        disable_robustness,
        require_full_subgroups,
        required_subgroup_size,
        allocator,
    );
}

// =============================================================================
// Pipeline Creation with Device Shader Lookup
// =============================================================================

// Create pipeline by looking up shader from device registry
// Convenience function that combines shader lookup and pipeline creation.
pub fn create_pipeline_by_name(
    dev: *device_mod.VkDevice,
    p: *VkPipeline,
    shader_name: []const u8,
    parameter_count: u32,
    push_constant_size: u32,
    wg_denoms: [3]u32,
    spec_constants: shader.SpecializationConstants,
    alignment_value: u32,
    disable_robustness: bool,
    require_full_subgroups: bool,
    required_subgroup_size: u32,
    allocator: std.mem.Allocator,
) !void {
    const selected_shader_name = dev.kernel.shaderFor(shader_name) orelse shader_name;
    // Look up shader from device registry
    const shader_data = dev.getShader(selected_shader_name) orelse {
        std.log.err("ggml_vulkan: Shader '{s}' selected for '{s}' not found in device registry", .{ selected_shader_name, shader_name });
        return error.ShaderNotFound;
    };

    // Create pipeline using the shader
    try create_pipeline_from_shader(
        dev,
        p,
        selected_shader_name,
        shader_data,
        parameter_count,
        push_constant_size,
        wg_denoms,
        spec_constants,
        alignment_value,
        disable_robustness,
        require_full_subgroups,
        required_subgroup_size,
        allocator,
    );
}

// Create pipeline with cache lookup
// Returns existing pipeline if found in cache, otherwise creates and caches new one.
pub fn create_pipeline_cached(
    dev: *device_mod.VkDevice,
    p: *VkPipeline,
    name: []const u8,
    shader_data: shader.ShaderData,
    parameter_count: u32,
    push_constant_size: u32,
    wg_denoms: [3]u32,
    spec_constants: shader.SpecializationConstants,
    alignment_value: u32,
    disable_robustness: bool,
    require_full_subgroups: bool,
    required_subgroup_size: u32,
    cache: *shader.PipelineCache,
    allocator: std.mem.Allocator,
) !void {
    // Build cache key
    const key = shader.PipelineCacheKey{
        .shader_name = name,
        .wg_denoms = wg_denoms,
        .spec_constants_hash = shader.PipelineCache.hashSpecConstants(spec_constants.data()),
        .disable_robustness = disable_robustness,
        .require_full_subgroups = require_full_subgroups,
        .required_subgroup_size = required_subgroup_size,
    };

    // Check cache first
    if (cache.get(key)) |cached| {
        // Copy cached pipeline data
        p.* = cached;
        return;
    }

    // Create new pipeline
    try create_pipeline_from_shader(
        dev,
        p,
        name,
        shader_data,
        parameter_count,
        push_constant_size,
        wg_denoms,
        spec_constants,
        alignment_value,
        disable_robustness,
        require_full_subgroups,
        required_subgroup_size,
        allocator,
    );

    // Cache for future use
    try cache.put(key, p.*);
}

// Create cached pipeline by looking up shader from device registry
// Combines shader lookup with cached pipeline creation.
pub fn create_pipeline_cached_by_name(
    dev: *device_mod.VkDevice,
    p: *VkPipeline,
    shader_name: []const u8,
    parameter_count: u32,
    push_constant_size: u32,
    wg_denoms: [3]u32,
    spec_constants: shader.SpecializationConstants,
    alignment_value: u32,
    disable_robustness: bool,
    require_full_subgroups: bool,
    required_subgroup_size: u32,
    cache: *shader.PipelineCache,
    allocator: std.mem.Allocator,
) !void {
    // Look up shader from device registry
    const shader_data = dev.getShader(shader_name) orelse {
        std.log.err("ggml_vulkan: Shader '{s}' not found in device registry", .{shader_name});
        return error.ShaderNotFound;
    };

    // Create cached pipeline using the shader
    try create_pipeline_cached(
        dev,
        p,
        shader_name,
        shader_data,
        parameter_count,
        push_constant_size,
        wg_denoms,
        spec_constants,
        alignment_value,
        disable_robustness,
        require_full_subgroups,
        required_subgroup_size,
        cache,
        allocator,
    );
}

// =============================================================================
// Matmul Pipeline Helpers
// =============================================================================

// Creates all three variants (L/M/S) of a matmul pipeline.
//
// Parameters:
//   dev: Target Vulkan device
//   pipelines: Output matmul pipeline struct (l, m, s, and aligned variants)
//   base_name: Base shader name (e.g., "matmul_f32")
//   shader_data: ShaderData for the matmul shader
//   parameter_count: Number of descriptor bindings
//   push_constant_size: Size of push constants struct
//   l_wg_denoms, m_wg_denoms, s_wg_denoms: Workgroup denoms for each variant
//   l_warptile, m_warptile, s_warptile: Specialization constants for each variant
//   l_align, m_align, s_align: Alignment for each variant
//   allocator: Allocator for pipeline storage
pub fn create_matmul_pipelines(
    dev: *device_mod.VkDevice,
    pipelines: *VkMatmulPipeline,
    base_name: []const u8,
    shader_data: shader.ShaderData,
    parameter_count: u32,
    push_constant_size: u32,
    l_wg_denoms: [3]u32,
    m_wg_denoms: [3]u32,
    s_wg_denoms: [3]u32,
    l_warptile: shader.SpecializationConstants,
    m_warptile: shader.SpecializationConstants,
    s_warptile: shader.SpecializationConstants,
    l_align: u32,
    m_align: u32,
    s_align: u32,
    allocator: std.mem.Allocator,
) !void {
    _ = base_name; // Used for logging/naming variants

    // Create large variant
    const l_pipeline = try allocOwnedPipeline(allocator, "matmul_l", push_constant_size, parameter_count, l_wg_denoms, l_align);
    try create_pipeline_from_shader(
        dev,
        l_pipeline,
        "matmul_l",
        shader_data,
        parameter_count,
        push_constant_size,
        l_wg_denoms,
        l_warptile,
        l_align,
        false,
        false,
        0,
        allocator,
    );
    pipelines.l = l_pipeline;

    // Create medium variant
    const m_pipeline = try allocOwnedPipeline(allocator, "matmul_m", push_constant_size, parameter_count, m_wg_denoms, m_align);
    try create_pipeline_from_shader(
        dev,
        m_pipeline,
        "matmul_m",
        shader_data,
        parameter_count,
        push_constant_size,
        m_wg_denoms,
        m_warptile,
        m_align,
        false,
        false,
        0,
        allocator,
    );
    pipelines.m = m_pipeline;

    // Create small variant
    const s_pipeline = try allocOwnedPipeline(allocator, "matmul_s", push_constant_size, parameter_count, s_wg_denoms, s_align);
    try create_pipeline_from_shader(
        dev,
        s_pipeline,
        "matmul_s",
        shader_data,
        parameter_count,
        push_constant_size,
        s_wg_denoms,
        s_warptile,
        s_align,
        false,
        false,
        0,
        allocator,
    );
    pipelines.s = s_pipeline;
}

// Destroy all pipelines in a matmul pipeline struct
pub fn destroy_matmul_pipelines(
    dev: *device_mod.VkDevice,
    pipelines: *VkMatmulPipeline,
    allocator: std.mem.Allocator,
) void {
    pipelines.deinit(dev, allocator);
}

// ============================================================================
// Tests
// ============================================================================

test "VkMatmulPipeline.is_empty" {
    // All null - is empty
    const empty = VkMatmulPipeline{};
    try std.testing.expect(empty.is_empty());

    // One variant set - not empty
    var not_empty = VkMatmulPipeline{};
    var dummy: VkPipeline = undefined;
    not_empty.l = &dummy;
    try std.testing.expect(!not_empty.is_empty());
}

test "VkMatmulPipeline.deinit clears owned slots without device" {
    const allocator = std.testing.allocator;

    var matmul_pipeline = VkMatmulPipeline{};
    inline for (.{ "l", "m", "s", "a_l", "a_m", "a_s" }) |field_name| {
        const pipeline_ptr = try allocOwnedPipeline(allocator, field_name, 0, 0, .{ 1, 1, 1 }, 1);
        @field(matmul_pipeline, field_name) = pipeline_ptr;
    }

    matmul_pipeline.deinit(null, allocator);

    inline for (.{ "l", "m", "s", "a_l", "a_m", "a_s" }) |field_name| {
        try std.testing.expect(@field(matmul_pipeline, field_name) == null);
    }
}

test "VkDescriptorPool init" {
    const allocator = std.testing.allocator;
    var pool = VkDescriptorPool.init(allocator);
    defer pool.deinit(null);

    try std.testing.expectEqual(vk.DescriptorPool.null_handle, pool.pool);
    try std.testing.expectEqual(@as(usize, 0), pool.set_idx);
    try std.testing.expectEqual(vk.Device.null_handle, pool.device);
}

test "VkDescriptorPool next_set with empty" {
    const allocator = std.testing.allocator;
    var pool = VkDescriptorPool.init(allocator);
    defer pool.deinit(null);

    // Empty pool should return null
    try std.testing.expectEqual(@as(?vk.DescriptorSet, null), pool.next_set());
}

test "pipeline: descriptor pool reset rewinds descriptor cursor" {
    const allocator = std.testing.allocator;
    var pool = VkDescriptorPool.init(allocator);
    defer pool.deinit(null);

    try pool.sets.append(allocator, @fromBackingInt(@intCast(21)));
    try pool.sets.append(allocator, @fromBackingInt(@intCast(22)));

    try std.testing.expectEqual(@as(?vk.DescriptorSet, @fromBackingInt(@intCast(21))), pool.next_set());
    try std.testing.expectEqual(@as(usize, 1), pool.set_idx);

    try pool.reset(null);
    try std.testing.expectEqual(@as(usize, 0), pool.set_idx);
    try std.testing.expectEqual(@as(?vk.DescriptorSet, @fromBackingInt(@intCast(21))), pool.next_set());
}

test "pipeline: descriptor pool reset failure preserves descriptor cursor" {
    var pool = VkDescriptorPool.init(std.testing.allocator);
    defer pool.deinit(null);

    pool.pool = @fromBackingInt(@intCast(21));
    pool.set_idx = 1;

    try std.testing.expectError(error.NoDeviceWrapper, pool.reset(null));
    try std.testing.expectEqual(@as(usize, 1), pool.set_idx);
}

test "pipeline: dispatch rejects descriptor counts beyond the shared layout" {
    try validateDispatchDescriptorCount(descriptor.MAX_PARAMETER_COUNT, descriptor.MAX_PARAMETER_COUNT);
    try std.testing.expectError(
        error.TooManyDescriptorBindings,
        validateDispatchDescriptorCount(descriptor.MAX_PARAMETER_COUNT + 1, descriptor.MAX_PARAMETER_COUNT + 1),
    );
}

test "VkPipeline default state" {
    const p = VkPipeline{
        .name = "test",
        .push_constant_size = 64,
        .parameter_count = 3,
        .wg_denoms = .{ 1, 1, 1 },
        .alignment = 16,
    };

    try std.testing.expectEqualStrings("test", p.name);
    try std.testing.expectEqual(@as(u32, 64), p.push_constant_size);
    try std.testing.expectEqual(@as(u32, 3), p.parameter_count);
    try std.testing.expectEqual([3]u32{ 1, 1, 1 }, p.wg_denoms);
    try std.testing.expectEqual(@as(u32, 16), p.alignment);
    try std.testing.expect(!p.initialized);
    try std.testing.expect(!p.needed.load(.acquire));
    try std.testing.expect(!p.compiled.load(.acquire));
}

test "create_pipeline rejects missing device wrapper" {
    var dev = device_mod.VkDevice.init(std.testing.allocator, 0);
    var p = VkPipeline{
        .name = "no_device_wrapper",
        .push_constant_size = 0,
        .parameter_count = 0,
        .wg_denoms = .{ 1, 1, 1 },
        .alignment = 1,
    };

    const valid_spv = [_]u32{
        0x07230203,
        0x00010000,
        0x00000000,
        0x00000001,
        0x00010000,
    };

    try std.testing.expectError(
        error.NoDeviceWrapper,
        create_pipeline(
            &dev,
            &p,
            &valid_spv,
            "main",
            0,
            0,
            .{ 1, 1, 1 },
            &[_]u32{},
            false,
            false,
            0,
            std.testing.allocator,
        ),
    );
}

test "create_pipeline_from_shader rejects invalid shader data" {
    var dev = device_mod.VkDevice.init(std.testing.allocator, 0);
    var p = VkPipeline{
        .name = "invalid_shader",
        .push_constant_size = 0,
        .parameter_count = 1,
        .wg_denoms = .{ 1, 1, 1 },
        .alignment = 1,
    };

    const invalid_spv = [_]u8{ 0x00, 0x01, 0x02 };
    const shader_data = shader.ShaderData{
        .name = "invalid_shader",
        .data = &invalid_spv,
        .entrypoint = "main",
    };

    var spec = shader.SpecializationConstants.init(std.testing.allocator);
    defer spec.deinit();

    try std.testing.expectError(
        error.InvalidShaderData,
        create_pipeline_from_shader(
            &dev,
            &p,
            "invalid_shader",
            shader_data,
            1,
            0,
            .{ 1, 1, 1 },
            spec,
            1,
            false,
            false,
            0,
            std.testing.allocator,
        ),
    );
}

test "dispatch_pipeline rejects incomplete pipeline" {
    const allocator = std.testing.allocator;

    var subctx = context_mod.VkContext.init(allocator);
    defer subctx.deinit();

    var p = VkPipeline{
        .name = "incomplete",
        .push_constant_size = 0,
        .parameter_count = 1,
        .wg_denoms = .{ 1, 1, 1 },
        .alignment = 1,
    };

    const descriptor_infos = [_]vk.DescriptorBufferInfo{.{
        .buffer = .null_handle,
        .offset = 0,
        .range = 16,
    }};

    try std.testing.expectError(
        error.PipelineNotReady,
        dispatch_pipeline(
            &subctx,
            &p,
            &descriptor_infos,
            &[_]u8{},
            .{ 1, 1, 1 },
            .null_handle,
            undefined,
            .null_handle,
        ),
    );
}

test "dispatch_pipeline requires active submission" {
    const allocator = std.testing.allocator;

    var subctx = context_mod.VkContext.init(allocator);
    defer subctx.deinit();

    var p = VkPipeline{
        .name = "no_active_submission",
        .pipeline = @fromBackingInt(@intCast(1)),
        .layout = @fromBackingInt(@intCast(2)),
        .dsl = @fromBackingInt(@intCast(3)),
        .push_constant_size = 0,
        .parameter_count = 1,
        .wg_denoms = .{ 1, 1, 1 },
        .alignment = 1,
        .initialized = true,
    };
    p.compiled.store(true, .release);

    const descriptor_infos = [_]vk.DescriptorBufferInfo{.{
        .buffer = @fromBackingInt(@intCast(4)),
        .offset = 0,
        .range = 16,
    }};

    try std.testing.expectError(
        error.NoActiveSubmission,
        dispatch_pipeline(
            &subctx,
            &p,
            &descriptor_infos,
            &[_]u8{},
            .{ 1, 1, 1 },
            @fromBackingInt(@intCast(5)),
            undefined,
            @fromBackingInt(@intCast(6)),
        ),
    );
}

test "dispatch_pipeline validates descriptor count before Vulkan writes" {
    const allocator = std.testing.allocator;

    var subctx = context_mod.VkContext.init(allocator);
    defer subctx.deinit();

    var submission = context_mod.VkSubmission.init(allocator, @fromBackingInt(@intCast(1)));
    defer submission.deinit(allocator);
    subctx.s = &submission;

    var p = VkPipeline{
        .name = "descriptor_count_mismatch",
        .pipeline = @fromBackingInt(@intCast(2)),
        .layout = @fromBackingInt(@intCast(3)),
        .dsl = @fromBackingInt(@intCast(4)),
        .push_constant_size = 0,
        .parameter_count = 2,
        .wg_denoms = .{ 1, 1, 1 },
        .alignment = 1,
        .initialized = true,
    };
    p.compiled.store(true, .release);

    const descriptor_infos = [_]vk.DescriptorBufferInfo{.{
        .buffer = @fromBackingInt(@intCast(5)),
        .offset = 0,
        .range = 16,
    }};

    try std.testing.expectError(
        error.DescriptorCountMismatch,
        dispatch_pipeline(
            &subctx,
            &p,
            &descriptor_infos,
            &[_]u8{},
            .{ 1, 1, 1 },
            @fromBackingInt(@intCast(6)),
            undefined,
            @fromBackingInt(@intCast(7)),
        ),
    );
}

test "pipeline: validatePushConstantSize and validateWorkgroupCount enforce limits" {
    try validatePushConstantSize(0, 256);
    try validatePushConstantSize(128, 128);
    try std.testing.expectError(error.PushConstantSizeExceeded, validatePushConstantSize(128, 132));

    try validateWorkgroupCount(.{ 0, 0, 0 }, .{ 999999, 1, 1 });
    try validateWorkgroupCount(.{ 65535, 65535, 65535 }, .{ 65535, 1, 1 });
    try std.testing.expectError(
        error.WorkgroupCountExceeded,
        validateWorkgroupCount(.{ 65535, 65535, 65535 }, .{ 65536, 1, 1 }),
    );
    try std.testing.expectError(
        error.WorkgroupCountExceeded,
        validateWorkgroupCount(.{ 0, 0, 0 }, .{ @as(usize, std.math.maxInt(u32)) + 1, 1, 1 }),
    );
}
