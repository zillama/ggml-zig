// Device initialization for the Vulkan backend.
//
// This module contains the logic to initialize a Vulkan logical device:
// - Query physical device properties and extensions
// - Create logical device with compute/transfer queues
// - Initialize device capabilities (fp16, cooperative matrix, etc.)
//
// Main functions:
// - getDevice() - equivalent to ggml_vk_get_device (lines 4220-4930)

const std = @import("std");
const vk_mod = @import("../core/vk.zig");
const vk = vk_mod.vk;
const instance_mod = @import("instance.zig");
const device_mod = @import("device.zig");
const queue_mod = @import("queue.zig");
const env = @import("../env.zig");
const profiles = @import("profiles.zig");
const disk_cache = @import("../pipeline/cache.zig");
const descriptor = @import("../pipeline/descriptor.zig");
const embedded_shaders = @import("../pipeline/shaders/embedded.zig");
const memory = @import("../memory/memory.zig");

fn vkBoolToBool(v: anytype) bool {
    return switch (@typeInfo(@TypeOf(v))) {
        .bool => v,
        .int => v != 0,
        .comptime_int => v != 0,
        .@"enum" => @backingInt(v) != 0,
        else => @compileError("vkBoolToBool: unsupported type"),
    };
}

/// Returns the name of the driver_id enum, or "unknown" for unrecognized values.
/// VK_DRIVER_ID values start at 1; 0 means "not set" or "unknown".
fn driverIdName(driver_id: vk.DriverId) []const u8 {
    // Non-exhaustive enum: @tagName panics on unrecognized values, so check first
    const raw = @backingInt(driver_id);
    if (raw == 0) return "unknown";
    // Use std.fmt to try to get the name; fall back to "unknown" if not recognized
    return switch (driver_id) {
        .amd_proprietary => "amd_proprietary",
        .amd_open_source => "amd_open_source",
        .mesa_radv => "mesa_radv",
        .nvidia_proprietary => "nvidia_proprietary",
        .intel_proprietary_windows => "intel_proprietary_windows",
        .intel_open_source_mesa => "intel_open_source_mesa",
        .imagination_proprietary => "imagination_proprietary",
        .qualcomm_proprietary => "qualcomm_proprietary",
        .arm_proprietary => "arm_proprietary",
        .google_swiftshader => "google_swiftshader",
        .ggp_proprietary => "ggp_proprietary",
        .broadcom_proprietary => "broadcom_proprietary",
        .mesa_llvmpipe => "mesa_llvmpipe",
        .moltenvk => "moltenvk",
        .coreavi_proprietary => "coreavi_proprietary",
        .juice_proprietary => "juice_proprietary",
        .verisilicon_proprietary => "verisilicon_proprietary",
        .mesa_turnip => "mesa_turnip",
        .mesa_v3dv => "mesa_v3dv",
        .mesa_panvk => "mesa_panvk",
        .samsung_proprietary => "samsung_proprietary",
        .mesa_venus => "mesa_venus",
        .mesa_dozen => "mesa_dozen",
        .mesa_nvk => "mesa_nvk",
        .imagination_open_source_mesa => "imagination_open_source_mesa",
        .mesa_honeykrisp => "mesa_honeykrisp",
        .vulkan_sc_emulation_on_vulkan => "vulkan_sc_emulation_on_vulkan",
        .mesa_kosmickrisp => "mesa_kosmickrisp",
        _ => "unknown",
    };
}

fn boolToVkBool(comptime T: type, b: bool) T {
    return switch (@typeInfo(T)) {
        .bool => b,
        .int => if (b) @as(T, 1) else @as(T, 0),
        .comptime_int => if (b) @as(T, 1) else @as(T, 0),
        .@"enum" => @as(T, @fromBackingInt(@intCast(@as(u32, @intFromBool(b))))),
        else => @compileError("boolToVkBool: unsupported type"),
    };
}

fn floorLog2U32(v: u32) u32 {
    if (v == 0) return 0;
    return std.math.log2_int(u32, v);
}

fn copyFixedCStr(dst: []u8, src: []const u8) usize {
    const raw = std.mem.sliceTo(src, 0);
    const len = @min(raw.len, dst.len);
    if (len > 0) {
        @memcpy(dst[0..len], raw[0..len]);
    }
    return len;
}

fn queryDeviceCaps(
    device: *device_mod.VkDevice,
    vki: vk_mod.InstanceWrapper,
    physical_device: vk.PhysicalDevice,
) DeviceError!void {
    // Use vkGetPhysicalDevice*2 to populate properties/features chains.
    // This is required to accurately determine subgroup size, maintenance limits,
    // and extension feature support (so we can safely enable features at vkCreateDevice).
    // Note: use @hasField since vulkan-zig puts functions as struct fields in the dispatch table.
    const has_props2 = @hasField(@TypeOf(vki.dispatch), "vkGetPhysicalDeviceProperties2") or
        @hasField(@TypeOf(vki.dispatch), "vkGetPhysicalDeviceProperties2KHR");
    const has_feats2 = @hasField(@TypeOf(vki.dispatch), "vkGetPhysicalDeviceFeatures2") or
        @hasField(@TypeOf(vki.dispatch), "vkGetPhysicalDeviceFeatures2KHR");

    // Best-effort: if the loader/driver doesn't expose these entrypoints via the
    // dispatch table, keep conservative defaults instead of failing backend init.
    if (!has_props2 or !has_feats2) return;

    // ---- Properties2 chain ----
    var props2: vk.PhysicalDeviceProperties2 = std.mem.zeroes(vk.PhysicalDeviceProperties2);
    props2.s_type = .physical_device_properties_2;
    props2.p_next = null;

    // Driver properties (Vulkan 1.2 / VK_KHR_driver_properties). Best-effort.
    // Driver properties are recorded for logging and cache identity only.
    // NOTE: Zig Vulkan bindings differ across versions: some expose
    // `PhysicalDeviceDriverProperties`, others `PhysicalDeviceDriverPropertiesKHR`.
    const has_driver_props_core = @hasDecl(vk, "PhysicalDeviceDriverProperties");
    const has_driver_props_khr = @hasDecl(vk, "PhysicalDeviceDriverPropertiesKHR");
    const has_driver_props = has_driver_props_core or has_driver_props_khr;

    const DriverPropsT = if (has_driver_props_core)
        vk.PhysicalDeviceDriverProperties
    else if (has_driver_props_khr)
        vk.PhysicalDeviceDriverPropertiesKHR
    else
        void;

    var driver_props: DriverPropsT = undefined;
    if (has_driver_props) {
        driver_props = std.mem.zeroes(DriverPropsT);
        driver_props.s_type = if (has_driver_props_core)
            .physical_device_driver_properties
        else
            .physical_device_driver_properties_khr;
        driver_props.p_next = props2.p_next;
        props2.p_next = &driver_props;
    }

    // Vulkan 1.2 properties (for shaderRoundingModeRTEFloat16, etc.)
    var vk12_props: vk.PhysicalDeviceVulkan12Properties = std.mem.zeroes(vk.PhysicalDeviceVulkan12Properties);
    vk12_props.s_type = .physical_device_vulkan_1_2_properties;
    vk12_props.p_next = props2.p_next;
    props2.p_next = &vk12_props;

    var subgroup_props: vk.PhysicalDeviceSubgroupProperties = std.mem.zeroes(vk.PhysicalDeviceSubgroupProperties);
    subgroup_props.s_type = .physical_device_subgroup_properties;
    subgroup_props.p_next = props2.p_next;
    props2.p_next = &subgroup_props;

    var maint3_props: vk.PhysicalDeviceMaintenance3Properties = std.mem.zeroes(vk.PhysicalDeviceMaintenance3Properties);
    maint3_props.s_type = .physical_device_maintenance_3_properties;
    maint3_props.p_next = props2.p_next;
    props2.p_next = &maint3_props;

    var maint4_props: vk.PhysicalDeviceMaintenance4Properties = std.mem.zeroes(vk.PhysicalDeviceMaintenance4Properties);
    maint4_props.s_type = .physical_device_maintenance_4_properties;
    maint4_props.p_next = props2.p_next;
    props2.p_next = &maint4_props;

    var sg_size_ctrl_props: vk.PhysicalDeviceSubgroupSizeControlPropertiesEXT = std.mem.zeroes(vk.PhysicalDeviceSubgroupSizeControlPropertiesEXT);
    sg_size_ctrl_props.s_type = .physical_device_subgroup_size_control_properties_ext;
    if (device.subgroup_size_control) {
        sg_size_ctrl_props.p_next = props2.p_next;
        props2.p_next = &sg_size_ctrl_props;
    }

    const has_idp_props_core = @hasDecl(vk, "PhysicalDeviceShaderIntegerDotProductProperties");
    const has_idp_props_khr = @hasDecl(vk, "PhysicalDeviceShaderIntegerDotProductPropertiesKHR");
    const has_idp_props = has_idp_props_core or has_idp_props_khr;
    const IdpPropsT = if (has_idp_props_core)
        vk.PhysicalDeviceShaderIntegerDotProductProperties
    else if (has_idp_props_khr)
        vk.PhysicalDeviceShaderIntegerDotProductPropertiesKHR
    else
        void;
    var idp_props: IdpPropsT = undefined;
    if (has_idp_props and device.integer_dot_product) {
        idp_props = std.mem.zeroes(IdpPropsT);
        idp_props.s_type = if (has_idp_props_core)
            .physical_device_shader_integer_dot_product_properties
        else
            .physical_device_shader_integer_dot_product_properties_khr;
        idp_props.p_next = props2.p_next;
        props2.p_next = &idp_props;
    }

    var pr_props: vk.PhysicalDevicePipelineRobustnessPropertiesEXT = std.mem.zeroes(vk.PhysicalDevicePipelineRobustnessPropertiesEXT);
    pr_props.s_type = .physical_device_pipeline_robustness_properties_ext;
    pr_props.p_next = props2.p_next;
    props2.p_next = &pr_props;

    // Stable identifiers (best-effort; may be ignored by older drivers/loaders).
    var id_props: vk.PhysicalDeviceIDProperties = std.mem.zeroes(vk.PhysicalDeviceIDProperties);
    id_props.s_type = .physical_device_id_properties;
    id_props.p_next = props2.p_next;
    props2.p_next = &id_props;

    var pci_props: vk.PhysicalDevicePCIBusInfoPropertiesEXT = std.mem.zeroes(vk.PhysicalDevicePCIBusInfoPropertiesEXT);
    pci_props.s_type = .physical_device_pci_bus_info_properties_ext;
    pci_props.p_next = props2.p_next;
    props2.p_next = &pci_props;

    // Optional: push descriptor properties (VK_KHR_push_descriptor)
    var push_desc_props: vk.PhysicalDevicePushDescriptorPropertiesKHR = std.mem.zeroes(vk.PhysicalDevicePushDescriptorPropertiesKHR);
    push_desc_props.s_type = .physical_device_push_descriptor_properties_khr;
    if (device.push_descriptor) {
        push_desc_props.p_next = props2.p_next;
        props2.p_next = &push_desc_props;
    }

    // Optional: memory budget properties (VK_EXT_memory_budget)
    var membudget_props: vk.PhysicalDeviceMemoryBudgetPropertiesEXT = std.mem.zeroes(vk.PhysicalDeviceMemoryBudgetPropertiesEXT);
    membudget_props.s_type = .physical_device_memory_budget_properties_ext;
    membudget_props.p_next = props2.p_next;
    if (device.memory_budget_supported) {
        props2.p_next = &membudget_props;
    }

    // Some drivers may ignore unknown pNext entries; that is fine.
    if (vki.dispatch.vkGetPhysicalDeviceProperties2) |f| {
        f(physical_device, &props2);
    } else if (vki.dispatch.vkGetPhysicalDeviceProperties2KHR) |f| {
        f(physical_device, &props2);
    }

    // Record driver metadata when available.
    if (has_driver_props) {
        // If the binding exposes driver_id, this is the most stable discriminator.
        if (comptime @hasField(@TypeOf(driver_props), "driver_id")) {
            device.driver_id = driver_props.driver_id;
        }
        if (comptime @hasField(@TypeOf(driver_props), "driver_name")) {
            device.driver_name_len = copyFixedCStr(&device.driver_name, &driver_props.driver_name);
        }
        if (comptime @hasField(@TypeOf(driver_props), "driver_info")) {
            device.driver_info_len = copyFixedCStr(&device.driver_info, &driver_props.driver_info);
        }
        if (comptime @hasField(@TypeOf(driver_props), "conformance_version")) {
            device.driver_conformance_version = driver_props.conformance_version;
        }
    }

    if (has_idp_props and device.integer_dot_product) {
        device.integer_dot_product_4x8_signed_accelerated = vkBoolToBool(idp_props.integer_dot_product_4x8_bit_packed_signed_accelerated);
        device.integer_dot_product_4x8_unsigned_accelerated = vkBoolToBool(idp_props.integer_dot_product_4x8_bit_packed_unsigned_accelerated);
        device.integer_dot_product_4x8_mixed_accelerated = vkBoolToBool(idp_props.integer_dot_product_4x8_bit_packed_mixed_signedness_accelerated);
    }

    if (device.push_descriptor) {
        device.max_push_descriptors = push_desc_props.max_push_descriptors;
    }

    // CRITICAL FIX (Bug #13): Set float_controls_rte_fp16 from Vulkan 1.2 properties
    // Vendor: device->float_controls_rte_fp16 = vk12_props.shaderRoundingModeRTEFloat16;
    // See vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp:4421
    device.float_controls_rte_fp16 = vkBoolToBool(vk12_props.shader_rounding_mode_rte_float_16);

    // If memory budget was queried, copy budgets/usages into device struct
    if (device.memory_budget_supported) {
        device.memory_budget_supported = true;
        var i: usize = 0;
        const heap_count: usize = @as(usize, device.memory_heap_count);
        while (i < heap_count and i < membudget_props.heap_budget.len) {
            device.memory_heap_budget[i] = membudget_props.heap_budget[i];
            device.memory_heap_usage[i] = membudget_props.heap_usage[i];
            i += 1;
        }
    }

    // Subgroup size and supported operations (used by fusion decisions and pipeline selection).
    if (subgroup_props.subgroup_size != 0) {
        device.subgroup_size = subgroup_props.subgroup_size;
        device.subgroup_size_log2 = floorLog2U32(device.subgroup_size);
    }

    // Record stable identity info for comparison/debug output.
    // Vulkan 1.1+ guarantees ID properties, but treat it as best-effort.
    {
        var any_uuid_byte: bool = false;
        for (id_props.device_uuid) |b| {
            if (b != 0) {
                any_uuid_byte = true;
                break;
            }
        }
        if (any_uuid_byte) {
            device.device_uuid = id_props.device_uuid;
            device.has_device_uuid = true;
        }

        if (pci_props.pci_domain != 0 or pci_props.pci_bus != 0 or pci_props.pci_device != 0 or pci_props.pci_function != 0) {
            device.pci_domain = pci_props.pci_domain;
            device.pci_bus = pci_props.pci_bus;
            device.pci_device = pci_props.pci_device;
            device.pci_function = pci_props.pci_function;
            device.has_pci_bus_info = true;
        }
    }

    // supported_operations is a bitflag set; map the common ones we use.
    // CRITICAL FIX (Bug #10): Vendor checks BOTH supported_stages AND supported_operations
    // See vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp:4423-4436
    const ops = subgroup_props.supported_operations;
    const stages = subgroup_props.supported_stages;
    const compute_supported = stages.compute;
    device.subgroup_arithmetic = compute_supported and ops.arithmetic;
    device.subgroup_shuffle = compute_supported and ops.shuffle;
    device.subgroup_ballot = compute_supported and ops.ballot;
    device.subgroup_clustered = compute_supported and ops.clustered;
    device.subgroup_vote = compute_supported and ops.vote;

    // Maintenance limits (profile overrides are applied right after resolving the device profile).
    const maint3_limit: u64 = @intCast(maint3_props.max_memory_allocation_size);
    const maint4_limit: u64 = @intCast(maint4_props.max_buffer_size);
    device.max_memory_allocation_size = if (maint3_limit != 0) maint3_limit else @as(u64, device.properties.limits.max_storage_buffer_range);
    device.max_buffer_size = if (maint4_limit != 0) maint4_limit else device.max_memory_allocation_size;
    if (device.max_memory_allocation_size == 0) {
        device.max_memory_allocation_size = @as(u64, device.properties.limits.max_storage_buffer_range);
    }
    if (device.max_buffer_size == 0) {
        device.max_buffer_size = device.max_memory_allocation_size;
    }
    device.suballocation_block_size = @min(1024 * 1024 * 1024, device.max_memory_allocation_size);
    device.suballoc_slab_max_bytes = @min(64 * 1024 * 1024, device.max_memory_allocation_size);

    // Subgroup size control properties (only trust when extension was advertised and bounds are valid).
    // NOTE: subgroup_require_full_support is set in buildEnabledFeaturesChain from feature query, not here.
    if (device.subgroup_size_control and
        sg_size_ctrl_props.min_subgroup_size > 0 and
        sg_size_ctrl_props.max_subgroup_size >= sg_size_ctrl_props.min_subgroup_size)
    {
        device.subgroup_min_size = sg_size_ctrl_props.min_subgroup_size;
        device.subgroup_max_size = sg_size_ctrl_props.max_subgroup_size;
        device.max_compute_workgroup_subgroups = sg_size_ctrl_props.max_compute_workgroup_subgroups;
        device.subgroup_required_size_stages_compute = sg_size_ctrl_props.required_subgroup_size_stages.compute;
    } else {
        device.subgroup_min_size = device.subgroup_size;
        device.subgroup_max_size = device.subgroup_size;
        device.max_compute_workgroup_subgroups = 0;
        device.subgroup_required_size_stages_compute = false;
    }
}

fn queryCooperativeMatrixCaps(
    device: *device_mod.VkDevice,
    vki: vk_mod.InstanceWrapper,
    physical_device: vk.PhysicalDevice,
    allocator: std.mem.Allocator,
) void {
    device.coopmat_acc_f32_support = false;
    device.coopmat_acc_f16_support = false;
    device.coopmat_bf16_support = false;
    device.coopmat_support_16x16x16_f32acc = false;
    device.coopmat_support_16x16x16_f16acc = false;
    device.coopmat_int_support = false;
    device.coopmat_m = 0;
    device.coopmat_n = 0;
    device.coopmat_k = 0;
    device.coopmat_int_m = 0;
    device.coopmat_int_n = 0;
    device.coopmat_int_k = 0;

    if (!device.coopmat_support) return;
    if (vki.dispatch.vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR == null) {
        device.coopmat_support = false;
        return;
    }

    var bf16_coopmat_supported = false;
    if (device.bf16) {
        var feats2_q: vk.PhysicalDeviceFeatures2 = std.mem.zeroes(vk.PhysicalDeviceFeatures2);
        feats2_q.s_type = .physical_device_features_2;
        var bf16_q: vk.PhysicalDeviceShaderBfloat16FeaturesKHR = std.mem.zeroes(vk.PhysicalDeviceShaderBfloat16FeaturesKHR);
        bf16_q.s_type = .physical_device_shader_bfloat16_features_khr;
        feats2_q.p_next = &bf16_q;
        if (vki.dispatch.vkGetPhysicalDeviceFeatures2) |f| {
            f(physical_device, &feats2_q);
            bf16_coopmat_supported = vkBoolToBool(bf16_q.shader_b_float_16_type) and
                vkBoolToBool(bf16_q.shader_b_float_16_cooperative_matrix);
        } else if (vki.dispatch.vkGetPhysicalDeviceFeatures2KHR) |f| {
            f(physical_device, &feats2_q);
            bf16_coopmat_supported = vkBoolToBool(bf16_q.shader_b_float_16_type) and
                vkBoolToBool(bf16_q.shader_b_float_16_cooperative_matrix);
        }
    }

    var prop_count: u32 = 0;
    _ = vki.getPhysicalDeviceCooperativeMatrixPropertiesKHR(physical_device, &prop_count, null) catch {
        device.coopmat_support = false;
        return;
    };
    if (prop_count == 0) {
        device.coopmat_support = false;
        return;
    }

    const props = allocator.alloc(vk.CooperativeMatrixPropertiesKHR, prop_count) catch {
        device.coopmat_support = false;
        return;
    };
    defer allocator.free(props);

    for (props) |*prop| {
        prop.* = std.mem.zeroes(vk.CooperativeMatrixPropertiesKHR);
        prop.s_type = .cooperative_matrix_properties_khr;
    }

    _ = vki.getPhysicalDeviceCooperativeMatrixPropertiesKHR(physical_device, &prop_count, props.ptr) catch {
        device.coopmat_support = false;
        return;
    };

    for (props[0..prop_count]) |prop| {
        if (prop.a_type == .float16_khr and
            prop.b_type == .float16_khr and
            prop.scope == .subgroup_khr)
        {
            if (prop.c_type == .float32_khr and prop.result_type == .float32_khr) {
                if (device.coopmat_m == 0) {
                    device.coopmat_acc_f32_support = true;
                    device.coopmat_m = prop.m_size;
                    device.coopmat_n = prop.n_size;
                    device.coopmat_k = prop.k_size;
                } else if (device.coopmat_m == prop.m_size and device.coopmat_n == prop.n_size and device.coopmat_k == prop.k_size) {
                    device.coopmat_acc_f32_support = true;
                }
                if (prop.m_size == 16 and prop.n_size == 16 and prop.k_size == 16) {
                    device.coopmat_support_16x16x16_f32acc = true;
                }
            } else if (prop.c_type == .float16_khr and prop.result_type == .float16_khr) {
                if (device.coopmat_m == 0) {
                    device.coopmat_acc_f16_support = true;
                    device.coopmat_m = prop.m_size;
                    device.coopmat_n = prop.n_size;
                    device.coopmat_k = prop.k_size;
                } else if (device.coopmat_m == prop.m_size and device.coopmat_n == prop.n_size and device.coopmat_k == prop.k_size) {
                    device.coopmat_acc_f16_support = true;
                }
                if (prop.m_size == 16 and prop.n_size == 16 and prop.k_size == 16) {
                    device.coopmat_support_16x16x16_f16acc = true;
                }
            }
        } else if (prop.a_type == .sint8_khr and
            prop.b_type == .sint8_khr and
            prop.c_type == .sint32_khr and
            prop.result_type == .sint32_khr and
            prop.scope == .subgroup_khr and
            device.coopmat_int_m == 0)
        {
            device.coopmat_int_support = true;
            device.coopmat_int_m = prop.m_size;
            device.coopmat_int_n = prop.n_size;
            device.coopmat_int_k = prop.k_size;
        } else if (bf16_coopmat_supported and
            prop.a_type == .bfloat16_khr and
            prop.b_type == .bfloat16_khr and
            prop.c_type == .float32_khr and
            prop.result_type == .float32_khr and
            prop.scope == .subgroup_khr)
        {
            if (device.coopmat_m == 0) {
                device.coopmat_bf16_support = true;
                device.coopmat_m = prop.m_size;
                device.coopmat_n = prop.n_size;
                device.coopmat_k = prop.k_size;
            } else if (device.coopmat_m == prop.m_size and device.coopmat_n == prop.n_size and device.coopmat_k == prop.k_size) {
                device.coopmat_bf16_support = true;
            }
        }
    }

    if (device.coopmat_m == 0 or !device.coopmat_acc_f32_support) {
        std.log.debug("ggml_vulkan: No suitable cooperative matrix mode found; disabling coopmat", .{});
        device.coopmat_support = false;
        device.coopmat_bf16_support = false;
    }
}

fn queryCooperativeMatrix2Caps(
    device: *device_mod.VkDevice,
    vki: vk_mod.InstanceWrapper,
    physical_device: vk.PhysicalDevice,
    allocator: std.mem.Allocator,
    bf16_coopmat_supported: bool,
) void {
    device.coopmat2_bf16_support = false;
    if (!device.coopmat2) return;
    if (vki.dispatch.vkGetPhysicalDeviceCooperativeMatrixFlexibleDimensionsPropertiesNV == null) {
        device.coopmat2 = false;
        return;
    }

    var props2: vk.PhysicalDeviceProperties2 = std.mem.zeroes(vk.PhysicalDeviceProperties2);
    props2.s_type = .physical_device_properties_2;
    var coop2_props: vk.PhysicalDeviceCooperativeMatrix2PropertiesNV = std.mem.zeroes(vk.PhysicalDeviceCooperativeMatrix2PropertiesNV);
    coop2_props.s_type = .physical_device_cooperative_matrix_2_properties_nv;
    props2.p_next = &coop2_props;
    if (vki.dispatch.vkGetPhysicalDeviceProperties2) |f| {
        f(physical_device, &props2);
    } else if (vki.dispatch.vkGetPhysicalDeviceProperties2KHR) |f| {
        f(physical_device, &props2);
    } else {
        device.coopmat2 = false;
        return;
    }

    if (coop2_props.cooperative_matrix_flexible_dimensions_max_dimension < 512 or
        coop2_props.cooperative_matrix_workgroup_scope_max_workgroup_size < 256 or
        device.max_compute_work_group_invocations < 256 or
        device.max_compute_work_group_size[0] < 256)
    {
        device.coopmat2 = false;
        return;
    }

    var count: u32 = 0;
    const count_res = vki.getPhysicalDeviceCooperativeMatrixFlexibleDimensionsPropertiesNV(physical_device, &count, null) catch {
        device.coopmat2 = false;
        return;
    };
    if (count_res != .success or count == 0) {
        device.coopmat2 = false;
        return;
    }

    const props = allocator.alloc(vk.CooperativeMatrixFlexibleDimensionsPropertiesNV, count) catch {
        device.coopmat2 = false;
        return;
    };
    defer allocator.free(props);
    for (props) |*prop| {
        prop.* = std.mem.zeroes(vk.CooperativeMatrixFlexibleDimensionsPropertiesNV);
        prop.s_type = .cooperative_matrix_flexible_dimensions_properties_nv;
    }

    const list_res = vki.getPhysicalDeviceCooperativeMatrixFlexibleDimensionsPropertiesNV(physical_device, &count, props.ptr) catch {
        device.coopmat2 = false;
        return;
    };
    if (list_res != .success) {
        device.coopmat2 = false;
        return;
    }

    var found_fp16_128 = false;
    var found_fp16_256 = false;
    var found_fp32_128 = false;
    var found_fp32_256 = false;
    var found_bf16_128 = false;
    var found_bf16_256 = false;

    for (props[0..count]) |prop| {
        if (vkBoolToBool(prop.saturating_accumulation) or prop.scope != .workgroup_khr) continue;
        if (prop.m_granularity == 0 or prop.n_granularity == 0 or prop.k_granularity == 0) continue;

        if (prop.a_type == .float16_khr and prop.b_type == .float16_khr) {
            if (prop.workgroup_invocations == 128 and
                prop.m_granularity <= 32 and prop.n_granularity <= 16 and prop.k_granularity <= 16)
            {
                if (prop.c_type == .float16_khr and prop.result_type == .float16_khr) found_fp16_128 = true;
                if (prop.c_type == .float32_khr and prop.result_type == .float32_khr) found_fp32_128 = true;
            }
            if (prop.workgroup_invocations == 256 and
                prop.m_granularity <= 32 and prop.n_granularity <= 32 and prop.k_granularity <= 16)
            {
                if (prop.c_type == .float16_khr and prop.result_type == .float16_khr) found_fp16_256 = true;
                if (prop.c_type == .float32_khr and prop.result_type == .float32_khr) found_fp32_256 = true;
            }
        } else if (bf16_coopmat_supported and
            prop.a_type == .bfloat16_khr and prop.b_type == .bfloat16_khr and
            prop.c_type == .float32_khr and prop.result_type == .float32_khr)
        {
            if (prop.workgroup_invocations == 128 and
                prop.m_granularity <= 32 and prop.n_granularity <= 16 and prop.k_granularity <= 16)
            {
                found_bf16_128 = true;
            }
            if (prop.workgroup_invocations == 256 and
                prop.m_granularity <= 32 and prop.n_granularity <= 32 and prop.k_granularity <= 16)
            {
                found_bf16_256 = true;
            }
        }
    }

    if (found_fp16_128 and found_fp16_256 and found_fp32_128 and found_fp32_256) {
        device.coopmat2_bf16_support = found_bf16_128 and found_bf16_256;
    } else {
        device.coopmat2 = false;
        device.coopmat2_bf16_support = false;
    }
}

const EnabledFeatureChain = struct {
    feats2: vk.PhysicalDeviceFeatures2,
    vk11: vk.PhysicalDeviceVulkan11Features,
    vk12: vk.PhysicalDeviceVulkan12Features,
    sg_size_ctrl: vk.PhysicalDeviceSubgroupSizeControlFeaturesEXT,
    pr: vk.PhysicalDevicePipelineRobustnessFeaturesEXT,
    coop: vk.PhysicalDeviceCooperativeMatrixFeaturesKHR,
    coop2: vk.PhysicalDeviceCooperativeMatrix2FeaturesNV,
    idp: vk.PhysicalDeviceShaderIntegerDotProductFeatures,
    bf16: vk.PhysicalDeviceShaderBfloat16FeaturesKHR,
};

fn buildEnabledFeaturesChain(
    device: *device_mod.VkDevice,
    vki: vk_mod.InstanceWrapper,
    physical_device: vk.PhysicalDevice,
    allocator: std.mem.Allocator,
    out_chain: *EnabledFeatureChain,
) DeviceError!void {

    // Query supported features via Features2 chain.
    var feats2_q: vk.PhysicalDeviceFeatures2 = std.mem.zeroes(vk.PhysicalDeviceFeatures2);
    feats2_q.s_type = .physical_device_features_2;
    feats2_q.p_next = null;

    // Vulkan 1.1/1.2 core feature structs (required; instanceInit enforces Vulkan 1.2+).
    var vk11_q: vk.PhysicalDeviceVulkan11Features = std.mem.zeroes(vk.PhysicalDeviceVulkan11Features);
    vk11_q.s_type = .physical_device_vulkan_1_1_features;
    vk11_q.p_next = feats2_q.p_next;
    feats2_q.p_next = &vk11_q;

    var vk12_q: vk.PhysicalDeviceVulkan12Features = std.mem.zeroes(vk.PhysicalDeviceVulkan12Features);
    vk12_q.s_type = .physical_device_vulkan_1_2_features;
    vk12_q.p_next = feats2_q.p_next;
    feats2_q.p_next = &vk12_q;

    var storage8_q: vk.PhysicalDevice8BitStorageFeatures = std.mem.zeroes(vk.PhysicalDevice8BitStorageFeatures);
    storage8_q.s_type = .physical_device_8bit_storage_features;
    storage8_q.p_next = feats2_q.p_next;
    feats2_q.p_next = &storage8_q;

    var storage16_q: vk.PhysicalDevice16BitStorageFeatures = std.mem.zeroes(vk.PhysicalDevice16BitStorageFeatures);
    storage16_q.s_type = .physical_device_16bit_storage_features;
    storage16_q.p_next = feats2_q.p_next;
    feats2_q.p_next = &storage16_q;

    var f16i8_q: vk.PhysicalDeviceShaderFloat16Int8FeaturesKHR = std.mem.zeroes(vk.PhysicalDeviceShaderFloat16Int8FeaturesKHR);
    f16i8_q.s_type = .physical_device_shader_float16_int8_features_khr;
    f16i8_q.p_next = feats2_q.p_next;
    feats2_q.p_next = &f16i8_q;

    var sg_size_ctrl_q: vk.PhysicalDeviceSubgroupSizeControlFeaturesEXT = std.mem.zeroes(vk.PhysicalDeviceSubgroupSizeControlFeaturesEXT);
    sg_size_ctrl_q.s_type = .physical_device_subgroup_size_control_features_ext;
    sg_size_ctrl_q.p_next = feats2_q.p_next;
    feats2_q.p_next = &sg_size_ctrl_q;

    var pr_q: vk.PhysicalDevicePipelineRobustnessFeaturesEXT = std.mem.zeroes(vk.PhysicalDevicePipelineRobustnessFeaturesEXT);
    pr_q.s_type = .physical_device_pipeline_robustness_features_ext;
    pr_q.p_next = feats2_q.p_next;
    feats2_q.p_next = &pr_q;

    var coop_q: vk.PhysicalDeviceCooperativeMatrixFeaturesKHR = std.mem.zeroes(vk.PhysicalDeviceCooperativeMatrixFeaturesKHR);
    coop_q.s_type = .physical_device_cooperative_matrix_features_khr;
    coop_q.p_next = feats2_q.p_next;
    feats2_q.p_next = &coop_q;

    var coop2_q: vk.PhysicalDeviceCooperativeMatrix2FeaturesNV = std.mem.zeroes(vk.PhysicalDeviceCooperativeMatrix2FeaturesNV);
    coop2_q.s_type = .physical_device_cooperative_matrix_2_features_nv;
    if (device.coopmat2) {
        coop2_q.p_next = feats2_q.p_next;
        feats2_q.p_next = &coop2_q;
    }

    var idp_q: vk.PhysicalDeviceShaderIntegerDotProductFeatures = std.mem.zeroes(vk.PhysicalDeviceShaderIntegerDotProductFeatures);
    idp_q.s_type = .physical_device_shader_integer_dot_product_features;
    idp_q.p_next = feats2_q.p_next;
    feats2_q.p_next = &idp_q;

    // SPV_KHR_bfloat16 (bf16 matmul shaders) requires the extension feature
    // struct in the query/enable chain.
    var bf16_q: vk.PhysicalDeviceShaderBfloat16FeaturesKHR = std.mem.zeroes(vk.PhysicalDeviceShaderBfloat16FeaturesKHR);
    bf16_q.s_type = .physical_device_shader_bfloat16_features_khr;
    if (device.bf16) {
        bf16_q.p_next = feats2_q.p_next;
        feats2_q.p_next = &bf16_q;
    }

    if (vki.dispatch.vkGetPhysicalDeviceFeatures2) |f| {
        f(physical_device, &feats2_q);
    } else if (vki.dispatch.vkGetPhysicalDeviceFeatures2KHR) |f| {
        f(physical_device, &feats2_q);
    }

    // Compute which features we will actually enable.
    // Prefer core Vulkan 1.1/1.2 feature structs (matches vendor ggml-vulkan).
    // Keep the extension feature structs in the query chain as a fallback for aliasing/compat.
    const storage8_supported = vkBoolToBool(vk12_q.storage_buffer_8_bit_access) or vkBoolToBool(storage8_q.storage_buffer_8_bit_access);
    const storage16_supported = vkBoolToBool(vk11_q.storage_buffer_16_bit_access) or vkBoolToBool(storage16_q.storage_buffer_16_bit_access);
    const float16_supported = vkBoolToBool(vk12_q.shader_float_16) or vkBoolToBool(f16i8_q.shader_float_16);
    const int8_supported = vkBoolToBool(vk12_q.shader_int_8) or vkBoolToBool(f16i8_q.shader_int_8);
    const sg_size_ctrl_supported = vkBoolToBool(sg_size_ctrl_q.subgroup_size_control);
    const compute_full_subgroups_supported = vkBoolToBool(sg_size_ctrl_q.compute_full_subgroups);
    const pr_supported = vkBoolToBool(pr_q.pipeline_robustness);
    const coop_supported = vkBoolToBool(coop_q.cooperative_matrix);
    const idp_supported = vkBoolToBool(idp_q.shader_integer_dot_product);
    const bf16_type_supported = device.bf16 and vkBoolToBool(bf16_q.shader_b_float_16_type);

    // Base features live in feats2.features.
    device.shader_int64 = vkBoolToBool(feats2_q.features.shader_int_64);

    // CRITICAL FIX (Bug #15 & #16): Set Vulkan 1.2 core features
    // Vendor: device->buffer_device_address = vk12_features.bufferDeviceAddress;
    //         device->vulkan_memory_model = vk12_features.vulkanMemoryModel;
    // See vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp:4602-4603
    device.buffer_device_address = vkBoolToBool(vk12_q.buffer_device_address);
    device.vulkan_memory_model = vkBoolToBool(vk12_q.vulkan_memory_model);

    // Update device booleans based on real feature availability.
    // NOTE: quant kernels use 8-bit/16-bit storage types even when arithmetic is F32.
    // So we enable the storage / shaderFloat16 features whenever supported; `device.fp16`
    // remains the gating signal for *fp16 arithmetic* paths.
    device.storage_buffer_8bit_access = storage8_supported;
    device.storage_buffer_16bit_access = storage16_supported;
    device.shader_int8 = int8_supported;
    device.shader_float16 = float16_supported;
    device.fp16 = device.fp16 and storage16_supported and float16_supported;
    device.subgroup_size_control = device.subgroup_size_control and sg_size_ctrl_supported;
    device.pipeline_robustness = device.pipeline_robustness and pr_supported;
    device.coopmat_support = device.coopmat_support and coop_supported;
    device.integer_dot_product = device.integer_dot_product and idp_supported;
    device.bf16 = bf16_type_supported;
    device.coopmat_bf16_support = device.coopmat_bf16_support and
        device.coopmat_support and
        bf16_type_supported and
        vkBoolToBool(bf16_q.shader_b_float_16_cooperative_matrix) and
        device.vulkan_memory_model and
        float16_supported and
        storage16_supported;

    const coop2_features_ok = device.coopmat2 and
        device.buffer_device_address and
        float16_supported and
        storage16_supported and
        vkBoolToBool(coop2_q.cooperative_matrix_workgroup_scope) and
        vkBoolToBool(coop2_q.cooperative_matrix_flexible_dimensions) and
        vkBoolToBool(coop2_q.cooperative_matrix_reductions) and
        vkBoolToBool(coop2_q.cooperative_matrix_conversions) and
        vkBoolToBool(coop2_q.cooperative_matrix_per_element_operations) and
        vkBoolToBool(coop2_q.cooperative_matrix_tensor_addressing) and
        vkBoolToBool(coop2_q.cooperative_matrix_block_loads);
    device.coopmat2 = coop2_features_ok;
    const bf16_coopmat_supported = bf16_type_supported and
        vkBoolToBool(bf16_q.shader_b_float_16_cooperative_matrix) and
        device.vulkan_memory_model and
        float16_supported and
        storage16_supported;
    queryCooperativeMatrix2Caps(device, vki, physical_device, allocator, bf16_coopmat_supported);

    // CRITICAL FIX (Bug #11): Set subgroup_require_full_support from FEATURE, not property
    // Vendor: device->subgroup_require_full_support = subgroup_size_control_features.computeFullSubgroups;
    // See vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp:4615
    device.subgroup_require_full_support = compute_full_subgroups_supported;
    device.coopmat1_fa_support = device.coopmat_support and
        device.subgroup_require_full_support and
        device.coopmat_support_16x16x16_f32acc;

    // Build the enabled features chain to pass into vkCreateDevice.
    // IMPORTANT: this chain is self-referential via pNext pointers. Returning it by
    // value can copy the struct and leave pNext pointers dangling.
    // Build it in-place in caller-owned storage.
    out_chain.feats2 = std.mem.zeroes(vk.PhysicalDeviceFeatures2);
    out_chain.feats2.s_type = .physical_device_features_2;
    out_chain.feats2.p_next = null;
    out_chain.feats2.features.shader_int_64 = boolToVkBool(@TypeOf(out_chain.feats2.features.shader_int_64), device.shader_int64);
    out_chain.feats2.features.shader_int_16 = boolToVkBool(@TypeOf(out_chain.feats2.features.shader_int_16), vkBoolToBool(feats2_q.features.shader_int_16));

    out_chain.vk11 = std.mem.zeroes(vk.PhysicalDeviceVulkan11Features);
    out_chain.vk11.s_type = .physical_device_vulkan_1_1_features;
    out_chain.vk11.p_next = out_chain.feats2.p_next;
    out_chain.feats2.p_next = &out_chain.vk11;
    out_chain.vk11.storage_buffer_16_bit_access = boolToVkBool(@TypeOf(out_chain.vk11.storage_buffer_16_bit_access), storage16_supported);
    out_chain.vk11.uniform_and_storage_buffer_16_bit_access = boolToVkBool(@TypeOf(out_chain.vk11.uniform_and_storage_buffer_16_bit_access), storage16_supported);

    out_chain.vk12 = std.mem.zeroes(vk.PhysicalDeviceVulkan12Features);
    out_chain.vk12.s_type = .physical_device_vulkan_1_2_features;
    out_chain.vk12.p_next = out_chain.feats2.p_next;
    out_chain.feats2.p_next = &out_chain.vk12;
    out_chain.vk12.shader_float_16 = boolToVkBool(@TypeOf(out_chain.vk12.shader_float_16), float16_supported);
    out_chain.vk12.shader_int_8 = boolToVkBool(@TypeOf(out_chain.vk12.shader_int_8), int8_supported);
    out_chain.vk12.storage_buffer_8_bit_access = boolToVkBool(@TypeOf(out_chain.vk12.storage_buffer_8_bit_access), storage8_supported);
    out_chain.vk12.uniform_and_storage_buffer_8_bit_access = boolToVkBool(@TypeOf(out_chain.vk12.uniform_and_storage_buffer_8_bit_access), storage8_supported);
    out_chain.vk12.storage_push_constant_8 = boolToVkBool(@TypeOf(out_chain.vk12.storage_push_constant_8), storage8_supported);
    // CRITICAL FIX (Bug #17): Enable buffer_device_address and vulkan_memory_model if supported
    out_chain.vk12.buffer_device_address = boolToVkBool(@TypeOf(out_chain.vk12.buffer_device_address), device.buffer_device_address);
    out_chain.vk12.vulkan_memory_model = boolToVkBool(@TypeOf(out_chain.vk12.vulkan_memory_model), device.vulkan_memory_model);

    // NOTE: 8-bit/16-bit storage and shaderFloat16/Int8 are enabled through the
    // core VkPhysicalDeviceVulkan12Features/Vulkan11Features structs above.
    // Chaining the promoted extension structs here violates
    // VUID-VkDeviceCreateInfo-pNext-02829/02830.

    out_chain.sg_size_ctrl = std.mem.zeroes(vk.PhysicalDeviceSubgroupSizeControlFeaturesEXT);
    out_chain.sg_size_ctrl.s_type = .physical_device_subgroup_size_control_features_ext;
    out_chain.sg_size_ctrl.p_next = out_chain.feats2.p_next;
    out_chain.feats2.p_next = &out_chain.sg_size_ctrl;
    out_chain.sg_size_ctrl.subgroup_size_control = boolToVkBool(@TypeOf(out_chain.sg_size_ctrl.subgroup_size_control), device.subgroup_size_control);
    out_chain.sg_size_ctrl.compute_full_subgroups = boolToVkBool(@TypeOf(out_chain.sg_size_ctrl.compute_full_subgroups), device.subgroup_require_full_support);

    out_chain.pr = std.mem.zeroes(vk.PhysicalDevicePipelineRobustnessFeaturesEXT);
    out_chain.pr.s_type = .physical_device_pipeline_robustness_features_ext;
    out_chain.pr.p_next = out_chain.feats2.p_next;
    out_chain.feats2.p_next = &out_chain.pr;
    out_chain.pr.pipeline_robustness = boolToVkBool(@TypeOf(out_chain.pr.pipeline_robustness), device.pipeline_robustness);

    out_chain.coop = std.mem.zeroes(vk.PhysicalDeviceCooperativeMatrixFeaturesKHR);
    out_chain.coop.s_type = .physical_device_cooperative_matrix_features_khr;
    out_chain.coop.p_next = out_chain.feats2.p_next;
    out_chain.feats2.p_next = &out_chain.coop;
    out_chain.coop.cooperative_matrix = boolToVkBool(@TypeOf(out_chain.coop.cooperative_matrix), device.coopmat_support);

    if (device.coopmat2) {
        out_chain.coop2 = std.mem.zeroes(vk.PhysicalDeviceCooperativeMatrix2FeaturesNV);
        out_chain.coop2.s_type = .physical_device_cooperative_matrix_2_features_nv;
        out_chain.coop2.p_next = out_chain.feats2.p_next;
        out_chain.feats2.p_next = &out_chain.coop2;
        out_chain.coop2.cooperative_matrix_workgroup_scope = .true;
        out_chain.coop2.cooperative_matrix_flexible_dimensions = .true;
        out_chain.coop2.cooperative_matrix_reductions = .true;
        out_chain.coop2.cooperative_matrix_conversions = .true;
        out_chain.coop2.cooperative_matrix_per_element_operations = .true;
        out_chain.coop2.cooperative_matrix_tensor_addressing = .true;
        out_chain.coop2.cooperative_matrix_block_loads = .true;
    }

    out_chain.idp = std.mem.zeroes(vk.PhysicalDeviceShaderIntegerDotProductFeatures);
    out_chain.idp.s_type = .physical_device_shader_integer_dot_product_features;
    out_chain.idp.p_next = out_chain.feats2.p_next;
    out_chain.feats2.p_next = &out_chain.idp;
    out_chain.idp.shader_integer_dot_product = boolToVkBool(@TypeOf(out_chain.idp.shader_integer_dot_product), device.integer_dot_product);

    if (device.bf16) {
        out_chain.bf16 = std.mem.zeroes(vk.PhysicalDeviceShaderBfloat16FeaturesKHR);
        out_chain.bf16.s_type = .physical_device_shader_bfloat16_features_khr;
        out_chain.bf16.p_next = out_chain.feats2.p_next;
        out_chain.feats2.p_next = &out_chain.bf16;
        out_chain.bf16.shader_b_float_16_type = boolToVkBool(@TypeOf(out_chain.bf16.shader_b_float_16_type), bf16_type_supported);
        out_chain.bf16.shader_b_float_16_dot_product = boolToVkBool(@TypeOf(out_chain.bf16.shader_b_float_16_dot_product), vkBoolToBool(bf16_q.shader_b_float_16_dot_product));
        out_chain.bf16.shader_b_float_16_cooperative_matrix = boolToVkBool(@TypeOf(out_chain.bf16.shader_b_float_16_cooperative_matrix), vkBoolToBool(bf16_q.shader_b_float_16_cooperative_matrix));
    }

    return;
}

/// Error set for device initialization
pub const DeviceError = error{
    NoInstance,
    DeviceIndexOutOfRange,
    PhysicalDeviceNotFound,
    DeviceCreationFailed,
    CommandPoolCreationFailed,
    DescriptorInitFailed,
    NoQueueFamily,
    NoComputeOnlyQueueFamily,
    OutOfMemory,
    Vulkan12FeaturesUnavailable,
    DeviceLost,
    InvalidDeviceProfile,
};

fn deviceFormFromVulkanType(device_type: vk.PhysicalDeviceType) profiles.DeviceForm {
    return switch (device_type) {
        .integrated_gpu => .igpu,
        .discrete_gpu => .dgpu,
        else => .unknown,
    };
}

fn buildDeviceIdentity(device: *const device_mod.VkDevice, idx: usize) profiles.DeviceIdentity {
    const form = deviceFormFromVulkanType(device.properties.device_type);
    return profiles.DeviceIdentity.fromIds(
        idx,
        device.vendor_id,
        device.properties.device_id,
        device.driver_id,
        form,
        device.subgroup_size_control,
        device.subgroup_size,
        device.subgroup_min_size,
    );
}

fn applyProfileOverridesToDevice(device: *device_mod.VkDevice, cfg: profiles.DeviceConfig) void {
    if (cfg.disable_bf16) device.bf16 = false;
    if (cfg.disable_coopmat) {
        device.coopmat_support = false;
        device.coopmat2 = false;
    }
    if (cfg.disable_coopmat2) device.coopmat2 = false;
    if (cfg.disable_integer_dot_product) device.integer_dot_product = false;
    if (cfg.disable_f16) device.fp16 = false;
    if (!cfg.enable_memory_priority) device.memory_priority = false;
    device.prefer_host_memory = cfg.prefer_host_memory;
    device.disable_host_visible_vidmem = cfg.disable_host_visible_vidmem;
    device.allow_sysmem_fallback = cfg.allow_sysmem_fallback;
    device.disable_graph_optimize = !cfg.graph_optimize;
    device.disable_suballocation = cfg.disable_suballocation;
    device.disable_split_k = cfg.disable_split_k;
    device.force_split_k = @intCast(@min(cfg.force_split_k, 8));
    device.disable_fusion = cfg.fusion == .off;

    if (cfg.force_max_allocation_size) |lim| {
        if (lim != 0) device.max_memory_allocation_size = lim;
    }
    if (cfg.force_max_buffer_size) |lim| {
        if (lim != 0) device.max_buffer_size = lim;
    }
    if (device.max_buffer_size == 0) device.max_buffer_size = device.max_memory_allocation_size;
    device.suballocation_block_size = @min(
        cfg.suballocation_block_size orelse (1024 * 1024 * 1024),
        device.max_memory_allocation_size,
    );
    device.suballoc_slab_max_bytes = @min(
        cfg.suballocation_block_size orelse (64 * 1024 * 1024),
        device.max_memory_allocation_size,
    );
}

fn resolveLargeMatVecWidth(device: *const device_mod.VkDevice, specific: ?u32) u32 {
    return specific orelse device.kernel.simd orelse device.subgroup_size;
}

fn sanitizePrebuiltProfile(device: *const device_mod.VkDevice, profile: *profiles.Profile) void {
    const k = &profile.kernel;
    const width_fields = .{
        .{ "simd", &k.simd, @as(u32, 8), false },
        .{ "cm1_simd", &k.cm1_simd, if (k.matmul_backends.cm1 or k.flash_attn_backends.cm1) @max(device.coopmat_m, device.coopmat_n) else @as(u32, 8), (k.matmul_backends.cm1 and !device.coopmat_support) or (k.flash_attn_backends.cm1 and !device.coopmat1_fa_support) },
        .{ "matvec_simd", &k.matvec_simd, @as(u32, 8), false },
        .{ "mmvq_simd", &k.mmvq_simd, @as(u32, 8), false },
        .{ "quantize_simd", &k.quantize_simd, @as(u32, 8), false },
        .{ "matmul_id_simd", &k.matmul_id_simd, @as(u32, 16), false },
        .{ "p021_simd", &k.p021_simd, @as(u32, 8), false },
    };
    inline for (width_fields) |entry| {
        if (entry[1].*) |width| {
            if (entry[3] or width < entry[2] or width > device.subgroup_max_size or
                (width != device.subgroup_size and !device.canRequireSubgroupSize(width)) or
                !device.fitsComputeWorkgroupX(width, width))
            {
                std.log.debug("ggml_vulkan: skipping prebuilt {s}={d} on {s}", .{ entry[0], width, device.getName() });
                entry[1].* = null;
            }
        }
    }
    if (!k.mmvq_types.isEmpty() and !device.supportsMmvqIntegerDot()) {
        std.log.debug("ggml_vulkan: clearing prebuilt MMVQ type mask on {s} (no accelerated 4x8 integer dot)", .{device.getName()});
        k.mmvq_types = .empty;
    }
    if (!device.coopmat_support) k.matmul_backends.cm1 = false;
    if (!device.coopmat2) k.matmul_backends.cm2 = false;
    if (!device.coopmat1_fa_support) k.flash_attn_backends.cm1 = false;
    if (k.flash_attn_f16acc == true and !device.fp16) k.flash_attn_f16acc = false;
    if (k.matmul_f16 == true and !device.fp16) k.matmul_f16 = null;
    if (k.matmul_f16acc == true and !device.fp16 and !device.coopmat2) k.matmul_f16acc = false;
    if (!device.subgroup_arithmetic or !device.subgroup_require_full_support) {
        k.matvec_backends.subgroup = false;
        k.matvec_backends.no_shmem = false;
        k.p021_backends.subgroup = false;
        k.quantize_backends.subgroup = false;
        k.rms_backends.subgroup = false;
    }
    if (!device.subgroup_clustered) k.quantize_backends.subgroup = false;
    if (device.max_compute_work_group_invocations < 256 or device.max_compute_work_group_size[0] < 256) k.rms_backends.subgroup = false;
    if (k.matvec_wg == .large) {
        const w = resolveLargeMatVecWidth(device, k.matvec_simd);
        if (!device.fitsComputeWorkgroupX(w * 4, w)) k.matvec_wg = .auto;
    }
    if (k.matvec_wg_q8_1 == .large) {
        const w = resolveLargeMatVecWidth(device, k.mmvq_simd);
        if (!device.fitsComputeWorkgroupX(w * 4, w)) k.matvec_wg_q8_1 = .auto;
    }
    if (k.mul_mat_large == true and (device.max_compute_work_group_invocations < 256 or
        device.max_compute_work_group_size[0] < 256 or device.max_compute_shared_memory_size < 32 * 1024))
    {
        k.mul_mat_large = null;
    }
}

fn validateKernelProfile(device: *const device_mod.VkDevice) error{InvalidDeviceProfile}!void {
    const kernel = device.kernel;
    const widths = [_]?u32{
        kernel.simd,
        kernel.cm1_simd,
        kernel.matvec_simd,
        kernel.mmvq_simd,
        kernel.quantize_simd,
        kernel.matmul_id_simd,
        kernel.p021_simd,
    };
    const cm1_selected = (kernel.matmul_backends.cm1 and device.coopmat_support) or
        (kernel.flash_attn_backends.cm1 and device.coopmat1_fa_support);
    for (widths, 0..) |maybe_width, i| {
        const width = maybe_width orelse continue;
        const minimum: u32 = if (i == 1 and cm1_selected) @max(device.coopmat_m, device.coopmat_n) else if (i == 5) 16 else 8;
        if (width < minimum or width > device.subgroup_max_size or
            (width != device.subgroup_size and !device.canRequireSubgroupSize(width)) or
            !device.fitsComputeWorkgroupX(width, width)) return error.InvalidDeviceProfile;
    }
    if (!kernel.mmvq_types.isEmpty() and !device.supportsMmvqIntegerDot())
        return error.InvalidDeviceProfile;
    if (!(kernel.matmul_backends.scalar or
        (kernel.matmul_backends.cm1 and device.coopmat_support) or
        (kernel.matmul_backends.cm2 and device.coopmat2))) return error.InvalidDeviceProfile;
    if (kernel.matmul_f16 == false and !kernel.matmul_f32) return error.InvalidDeviceProfile;
    if (kernel.flash_attn_backends.cm1 and !kernel.flash_attn_backends.scalar and !device.coopmat1_fa_support)
        return error.InvalidDeviceProfile;
    if (kernel.flash_attn_f16acc == true and !device.fp16) return error.InvalidDeviceProfile;
    if (kernel.matmul_f16 == true and !device.fp16) return error.InvalidDeviceProfile;
    if (kernel.matmul_f16acc == true) {
        const f16acc_supported =
            (kernel.matmul_backends.scalar and device.fp16) or
            (kernel.matmul_backends.cm1 and device.fp16 and device.coopmat_support and device.coopmat_acc_f16_support) or
            (kernel.matmul_backends.cm2 and device.coopmat2);
        if (!f16acc_supported) return error.InvalidDeviceProfile;
    }
    const subgroup_supported = device.subgroup_arithmetic and device.subgroup_require_full_support;
    if ((kernel.matvec_backends.subgroup or kernel.matvec_backends.no_shmem) and
        !kernel.matvec_backends.base and !subgroup_supported) return error.InvalidDeviceProfile;
    if (kernel.p021_backends.subgroup and !kernel.p021_backends.base and !subgroup_supported)
        return error.InvalidDeviceProfile;
    if (kernel.quantize_backends.subgroup and !kernel.quantize_backends.base and
        (!subgroup_supported or !device.subgroup_clustered)) return error.InvalidDeviceProfile;
    if (kernel.rms_backends.subgroup and !kernel.rms_backends.base and
        (!subgroup_supported or device.max_compute_work_group_invocations < 256 or device.max_compute_work_group_size[0] < 256))
        return error.InvalidDeviceProfile;
    if (!kernel.matvec_base_types.isEmpty() and !kernel.matvec_backends.base) return error.InvalidDeviceProfile;
    if (kernel.matvec_wg == .large) {
        const w = resolveLargeMatVecWidth(device, kernel.matvec_simd);
        if (!device.fitsComputeWorkgroupX(w * 4, w)) return error.InvalidDeviceProfile;
    }
    if (kernel.matvec_wg_q8_1 == .large) {
        const w = resolveLargeMatVecWidth(device, kernel.mmvq_simd);
        if (!device.fitsComputeWorkgroupX(w * 4, w)) return error.InvalidDeviceProfile;
    }
    if (kernel.mul_mat_large == true and (device.max_compute_work_group_invocations < 256 or
        device.max_compute_work_group_size[0] < 256 or device.max_compute_shared_memory_size < 32 * 1024)) return error.InvalidDeviceProfile;
}

fn validateShaderOverrideTargets(device: *const device_mod.VkDevice) error{InvalidDeviceProfile}!void {
    for (device.kernel.shader_overrides[0..device.kernel.shader_override_count]) |override| {
        if (override.value_len == 0) continue;
        const target = override.value[0..override.value_len];
        if (device.getShader(target) == null and embedded_shaders.getShader(target) == null)
            return error.InvalidDeviceProfile;
    }
}

/// Check if an extension is in the list
fn hasExtension(extensions: []const vk.ExtensionProperties, name: []const u8) bool {
    for (extensions) |ext| {
        const ext_name = std.mem.sliceTo(&ext.extension_name, 0);
        if (std.mem.eql(u8, ext_name, name)) {
            return true;
        }
    }
    return false;
}

/// Initializes or retrieves a VkDevice for the given device index.
pub fn getDevice(allocator: std.mem.Allocator, idx: usize) DeviceError!*device_mod.VkDevice {
    // Check if already initialized
    if (device_mod.getDevice(idx)) |existing| {
        return existing;
    }

    std.log.debug("ggml_vk_get_device({})", .{idx});

    // Get instance
    const inst = instance_mod.getInstance() orelse {
        return DeviceError.NoInstance;
    };

    const vki = inst.vki orelse {
        return DeviceError.NoInstance;
    };

    // Devices are cached globally and destroyed during `instanceDeinit()`, so their
    // allocations must use the instance allocator (not an arbitrary caller allocator).
    // This avoids allocator mismatches and ensures leak-free teardown.
    _ = allocator;
    const gpa = inst.allocator;

    // Validate device index
    if (idx >= inst.device_indices.items.len) {
        return DeviceError.DeviceIndexOutOfRange;
    }

    const phys_idx = inst.device_indices.items[idx];
    if (phys_idx >= inst.physical_devices.len) {
        return DeviceError.PhysicalDeviceNotFound;
    }

    const physical_device = inst.physical_devices[phys_idx];

    // Create device struct
    const device = gpa.create(device_mod.VkDevice) catch {
        return DeviceError.OutOfMemory;
    };
    errdefer {
        device.deinit();
        gpa.destroy(device);
    }

    device.* = device_mod.VkDevice.init(gpa, idx);
    device.physical_device = physical_device;
    device.vki = vki;

    // Set device name
    var name_buf: [32]u8 = undefined;
    const name = std.fmt.bufPrint(&name_buf, "Vulkan{}", .{idx}) catch "Vulkan";
    device.setName(name);

    // Get device properties
    device.properties = vki.getPhysicalDeviceProperties(physical_device);
    device.memory_properties = vki.getPhysicalDeviceMemoryProperties(physical_device);
    device.has_memory_properties = true;
    device.vendor_id = device.properties.vendor_id;

    // Cache core compute/dispatch limits directly on VkDevice so checks do not read uninitialized
    // `properties` in unit tests.
    device.max_compute_work_group_invocations = device.properties.limits.max_compute_work_group_invocations;
    device.max_compute_work_group_size = device.properties.limits.max_compute_work_group_size;
    device.max_compute_work_group_count = device.properties.limits.max_compute_work_group_count;
    device.max_compute_shared_memory_size = device.properties.limits.max_compute_shared_memory_size;
    device.max_push_constants_size = device.properties.limits.max_push_constants_size;
    device.max_storage_buffer_range = device.properties.limits.max_storage_buffer_range;
    device.max_workgroup_size_log2 = floorLog2U32(device.max_compute_work_group_invocations);

    // Enumerate device extensions
    var ext_count: u32 = 0;
    _ = vki.enumerateDeviceExtensionProperties(physical_device, null, &ext_count, null) catch {};

    const ext_props = if (ext_count > 0)
        gpa.alloc(vk.ExtensionProperties, ext_count) catch null
    else
        null;
    defer if (ext_props) |e| gpa.free(e);

    if (ext_props) |props| {
        _ = vki.enumerateDeviceExtensionProperties(physical_device, null, &ext_count, props.ptr) catch {};
    }

    // Check extensions
    const extensions = ext_props orelse &[_]vk.ExtensionProperties{};

    const maintenance4_support = hasExtension(extensions, "VK_KHR_maintenance4");
    const fp16_storage = hasExtension(extensions, "VK_KHR_16bit_storage");
    const fp16_compute = hasExtension(extensions, "VK_KHR_shader_float16_int8");
    const pipeline_robustness = hasExtension(extensions, "VK_EXT_pipeline_robustness");
    const init_env = env.load();
    const device_name = std.mem.sliceTo(&device.properties.device_name, 0);
    device.bf16 = hasExtension(extensions, "VK_KHR_shader_bfloat16");
    device.subgroup_size_control = hasExtension(extensions, "VK_EXT_subgroup_size_control");
    device.coopmat_support = hasExtension(extensions, "VK_KHR_cooperative_matrix");
    device.coopmat2 = hasExtension(extensions, "VK_NV_cooperative_matrix2");
    device.integer_dot_product = hasExtension(extensions, "VK_KHR_shader_integer_dot_product");
    device.memory_priority = hasExtension(extensions, "VK_EXT_memory_priority");
    device.memory_budget_supported = hasExtension(extensions, "VK_EXT_memory_budget");
    device.push_descriptor = hasExtension(extensions, "VK_KHR_push_descriptor");
    device.fp16 = fp16_storage and fp16_compute;
    device.trace_buffers = init_env.trace.trace_buffers;
    device.pipeline_robustness = pipeline_robustness;

    // UMA detection
    device.uma = device.properties.device_type == .integrated_gpu;

    // Subgroup size (default; would need subgroup properties query for accurate value)
    device.subgroup_size = 32;
    device.subgroup_size_log2 = 5;

    // Populate memory heap device-local flags (used for budget-based reporting)
    const mem_props = device.memory_properties;
    device.memory_heap_count = mem_props.memory_heap_count;
    for (0..@as(usize, mem_props.memory_heap_count)) |i| {
        const heap = mem_props.memory_heaps[i];
        if (i < device.memory_heap_device_local.len) {
            device.memory_heap_device_local[i] = heap.flags.device_local;
        }
    }

    const rebar_info = memory.detectRebar(&mem_props);
    device.rebar = !device.uma and rebar_info.has_full_rebar;
    device.bar_size_bytes = rebar_info.bar_size_bytes;

    // Populate accurate properties/features and compute derived caps.
    try queryDeviceCaps(device, vki, physical_device);
    if (device.push_descriptor and device.max_push_descriptors < descriptor.MAX_PARAMETER_COUNT) {
        device.push_descriptor = false;
    }
    queryCooperativeMatrixCaps(device, vki, physical_device, gpa);

    // Resolve the device profile once hardware identity and caps are known.
    const full_id = buildDeviceIdentity(device, idx);
    var resolved_profile = profiles.resolvePrebuilt(init_env.config.prebuilt_profiles, full_id);
    sanitizePrebuiltProfile(device, &resolved_profile);
    profiles.applyUserRules(&resolved_profile, init_env.config.device_tune, full_id) catch |err| {
        std.log.err("GGML_VK_DEVICE_TUNE invalid for {d} ({x:0>4}:{x:0>4}): {s}", .{ idx, full_id.vendor_id, full_id.device_id, @errorName(err) });
        return error.InvalidDeviceProfile;
    };
    device.tuning = resolved_profile.config;
    device.kernel = resolved_profile.kernel;
    applyProfileOverridesToDevice(device, device.tuning);
    if (resolved_profile.applied.count > 0) {
        var applied_buf: [512]u8 = undefined;
        var pos: usize = 0;
        for (resolved_profile.applied.slice(), 0..) |sel, i| {
            const sep: []const u8 = if (i == 0) "" else ", ";
            const written = std.fmt.bufPrint(applied_buf[pos..], "{s}{s}", .{ sep, sel }) catch break;
            pos += written.len;
        }
        std.log.info("ggml_vulkan: profile[{d}] {x:0>4}:{x:0>4} ({s}, arch={s}) applied: [{s}]", .{
            idx,
            full_id.vendor_id,
            full_id.device_id,
            @tagName(full_id.form),
            @tagName(full_id.arch),
            applied_buf[0..pos],
        });
    }
    validateKernelProfile(device) catch |err| {
        std.log.err("GGML_VK_DEVICE_TUNE exceeds device capabilities on {s}: {s}", .{ device_name, @errorName(err) });
        return error.InvalidDeviceProfile;
    };

    if (init_env.config.log_device_features) {
        const cv = device.driver_conformance_version;
        std.log.info(
            "vk device {s}: driver_id={s} driver_name='{s}' driver_info='{s}' conformance={d}.{d}.{d}.{d} api=0x{x} driver_ver=0x{x} uma={} fp16={} bf16={} storage8={} storage16={} int8={} f16={} pipeline_robustness={}",
            .{
                device.getName(),
                driverIdName(device.driver_id),
                device.getDriverName(),
                device.getDriverInfo(),
                cv.major,
                cv.minor,
                cv.subminor,
                cv.patch,
                device.properties.api_version,
                device.properties.driver_version,
                device.uma,
                device.fp16,
                device.bf16,
                device.storage_buffer_8bit_access,
                device.storage_buffer_16bit_access,
                device.shader_int8,
                device.shader_float16,
                device.pipeline_robustness,
            },
        );
        std.log.info(
            "vk device {s}: limits wg_inv={d} wg_size=[{d},{d},{d}] wg_count=[{d},{d},{d}] shmem={d} push_const={d} ssbo_range={d} ssbo_align={d} subgroup={d} range=[{d},{d}] max_wg_sg={d} sg_ctrl={} req_sg_compute={} full_sg={} sg_ops(arith={} shuf={} ballot={} clust={} vote={}) idp={} idp_4x8_acc(s={} u={} m={}) coopmat={} coopmat_bf16={}",
            .{
                device.getName(),
                device.max_compute_work_group_invocations,
                device.max_compute_work_group_size[0],
                device.max_compute_work_group_size[1],
                device.max_compute_work_group_size[2],
                device.max_compute_work_group_count[0],
                device.max_compute_work_group_count[1],
                device.max_compute_work_group_count[2],
                device.max_compute_shared_memory_size,
                device.max_push_constants_size,
                device.max_storage_buffer_range,
                device.properties.limits.min_storage_buffer_offset_alignment,
                device.subgroup_size,
                device.subgroup_min_size,
                device.subgroup_max_size,
                device.max_compute_workgroup_subgroups,
                device.subgroup_size_control,
                device.subgroup_required_size_stages_compute,
                device.subgroup_require_full_support,
                device.subgroup_arithmetic,
                device.subgroup_shuffle,
                device.subgroup_ballot,
                device.subgroup_clustered,
                device.subgroup_vote,
                device.integer_dot_product,
                device.integer_dot_product_4x8_signed_accelerated,
                device.integer_dot_product_4x8_unsigned_accelerated,
                device.integer_dot_product_4x8_mixed_accelerated,
                device.coopmat_support,
                device.coopmat_bf16_support,
            },
        );
    }

    // Query queue families
    var queue_family_count: u32 = 0;
    vki.getPhysicalDeviceQueueFamilyProperties(physical_device, &queue_family_count, null);

    const queue_family_props = if (queue_family_count > 0)
        gpa.alloc(vk.QueueFamilyProperties, queue_family_count) catch null
    else
        null;
    defer if (queue_family_props) |q| gpa.free(q);

    if (queue_family_props) |props| {
        vki.getPhysicalDeviceQueueFamilyProperties(physical_device, &queue_family_count, props.ptr);
    }

    const queue_props = queue_family_props orelse return DeviceError.NoQueueFamily;

    // Find compute queue family (prefer non-graphics)
    // Uses queue_mod.find_queue_family_index instead of local duplicate
    const compute_queue_family = queue_mod.find_queue_family_index(
        queue_props,
        .{ .compute = true },
        .{ .graphics = true },
        -1, // no exclude
        1,
    ) catch |err| {
        std.log.err("vk device {s}: failed to find compute queue family: {s}", .{ device.getName(), @errorName(err) });
        return DeviceError.NoQueueFamily;
    };

    // Profiling support: allow requiring a compute-only queue family (no graphics bit).
    // Many drivers only expose a graphics+compute queue family; in that case we must fall
    // back to it unless the user explicitly requires compute-only.
    if (device.tuning.require_compute_only_queue) {
        if (queue_props[compute_queue_family].queue_flags.graphics) {
            return DeviceError.NoComputeOnlyQueueFamily;
        }
    }

    // Find transfer queue family (prefer dedicated, fallback to compute)
    const transfer_queue_family = queue_mod.find_queue_family_index(
        queue_props,
        .{ .transfer = true },
        .{ .compute = true, .graphics = true },
        @as(i32, @intCast(compute_queue_family)),
        1,
    ) catch compute_queue_family; // Fallback to compute queue if no dedicated transfer

    if (init_env.config.log_queue_selection) {
        const cflags = queue_props[compute_queue_family].queue_flags;
        const tflags = queue_props[transfer_queue_family].queue_flags;
        std.log.info(
            "vk device {s}: compute_queue_family={} queue_count={} flags=[compute={} graphics={} transfer={}]",
            .{
                device.getName(),
                compute_queue_family,
                queue_props[compute_queue_family].queue_count,
                cflags.compute,
                cflags.graphics,
                cflags.transfer,
            },
        );
        std.log.info(
            "vk device {s}: transfer_queue_family={} queue_count={} flags=[compute={} graphics={} transfer={}]",
            .{
                device.getName(),
                transfer_queue_family,
                queue_props[transfer_queue_family].queue_count,
                tflags.compute,
                tflags.graphics,
                tflags.transfer,
            },
        );
    }

    device.single_queue = (compute_queue_family == transfer_queue_family) and
        queue_props[compute_queue_family].queue_count == 1;

    // Prepare queue create infos
    const priorities: [2]f32 = .{ 1.0, 1.0 };

    var queue_create_infos: [2]vk.DeviceQueueCreateInfo = undefined;
    var queue_create_count: u32 = 0;

    if (compute_queue_family != transfer_queue_family) {
        // Separate compute and transfer queues
        queue_create_infos[0] = .{
            .s_type = .device_queue_create_info,
            .p_next = null,
            .flags = .{},
            .queue_family_index = compute_queue_family,
            .queue_count = 1,
            .p_queue_priorities = &priorities,
        };
        queue_create_infos[1] = .{
            .s_type = .device_queue_create_info,
            .p_next = null,
            .flags = .{},
            .queue_family_index = transfer_queue_family,
            .queue_count = 1,
            .p_queue_priorities = @ptrCast(&priorities[1]),
        };
        queue_create_count = 2;
    } else if (!device.single_queue) {
        // Same family, multiple queues
        queue_create_infos[0] = .{
            .s_type = .device_queue_create_info,
            .p_next = null,
            .flags = .{},
            .queue_family_index = compute_queue_family,
            .queue_count = 2,
            .p_queue_priorities = &priorities,
        };
        queue_create_count = 1;
    } else {
        // Single queue
        queue_create_infos[0] = .{
            .s_type = .device_queue_create_info,
            .p_next = null,
            .flags = .{},
            .queue_family_index = compute_queue_family,
            .queue_count = 1,
            .p_queue_priorities = &priorities,
        };
        queue_create_count = 1;
    }

    // Required extensions
    var enabled_extensions: [16][*:0]const u8 = undefined;
    var enabled_ext_count: usize = 0;

    enabled_extensions[enabled_ext_count] = "VK_KHR_16bit_storage";
    enabled_ext_count += 1;

    // Quant kernels use float16 fields (e.g. q*_K `dm`) even when arithmetic is F32.
    // Enable the float16 shader type extension whenever available.
    if (hasExtension(extensions, "VK_KHR_shader_float16_int8")) {
        enabled_extensions[enabled_ext_count] = "VK_KHR_shader_float16_int8";
        enabled_ext_count += 1;
    }

    // Some quant blocks use 8-bit storage in SSBOs.
    if (hasExtension(extensions, "VK_KHR_8bit_storage")) {
        enabled_extensions[enabled_ext_count] = "VK_KHR_8bit_storage";
        enabled_ext_count += 1;
    }

    if (device.subgroup_size_control) {
        enabled_extensions[enabled_ext_count] = "VK_EXT_subgroup_size_control";
        enabled_ext_count += 1;
    }

    if (device.coopmat_support) {
        enabled_extensions[enabled_ext_count] = "VK_KHR_cooperative_matrix";
        enabled_ext_count += 1;
    }

    if (maintenance4_support) {
        enabled_extensions[enabled_ext_count] = "VK_KHR_maintenance4";
        enabled_ext_count += 1;
    }

    if (pipeline_robustness) {
        enabled_extensions[enabled_ext_count] = "VK_EXT_pipeline_robustness";
        enabled_ext_count += 1;
    }

    if (device.memory_priority) {
        enabled_extensions[enabled_ext_count] = "VK_EXT_memory_priority";
        enabled_ext_count += 1;
    }

    if (device.integer_dot_product) {
        enabled_extensions[enabled_ext_count] = "VK_KHR_shader_integer_dot_product";
        enabled_ext_count += 1;
    }

    if (device.bf16) {
        enabled_extensions[enabled_ext_count] = "VK_KHR_shader_bfloat16";
        enabled_ext_count += 1;
    }

    if (device.push_descriptor) {
        if (enabled_ext_count < enabled_extensions.len) {
            enabled_extensions[enabled_ext_count] = "VK_KHR_push_descriptor";
            enabled_ext_count += 1;
        } else {
            device.push_descriptor = false;
        }
    }

    // Build enabled feature chain using Features2.
    // This avoids relying on implicit/default feature enablement.
    // NOTE: enabled feature chain is self-referential via pNext pointers, so it
    // must be built in-place in caller-owned storage.
    if (device.coopmat2 and enabled_ext_count >= enabled_extensions.len) {
        std.log.warn("vk device {s}: extension list full; disabling VK_NV_cooperative_matrix2", .{device.getName()});
        device.coopmat2 = false;
    }
    var enabled_feat: EnabledFeatureChain = undefined;
    try buildEnabledFeaturesChain(device, vki, physical_device, gpa, &enabled_feat);
    if (device.coopmat2) {
        enabled_extensions[enabled_ext_count] = "VK_NV_cooperative_matrix2";
        enabled_ext_count += 1;
    }

    // Create logical device
    const device_create_info: vk.DeviceCreateInfo = .{
        .s_type = .device_create_info,
        .p_next = &enabled_feat.feats2,
        .flags = .{},
        .queue_create_info_count = queue_create_count,
        .p_queue_create_infos = &queue_create_infos,
        .enabled_layer_count = 0,
        .pp_enabled_layer_names = null,
        .enabled_extension_count = @intCast(enabled_ext_count),
        .pp_enabled_extension_names = @ptrCast(&enabled_extensions),
        .p_enabled_features = null,
    };

    device.device = vki.createDevice(physical_device, &device_create_info, null) catch |err| {
        std.log.err("vk device {s}: createDevice failed: {s}", .{ device.getName(), @errorName(err) });
        return DeviceError.DeviceCreationFailed;
    };

    // Load device-level functions
    device.vkd = vk_mod.loadDeviceDispatch(device.device, vki);
    const vkd = device.vkd.?;
    if (device.push_descriptor and vkd.dispatch.vkCmdPushDescriptorSetKHR == null) {
        std.log.warn("vk device {s}: vkCmdPushDescriptorSetKHR missing; disabling VK_KHR_push_descriptor", .{device.getName()});
        device.push_descriptor = false;
    }

    // Get queues
    const compute_queue = vkd.getDeviceQueue(device.device, compute_queue_family, 0);
    device.compute_queue.queue_family_index = compute_queue_family;
    device.compute_queue.queue = compute_queue;
    device.compute_queue.stage_flags = queue_mod.StageFlags.ComputeAndTransfer;
    device.compute_queue.transfer_only = false;

    if (device.single_queue) {
        // Same queue for transfer
        device.transfer_queue = device.compute_queue;
        if (init_env.config.log_queue_selection) {
            std.log.info(
                "vk device {s}: selected queue indices compute_idx=0 transfer_idx=0 single_queue={}",
                .{ device.getName(), device.single_queue },
            );
        }
    } else {
        const transfer_queue_idx: u32 = if (compute_queue_family == transfer_queue_family) 1 else 0;
        const transfer_queue = vkd.getDeviceQueue(device.device, transfer_queue_family, transfer_queue_idx);
        device.transfer_queue.queue_family_index = transfer_queue_family;
        device.transfer_queue.queue = transfer_queue;
        device.transfer_queue.stage_flags = queue_mod.StageFlags.Transfer;
        device.transfer_queue.transfer_only = true;

        if (init_env.config.log_queue_selection) {
            std.log.info(
                "vk device {s}: selected queue indices compute_idx=0 transfer_idx={} single_queue={}",
                .{ device.getName(), transfer_queue_idx, device.single_queue },
            );
        }
    }

    // Create shared pipeline cache, seeding from disk cache when available (best-effort).
    var initial_cache_data: ?[]u8 = null;
    defer if (initial_cache_data) |buf| device.allocator.free(buf);
    if (!device.tuning.disable_pipeline_cache_disk) {
        if (disk_cache.resolveCacheDir(device.allocator, null)) |cache_dir| {
            defer device.allocator.free(cache_dir);
            var key_buf: [96]u8 = undefined;
            const key = disk_cache.formatDeviceCacheKey(&key_buf, .{
                .vendor_id = device.vendor_id,
                .device_id = device.properties.device_id,
                .driver_version = device.properties.driver_version,
                .has_device_uuid = device.has_device_uuid,
                .device_uuid = device.device_uuid,
            });
            if (key.len > 0) {
                var cache_name_buf: [128]u8 = undefined;
                if (std.fmt.bufPrint(&cache_name_buf, "vk_pipe_{s}.bin", .{key})) |filename| {
                    if (disk_cache.readCacheFile(device.allocator, cache_dir, filename, disk_cache.max_pipeline_bytes)) |data| {
                        const props = device.properties;
                        if (disk_cache.matchesPipelineHeader(data, props.vendor_id, props.device_id, props.pipeline_cache_uuid)) {
                            initial_cache_data = data;
                        } else device.allocator.free(data);
                    }
                } else |_| {}
            }
        }
    }
    const seeded_cache_info: vk.PipelineCacheCreateInfo = .{
        .s_type = .pipeline_cache_create_info,
        .p_next = null,
        .flags = .{},
        .initial_data_size = if (initial_cache_data) |buf| buf.len else 0,
        .p_initial_data = if (initial_cache_data) |buf| buf.ptr else null,
    };
    const empty_cache_info: vk.PipelineCacheCreateInfo = .{
        .s_type = .pipeline_cache_create_info,
        .p_next = null,
        .flags = .{},
        .initial_data_size = 0,
        .p_initial_data = null,
    };
    device.pipeline_cache = vkd.createPipelineCache(device.device, &seeded_cache_info, null) catch |err| blk: {
        if (initial_cache_data != null) {
            std.log.debug("ggml_vulkan: seeded createPipelineCache failed ({}); retrying empty", .{err});
            break :blk vkd.createPipelineCache(device.device, &empty_cache_info, null) catch |err2| {
                std.log.debug("ggml_vulkan: createPipelineCache failed (continuing without cache): {}", .{err2});
                break :blk .null_handle;
            };
        }
        std.log.debug("ggml_vulkan: createPipelineCache failed (continuing without cache): {}", .{err});
        break :blk .null_handle;
    };

    // Create fence
    const fence_info: vk.FenceCreateInfo = .{
        .s_type = .fence_create_info,
        .p_next = null,
        .flags = .{},
    };
    device.fence = vkd.createFence(device.device, &fence_info, null) catch |err| blk: {
        std.log.warn("vk device {s}: createFence failed, falling back to null fence: {s}", .{ device.getName(), @errorName(err) });
        break :blk .null_handle;
    };

    // Create command pools required by the core submission path.
    queue_mod.init_command_pool(&device.compute_queue.cmd_pool, &device.compute_queue, gpa);
    {
        const pool_info = vk.CommandPoolCreateInfo{
            .flags = .{ .reset_command_buffer = true },
            .queue_family_index = compute_queue_family,
        };
        device.compute_queue.cmd_pool.pool_handle = vkd.createCommandPool(device.device, &pool_info, null) catch |err| {
            std.log.err("vk device {s}: createCommandPool(compute) failed: {s}", .{ device.getName(), @errorName(err) });
            return DeviceError.CommandPoolCreationFailed;
        };
    }

    if (device.single_queue) {
        device.transfer_queue.cmd_pool = device.compute_queue.cmd_pool;
    } else {
        queue_mod.init_command_pool(&device.transfer_queue.cmd_pool, &device.transfer_queue, gpa);
        const pool_info = vk.CommandPoolCreateInfo{
            .flags = .{ .reset_command_buffer = true },
            .queue_family_index = transfer_queue_family,
        };
        device.transfer_queue.cmd_pool.pool_handle = vkd.createCommandPool(device.device, &pool_info, null) catch |err| {
            std.log.err("vk device {s}: createCommandPool(transfer) failed: {s}", .{ device.getName(), @errorName(err) });
            return DeviceError.CommandPoolCreationFailed;
        };
    }

    // Create a shared descriptor set layout + allocator (fixed MAX_PARAMETER_COUNT layout).
    // This is required so op_impl can allocate descriptor sets compatible with all pipelines.
    if (!device.descriptor_pool_initialized) {
        var layout_bindings: [descriptor.MAX_PARAMETER_COUNT]vk.DescriptorSetLayoutBinding = undefined;
        for (0..descriptor.MAX_PARAMETER_COUNT) |i| {
            layout_bindings[i] = vk.DescriptorSetLayoutBinding{
                .binding = @intCast(i),
                .descriptor_type = .storage_buffer,
                .descriptor_count = 1,
                .stage_flags = .{ .compute = true },
                .p_immutable_samplers = null,
            };
        }

        const dsl_info = vk.DescriptorSetLayoutCreateInfo{
            .flags = .{},
            .binding_count = descriptor.MAX_PARAMETER_COUNT,
            .p_bindings = &layout_bindings,
        };

        device.dsl = vkd.createDescriptorSetLayout(device.device, &dsl_info, null) catch |err| {
            std.log.err("vk device {s}: createDescriptorSetLayout failed: {s}", .{ device.getName(), @errorName(err) });
            return DeviceError.DescriptorInitFailed;
        };

        device.descriptor_pool = descriptor.DescriptorSetAllocator.initWithLayout(
            gpa,
            vkd,
            device.device,
            device.dsl,
        ) catch |err| {
            std.log.err("vk device {s}: DescriptorSetAllocator.initWithLayout failed: {s}", .{ device.getName(), @errorName(err) });
            return DeviceError.DescriptorInitFailed;
        };
        device.descriptor_pool_initialized = true;

        if (device.push_descriptor and device.push_dsl == .null_handle) {
            const push_dsl_info = vk.DescriptorSetLayoutCreateInfo{
                .flags = .{ .push_descriptor = true },
                .binding_count = descriptor.MAX_PARAMETER_COUNT,
                .p_bindings = &layout_bindings,
            };
            device.push_dsl = vkd.createDescriptorSetLayout(device.device, &push_dsl_info, null) catch |err| blk: {
                std.log.warn("vk device {s}: push_descriptor DSL creation failed ({s}); using descriptor pool", .{ device.getName(), @errorName(err) });
                device.push_descriptor = false;
                break :blk .null_handle;
            };
        }
    }

    // Prefer large tiles on devices with 256-wide workgroups and at least
    // 32 KiB of shared memory. Keep medium as the fallback for both operations.
    const prefer_large = device.max_compute_work_group_invocations >= 256 and
        device.max_compute_work_group_size[0] >= 256 and
        device.max_compute_shared_memory_size >= 32 * 1024;
    device.mul_mat_l = @splat(device.kernel.mul_mat_large orelse prefer_large);
    device.mul_mat_m = @splat(true);
    device.mul_mat_s = @splat(device.kernel.mul_mat_small orelse true);
    device.mul_mat_id_l = device.mul_mat_l;
    device.mul_mat_id_m = device.mul_mat_m;
    device.mul_mat_id_s = device.mul_mat_s;

    // Reserved for add_rms / multi_add_rms partials (not yet wired).
    // rms_norm_mul and rms_norm_mul_rope do not use partial sums and are gated
    // on !disable_fusion + pipeline readiness.

    device.partials_binding_alignment = @max(
        4,
        @as(u32, @intCast(device.properties.limits.min_storage_buffer_offset_alignment)),
    );

    // CRITICAL FIX (Bug #14): Set multi_add based on RTE fp16 + push constant size + env
    // Vendor: device->multi_add = vk12_props.shaderRoundingModeRTEFloat16 &&
    //                             device->properties.limits.maxPushConstantsSize >= sizeof(vk_op_multi_add_push_constants) &&
    //                             getenv("GGML_VK_DISABLE_MULTI_ADD") == nullptr;
    // See vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp:4597-4599
    const push_constants = @import("../pipeline/push_constants.zig");
    device.multi_add = device.float_controls_rte_fp16 and
        device.properties.limits.max_push_constants_size >= @sizeOf(push_constants.OpMultiAddPushConstants) and
        !device.tuning.disable_multi_add;

    device.support_async = !device.tuning.disable_async;

    // Initialize the compile-time embedded vendored shader registry.
    device.loadVendoredShaders() catch |err| {
        std.log.warn("ggml_vulkan: Failed to initialize vendored shaders for device {}: {}", .{ idx, err });
        // Continue without vendored shaders - compiled shaders will still work.
    };
    device.loadProfileShaderPaths() catch |err| {
        std.log.err("ggml_vulkan: invalid profile shader path for device {}: {s}", .{ idx, @errorName(err) });
        return error.InvalidDeviceProfile;
    };
    validateShaderOverrideTargets(device) catch |err| {
        std.log.err("GGML_VK_DEVICE_TUNE references an unavailable shader on {s}: {s}", .{ device_name, @errorName(err) });
        return error.InvalidDeviceProfile;
    };

    // Bind stable buffer-type targets before publishing this device to concurrent lookups.

    // Store device globally only after profile resources are valid.
    device_mod.setDevice(idx, device);

    std.log.info(
        "ggml_vulkan: Initialized device {}: {s} ({s}, driver={s}, uma={}, rebar={}, bar_mb={}, fp16={}, bf16={}, sg={} ({}..{}), coopmat={}, coopmat2={}, coopmat2_bf16={}, int_dot={}, push_desc={}, single_queue={}, mem_budget={})",
        .{
            idx,
            device.getName(),
            device_name,
            device.getDriverName(),
            device.uma,
            device.rebar,
            device.bar_size_bytes / (1024 * 1024),
            device.fp16,
            device.bf16,
            device.subgroup_size,
            device.subgroup_min_size,
            device.subgroup_max_size,
            device.coopmat_support,
            device.coopmat2,
            device.coopmat2_bf16_support,
            device.integer_dot_product,
            device.push_descriptor,
            device.single_queue,
            device.memory_budget_supported,
        },
    );

    return device;
}

/// Cleanup and destroy a device
pub fn destroyDevice(device: *device_mod.VkDevice) void {
    device.deinit();
}

test "device_init: helper conversions and driver naming" {
    try std.testing.expect(vkBoolToBool(true));
    try std.testing.expect(!vkBoolToBool(false));
    try std.testing.expect(vkBoolToBool(@as(u32, 1)));
    try std.testing.expect(!vkBoolToBool(@as(u32, 0)));

    try std.testing.expectEqual(true, boolToVkBool(bool, true));
    try std.testing.expectEqual(false, boolToVkBool(bool, false));
    try std.testing.expectEqual(@as(u32, 1), boolToVkBool(u32, true));
    try std.testing.expectEqual(@as(u32, 0), boolToVkBool(u32, false));

    try std.testing.expectEqual(@as(u32, 0), floorLog2U32(0));
    try std.testing.expectEqual(@as(u32, 0), floorLog2U32(1));
    try std.testing.expectEqual(@as(u32, 1), floorLog2U32(2));
    try std.testing.expectEqual(@as(u32, 10), floorLog2U32(1024));
    try std.testing.expectEqual(@as(u32, 10), floorLog2U32(1025));

    try std.testing.expectEqualStrings("intel_open_source_mesa", driverIdName(.intel_open_source_mesa));
    try std.testing.expectEqualStrings("unknown", driverIdName(@fromBackingInt(@intCast(0))));
    try std.testing.expectEqualStrings("unknown", driverIdName(@fromBackingInt(@intCast(9999))));
}

test "device_init: copyFixedCStr and subgroup/workgroup cap helpers" {
    var dst: [8]u8 = undefined;
    const len = copyFixedCStr(&dst, "Mesa\x00ignored");
    try std.testing.expectEqualStrings("Mesa", dst[0..len]);

    var dev = device_mod.VkDevice.init(std.testing.allocator, 0);
    dev.subgroup_size = 32;
    dev.subgroup_size_control = true;
    dev.subgroup_required_size_stages_compute = false;
    dev.subgroup_min_size = 16;
    dev.subgroup_max_size = 32;
    try std.testing.expect(!dev.canRequireSubgroupSize(16));

    dev.subgroup_required_size_stages_compute = true;
    try std.testing.expect(dev.canRequireSubgroupSize(16));
    try std.testing.expect(dev.canRequireSubgroupSize(32));
    try std.testing.expect(!dev.canRequireSubgroupSize(8));
    try std.testing.expect(!dev.canRequireSubgroupSize(0));

    dev.max_workgroup_size_log2 = 10;
    dev.max_compute_work_group_invocations = 512;
    dev.max_compute_work_group_size = .{ 256, 64, 64 };
    dev.max_compute_workgroup_subgroups = 8;
    try std.testing.expectEqual(@as(u32, 128), dev.maxComputeWorkgroupSizeX(16));
    try std.testing.expect(dev.fitsComputeWorkgroupX(128, 16));
    try std.testing.expect(!dev.fitsComputeWorkgroupX(129, 16));
    try std.testing.expectEqual(@as(u32, 256), dev.maxComputeWorkgroupSizeX(32));
}

test "device_init: profile form follows explicit Vulkan GPU type" {
    try std.testing.expectEqual(profiles.DeviceForm.igpu, deviceFormFromVulkanType(.integrated_gpu));
    try std.testing.expectEqual(profiles.DeviceForm.dgpu, deviceFormFromVulkanType(.discrete_gpu));
    try std.testing.expectEqual(profiles.DeviceForm.unknown, deviceFormFromVulkanType(.other));
    try std.testing.expectEqual(profiles.DeviceForm.unknown, deviceFormFromVulkanType(.virtual_gpu));
    try std.testing.expectEqual(profiles.DeviceForm.unknown, deviceFormFromVulkanType(.cpu));
}

test "device_init: profile overrides reject choices outside advertised capabilities" {
    var dev = device_mod.VkDevice.init(std.testing.allocator, 0);
    defer dev.deinit();
    dev.subgroup_size = 32;
    dev.subgroup_min_size = 8;
    dev.subgroup_max_size = 32;
    dev.subgroup_size_control = true;
    dev.subgroup_required_size_stages_compute = true;
    dev.max_workgroup_size_log2 = 8;
    dev.max_compute_work_group_invocations = 256;
    dev.max_compute_work_group_size[0] = 256;
    dev.max_compute_shared_memory_size = 32 * 1024;

    dev.kernel.simd = 8;
    try validateKernelProfile(&dev);
    dev.kernel.simd = 64;
    try std.testing.expectError(error.InvalidDeviceProfile, validateKernelProfile(&dev));
    dev.kernel = .{ .matmul_backends = .{ .cm2 = true } };
    try std.testing.expectError(error.InvalidDeviceProfile, validateKernelProfile(&dev));
    dev.coopmat2 = true;
    try validateKernelProfile(&dev);
    dev.kernel = .{ .mmvq_types = .all };
    try std.testing.expectError(error.InvalidDeviceProfile, validateKernelProfile(&dev));
    dev.integer_dot_product = true;
    try std.testing.expectError(error.InvalidDeviceProfile, validateKernelProfile(&dev));
    dev.integer_dot_product_4x8_signed_accelerated = true;
    try validateKernelProfile(&dev);
    dev.kernel = .{ .flash_attn_backends = .{ .cm1 = true } };
    try std.testing.expectError(error.InvalidDeviceProfile, validateKernelProfile(&dev));
    dev.coopmat1_fa_support = true;
    try validateKernelProfile(&dev);
    dev.kernel = .{ .matvec_backends = .{ .subgroup = true } };
    dev.subgroup_arithmetic = true;
    try std.testing.expectError(error.InvalidDeviceProfile, validateKernelProfile(&dev));
    dev.subgroup_require_full_support = true;
    try validateKernelProfile(&dev);
    dev.kernel = .{ .matmul_f16acc = true };
    dev.coopmat2 = false;
    try std.testing.expectError(error.InvalidDeviceProfile, validateKernelProfile(&dev));
    dev.fp16 = true;
    try validateKernelProfile(&dev);
}

test "device_init: shader overrides require an available shader asset" {
    var dev = device_mod.VkDevice.init(std.testing.allocator, 0);
    defer dev.deinit();

    const override = &dev.kernel.shader_overrides[0];
    @memcpy(override.key[0..7], "add_f32");
    @memcpy(override.value[0..14], "missing_shader");
    override.key_len = 7;
    override.value_len = 14;
    dev.kernel.shader_override_count = 1;
    try std.testing.expectError(error.InvalidDeviceProfile, validateShaderOverrideTargets(&dev));

    @memcpy(override.value[0..7], "add_f32");
    override.value_len = 7;
    try validateShaderOverrideTargets(&dev);
}
