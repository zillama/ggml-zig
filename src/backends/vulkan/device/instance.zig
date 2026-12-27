// Instance and device initialization for the Vulkan backend.
//
// This module handles:
// - Vulkan instance creation with appropriate extensions
// - Physical device enumeration and selection
// - Logical device creation with compute queues
// - Runtime function pointer loading via vulkan-zig

const std = @import("std");
const profiles = @import("profiles.zig");
const vk_mod = @import("../core/vk.zig");
const vk = vk_mod.vk;
const device_mod = @import("device.zig");
const env = @import("../env.zig");
const queue_mod = @import("queue.zig");
const vendored_shaders = @import("../pipeline/shaders/embedded_vendored.zig");

pub const VkInstance = struct {
    /// The Vulkan instance handle
    instance: vk.Instance = .null_handle,

    /// Base-level function dispatch (loaded from libvulkan)
    vkb: ?vk_mod.BaseWrapper = null,

    /// Instance-level function dispatch
    vki: ?vk_mod.InstanceWrapper = null,

    /// VK_EXT_debug_utils enabled for debugging
    debug_utils_support: bool = false,

    // Indices of physical devices to use
    device_indices: std.ArrayList(usize),

    // Whether each device supports VK_EXT_memory_budget
    device_supports_membudget: std.ArrayList(bool),

    /// Physical devices enumerated from the instance
    physical_devices: []vk.PhysicalDevice = &.{},
    /// Owned by this instance until deinit; indices refer to the visible device list.
    layer_rules: []profiles.LayerRule = &.{},

    /// Allocator for dynamic arrays
    allocator: std.mem.Allocator,

    pub fn init(allocator: std.mem.Allocator) VkInstance {
        return .{
            .device_indices = .empty,
            .device_supports_membudget = .empty,
            .physical_devices = &.{},
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *VkInstance) void {
        self.allocator.free(self.layer_rules);
        self.device_indices.deinit(self.allocator);
        self.device_supports_membudget.deinit(self.allocator);
        if (self.physical_devices.len > 0) {
            self.allocator.free(self.physical_devices);
        }
        // Note: Instance destruction should be done via Vulkan API
    }
};

/// Global Vulkan instance (singleton pattern matching vendor)
var vk_instance: ?VkInstance = null;
var vk_instance_initialized: bool = false;

pub const GGML_VK_MAX_DEVICES: usize = 16;

/// Error set for instance initialization
pub const InstanceError = error{
    VulkanLibraryNotFound,
    VulkanSymbolNotFound,
    InstanceCreationFailed,
    NoDevicesFound,
    DeviceEnumerationFailed,
    Vulkan12Required,
    OutOfMemory,
    Unknown,
};

/// Check if an extension is available in the list
fn hasExtension(extensions: []const vk.ExtensionProperties, name: []const u8) bool {
    for (extensions) |ext| {
        const ext_name = std.mem.sliceTo(&ext.extension_name, 0);
        if (std.mem.eql(u8, ext_name, name)) {
            return true;
        }
    }
    return false;
}

/// Check if debug markers are enabled via environment variable
fn debugMarkersEnabled() bool {
    return env.config().debug_markers;
}

/// Initializes the global Vulkan instance, enumerates physical devices, and selects GPUs.
pub fn instanceInit(allocator: std.mem.Allocator) InstanceError!void {
    if (vk_instance_initialized) {
        return;
    }

    // Initialize instance state
    vk_instance = VkInstance.init(allocator);
    errdefer instanceDeinit();
    var instance = &(vk_instance.?);

    // Load base Vulkan functions from system loader
    instance.vkb = vk_mod.loadBaseDispatch() catch |err| {
        std.log.err("Failed to load Vulkan base dispatch: {any}", .{err});
        return InstanceError.VulkanLibraryNotFound;
    };

    std.log.debug("Base dispatch loaded successfully", .{});
    const vkb = instance.vkb.?;

    // Check Vulkan API version - require 1.2+
    var api_version: u32 = 0;
    if (vkb.dispatch.vkEnumerateInstanceVersion) |enumerate_version| {
        const result = enumerate_version(&api_version);
        if (result != .success) {
            api_version = @bitCast(vk_mod.API_VERSION_1_0);
        }
    } else {
        api_version = @bitCast(vk_mod.API_VERSION_1_0);
    }

    const api_ver_12: u32 = @bitCast(vk_mod.API_VERSION_1_2);
    if (api_version < api_ver_12) {
        std.log.err("ggml_vulkan: Error: Vulkan 1.2 required (found {}.{})", .{
            (api_version >> 22) & 0x7F,
            (api_version >> 12) & 0x3FF,
        });
        return InstanceError.Vulkan12Required;
    }

    // Enumerate instance extensions to check what's available
    var extension_count: u32 = 0;
    _ = vkb.enumerateInstanceExtensionProperties(null, &extension_count, null) catch |err| {
        std.log.warn("ggml_vulkan: enumerateInstanceExtensionProperties(count) failed: {s}", .{@errorName(err)});
        extension_count = 0;
    };

    var extensions: []vk.ExtensionProperties = &.{};
    if (extension_count > 0) {
        extensions = allocator.alloc(vk.ExtensionProperties, extension_count) catch {
            return InstanceError.OutOfMemory;
        };

        _ = vkb.enumerateInstanceExtensionProperties(null, &extension_count, extensions.ptr) catch |err| {
            std.log.warn("ggml_vulkan: enumerateInstanceExtensionProperties(list) failed: {s}", .{@errorName(err)});
            allocator.free(extensions);
            extensions = &.{};
            extension_count = 0;
        };
    }
    // Defer the free AFTER the if block so extensions stays valid
    defer if (extension_count > 0) allocator.free(extensions);

    // Prepare extension list
    var enabled_extensions: [8][*:0]const u8 = undefined;
    var ext_count: usize = 0;
    var portability_enumeration_enabled: bool = false;

    // Check for debug utils extension (for debug markers)
    const debug_utils_available = hasExtension(extensions, "VK_EXT_debug_utils");
    const debug_markers_requested = debugMarkersEnabled();

    if (debug_utils_available and debug_markers_requested) {
        enabled_extensions[ext_count] = "VK_EXT_debug_utils";
        ext_count += 1;
        instance.debug_utils_support = true;
    }

    // On macOS/MoltenVK, enable portability enumeration
    if (@import("builtin").os.tag == .macos) {
        if (hasExtension(extensions, "VK_KHR_portability_enumeration")) {
            enabled_extensions[ext_count] = "VK_KHR_portability_enumeration";
            ext_count += 1;
            portability_enumeration_enabled = true;
        }
    }

    // Opt-in Khronos validation layer for diagnosing DeviceLost / OOB faults.
    const use_validation = env.config().validation;
    const validation_layers = [_][*:0]const u8{"VK_LAYER_KHRONOS_validation"};

    // Application info
    const app_info = vk.ApplicationInfo{
        .p_application_name = "ggml-vulkan",
        .application_version = 1,
        .p_engine_name = null,
        .engine_version = 0,
        .api_version = api_version,
    };

    // Create instance
    const instance_create_info = vk.InstanceCreateInfo{
        // On macOS/MoltenVK, when VK_KHR_portability_enumeration is enabled,
        // VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR must be set.
        .flags = if (portability_enumeration_enabled) .{ .enumerate_portability_khr = true } else .{},
        .p_application_info = &app_info,
        .enabled_layer_count = if (use_validation) 1 else 0,
        .pp_enabled_layer_names = if (use_validation) @ptrCast(&validation_layers) else null,
        .enabled_extension_count = @intCast(ext_count),
        .pp_enabled_extension_names = if (ext_count > 0) @ptrCast(&enabled_extensions) else null,
    };

    instance.instance = vkb.createInstance(&instance_create_info, null) catch |err| {
        std.log.err("Failed to create Vulkan instance: {}", .{err});
        return InstanceError.InstanceCreationFailed;
    };

    // Load instance-level functions
    instance.vki = vk_mod.loadInstanceDispatch(instance.instance, vkb);

    // Enumerate physical devices
    const vki = instance.vki.?;

    var device_count: u32 = 0;
    _ = vki.enumeratePhysicalDevices(instance.instance, &device_count, null) catch |err| {
        std.log.err("ggml_vulkan: enumeratePhysicalDevices(count) failed: {s}", .{@errorName(err)});
        return InstanceError.DeviceEnumerationFailed;
    };

    if (device_count == 0) {
        std.log.info("ggml_vulkan: No devices found.", .{});
        vk_instance_initialized = true;
        return;
    }

    instance.physical_devices = allocator.alloc(vk.PhysicalDevice, device_count) catch {
        return InstanceError.OutOfMemory;
    };

    _ = vki.enumeratePhysicalDevices(instance.instance, &device_count, instance.physical_devices.ptr) catch |err| {
        std.log.err("ggml_vulkan: enumeratePhysicalDevices(list) failed: {s}", .{@errorName(err)});
        return InstanceError.DeviceEnumerationFailed;
    };

    // Check for GGML_VK_VISIBLE_DEVICES environment variable
    if (env.config().visible_devices) |value| {
        try parseVisibleDevicesEnv(allocator, value, device_count, &instance.device_indices, true);
    } else {
        // Default: select all non-CPU devices.
        //
        // Note: we intentionally avoid filtering only on discrete/integrated here.
        // On some hybrid/iGPU+dGPU setups and/or binding mismatches, relying on a
        // narrow PhysicalDeviceType match can hide valid devices.
        //
        for (instance.physical_devices, 0..) |phys_device, i| {
            const props = vki.getPhysicalDeviceProperties(phys_device);

            if (props.device_type != .cpu) {
                // Note: Full implementation would check ggml_vk_device_is_supported()
                // which validates extension support, queue families, and memory heaps.
                // For now, assume all discrete/integrated GPUs are supported.
                instance.device_indices.append(allocator, i) catch {
                    return InstanceError.OutOfMemory;
                };
            }
        }

        // Fallback: if no GPUs found, use first non-CPU device
        if (instance.device_indices.items.len == 0) {
            for (instance.physical_devices, 0..) |phys_device, i| {
                const props = vki.getPhysicalDeviceProperties(phys_device);
                if (props.device_type != .cpu) {
                    instance.device_indices.append(allocator, i) catch {
                        return InstanceError.OutOfMemory;
                    };
                    break;
                }
            }
        }

        if (instance.device_indices.items.len == 0) {
            std.log.info("ggml_vulkan: No suitable devices found.", .{});
            vk_instance_initialized = true;
            return;
        }
    }

    std.log.debug("ggml_vulkan: Found {} Vulkan devices:", .{instance.device_indices.items.len});

    // Check memory budget extension support for each device
    for (instance.device_indices.items, 0..) |dev_idx, visible_idx| {
        const phys_device = instance.physical_devices[dev_idx];

        // Enumerate device extensions
        var dev_ext_count: u32 = 0;
        _ = vki.enumerateDeviceExtensionProperties(phys_device, null, &dev_ext_count, null) catch |err| {
            std.log.warn("ggml_vulkan: device {} enumerateDeviceExtensionProperties(count) failed: {s}", .{ dev_idx, @errorName(err) });
            instance.device_supports_membudget.append(allocator, false) catch |append_err| {
                std.log.debug("ggml_vulkan: device {} device_supports_membudget.append failed: {s}", .{ dev_idx, @errorName(append_err) });
            };
            continue;
        };

        var membudget_supported = false;
        if (dev_ext_count > 0) {
            const dev_extensions = allocator.alloc(vk.ExtensionProperties, dev_ext_count) catch |err| {
                std.log.warn("ggml_vulkan: device {} extension list alloc failed: {s}", .{ dev_idx, @errorName(err) });
                instance.device_supports_membudget.append(allocator, false) catch |append_err| {
                    std.log.debug("ggml_vulkan: device {} device_supports_membudget.append failed: {s}", .{ dev_idx, @errorName(append_err) });
                };
                continue;
            };
            defer allocator.free(dev_extensions);

            if (vki.enumerateDeviceExtensionProperties(phys_device, null, &dev_ext_count, dev_extensions.ptr)) |_| {
                membudget_supported = hasExtension(dev_extensions, "VK_EXT_memory_budget");
            } else |err| {
                std.log.warn("ggml_vulkan: device {} enumerateDeviceExtensionProperties(list) failed: {s}", .{ dev_idx, @errorName(err) });
            }
        }

        instance.device_supports_membudget.append(allocator, membudget_supported) catch |err| {
            std.log.debug("ggml_vulkan: device {} device_supports_membudget.append failed: {s}", .{ dev_idx, @errorName(err) });
        };

        // Print device info
        const props = vki.getPhysicalDeviceProperties(phys_device);
        const name = std.mem.sliceTo(&props.device_name, 0);
        std.log.info("ggml_vulkan: Device {}: {s} (type: {s}, physical: {})", .{ visible_idx, name, @tagName(props.device_type), dev_idx });
    }

    if (env.config().split_layers) |spec| {
        const n = instance.device_indices.items.len;
        const identities = allocator.alloc(profiles.DeviceIdentity, n) catch return error.OutOfMemory;
        defer allocator.free(identities);
        for (instance.device_indices.items, 0..) |physical, i| {
            const props = vki.getPhysicalDeviceProperties(instance.physical_devices[physical]);
            const form: profiles.DeviceForm = if (props.device_type == .integrated_gpu) .igpu else .dgpu;
            identities[i] = profiles.DeviceIdentity.fromIds(
                i,
                props.vendor_id,
                props.device_id,
                @fromBackingInt(@intCast(0)),
                form,
                false,
                0,
                0,
            );
        }
        instance.layer_rules = profiles.parseLayers(allocator, spec, identities) catch |err| blk: {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            std.log.warn("GGML_VK_SPLIT_LAYERS ignored: {s} ({s})", .{ spec, @errorName(err) });
            break :blk &.{};
        };
    }
    vk_instance_initialized = true;
}

pub fn manualLayerDevice(layer: u32) ?usize {
    const inst = getInstance() orelse return null;
    return profiles.deviceForLayer(inst.layer_rules, layer);
}

fn parseVisibleDevicesEnv(
    allocator: std.mem.Allocator,
    visible_devices_value: []const u8,
    device_count: u32,
    out_indices: *std.ArrayList(usize),
    comptime log_invalid_indices: bool,
) InstanceError!void {
    // Parse comma-separated device indices.
    // Note: the order provided here is preserved and becomes the backend's
    // device ordering (i.e. it acts as a priority list).
    var it = std.mem.splitScalar(u8, visible_devices_value, ',');
    while (it.next()) |part| {
        const trimmed = std.mem.trim(u8, part, " \t\n\r");
        if (trimmed.len == 0) continue;

        const idx = std.fmt.parseInt(usize, trimmed, 10) catch |err| {
            if (log_invalid_indices) {
                std.log.warn("ggml_vulkan: Skipping invalid token '{s}' in GGML_VK_VISIBLE_DEVICES: {s}", .{ trimmed, @errorName(err) });
            }
            continue;
        };
        if (idx >= device_count) {
            if (log_invalid_indices) {
                std.log.err("ggml_vulkan: Invalid device index {} in GGML_VK_VISIBLE_DEVICES.", .{idx});
            }
            return InstanceError.Unknown;
        }
        out_indices.append(allocator, idx) catch {
            return InstanceError.OutOfMemory;
        };
    }
}

/// Get the global Vulkan instance
pub fn getInstance() ?*VkInstance {
    return if (vk_instance) |*inst| inst else null;
}

/// Check if the instance is initialized
pub fn isInitialized() bool {
    return vk_instance_initialized;
}

/// Get the number of available devices
pub fn getDeviceCount() usize {
    if (vk_instance) |inst| {
        return inst.device_indices.items.len;
    }
    return 0;
}

/// Get the physical device at the given index
pub fn getPhysicalDevice(idx: usize) ?vk.PhysicalDevice {
    if (vk_instance) |inst| {
        if (idx >= inst.device_indices.items.len) return null;
        const phys_idx = inst.device_indices.items[idx];
        if (phys_idx >= inst.physical_devices.len) return null;
        return inst.physical_devices[phys_idx];
    }
    return null;
}

/// Deinitialize the Vulkan instance
pub fn instanceDeinit() void {
    if (vk_instance) |*inst| {
        // Global transfer caches retain VkDevice pointers/handles during teardown,
        // so release them before device_mod.deinitAllDevices invalidates device state.
        const buffer = @import("../memory/buffer.zig");
        const write_cache_safe = buffer.deinitGlobalPipelinedWriteCache();
        const copy_cache_safe = buffer.deinitGlobalPipelinedCopyCache();
        const transfer_cache_safe = buffer.deinitGlobalSyncTransferCache();
        if (!write_cache_safe or !copy_cache_safe or !transfer_cache_safe) {
            std.log.err("vk shutdown: retaining Vulkan instance because transfer resources could not be safely drained", .{});
            return;
        }
        buffer.deinitGlobalSyncStagingCache();

        device_mod.deinitAllDevices(inst.allocator);
        vendored_shaders.deinitGlobalVendoredShaders();

        if (inst.vki) |vki| {
            if (inst.instance != .null_handle) {
                vki.destroyInstance(inst.instance, null);
            }
        }
        inst.deinit();
        vk_instance = null;
    }
    vk_instance_initialized = false;
}

test "VkInstance init/deinit" {
    const allocator = std.testing.allocator;
    var inst = VkInstance.init(allocator);
    defer inst.deinit();

    try std.testing.expect(inst.device_indices.items.len == 0);
    try std.testing.expect(inst.instance == .null_handle);
}

test "GGML_VK_VISIBLE_DEVICES parsing preserves order" {
    const allocator = std.testing.allocator;

    var indices: std.ArrayList(usize) = .empty;
    defer indices.deinit(allocator);

    try parseVisibleDevicesEnv(allocator, " 2, 0,\t1 ", 8, &indices, false);
    try std.testing.expectEqualSlices(usize, &.{ 2, 0, 1 }, indices.items);
}

test "GGML_VK_VISIBLE_DEVICES parsing skips invalid tokens" {
    const allocator = std.testing.allocator;

    var indices: std.ArrayList(usize) = .empty;
    defer indices.deinit(allocator);

    try parseVisibleDevicesEnv(allocator, "abc, 1, -1, 3", 8, &indices, false);
    try std.testing.expectEqualSlices(usize, &.{ 1, 3 }, indices.items);
}

test "GGML_VK_VISIBLE_DEVICES parsing rejects out-of-range index" {
    const allocator = std.testing.allocator;

    var indices: std.ArrayList(usize) = .empty;
    defer indices.deinit(allocator);

    try std.testing.expectError(InstanceError.Unknown, parseVisibleDevicesEnv(allocator, "2", 2, &indices, false));
}
