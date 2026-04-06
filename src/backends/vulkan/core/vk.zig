// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp
// Re-exports vulkan-zig bindings for use in the Vulkan backend.
//
// vulkan-zig provides:
// - Runtime function pointer loading (no static linking to libvulkan)
// - Idiomatic Zig API with error unions and proper types
// - Dispatch tables: BaseWrapper, InstanceWrapper, DeviceWrapper
// - Type-safe handles and packed bitflags
//
// Usage:
//   const vk_mod = @import("vk.zig");
//   const vk = vk_mod.vk;  // Access all vulkan-zig types via vk.*

const std = @import("std");

// Import vulkan-zig module through ggml's re-export
// The vulkan module is injected by build.zig into ggml, then re-exported as vulkan_bindings
const ggml = @import("../../../ggml.zig");

/// The vulkan-zig bindings namespace. Access all Vulkan types via vk.*
/// Examples: vk.Instance, vk.Device, vk.Buffer, vk.CommandBuffer, etc.
pub const vk = ggml.vulkan_bindings;

// =============================================================================
// Dispatch Wrappers - load function pointers at runtime
// =============================================================================

pub const BaseWrapper = vk.BaseWrapper;
pub const InstanceWrapper = vk.InstanceWrapper;
pub const DeviceWrapper = vk.DeviceWrapper;

// =============================================================================
// Loader Functions
// =============================================================================

// Keep the Vulkan library handle and function pointer alive for the lifetime of the program
var vk_lib_handle: ?*anyopaque = null;
var vkGetInstanceProcAddr_func: ?*const fn (vk.Instance, [*:0]const u8) callconv(.c) vk.PfnVoidFunction = null;

// Forward declaration matching GLFW's glfwGetInstanceProcAddress signature
// pub extern fn glfwGetInstanceProcAddress(instance: vk.Instance, procname: [*:0]const u8) vk.PfnVoidFunction;
fn vkGetInstanceProcAddrWrapper(instance: vk.Instance, procname: [*:0]const u8) vk.PfnVoidFunction {
    // Use the cached function pointer
    if (vkGetInstanceProcAddr_func) |func| {
        return func(instance, procname);
    }
    return null;
}

/// Load the base Vulkan functions from the system loader.
/// This is the first step - load vkGetInstanceProcAddr from libvulkan.
///
/// Note: We use std.c.dlopen/dlsym because std.DynLib.lookup() has issues
/// with function pointer type conversion that cause segfaults when calling
/// the looked-up function, even in Zig 0.16-dev. The C functions work reliably.
pub fn loadBaseDispatch() !BaseWrapper {
    // Use std.c.dlopen for reliable function pointer loading
    if (vk_lib_handle == null) {
        vk_lib_handle = std.c.dlopen("libvulkan.so.1", .{ .NOW = true });
        if (vk_lib_handle == null) {
            const err = std.c.dlerror();
            if (err) |e| {
                std.log.err("Failed to load libvulkan.so.1: {s}", .{e});
            }
            return error.VulkanLibraryNotFound;
        }
    }

    // Use std.c.dlsym
    if (vkGetInstanceProcAddr_func == null) {
        const symbol = std.c.dlsym(vk_lib_handle, "vkGetInstanceProcAddr");
        if (symbol == null) {
            const err = std.c.dlerror();
            if (err) |e| {
                std.log.err("Failed to find vkGetInstanceProcAddr: {s}", .{e});
            }
            return error.VulkanSymbolNotFound;
        }

        // Cast to our function pointer type
        vkGetInstanceProcAddr_func = @ptrCast(@alignCast(symbol));
    }

    // Pass the wrapper function to BaseWrapper.load()
    return BaseWrapper.load(vkGetInstanceProcAddrWrapper);
}

/// Load instance-level functions after creating a VkInstance
pub fn loadInstanceDispatch(instance: vk.Instance, vkb: BaseWrapper) InstanceWrapper {
    return InstanceWrapper.load(instance, vkb.dispatch.vkGetInstanceProcAddr.?);
}

/// Load device-level functions after creating a VkDevice
pub fn loadDeviceDispatch(device: vk.Device, vki: InstanceWrapper) DeviceWrapper {
    return DeviceWrapper.load(device, vki.dispatch.vkGetDeviceProcAddr.?);
}

// =============================================================================
// Error Handling
// =============================================================================

/// Error set for Vulkan operations
pub const VulkanError = error{
    VulkanLibraryNotFound,
    VulkanSymbolNotFound,
    OutOfHostMemory,
    OutOfDeviceMemory,
    InitializationFailed,
    DeviceLost,
    MemoryMapFailed,
    LayerNotPresent,
    ExtensionNotPresent,
    FeatureNotPresent,
    IncompatibleDriver,
    TooManyObjects,
    FormatNotSupported,
    FragmentedPool,
    Unknown,
};

/// Convert a Vulkan result to a Zig error
pub fn checkResult(result: vk.Result) VulkanError!void {
    return switch (result) {
        .success => {},
        .error_out_of_host_memory => error.OutOfHostMemory,
        .error_out_of_device_memory => error.OutOfDeviceMemory,
        .error_initialization_failed => error.InitializationFailed,
        .error_device_lost => error.DeviceLost,
        .error_memory_map_failed => error.MemoryMapFailed,
        .error_layer_not_present => error.LayerNotPresent,
        .error_extension_not_present => error.ExtensionNotPresent,
        .error_feature_not_present => error.FeatureNotPresent,
        .error_incompatible_driver => error.IncompatibleDriver,
        .error_too_many_objects => error.TooManyObjects,
        .error_format_not_supported => error.FormatNotSupported,
        .error_fragmented_pool => error.FragmentedPool,
        else => error.Unknown,
    };
}

// =============================================================================
// Constants
// =============================================================================

// Version helpers (vulkan-zig provides these)
pub const API_VERSION_1_0 = vk.API_VERSION_1_0;
pub const API_VERSION_1_1 = vk.API_VERSION_1_1;
pub const API_VERSION_1_2 = vk.API_VERSION_1_2;
pub const API_VERSION_1_3 = vk.API_VERSION_1_3;

pub const makeApiVersion = vk.makeApiVersion;

// Whole size constant for buffer operations
pub const WHOLE_SIZE = vk.WHOLE_SIZE;
