// Refactor: Now uses vk.zig types instead of ?*anyopaque
// Diff: cmd_buffer_idx changed from C++ uint32_t to Zig u32 (matching ABI)

const std = @import("std");
const vk_mod = @import("../core/vk.zig");
const vk = vk_mod.vk;

// Vulkan queue operations require external host synchronization. The vendor
// backend protects submissions with a process-wide queue mutex; share one lock
// across all queues and users of this Zig port for the same guarantee.
var queue_api_mutex: std.Io.Mutex = .init;

pub fn submitSerializedWithMutex(
    mutex: *std.Io.Mutex,
    vkd: vk.DeviceWrapper,
    queue: vk.Queue,
    submits: ?[]const vk.SubmitInfo,
    fence: vk.Fence,
) !void {
    std.Io.Threaded.mutexLockUncancelable(mutex);
    defer std.Io.Threaded.mutexUnlock(mutex);
    try vkd.queueSubmit(queue, submits, fence);
}

pub fn waitIdleSerializedWithMutex(mutex: *std.Io.Mutex, vkd: vk.DeviceWrapper, queue: vk.Queue) !void {
    std.Io.Threaded.mutexLockUncancelable(mutex);
    defer std.Io.Threaded.mutexUnlock(mutex);
    try vkd.queueWaitIdle(queue);
}

pub fn deviceWaitIdleSerializedWithMutex(mutex: *std.Io.Mutex, vkd: vk.DeviceWrapper, device: vk.Device) !void {
    std.Io.Threaded.mutexLockUncancelable(mutex);
    defer std.Io.Threaded.mutexUnlock(mutex);
    try vkd.deviceWaitIdle(device);
}

pub fn submitSerialized(
    vkd: vk.DeviceWrapper,
    queue: vk.Queue,
    submits: ?[]const vk.SubmitInfo,
    fence: vk.Fence,
) !void {
    try submitSerializedWithMutex(&queue_api_mutex, vkd, queue, submits, fence);
}

pub fn waitIdleSerialized(vkd: vk.DeviceWrapper, queue: vk.Queue) !void {
    try waitIdleSerializedWithMutex(&queue_api_mutex, vkd, queue);
}

pub fn deviceWaitIdleSerialized(vkd: vk.DeviceWrapper, device: vk.Device) !void {
    try deviceWaitIdleSerializedWithMutex(&queue_api_mutex, vkd, device);
}

pub const VkCommandPool = struct {
    pool_handle: ?vk.CommandPool = null, // vk::CommandPool (nullable)
    cmd_buffer_idx: u32 = 0, // uint32_t in C++
    cmd_buffers: std.ArrayList(vk.CommandBuffer) = std.ArrayList(vk.CommandBuffer).empty, // std::vector<vk::CommandBuffer>
    queue_ptr: ?*VkQueue = null, // vk_queue *q in C++
    allocator: ?std.mem.Allocator = null, // For cmd_buffers allocation
    initialized: bool = false,

    pub fn init(self: *VkCommandPool, alloc: std.mem.Allocator) void {
        self.pool_handle = null;
        self.cmd_buffer_idx = 0;
        self.cmd_buffers = std.ArrayList(vk.CommandBuffer).empty;
        self.allocator = alloc;
        self.initialized = true;
    }

    pub fn deinit(self: *VkCommandPool) void {
        if (self.initialized) {
            if (self.allocator) |alloc| {
                self.cmd_buffers.deinit(alloc);
                self.cmd_buffers = std.ArrayList(vk.CommandBuffer).empty;
            }
            self.initialized = false;
        }
    }
};

pub fn init_command_pool(pool: *VkCommandPool, queue: *VkQueue, alloc: std.mem.Allocator) void {
    pool.pool_handle = null;
    pool.cmd_buffer_idx = 0;
    pool.cmd_buffers = std.ArrayList(vk.CommandBuffer).empty;
    pool.queue_ptr = queue;
    pool.allocator = alloc;
    pool.initialized = true;
}

pub fn destroy_command_pool(pool: *VkCommandPool) void {
    if (pool.initialized) {
        if (pool.allocator) |alloc| {
            pool.cmd_buffers.deinit(alloc);
            pool.cmd_buffers = std.ArrayList(vk.CommandBuffer).empty;
        }
        pool.initialized = false;
    }
    pool.pool_handle = null;
    pool.cmd_buffer_idx = 0;
    pool.queue_ptr = null;
}

pub const VkPipelineStageFlags = u32;

pub const StageFlags = struct {
    pub const ComputeShader: VkPipelineStageFlags = 0x00000020; // VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    pub const Transfer: VkPipelineStageFlags = 0x00001000; // VK_PIPELINE_STAGE_TRANSFER_BIT
    pub const ComputeAndTransfer: VkPipelineStageFlags = ComputeShader | Transfer;
};

// Refactor: Now uses vk.Queue from vk.zig instead of ?*anyopaque
// Diff: queue_family_index changed from C++ uint32_t to Zig u32 (matching ABI)
pub const VkQueue = struct {
    queue_family_index: u32 = 0, // uint32_t in C++
    queue: vk.Queue = .null_handle, // vk::Queue
    cmd_pool: VkCommandPool = .{},
    stage_flags: VkPipelineStageFlags = 0,
    transfer_only: bool = false,
};

pub fn init_queue(queue: *VkQueue, family_index: u32, stage_flags: VkPipelineStageFlags, transfer_only: bool) void {
    queue.queue_family_index = family_index;
    queue.queue = .null_handle;
    queue.stage_flags = stage_flags;
    queue.transfer_only = transfer_only;
    queue.cmd_pool = .{
        .pool_handle = .null_handle,
        .cmd_buffer_idx = 0,
        .cmd_buffers = std.ArrayList(vk.CommandBuffer).empty,
        .queue_ptr = queue,
        .allocator = null,
        .initialized = false,
    };
}

pub fn create(queue: *VkQueue, family_index: u32, stage_flags: VkPipelineStageFlags, transfer_only: bool, handle: vk.Queue) void {
    init_queue(queue, family_index, stage_flags, transfer_only);
    queue.queue = handle;
}

pub fn set_handle(queue: *VkQueue, handle: vk.Queue) void {
    queue.queue = handle;
}

// "copy everything except the cmd_pool"
pub fn copy_from(dest: *VkQueue, src: *const VkQueue) void {
    dest.queue_family_index = src.queue_family_index;
    dest.queue = src.queue;
    dest.stage_flags = src.stage_flags;
    dest.transfer_only = src.transfer_only;
    // Note: cmd_pool is NOT copied (matches C++ copyFrom behavior)
}

pub const CleanupFrequency = 10;

pub fn cleanup_command_pool(pool: *VkCommandPool) void {
    pool.cmd_buffer_idx = 0;
}

pub fn maybe_cleanup_command_pool(pool: *VkCommandPool) void {
    if (pool.cmd_buffer_idx >= CleanupFrequency) {
        cleanup_command_pool(pool);
    }
}

// Finds the best queue family index matching requirements and avoiding undesired flags.
// Search strategy:
//   1. Try families with required flags, avoiding undesired ones, not compute_index
//   2. Fall back to required flags only, not compute_index
//   3. Fall back to required flags anywhere (may reuse compute queue)
//   4. Last resort: any family with required flags, ignoring min queue count
//   5. If still not found and compute_index valid, return compute_index (fallback to compute queue)
// Refactor: C++ aborts on failure, Zig returns error union. Uses vk.QueueFlags instead of custom flags.

pub const QueueFamilyError = error{
    NoSuitableQueueFamily,
};

/// Find queue family matching requirements.
/// Uses vk.QueueFamilyProperties from vulkan-zig.
pub fn find_queue_family_index(
    queue_family_props: []const vk.QueueFamilyProperties,
    required: vk.QueueFlags,
    avoid: vk.QueueFlags,
    compute_index: i32,
    min_num_queues: u32,
) QueueFamilyError!u32 {
    // Helper to check if flags contain required bits
    const hasRequired = struct {
        fn check(flags: vk.QueueFlags, req: vk.QueueFlags) bool {
            return flags.contains(req);
        }
    }.check;

    // Helper to check if flags intersect with avoid bits
    const intersectsAvoid = struct {
        fn check(flags: vk.QueueFlags, av: vk.QueueFlags) bool {
            return flags.intersect(av).toInt() != 0;
        }
    }.check;

    // Try with avoid preferences first
    for (queue_family_props, 0..) |props, i| {
        if (props.queue_count >= min_num_queues and
            (compute_index < 0 or i != @as(usize, @intCast(compute_index))) and
            hasRequired(props.queue_flags, required) and
            !intersectsAvoid(props.queue_flags, avoid))
        {
            return @as(u32, @intCast(i));
        }
    }

    // Fall back to only required
    for (queue_family_props, 0..) |props, i| {
        if (props.queue_count >= min_num_queues and
            (compute_index < 0 or i != @as(usize, @intCast(compute_index))) and
            hasRequired(props.queue_flags, required))
        {
            return @as(u32, @intCast(i));
        }
    }

    // Fall back to reusing compute queue
    for (queue_family_props, 0..) |props, i| {
        if (props.queue_count >= min_num_queues and
            hasRequired(props.queue_flags, required))
        {
            return @as(u32, @intCast(i));
        }
    }

    // Fall back to ignoring min_num_queues
    for (queue_family_props, 0..) |props, i| {
        if (hasRequired(props.queue_flags, required)) {
            return @as(u32, @intCast(i));
        }
    }

    // All commands that are allowed on a queue that supports transfer operations are also allowed
    // on a queue that supports either graphics or compute operations.
    // Thus, if the capabilities of a queue family include VK_QUEUE_GRAPHICS_BIT or VK_QUEUE_COMPUTE_BIT,
    // then reporting the VK_QUEUE_TRANSFER_BIT capability separately for that queue family is optional.
    if (compute_index >= 0) {
        return @as(u32, @intCast(compute_index));
    }

    // No suitable queue family found - C++ aborts, Zig returns error
    return QueueFamilyError.NoSuitableQueueFamily;
}

fn makeQueueFamilyProps(flags: vk.QueueFlags, count: u32) vk.QueueFamilyProperties {
    var props = std.mem.zeroes(vk.QueueFamilyProperties);
    props.queue_flags = flags;
    props.queue_count = count;
    return props;
}

test "queue: init create copy and cleanup preserve expected state" {
    var queue = VkQueue{};
    init_queue(&queue, 3, StageFlags.ComputeAndTransfer, true);

    try std.testing.expectEqual(@as(u32, 3), queue.queue_family_index);
    try std.testing.expectEqual(StageFlags.ComputeAndTransfer, queue.stage_flags);
    try std.testing.expect(queue.transfer_only);
    try std.testing.expect(!queue.cmd_pool.initialized);
    try std.testing.expect(queue.cmd_pool.queue_ptr == &queue);

    init_command_pool(&queue.cmd_pool, &queue, std.testing.allocator);
    try std.testing.expect(queue.cmd_pool.initialized);
    try std.testing.expect(queue.cmd_pool.allocator != null);

    const fake_handle: vk.Queue = @fromBackingInt(@intCast(1));
    create(&queue, 5, StageFlags.Transfer, false, fake_handle);
    try std.testing.expectEqual(@as(u32, 5), queue.queue_family_index);
    try std.testing.expectEqual(StageFlags.Transfer, queue.stage_flags);
    try std.testing.expect(!queue.transfer_only);
    try std.testing.expectEqual(fake_handle, queue.queue);

    var copied = VkQueue{};
    init_queue(&copied, 9, StageFlags.ComputeShader, true);
    copied.cmd_pool.cmd_buffer_idx = 7;
    queue.cmd_pool.cmd_buffer_idx = 2;
    copy_from(&copied, &queue);
    try std.testing.expectEqual(@as(u32, 5), copied.queue_family_index);
    try std.testing.expectEqual(StageFlags.Transfer, copied.stage_flags);
    try std.testing.expect(!copied.transfer_only);
    try std.testing.expectEqual(fake_handle, copied.queue);
    try std.testing.expectEqual(@as(u32, 7), copied.cmd_pool.cmd_buffer_idx);

    set_handle(&copied, @fromBackingInt(@intCast(2)));
    try std.testing.expectEqual(@as(vk.Queue, @fromBackingInt(@intCast(2))), copied.queue);

    queue.cmd_pool.cmd_buffer_idx = CleanupFrequency;
    maybe_cleanup_command_pool(&queue.cmd_pool);
    try std.testing.expectEqual(@as(u32, 0), queue.cmd_pool.cmd_buffer_idx);

    copied.cmd_pool.cmd_buffer_idx = CleanupFrequency - 1;
    maybe_cleanup_command_pool(&copied.cmd_pool);
    try std.testing.expectEqual(@as(u32, CleanupFrequency - 1), copied.cmd_pool.cmd_buffer_idx);

    destroy_command_pool(&copied.cmd_pool);
    try std.testing.expect(!copied.cmd_pool.initialized);
    try std.testing.expectEqual(@as(u32, 0), copied.cmd_pool.cmd_buffer_idx);
    try std.testing.expect(copied.cmd_pool.pool_handle == null);
    try std.testing.expect(copied.cmd_pool.queue_ptr == null);
}

test "queue: find_queue_family_index prefers avoid-free non-compute queues" {
    const families = [_]vk.QueueFamilyProperties{
        makeQueueFamilyProps(.{ .compute = true, .graphics = true }, 1),
        makeQueueFamilyProps(.{ .compute = true }, 1),
    };

    const idx = try find_queue_family_index(&families, .{ .compute = true }, .{ .graphics = true }, 0, 1);
    try std.testing.expectEqual(@as(u32, 1), idx);
}

test "queue: find_queue_family_index falls back to compute queue or errors" {
    const no_transfer_families = [_]vk.QueueFamilyProperties{
        makeQueueFamilyProps(.{ .compute = true, .graphics = true }, 1),
        makeQueueFamilyProps(.{ .graphics = true }, 1),
    };

    const fallback_idx = try find_queue_family_index(&no_transfer_families, .{ .transfer = true }, .{ .graphics = true }, 0, 1);
    try std.testing.expectEqual(@as(u32, 0), fallback_idx);

    const bad_families = [_]vk.QueueFamilyProperties{
        makeQueueFamilyProps(.{ .graphics = true }, 1),
    };

    try std.testing.expectError(QueueFamilyError.NoSuitableQueueFamily, find_queue_family_index(&bad_families, .{ .compute = true }, .{}, -1, 1));
}
