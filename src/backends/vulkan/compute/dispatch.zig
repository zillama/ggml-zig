// Dispatch & Command Recording Module
//
// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp
//
// This module provides command buffer management, pipeline dispatching,
// and GPU work submission functionality for Vulkan compute operations.

const std = @import("std");
const descriptor = @import("../pipeline/descriptor.zig");
const push_constants = @import("../pipeline/push_constants.zig");
const buffer = @import("../memory/buffer.zig");
const pipeline = @import("../pipeline/pipeline.zig");
const context = @import("../core/context.zig");
const utils = @import("../utils.zig");
const vk_mod = @import("../core/vk.zig");
const vk = vk_mod.vk;

// ============================================================================
// Vulkan Handle Types (FFI placeholders)
// ============================================================================

/// Vulkan command buffer handle
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `vk::CommandBuffer`
pub const VkCommandBuffer = *opaque {};

/// Vulkan command pool handle
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `vk::CommandPool`
pub const VkCommandPoolHandle = *opaque {};

/// Vulkan fence handle
pub const VkFence = ?*opaque {};

/// Vulkan device handle
pub const VkDeviceHandle = *opaque {};

/// Vulkan queue handle
pub const VkQueueHandle = *opaque {};

/// Descriptor set handle (placeholder)
pub const DescriptorSetHandle = *opaque {};

// ============================================================================
// Command Pool Types
// ============================================================================

/// Command buffer level enum (Primary or Secondary)
/// Ported from Vulkan spec: `VkCommandBufferLevel`
pub const CommandBufferLevel = vk.CommandBufferLevel;

/// Command pool create flags - using vulkan-zig
pub const CommandPoolCreateFlags = vk.CommandPoolCreateFlags;

/// Command buffer usage flags - using vulkan-zig
pub const CommandBufferUsageFlags = vk.CommandBufferUsageFlags;

/// Command pool structure that manages command buffer allocation
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `struct vk_command_pool` (lines 184-195)
///
/// Refactor: Zig version uses ArrayList and tracks queue reference by index
/// Reason: Avoids C++ pointer patterns, uses Zig allocator idioms
pub const VkCommandPool = struct {
    /// Vulkan command pool handle (null when not initialized)
    pool: ?VkCommandPoolHandle = null,

    /// Current index into command buffer array for reuse
    cmd_buffer_idx: u32 = 0,

    /// Pre-allocated command buffers for reuse
    cmd_buffers: std.ArrayList(VkCommandBuffer),

    /// Allocator for command buffer list
    allocator: std.mem.Allocator,

    /// Associated queue family index
    queue_family_index: u32 = 0,

    /// Whether this pool is initialized
    initialized: bool = false,

    /// Initialize a new command pool (without Vulkan calls - FFI placeholder)
    pub fn init(allocator: std.mem.Allocator, queue_family_index: u32) VkCommandPool {
        return VkCommandPool{
            .pool = null,
            .cmd_buffer_idx = 0,
            .cmd_buffers = .empty,
            .allocator = allocator,
            .queue_family_index = queue_family_index,
            .initialized = false,
        };
    }

    /// Deinitialize and free resources
    pub fn deinit(self: *VkCommandPool, allocator: std.mem.Allocator) void {
        _ = allocator;
        self.cmd_buffers.deinit(self.allocator);
        self.pool = null;
        self.initialized = false;
        self.cmd_buffer_idx = 0;
    }

    /// Reset command pool for reuse
    /// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `ggml_vk_command_pool_cleanup` (line 2283)
    pub fn reset(self: *VkCommandPool) void {
        // In real implementation: device.resetCommandPool(pool)
        self.cmd_buffer_idx = 0;
    }

    /// Get or allocate a command buffer
    /// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `ggml_vk_create_cmd_buffer` (lines 2079-2097)
    ///
    /// Refactor: Returns optional instead of using GGML_ASSERT
    pub fn getCommandBuffer(self: *VkCommandPool) ?VkCommandBuffer {
        if (self.cmd_buffer_idx < self.cmd_buffers.items.len) {
            // Reuse existing command buffer
            const buf = self.cmd_buffers.items[self.cmd_buffer_idx];
            self.cmd_buffer_idx += 1;
            return buf;
        }
        // Would need to allocate new buffer via Vulkan FFI
        // In real implementation: device.allocateCommandBuffers(...)
        return null;
    }

    /// Add a new command buffer to the pool (for initialization)
    pub fn addCommandBuffer(self: *VkCommandPool, allocator: std.mem.Allocator, cmd_buffer: VkCommandBuffer) !void {
        _ = allocator;
        try self.cmd_buffers.append(self.allocator, cmd_buffer);
    }

    /// Get number of allocated command buffers
    pub fn bufferCount(self: *const VkCommandPool) usize {
        return self.cmd_buffers.items.len;
    }

    /// Get number of used command buffers
    pub fn usedCount(self: *const VkCommandPool) u32 {
        return self.cmd_buffer_idx;
    }
};

// ============================================================================
// Submission Types
// ============================================================================

/// Semaphore with timeline value
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `struct vk_semaphore` (lines 852-855)
pub const VkSemaphore = context.VkSemaphore;

/// Submission structure containing command buffer and synchronization
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `struct vk_submission` (lines 856-860)
///
/// Refactor: Uses Zig slices instead of std::vector
pub const VkSubmission = struct {
    /// Command buffer to submit
    command_buffer: ?VkCommandBuffer = null,

    /// Semaphores to wait on before execution
    wait_semaphores: []VkSemaphore = &.{},

    /// Semaphores to signal after execution
    signal_semaphores: []VkSemaphore = &.{},

    /// Whether the command buffer has been ended
    ended: bool = false,

    /// Create an empty submission
    pub fn init() VkSubmission {
        return VkSubmission{};
    }

    /// Set wait semaphores
    pub fn setWaitSemaphores(self: *VkSubmission, semaphores: []VkSemaphore) void {
        self.wait_semaphores = semaphores;
    }

    /// Set signal semaphores
    pub fn setSignalSemaphores(self: *VkSubmission, semaphores: []VkSemaphore) void {
        self.signal_semaphores = semaphores;
    }

    /// End the command buffer recording
    /// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `ggml_vk_end_submission` (lines 5870-5875)
    pub fn end(self: *VkSubmission) void {
        // In real implementation: command_buffer.end()
        self.ended = true;
    }

    /// Check if submission is ready to submit
    pub fn isReady(self: *const VkSubmission) bool {
        return self.command_buffer != null and self.ended;
    }
};

/// A sequence of submissions (typically for a single context)
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `typedef std::vector<vk_submission> vk_sequence` (line 862)
pub const VkSequence = std.ArrayList(VkSubmission);

// ============================================================================
// Dispatch Types
// ============================================================================

/// Workgroup dimensions for compute dispatch
pub const WorkgroupDimensions = struct {
    x: u32 = 1,
    y: u32 = 1,
    z: u32 = 1,

    /// Create from array
    pub fn fromArray(arr: [3]u32) WorkgroupDimensions {
        return WorkgroupDimensions{
            .x = arr[0],
            .y = arr[1],
            .z = arr[2],
        };
    }

    /// Convert to array
    pub fn toArray(self: WorkgroupDimensions) [3]u32 {
        return .{ self.x, self.y, self.z };
    }
};

/// Compute dispatch parameters
/// Encapsulates all data needed to dispatch a compute pipeline
pub const DispatchParams = struct {
    /// Element counts (will be divided by workgroup denominators)
    elements: [3]u32 = .{ 1, 1, 1 },

    /// Workgroup denominators from pipeline
    wg_denoms: [3]u32 = .{ 1, 1, 1 },

    /// Calculate actual workgroup counts
    pub fn workgroupCounts(self: *const DispatchParams) WorkgroupDimensions {
        return WorkgroupDimensions{
            .x = utils.ceilDiv(u32, self.elements[0], self.wg_denoms[0]),
            .y = utils.ceilDiv(u32, self.elements[1], self.wg_denoms[1]),
            .z = utils.ceilDiv(u32, self.elements[2], self.wg_denoms[2]),
        };
    }
};

/// Pipeline dispatch request
/// Contains all information needed to execute a compute shader
pub const PipelineDispatch = struct {
    /// Pipeline to dispatch
    pipeline: ?pipeline.VkPipeline = null,

    /// Descriptor buffers for this dispatch
    descriptor_buffers: []const descriptor.DescriptorBufferInfo = &.{},

    /// Push constants data (raw bytes)
    push_constant_data: []const u8 = &.{},

    /// Dispatch parameters
    params: DispatchParams = .{},

    /// Validate the dispatch is properly configured
    pub fn validate(self: *const PipelineDispatch) DispatchError!void {
        if (self.pipeline == null) {
            return DispatchError.NoPipeline;
        }

        if (self.descriptor_buffers.len > descriptor.MAX_PARAMETER_COUNT) {
            return DispatchError.TooManyDescriptors;
        }

        if (self.push_constant_data.len > push_constants.MAX_PUSH_CONSTANT_SIZE) {
            return DispatchError.PushConstantsTooLarge;
        }

        const wg = self.params.workgroupCounts();
        if (wg.x == 0 or wg.y == 0 or wg.z == 0) {
            return DispatchError.InvalidWorkgroupSize;
        }
    }
};

/// Errors that can occur during dispatch
pub const DispatchError = error{
    NoPipeline,
    TooManyDescriptors,
    PushConstantsTooLarge,
    InvalidWorkgroupSize,
    NoCommandBuffer,
    NoDescriptorSet,
    SubmissionFailed,
};

// ============================================================================
// Dispatch Recorder
// ============================================================================

/// Records dispatch operations into a command buffer
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `ggml_vk_dispatch_pipeline` (lines 5843-5867)
///
/// Refactor: Separate recording structure instead of standalone function
/// Reason: Better state management and testing
pub const DispatchRecorder = struct {
    /// Current command buffer being recorded
    command_buffer: ?VkCommandBuffer = null,

    /// Current descriptor set index
    descriptor_set_idx: u32 = 0,

    /// Available descriptor sets
    descriptor_sets: []DescriptorSetHandle = &.{},

    /// Whether recording is active
    recording: bool = false,

    /// Statistics
    dispatch_count: u32 = 0,
    barrier_count: u32 = 0,

    /// Begin recording
    pub fn begin(self: *DispatchRecorder, cmd_buffer: VkCommandBuffer) void {
        self.command_buffer = cmd_buffer;
        self.recording = true;
        self.dispatch_count = 0;
        self.barrier_count = 0;
    }

    /// End recording
    pub fn end(self: *DispatchRecorder) void {
        self.recording = false;
        self.command_buffer = null;
    }

    /// Record a pipeline dispatch
    /// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `ggml_vk_dispatch_pipeline` (lines 5843-5867)
    pub fn dispatchPipeline(
        self: *DispatchRecorder,
        dispatch: *const PipelineDispatch,
    ) DispatchError!void {
        try dispatch.validate();

        if (!self.recording) {
            return DispatchError.NoCommandBuffer;
        }

        if (self.descriptor_set_idx >= self.descriptor_sets.len) {
            return DispatchError.NoDescriptorSet;
        }

        const wg = dispatch.params.workgroupCounts();

        // In real implementation:
        // 1. Get descriptor set
        // 2. Update descriptor set with buffer infos
        // 3. Push constants
        // 4. Bind pipeline
        // 5. Bind descriptor sets
        // 6. Dispatch

        // Placeholder for actual Vulkan calls:
        _ = wg;

        self.descriptor_set_idx += 1;
        self.dispatch_count += 1;
    }

    /// Record a generic dispatch with typed push constants
    pub fn dispatchTyped(
        self: *DispatchRecorder,
        pip: pipeline.VkPipeline,
        buffers: []const descriptor.DescriptorBufferInfo,
        comptime T: type,
        constants: *const T,
        elements: [3]u32,
    ) DispatchError!void {
        const pc_bytes = std.mem.asBytes(constants);

        var dispatch = PipelineDispatch{
            .pipeline = pip,
            .descriptor_buffers = buffers,
            .push_constant_data = pc_bytes,
            .params = .{
                .elements = elements,
                .wg_denoms = .{ 1, 1, 1 }, // Would come from pipeline
            },
        };

        try self.dispatchPipeline(&dispatch);
    }

    /// Record a memory barrier
    pub fn recordBarrier(self: *DispatchRecorder) void {
        if (!self.recording) return;
        // In real implementation: vkCmdPipelineBarrier(...)
        self.barrier_count += 1;
    }

    /// Get dispatch statistics
    pub fn getStats(self: *const DispatchRecorder) struct { dispatches: u32, barriers: u32 } {
        return .{
            .dispatches = self.dispatch_count,
            .barriers = self.barrier_count,
        };
    }
};

// ============================================================================
// Work Submitter
// ============================================================================

/// Manages work submission to a Vulkan queue
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `ggml_vk_submit` (lines 2100-2176)
///
/// Refactor: Separate submitter structure for better queue management
pub const WorkSubmitter = struct {
    /// Sequences pending submission
    pending_sequences: std.ArrayList(VkSequence),

    /// Allocator for dynamic allocations
    allocator: std.mem.Allocator,

    /// Queue to submit to (handle)
    queue: ?VkQueueHandle = null,

    /// Queue family index
    queue_family_index: u32 = 0,

    /// Statistics
    submission_count: u32 = 0,

    /// Initialize submitter
    pub fn init(allocator: std.mem.Allocator) WorkSubmitter {
        return WorkSubmitter{
            .pending_sequences = .empty,
            .allocator = allocator,
        };
    }

    /// Deinitialize submitter
    pub fn deinit(self: *WorkSubmitter, allocator: std.mem.Allocator) void {
        _ = allocator;
        for (self.pending_sequences.items) |*seq| {
            seq.deinit(self.allocator);
        }
        self.pending_sequences.deinit(self.allocator);
    }

    /// Add a sequence for submission
    pub fn addSequence(self: *WorkSubmitter, allocator: std.mem.Allocator, sequence: VkSequence) !void {
        _ = allocator;
        try self.pending_sequences.append(self.allocator, sequence);
    }

    /// Submit all pending work
    /// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `ggml_vk_submit` (lines 2100-2176)
    pub fn submit(self: *WorkSubmitter, fence: VkFence) DispatchError!void {
        // fence is used in actual Vulkan implementation for signaling completion
        _ = fence;

        if (self.pending_sequences.items.len == 0) {
            // Empty submit with just fence signal
            // In real implementation: queue.submit({}, fence)
            return;
        }

        // Count total submissions for pre-allocation
        var total_submissions: usize = 0;
        for (self.pending_sequences.items) |seq| {
            total_submissions += seq.items.len;
        }

        // In real implementation:
        // 1. Build timeline semaphore submit infos
        // 2. Build submit infos with wait/signal semaphores
        // 3. Lock queue mutex
        // 4. Call vkQueueSubmit

        self.submission_count += 1;

        // Clear pending sequences
        for (self.pending_sequences.items) |*seq| {
            seq.clearRetainingCapacity();
        }
        self.pending_sequences.clearRetainingCapacity();
    }

    /// Get submission count
    pub fn getSubmissionCount(self: *const WorkSubmitter) u32 {
        return self.submission_count;
    }

    /// Check if there's pending work
    pub fn hasPendingWork(self: *const WorkSubmitter) bool {
        return self.pending_sequences.items.len > 0;
    }
};

// ============================================================================
// Begin Submission Helper
// ============================================================================

/// Begin a new submission with command buffer
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `ggml_vk_begin_submission` (lines 5805-5816)
pub fn beginSubmission(pool: *VkCommandPool, one_time: bool) ?VkSubmission {
    const cmd_buffer = pool.getCommandBuffer() orelse return null;

    const submission = VkSubmission{
        .command_buffer = cmd_buffer,
    };

    // In real implementation:
    // if (one_time) {
    //     cmd_buffer.begin({ .one_time_submit = true });
    // } else {
    //     cmd_buffer.begin({});
    // }
    _ = one_time;

    return submission;
}

/// End a submission and set semaphores
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `ggml_vk_end_submission` (lines 5870-5875)
pub fn endSubmission(
    submission: *VkSubmission,
    wait_semaphores: []VkSemaphore,
    signal_semaphores: []VkSemaphore,
) void {
    submission.end();
    submission.wait_semaphores = wait_semaphores;
    submission.signal_semaphores = signal_semaphores;
}

// ============================================================================
// Size Alignment Utility
// ============================================================================

/// Align size to alignment boundary
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `ggml_vk_align_size` (lines 5893-5896)
pub inline fn alignSize(width: usize, alignment: usize) usize {
    if (alignment == 0) return width;
    return ((width + alignment - 1) / alignment) * alignment;
}

// ============================================================================
// Dispatch Context (High-level dispatch management)
// ============================================================================

/// High-level dispatch context combining all dispatch functionality
/// Combines command pool, recorder, and submitter for unified operation
pub const DispatchContext = struct {
    /// Command pool for this context
    command_pool: VkCommandPool,

    /// Dispatch recorder
    recorder: DispatchRecorder,

    /// Work submitter
    submitter: WorkSubmitter,

    /// Allocator for dynamic allocations
    allocator: std.mem.Allocator,

    /// Current submission being built
    current_submission: ?VkSubmission = null,

    /// Initialize dispatch context
    pub fn init(allocator: std.mem.Allocator, queue_family_index: u32) DispatchContext {
        return DispatchContext{
            .command_pool = VkCommandPool.init(allocator, queue_family_index),
            .recorder = DispatchRecorder{},
            .submitter = WorkSubmitter.init(allocator),
            .allocator = allocator,
        };
    }

    /// Deinitialize dispatch context
    pub fn deinit(self: *DispatchContext) void {
        self.command_pool.deinit(self.allocator);
        self.submitter.deinit(self.allocator);
    }

    /// Begin a new dispatch sequence
    pub fn beginSequence(self: *DispatchContext, one_time: bool) !void {
        self.current_submission = beginSubmission(&self.command_pool, one_time);
        if (self.current_submission) |*sub| {
            if (sub.command_buffer) |cmd| {
                self.recorder.begin(cmd);
            }
        }
    }

    /// Dispatch a pipeline
    pub fn dispatch(
        self: *DispatchContext,
        pip: pipeline.VkPipeline,
        buffers: []const descriptor.DescriptorBufferInfo,
        pc_data: []const u8,
        elements: [3]u32,
    ) DispatchError!void {
        const params = DispatchParams{
            .elements = elements,
            .wg_denoms = .{ 1, 1, 1 },
        };

        const d = PipelineDispatch{
            .pipeline = pip,
            .descriptor_buffers = buffers,
            .push_constant_data = pc_data,
            .params = params,
        };

        try self.recorder.dispatchPipeline(&d);
    }

    /// End current sequence and submit
    pub fn endSequenceAndSubmit(self: *DispatchContext, fence: VkFence) !void {
        self.recorder.end();

        if (self.current_submission) |*sub| {
            sub.end();

            var seq: VkSequence = .{};
            try seq.append(self.allocator, sub.*);
            try self.submitter.addSequence(self.allocator, seq);
        }

        try self.submitter.submit(fence);
        self.current_submission = null;
    }

    /// Get statistics
    pub fn getStats(self: *const DispatchContext) struct {
        dispatches: u32,
        barriers: u32,
        submissions: u32,
    } {
        const recorder_stats = self.recorder.getStats();
        return .{
            .dispatches = recorder_stats.dispatches,
            .barriers = recorder_stats.barriers,
            .submissions = self.submitter.getSubmissionCount(),
        };
    }
};

// ============================================================================
// Command Buffer State Tracking
// ============================================================================

/// Command buffer state
pub const CommandBufferState = enum {
    initial,
    recording,
    executable,
    pending,
    invalid,
};

/// Command buffer tracker for debugging/validation
pub const CommandBufferTracker = struct {
    states: std.AutoHashMap(usize, CommandBufferState),

    pub fn init(allocator: std.mem.Allocator) CommandBufferTracker {
        return CommandBufferTracker{
            .states = std.AutoHashMap(usize, CommandBufferState).init(allocator),
        };
    }

    pub fn deinit(self: *CommandBufferTracker) void {
        self.states.deinit();
    }

    pub fn trackBegin(self: *CommandBufferTracker, cmd: VkCommandBuffer) !void {
        const key = @intFromPtr(cmd);
        try self.states.put(key, .recording);
    }

    pub fn trackEnd(self: *CommandBufferTracker, cmd: VkCommandBuffer) !void {
        const key = @intFromPtr(cmd);
        try self.states.put(key, .executable);
    }

    pub fn trackSubmit(self: *CommandBufferTracker, cmd: VkCommandBuffer) !void {
        const key = @intFromPtr(cmd);
        try self.states.put(key, .pending);
    }

    pub fn trackReset(self: *CommandBufferTracker, cmd: VkCommandBuffer) !void {
        const key = @intFromPtr(cmd);
        try self.states.put(key, .initial);
    }

    pub fn getState(self: *const CommandBufferTracker, cmd: VkCommandBuffer) CommandBufferState {
        const key = @intFromPtr(cmd);
        return self.states.get(key) orelse .initial;
    }
};

// ============================================================================
// Cleanup Frequency Constants
// ============================================================================

/// Frequency for command pool cleanup/reuse
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `cleanup_frequency` (line 2296)
pub const COMMAND_POOL_CLEANUP_FREQUENCY: u32 = 10;

// ============================================================================
// Tests
// ============================================================================

test "VkCommandPool basic operations" {
    const allocator = std.testing.allocator;

    var pool = VkCommandPool.init(allocator, 0);
    defer pool.deinit(allocator);

    try std.testing.expectEqual(@as(usize, 0), pool.bufferCount());
    try std.testing.expectEqual(@as(u32, 0), pool.usedCount());

    // Without actual command buffers, getCommandBuffer returns null
    try std.testing.expect(pool.getCommandBuffer() == null);
}

test "VkSubmission lifecycle" {
    var submission = VkSubmission.init();

    try std.testing.expect(!submission.isReady());
    try std.testing.expect(!submission.ended);

    submission.end();
    try std.testing.expect(submission.ended);

    // Still not ready - no command buffer
    try std.testing.expect(!submission.isReady());
}

test "WorkgroupDimensions" {
    const dims = WorkgroupDimensions{ .x = 16, .y = 8, .z = 4 };
    const arr = dims.toArray();

    try std.testing.expectEqual(@as(u32, 16), arr[0]);
    try std.testing.expectEqual(@as(u32, 8), arr[1]);
    try std.testing.expectEqual(@as(u32, 4), arr[2]);

    const dims2 = WorkgroupDimensions.fromArray(.{ 32, 16, 8 });
    try std.testing.expectEqual(@as(u32, 32), dims2.x);
    try std.testing.expectEqual(@as(u32, 16), dims2.y);
    try std.testing.expectEqual(@as(u32, 8), dims2.z);
}

test "DispatchParams workgroup calculation" {
    var params = DispatchParams{
        .elements = .{ 1024, 512, 1 },
        .wg_denoms = .{ 64, 32, 1 },
    };

    const wg = params.workgroupCounts();
    try std.testing.expectEqual(@as(u32, 16), wg.x); // 1024 / 64 = 16
    try std.testing.expectEqual(@as(u32, 16), wg.y); // 512 / 32 = 16
    try std.testing.expectEqual(@as(u32, 1), wg.z);
}

test "DispatchParams ceiling division" {
    var params = DispatchParams{
        .elements = .{ 100, 50, 7 },
        .wg_denoms = .{ 64, 32, 4 },
    };

    const wg = params.workgroupCounts();
    try std.testing.expectEqual(@as(u32, 2), wg.x); // ceil(100 / 64) = 2
    try std.testing.expectEqual(@as(u32, 2), wg.y); // ceil(50 / 32) = 2
    try std.testing.expectEqual(@as(u32, 2), wg.z); // ceil(7 / 4) = 2
}

test "PipelineDispatch validation" {
    var dispatch = PipelineDispatch{};

    // No pipeline
    try std.testing.expectError(DispatchError.NoPipeline, dispatch.validate());
}

test "DispatchRecorder statistics" {
    var recorder = DispatchRecorder{};

    const stats = recorder.getStats();
    try std.testing.expectEqual(@as(u32, 0), stats.dispatches);
    try std.testing.expectEqual(@as(u32, 0), stats.barriers);

    // Can't dispatch without recording
    var dispatch = PipelineDispatch{};
    try std.testing.expectError(DispatchError.NoPipeline, recorder.dispatchPipeline(&dispatch));
}

test "WorkSubmitter basic operations" {
    const allocator = std.testing.allocator;

    var submitter = WorkSubmitter.init(allocator);
    defer submitter.deinit(allocator);

    try std.testing.expect(!submitter.hasPendingWork());
    try std.testing.expectEqual(@as(u32, 0), submitter.getSubmissionCount());
}

test "ceilDiv utility" {
    try std.testing.expectEqual(@as(u32, 2), utils.ceilDiv(u32, 100, 64));
    try std.testing.expectEqual(@as(u32, 1), utils.ceilDiv(u32, 64, 64));
    try std.testing.expectEqual(@as(u32, 1), utils.ceilDiv(u32, 1, 64));
    try std.testing.expectEqual(@as(u32, 0), utils.ceilDiv(u32, 0, 64));
    try std.testing.expectEqual(@as(u32, 0), utils.ceilDiv(u32, 100, 0)); // Handle zero divisor
}

test "alignSize utility" {
    try std.testing.expectEqual(@as(usize, 256), alignSize(200, 64));
    try std.testing.expectEqual(@as(usize, 64), alignSize(64, 64));
    try std.testing.expectEqual(@as(usize, 128), alignSize(65, 64));
    try std.testing.expectEqual(@as(usize, 100), alignSize(100, 0)); // Handle zero alignment
}

test "DispatchContext basic lifecycle" {
    const allocator = std.testing.allocator;

    var ctx = DispatchContext.init(allocator, 0);
    defer ctx.deinit();

    const stats = ctx.getStats();
    try std.testing.expectEqual(@as(u32, 0), stats.dispatches);
    try std.testing.expectEqual(@as(u32, 0), stats.barriers);
    try std.testing.expectEqual(@as(u32, 0), stats.submissions);
}

test "CommandBufferTracker" {
    const allocator = std.testing.allocator;

    var tracker = CommandBufferTracker.init(allocator);
    defer tracker.deinit();

    // Create a fake command buffer pointer for testing
    var dummy: u8 = 0;
    const fake_cmd: VkCommandBuffer = @ptrCast(&dummy);

    try std.testing.expectEqual(CommandBufferState.initial, tracker.getState(fake_cmd));

    try tracker.trackBegin(fake_cmd);
    try std.testing.expectEqual(CommandBufferState.recording, tracker.getState(fake_cmd));

    try tracker.trackEnd(fake_cmd);
    try std.testing.expectEqual(CommandBufferState.executable, tracker.getState(fake_cmd));

    try tracker.trackSubmit(fake_cmd);
    try std.testing.expectEqual(CommandBufferState.pending, tracker.getState(fake_cmd));

    try tracker.trackReset(fake_cmd);
    try std.testing.expectEqual(CommandBufferState.initial, tracker.getState(fake_cmd));
}

test "CommandPoolCreateFlags packing" {
    const flags = CommandPoolCreateFlags{
        .transient_bit = true,
        .reset_command_buffer_bit = true,
    };

    const bits: u32 = flags.toInt();
    try std.testing.expectEqual(@as(u32, 0b11), bits);
}

test "CommandBufferUsageFlags packing" {
    const flags = CommandBufferUsageFlags{
        .one_time_submit_bit = true,
    };

    const bits: u32 = flags.toInt();
    try std.testing.expectEqual(@as(u32, 0b1), bits);
}
