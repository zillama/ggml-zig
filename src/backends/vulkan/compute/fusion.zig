// Operation Fusion Detection and Validation
// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp

const std = @import("std");
const ggml = @import("../../../ggml.zig");
const device_mod = @import("../device/device.zig");
const buffer = @import("../memory/buffer.zig");
const buffer_context = @import("../memory/buffer_context.zig");
const push_constants = @import("../pipeline/push_constants.zig");

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `MAX_FUSED_ADDS`
const MAX_FUSED_ADDS: u32 = 8;

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: GGML_ROPE_TYPE_* constants
pub const RopeType = enum(i32) {
    normal = 0,
    neox = 2,
    vision = 3,
    multi = 4,

    pub fn fromInt(val: i32) ?RopeType {
        return switch (val) {
            0 => .normal,
            2 => .neox,
            3 => .vision,
            4 => .multi,
            else => null,
        };
    }
};

/// Computation graph for fusion detection
pub const ComputationGraph = struct {
    nodes: []const ?*anyopaque, // Array of ggml_tensor pointers
    n_nodes: usize,

    pub fn getNode(self: *const ComputationGraph, idx: usize) ?*anyopaque {
        if (idx >= self.n_nodes) return null;
        return self.nodes[idx];
    }
};

/// Helper to convert *anyopaque to ggml_tensor (FFI boundary)
const GgmlTensor = extern struct {
    type: u32,
    backend: u32,
    buffer: ?*anyopaque,
    ne: [4]i64, // shape
    nb: [4]usize, // stride
    op: u32,
    op_params: [16]i32,
    flags: i32,
    src: [10]?*GgmlTensor,
    view_src: ?*GgmlTensor,
    view_offs: usize,
    data: ?*anyopaque,
    name: [64]u8,
    extra: ?*anyopaque,
};

// =============================================================================
// Fusion Utilities
// =============================================================================

/// Check if two tensors overlap in memory but are not equal
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `ggml_vk_tensors_overlap_but_not_equal`
fn tensorsOverlapButNotEqual(a: *const GgmlTensor, b: *const GgmlTensor) bool {
    // Both must have buffers
    const a_buf = a.buffer orelse return false;
    const b_buf = b.buffer orelse return false;

    // Different buffers = no overlap
    if (a_buf != b_buf) return false;

    // Get buffer offsets and sizes
    const a_base = getTensorOffset(a) + a.view_offs;
    const a_size = getTensorBytes(a);
    const b_base = getTensorOffset(b) + b.view_offs;
    const b_size = getTensorBytes(b);

    // Exactly equal = OK for elementwise ops
    if (a_base == b_base and a_size == b_size) {
        return false;
    }

    // Check for overlap
    if ((b_base <= a_base and a_base < b_base + b_size) or
        (a_base <= b_base and b_base < a_base + a_size))
    {
        return true;
    }

    return false;
}

/// Get tensor offset in buffer
// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: buffer offset extraction
fn getTensorOffset(tensor: *const GgmlTensor) usize {
    if (buffer_context.getGlobalContext()) |ctx| {
        return @intCast(ctx.getTensorOffset(tensor));
    }
    return 0; // Fallback if context not initialized
}

/// Get tensor size in bytes
fn getTensorBytes(tensor: *const GgmlTensor) usize {
    // nb[3] is the stride for the outermost dimension
    // For contiguous tensors: size = nb[3] * ne[3]
    const last_dim_idx: usize = 3;
    var total_size: usize = @intCast(tensor.nb[last_dim_idx] * @as(usize, @intCast(tensor.ne[last_dim_idx])));
    if (total_size == 0) {
        // Fallback: compute from shape
        total_size = @intCast(tensor.ne[0] * tensor.ne[1] * tensor.ne[2] * tensor.ne[3]);
        total_size *= 4; // Assume f32 for simplicity
    }
    return total_size;
}

/// Check if tensor is contiguous
/// Ported from vendor/llama.cpp/include/ggml.h: `ggml_is_contiguous`
fn isContiguous(tensor: *const GgmlTensor) bool {
    // Simplified check: nb[0] should be element size, and strides should be compact
    const type_size: usize = 4; // Assume f32 for now
    if (tensor.nb[0] != type_size) return false;
    if (tensor.nb[1] != type_size * @as(usize, @intCast(tensor.ne[0]))) return false;
    if (tensor.nb[2] != tensor.nb[1] * @as(usize, @intCast(tensor.ne[1]))) return false;
    if (tensor.nb[3] != tensor.nb[2] * @as(usize, @intCast(tensor.ne[2]))) return false;
    return true;
}

// =============================================================================
// Fusion Detection Functions
// =============================================================================

/// Detect and count multi-add fusion opportunities
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `ggml_vk_fuse_multi_add`
pub fn fuseMultiAdd(
    device: *const device_mod.VkDevice,
    cgraph: *const ComputationGraph,
    node_idx: usize,
) u32 {
    const first_node_ptr = cgraph.getNode(node_idx) orelse return 0;
    const first_node: *GgmlTensor = @ptrCast(@alignCast(first_node_ptr));

    // Must start with ADD
    const GGML_OP_ADD: u32 = 6; // From ggml.h
    if (first_node.op != GGML_OP_ADD) return 0;

    // Device must support multi-add
    if (!device.multi_add) return 0;

    // Count consecutive ADDs
    var num_adds: u32 = 1;
    while (node_idx + num_adds < cgraph.n_nodes and num_adds < MAX_FUSED_ADDS) {
        const next_node_ptr = cgraph.getNode(node_idx + num_adds) orelse break;
        const next_node: *GgmlTensor = @ptrCast(@alignCast(next_node_ptr));
        if (next_node.op != GGML_OP_ADD) break;
        num_adds += 1;
    }

    return if (num_adds > 1) num_adds - 1 else 0;
}

/// Check if RMS_NORM + MUL + ROPE can be fused
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `ggml_vk_can_fuse_rms_norm_mul_rope`
pub fn canFuseRmsNormMulRope(
    device: *const device_mod.VkDevice,
    cgraph: *const ComputationGraph,
    node_idx: usize,
) bool {
    // Need at least 3 nodes
    if (node_idx + 2 >= cgraph.n_nodes) return false;

    const rms_ptr = cgraph.getNode(node_idx + 0) orelse return false;
    const mul_ptr = cgraph.getNode(node_idx + 1) orelse return false;
    const rope_ptr = cgraph.getNode(node_idx + 2) orelse return false;

    const rms: *GgmlTensor = @ptrCast(@alignCast(rms_ptr));
    const mul: *GgmlTensor = @ptrCast(@alignCast(mul_ptr));
    const rope: *GgmlTensor = @ptrCast(@alignCast(rope_ptr));

    // Get ROPE mode from op_params[2]
    const mode_int = rope.op_params[2];
    const mode = RopeType.fromInt(mode_int) orelse return false;

    // Only NORMAL and NEOX modes supported
    if (mode != .normal and mode != .neox) return false;

    // All tensors must be contiguous
    if (!isContiguous(rms) or !isContiguous(mul) or !isContiguous(rope)) {
        return false;
    }

    // Shared memory size limit (for mul->rope data passing)
    if (mul.ne[0] > 1024) return false;

    // Check for unsafe tensor overlap
    const rms_src0 = rms.src[0] orelse return false;
    const mul_src0 = mul.src[0] orelse return false;
    const mul_src1 = mul.src[1] orelse return false;

    const other_src = if (mul_src0 == rms) mul_src1 else mul_src0;

    if (tensorsOverlapButNotEqual(rms_src0, rope) or
        tensorsOverlapButNotEqual(other_src, rope))
    {
        return false;
    }

    // Device must support fp16 RTE and have enough push constant space
    if (!device.float_controls_rte_fp16) return false;

    const push_const_size = @sizeOf(push_constants.RmsNormMulRopePushConstants);
    if (push_const_size > device.properties.limits.maxPushConstantsSize) {
        return false;
    }

    return true;
}

/// Check if ROPE + SET_ROWS can be fused
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `ggml_vk_can_fuse_rope_set_rows`
pub fn canFuseRopeSetRows(
    cgraph: *const ComputationGraph,
    node_idx: usize,
) bool {
    // Need at least 3 nodes: ROPE, VIEW, SET_ROWS
    if (node_idx + 2 >= cgraph.n_nodes) return false;

    const rope_ptr = cgraph.getNode(node_idx + 0) orelse return false;
    const view_ptr = cgraph.getNode(node_idx + 1) orelse return false;
    const set_rows_ptr = cgraph.getNode(node_idx + 2) orelse return false;

    const rope: *GgmlTensor = @ptrCast(@alignCast(rope_ptr));
    const view: *GgmlTensor = @ptrCast(@alignCast(view_ptr));
    const set_rows: *GgmlTensor = @ptrCast(@alignCast(set_rows_ptr));

    // ROPE src[0]->ne[3] must be 1
    const rope_src0 = rope.src[0] orelse return false;
    if (rope_src0.ne[3] != 1) return false;

    // SET_ROWS type must be F32 or F16
    const GGML_TYPE_F32: u32 = 0;
    const GGML_TYPE_F16: u32 = 1;
    const GGML_TYPE_I64: u32 = 9;
    if (set_rows.type != GGML_TYPE_F32 and set_rows.type != GGML_TYPE_F16) {
        return false;
    }

    // SET_ROWS src[1] must be I64 (indices)
    const set_rows_src1 = set_rows.src[1] orelse return false;
    if (set_rows_src1.type != GGML_TYPE_I64) return false;

    // VIEW should flatten rope's first two dims
    if (!isContiguous(view) or view.ne[0] != rope.ne[0] * rope.ne[1]) {
        return false;
    }

    // Only NORMAL/NEOX modes supported
    const mode_int = rope.op_params[2];
    const mode = RopeType.fromInt(mode_int) orelse return false;
    if (mode != .normal and mode != .neox) return false;

    return true;
}

/// Basic fusion check for simple patterns
/// Generic check for whether two consecutive ops can be fused
pub fn canFuse(
    cgraph: *const ComputationGraph,
    node_idx: usize,
    ops: []const u32,
) bool {
    // Need enough nodes
    if (node_idx + ops.len > cgraph.n_nodes) return false;

    // Check each op matches
    for (ops, 0..) |expected_op, i| {
        const node_ptr = cgraph.getNode(node_idx + i) orelse return false;
        const node: *GgmlTensor = @ptrCast(@alignCast(node_ptr));
        if (node.op != expected_op) return false;
    }

    return true;
}

// =============================================================================
// Tests
// =============================================================================

test "fusion: RopeType conversion" {
    try std.testing.expectEqual(RopeType.normal, RopeType.fromInt(0));
    try std.testing.expectEqual(RopeType.neox, RopeType.fromInt(2));
    try std.testing.expectEqual(null, RopeType.fromInt(99));
}

test "fusion: MAX_FUSED_ADDS constant" {
    try std.testing.expectEqual(@as(u32, 8), MAX_FUSED_ADDS);
}

test "fusion: ComputationGraph getNode respects bounds" {
    const opaque_a: *anyopaque = @ptrFromInt(1);
    const opaque_b: *anyopaque = @ptrFromInt(2);
    const nodes = [_]?*anyopaque{ opaque_a, opaque_b };
    const cgraph = ComputationGraph{
        .nodes = nodes[0..],
        .n_nodes = nodes.len,
    };

    try std.testing.expect(cgraph.getNode(0) == opaque_a);
    try std.testing.expect(cgraph.getNode(1) == opaque_b);
    try std.testing.expect(cgraph.getNode(2) == null);
}

test "fusion: canFuse matches exact operation sequence" {
    var a = std.mem.zeroes(GgmlTensor);
    var b = std.mem.zeroes(GgmlTensor);
    var c = std.mem.zeroes(GgmlTensor);

    a.op = 6;
    b.op = 8;
    c.op = 11;

    const nodes = [_]?*anyopaque{ @ptrCast(&a), @ptrCast(&b), @ptrCast(&c) };
    const cgraph = ComputationGraph{
        .nodes = nodes[0..],
        .n_nodes = nodes.len,
    };

    try std.testing.expect(canFuse(&cgraph, 0, &.{ 6, 8, 11 }));
    try std.testing.expect(!canFuse(&cgraph, 0, &.{ 6, 11 }));
    try std.testing.expect(!canFuse(&cgraph, 1, &.{ 8, 11, 12 }));
}
