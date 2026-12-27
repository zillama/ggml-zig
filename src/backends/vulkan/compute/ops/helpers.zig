// Operation Helpers Module
//
// Common utilities shared across all operation implementations.
// Extracted from op_impl.zig for better code organization.

const std = @import("std");
pub const env = @import("../../env.zig");
pub const vk_mod = @import("../../core/vk.zig");
pub const vk = vk_mod.vk;
pub const ops = @import("../ops.zig");
pub const device_mod = @import("../../device/device.zig");
pub const context_mod = @import("../../core/context.zig");
pub const pipeline = @import("../../pipeline/pipeline.zig");
pub const pipeline_registry = @import("../../pipeline/registry.zig");
pub const buffer = @import("../../memory/buffer.zig");
pub const descriptor = @import("../../pipeline/descriptor.zig");
pub const push_constants = @import("../../pipeline/push_constants.zig");
pub const graph = @import("../graph.zig");
pub const buffer_context = @import("../../memory/buffer_context.zig");

// ============================================================================
// Error Types
// ============================================================================

const op_error = @import("../op_error.zig");
pub const OpError = op_error.OpError;

// ============================================================================
// Sparse Buffer Clearing
// ============================================================================

pub fn ensureSparseDstClearedOnce(ctx: *graph.GraphComputeContext, dst: *graph.GgmlTensor) OpError!void {
    if (!ctx.vk_config.clear_sparse_dst) return;
    // Correctness fix: clear the destination buffer once, before its first sparse write.
    // This prevents run-to-run nondeterminism from reading uninitialized KV-cache regions.
    //
    // We record the fill into the *current* command buffer to preserve ordering with the
    // subsequent compute dispatch, then insert a transfer->compute barrier.
    if (buffer_context.getGlobalContext()) |buf_ctx| {
        if (buf_ctx.getTensorBuffer(dst)) |dst_buf| {
            if (!dst_buf.set_rows_cleared) {
                const dev = ctx.device orelse return OpError.NoDevice;
                const vkd = dev.vkd orelse return OpError.NoDevice;
                const compute_ctx = ctx.compute_ctx orelse return OpError.NoDevice;

                buffer.bufferMemsetAsync(compute_ctx, dst_buf, 0, 0, dst_buf.size) catch |err| {
                    std.log.err("vk set_rows clear bufferMemsetAsync failed: {s}", .{@errorName(err)});
                    return OpError.SyncFailed;
                };
                context_mod.sync_buffers(null, compute_ctx, false, vkd) catch |err| {
                    std.log.err("vk set_rows clear sync_buffers failed: {s}", .{@errorName(err)});
                    return OpError.SyncFailed;
                };
                dst_buf.set_rows_cleared = true;
            }
        }
    }
}

// ============================================================================
// Tensor Helper Functions
// ============================================================================

/// Convert ggml_type to Vulkan GgmlType
/// The main tensor uses ggml_type (i32-based enum) but Vulkan backend uses GgmlType (u32-based)
pub fn toVkType(t: @import("../../../../types.zig").ggml_type) ops.GgmlType {
    return ops.GgmlType.fromGgmlType(t);
}

/// Get type size in bytes for stride calculation
pub fn getTypeSize(t: ops.GgmlType) u32 {
    const ggml_type = t.toGgmlType() orelse return 0;
    return @intCast(ggml_type.type_size());
}

/// Get number of elements in a tensor
pub fn tensorNElements(t: *const graph.GgmlTensor) u64 {
    return @intCast(t.dims[0] * t.dims[1] * t.dims[2] * t.dims[3]);
}

/// Get number of rows in a tensor
pub fn tensorNRows(t: *const graph.GgmlTensor) u64 {
    return @intCast(t.dims[1] * t.dims[2] * t.dims[3]);
}

/// Calculate stride in elements (nb / type_size)
pub fn strideInElements(nb: usize, type_size: u32) u32 {
    if (type_size == 0) return 0;
    return @intCast(nb / type_size);
}

// ============================================================================
// Push Constant Initialization
// ============================================================================

/// Initialize binary push constants from source and destination tensors
pub fn initBinaryPushConstants(
    src0: *const graph.GgmlTensor,
    src1: *const graph.GgmlTensor,
    dst: *const graph.GgmlTensor,
) push_constants.OpBinaryPushConstants {
    const src0_type_size = getTypeSize(toVkType(src0.type_));
    const src1_type_size = getTypeSize(toVkType(src1.type_));
    const dst_type_size = getTypeSize(toVkType(dst.type_));

    return push_constants.OpBinaryPushConstants{
        // CRITICAL FIX: Vendor uses src0, not dst!
        // See vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp:9372,9387,9402,9417
        .ne = @intCast(tensorNElements(src0)),
        .ne00 = @intCast(src0.dims[0]),
        .ne01 = @intCast(src0.dims[1]),
        .ne02 = @intCast(src0.dims[2]),
        .ne03 = @intCast(src0.dims[3]),
        .nb00 = strideInElements(src0.strides[0], src0_type_size),
        .nb01 = strideInElements(src0.strides[1], src0_type_size),
        .nb02 = strideInElements(src0.strides[2], src0_type_size),
        .nb03 = strideInElements(src0.strides[3], src0_type_size),
        .ne10 = @intCast(src1.dims[0]),
        .ne11 = @intCast(src1.dims[1]),
        .ne12 = @intCast(src1.dims[2]),
        .ne13 = @intCast(src1.dims[3]),
        .nb10 = strideInElements(src1.strides[0], src1_type_size),
        .nb11 = strideInElements(src1.strides[1], src1_type_size),
        .nb12 = strideInElements(src1.strides[2], src1_type_size),
        .nb13 = strideInElements(src1.strides[3], src1_type_size),
        .ne20 = @intCast(dst.dims[0]),
        .ne21 = @intCast(dst.dims[1]),
        .ne22 = @intCast(dst.dims[2]),
        .ne23 = @intCast(dst.dims[3]),
        .nb20 = strideInElements(dst.strides[0], dst_type_size),
        .nb21 = strideInElements(dst.strides[1], dst_type_size),
        .nb22 = strideInElements(dst.strides[2], dst_type_size),
        .nb23 = strideInElements(dst.strides[3], dst_type_size),
        .misalign_offsets = 0,
        .param1 = 0.0,
        .param2 = 0.0,
        .param3 = 0,
    };
}

/// Initialize unary push constants from source and destination tensors
pub fn initUnaryPushConstants(
    src0: *const graph.GgmlTensor,
    dst: *const graph.GgmlTensor,
) push_constants.OpUnaryPushConstants {
    const src0_type_size = getTypeSize(toVkType(src0.type_));
    const dst_type_size = getTypeSize(toVkType(dst.type_));

    var pc = push_constants.OpUnaryPushConstants{
        .ne = @intCast(tensorNElements(dst)),
        .ne00 = @intCast(src0.dims[0]),
        .ne01 = @intCast(src0.dims[1]),
        .ne02 = @intCast(src0.dims[2]),
        .ne03 = @intCast(src0.dims[3]),
        .nb00 = strideInElements(src0.strides[0], src0_type_size),
        .nb01 = strideInElements(src0.strides[1], src0_type_size),
        .nb02 = strideInElements(src0.strides[2], src0_type_size),
        .nb03 = strideInElements(src0.strides[3], src0_type_size),
        .ne10 = @intCast(dst.dims[0]),
        .ne11 = @intCast(dst.dims[1]),
        .ne12 = @intCast(dst.dims[2]),
        .ne13 = @intCast(dst.dims[3]),
        .nb10 = strideInElements(dst.strides[0], dst_type_size),
        .nb11 = strideInElements(dst.strides[1], dst_type_size),
        .nb12 = strideInElements(dst.strides[2], dst_type_size),
        .nb13 = strideInElements(dst.strides[3], dst_type_size),
        .misalign_offsets = 0,
        .param1 = 0.0,
        .param2 = 0.0,
    };

    // Vendor parity: generic_unary_head.glsl uses fastdiv() constants for indexing.
    push_constants.initUnaryFastdiv(&pc);
    return pc;
}

// ============================================================================
// Element Count Calculation
// ============================================================================

/// Calculate dispatch elements for standard binary/unary ops
/// Most ops dispatch one thread per element
pub fn calcStandardElements(ne: u64) [3]u32 {
    // Dispatch 256 threads per workgroup, spread across dimensions
    if (ne > 262144) {
        const z = std.math.divCeil(u64, ne, 262144) catch 1;
        return .{ 512, 512, @intCast(z) }; // CRITICAL FIX: vendor doesn't cap Z dimension
    } else if (ne > 512) {
        const y = std.math.divCeil(u64, ne, 512) catch 1;
        return .{ 512, @intCast(y), 1 }; // CRITICAL FIX: vendor doesn't cap Y dimension
    } else {
        return .{ @intCast(ne), 1, 1 };
    }
}

/// Calculate dispatch elements for row-based ops (norm, softmax, etc.)
pub fn calcRowElements(nr: u64) [3]u32 {
    if (nr > 262144) {
        const z = std.math.divCeil(u64, nr, 262144) catch 1;
        return .{ 512, 512, @intCast(@min(z, 512)) };
    } else if (nr > 512) {
        const y = std.math.divCeil(u64, nr, 512) catch 1;
        return .{ 512, @intCast(@min(y, 512)), 1 };
    } else {
        return .{ @intCast(nr), 1, 1 };
    }
}

// ============================================================================
// Misalignment Handling
// ============================================================================

pub const MisalignInfo = struct {
    /// Descriptor buffer info with an aligned offset (aligned down).
    info: vk.DescriptorBufferInfo,
    /// Offset to add in shader element units (matches A_TYPE/B_TYPE/D_TYPE element indexing).
    elem_offset: u32,
    /// Misalignment in bytes (for debugging/validation).
    byte_offset: u32,
};

// Zig `packed struct(u32)` always orders fields LSB-to-MSB in the backing integer,
// matching GLSL bit shifts regardless of host endianness.
const BinaryMisalignOffsets = packed struct(u32) {
    d: u8,
    b: u8,
    a: u16,
};

const UnaryMisalignOffsets = packed struct(u32) {
    d: u16,
    a: u16,
};

pub fn minStorageAlignBytes(dev: *const device_mod.VkDevice) u64 {
    // Vulkan guarantees this is a power-of-two. Treat 0/1 as effectively "no alignment".
    const alignment_bytes: u64 = @intCast(dev.properties.limits.min_storage_buffer_offset_alignment);
    return if (alignment_bytes <= 1) 1 else alignment_bytes;
}

pub fn computeMisalignInfo(
    t: *const graph.GgmlTensor,
    dev: *device_mod.VkDevice,
    type_size_bytes: u32,
) OpError!MisalignInfo {
    var info = getBufferInfo(t, dev);
    if (info.buffer == .null_handle) return OpError.InvalidTensor;

    const alignment_bytes = minStorageAlignBytes(dev);
    if (!std.math.isPowerOfTwo(alignment_bytes)) return OpError.InvalidTensor;
    const align_mask = alignment_bytes - 1;
    const eff_off: u64 = info.offset;
    const mis_bytes_u64: u64 = if (alignment_bytes == 1) 0 else (eff_off & align_mask);
    const mis_bytes: u32 = @intCast(mis_bytes_u64);

    if (mis_bytes != 0) {
        // Align descriptor offset down.
        info.offset = eff_off - mis_bytes_u64;
    }

    // Convert byte misalignment into element offset for shaders.
    if (type_size_bytes == 0) return OpError.InvalidTensor;
    if (mis_bytes % type_size_bytes != 0) {
        // Vendor assumes tensor offsets are at least element-aligned.
        return OpError.InvalidTensor;
    }
    const elem_off: u32 = mis_bytes / type_size_bytes;

    // Sanity: the descriptor offset must now satisfy Vulkan alignment.
    if (alignment_bytes != 1 and (info.offset & align_mask) != 0) {
        return OpError.InvalidTensor;
    }

    return MisalignInfo{ .info = info, .elem_offset = elem_off, .byte_offset = mis_bytes };
}

pub fn packBinaryMisalign(a_elems: u32, b_elems: u32, d_elems: u32) OpError!u32 {
    // Matches vendor generic_binary_head.glsl packing while making the bit widths explicit.
    if (a_elems > 0xFFFF or b_elems > 0xFF or d_elems > 0xFF) return OpError.InvalidTensor;
    return @bitCast(BinaryMisalignOffsets{
        .a = @intCast(a_elems),
        .b = @intCast(b_elems),
        .d = @intCast(d_elems),
    });
}

pub fn packUnaryMisalign(a_elems: u32, d_elems: u32) OpError!u32 {
    // Matches generic_unary_head.glsl packing while making the bit widths explicit.
    if (a_elems > 0xFFFF or d_elems > 0xFFFF) return OpError.InvalidTensor;
    return @bitCast(UnaryMisalignOffsets{
        .a = @intCast(a_elems),
        .d = @intCast(d_elems),
    });
}

// ============================================================================
// Generic Op Dispatch
// ============================================================================

/// Generic dispatch function for f32 operations
pub fn allocDescriptorSet(dev: *device_mod.VkDevice, pip_name: []const u8) OpError!vk.DescriptorSet {
    if (dev.push_descriptor and dev.push_dsl != .null_handle) return .null_handle;
    return dev.descriptor_pool.getNext() catch |err| {
        std.log.err("vk descriptor_pool.getNext failed for pipeline '{s}': {s}", .{ pip_name, @errorName(err) });
        return switch (err) {
            error.DeviceNotInitialized => OpError.NoDevice,
            error.OutOfMemory, error.OutOfHostMemory => OpError.OutOfMemory,
            else => OpError.DispatchFailed,
        };
    };
}

/// Log the underlying error before collapsing into `OpError.SyncFailed`.
pub fn logAndMapSyncError(stage: []const u8, err: anyerror) OpError {
    std.log.err("vk op sync failed stage={s}: {s}", .{ stage, @errorName(err) });
    return OpError.SyncFailed;
}

/// Log the underlying error before mapping buffer allocation/upload failures to `OpError`.
pub fn logAndMapAllocError(stage: []const u8, err: anyerror) OpError {
    std.log.err("vk op alloc failed stage={s}: {s}", .{ stage, @errorName(err) });
    return switch (err) {
        error.OutOfMemory, error.OutOfHostMemory, error.OutOfDeviceMemory => OpError.OutOfMemory,
        error.NoDevice, error.DeviceNotInitialized => OpError.NoDevice,
        error.InvalidTensor, error.InvalidTensorSize => OpError.InvalidTensor,
        error.TransferFailed => OpError.SyncFailed,
        else => OpError.DispatchFailed,
    };
}

///
/// This is the core dispatch function that:
/// 1. Selects the appropriate pipeline
/// 2. Sets up buffer bindings
/// 3. Initializes push constants
/// 4. Records the dispatch command
pub fn opDispatchF32(
    ctx: *graph.GraphComputeContext,
    pip: *pipeline.VkPipeline,
    src0: ?*graph.GgmlTensor,
    src1: ?*graph.GgmlTensor,
    dst: *graph.GgmlTensor,
    pc_data: []const u8,
    elements: [3]u32,
) OpError!void {
    const dev = ctx.device orelse return OpError.NoDevice;
    if (ctx.compute_ctx == null) return OpError.NoDevice;

    var desc_count: usize = 0;
    var desc_infos: [4]vk.DescriptorBufferInfo = undefined;

    if (src0) |t| {
        const info = getBufferInfo(t, dev);
        if (info.buffer == .null_handle) return OpError.InvalidTensor;
        desc_infos[desc_count] = info;
        desc_count += 1;
    }

    if (src1) |t| {
        const info = getBufferInfo(t, dev);
        if (info.buffer == .null_handle) return OpError.InvalidTensor;
        desc_infos[desc_count] = info;
        desc_count += 1;
    }

    const dst_info = getBufferInfo(dst, dev);
    if (dst_info.buffer == .null_handle) return OpError.InvalidTensor;
    desc_infos[desc_count] = dst_info;
    desc_count += 1;

    return opDispatchInfos(ctx, pip, desc_infos[0..desc_count], pc_data, elements);
}

/// Records a compute dispatch using pre-resolved descriptor buffer infos.
pub fn opDispatchInfos(
    ctx: *graph.GraphComputeContext,
    pip: *pipeline.VkPipeline,
    desc_infos: []const vk.DescriptorBufferInfo,
    pc_data: []const u8,
    elements: [3]u32,
) OpError!void {
    const dev = ctx.device orelse return OpError.NoDevice;
    const compute_ctx = ctx.compute_ctx orelse return OpError.NoDevice;

    const desc_set = try allocDescriptorSet(dev, pip.name);

    pipeline.dispatch_pipeline(
        compute_ctx,
        pip,
        desc_infos,
        pc_data,
        elements,
        desc_set,
        dev.vkd orelse return OpError.NoDevice,
        dev.device,
    ) catch |err| {
        std.log.err("dispatch_pipeline failed for pipeline '{s}': {s}", .{ pip.name, @errorName(err) });
        return OpError.DispatchFailed;
    };
}

/// Multi-input dispatch function for fusion operations
/// Supports 2-12 input buffers + 1 output buffer
/// Used for multi-add fusion and RMS normalization fusion variants
pub fn opDispatchMultiInput(
    ctx: *graph.GraphComputeContext,
    pip: *pipeline.VkPipeline,
    input_tensors: []const *graph.GgmlTensor,
    dst: *graph.GgmlTensor,
    pc_data: []const u8,
    elements: [3]u32,
) OpError!void {
    const dev = ctx.device orelse return OpError.NoDevice;
    const vkd = dev.vkd orelse return OpError.NoDevice;
    const compute_ctx = ctx.compute_ctx orelse return OpError.NoDevice;

    // Validate buffer count.
    // Many vendored fusion shaders declare a fixed MAX_PARAMETER_COUNT descriptor set layout
    // (12 storage buffers) and rely on unused bindings being populated with a valid buffer.
    const total_buffers = input_tensors.len + 1;
    if (total_buffers > 12) return OpError.InvalidTensor;
    if (pip.parameter_count == 0 or pip.parameter_count > 12) return OpError.InvalidTensor;
    if (total_buffers > pip.parameter_count) return OpError.InvalidTensor;

    // Build descriptor buffer infos for all inputs + output
    var desc_infos: [12]vk.DescriptorBufferInfo = undefined;

    // Input tensors
    for (input_tensors, 0..) |t, i| {
        const info = getBufferInfo(t, dev);
        if (info.buffer == .null_handle) return OpError.InvalidTensor;
        desc_infos[i] = info;
    }

    // Output tensor
    const dst_info = getBufferInfo(dst, dev);
    if (dst_info.buffer == .null_handle) return OpError.InvalidTensor;
    desc_infos[input_tensors.len] = dst_info;

    // Get descriptor set from pool
    const desc_set = try allocDescriptorSet(dev, pip.name);

    // If the pipeline declares more bindings than we actively use, fill the remaining bindings
    // with a valid buffer (vendor points unused descriptors at src0).
    if (pip.parameter_count > total_buffers) {
        const pad_info = desc_infos[0];
        for (total_buffers..@as(usize, @intCast(pip.parameter_count))) |i| {
            desc_infos[i] = pad_info;
        }
    }

    // Dispatch pipeline with all buffers (including padding for unused bindings)
    pipeline.dispatch_pipeline(
        compute_ctx,
        pip,
        desc_infos[0..@as(usize, @intCast(pip.parameter_count))],
        pc_data,
        elements,
        desc_set,
        vkd,
        dev.device,
    ) catch |err| {
        std.log.err("opDispatchMultiInput failed for pipeline '{s}': {s}", .{ pip.name, @errorName(err) });
        return OpError.DispatchFailed;
    };
}

/// Dispatch with an explicit descriptor binding list.
///
/// Use this when shader bindings are not simply "N inputs + 1 output" in order,
/// e.g. vendor fused kernels that have unused holes or additional optional buffers.
pub fn opDispatchWithDescriptorBuffers(
    ctx: *graph.GraphComputeContext,
    pip: *pipeline.VkPipeline,
    tensors: []const *graph.GgmlTensor,
    pc_data: []const u8,
    elements: [3]u32,
) OpError!void {
    const dev = ctx.device orelse return OpError.NoDevice;
    const vkd = dev.vkd orelse return OpError.NoDevice;
    const compute_ctx = ctx.compute_ctx orelse return OpError.NoDevice;

    if (tensors.len == 0) return OpError.InvalidTensor;
    if (tensors.len > 16) return OpError.InvalidTensor;

    var desc_infos: [16]vk.DescriptorBufferInfo = undefined;
    for (tensors, 0..) |t, i| {
        const info = getBufferInfo(t, dev);
        if (info.buffer == .null_handle) return OpError.InvalidTensor;
        desc_infos[i] = info;
    }

    const desc_set = try allocDescriptorSet(dev, pip.name);

    pipeline.dispatch_pipeline(
        compute_ctx,
        pip,
        desc_infos[0..tensors.len],
        pc_data,
        elements,
        desc_set,
        vkd,
        dev.device,
    ) catch |err| {
        std.log.err("opDispatchWithDescriptorBuffers failed for pipeline '{s}': {s}", .{ pip.name, @errorName(err) });
        return OpError.DispatchFailed;
    };
}

/// Dispatch unary operation with misalignment handling
pub fn opDispatchUnaryPc(
    ctx: *graph.GraphComputeContext,
    pip: *pipeline.VkPipeline,
    src0: *graph.GgmlTensor,
    dst: *graph.GgmlTensor,
    pc: *push_constants.OpUnaryPushConstants,
    elements: [3]u32,
) OpError!void {
    const dev = ctx.device orelse return OpError.NoDevice;
    const compute_ctx = ctx.compute_ctx orelse return OpError.NoDevice;

    const a_type_size: u32 = getTypeSize(toVkType(src0.type_));
    const d_type_size: u32 = getTypeSize(toVkType(dst.type_));

    const a = try computeMisalignInfo(src0, dev, a_type_size);
    const d = try computeMisalignInfo(dst, dev, d_type_size);
    pc.misalign_offsets = try packUnaryMisalign(a.elem_offset, d.elem_offset);

    const desc_infos = [_]vk.DescriptorBufferInfo{ a.info, d.info };

    const desc_set = try allocDescriptorSet(dev, pip.name);
    const pc_bytes = std.mem.asBytes(pc);
    pipeline.dispatch_pipeline(
        compute_ctx,
        pip,
        &desc_infos,
        pc_bytes,
        elements,
        desc_set,
        dev.vkd orelse return OpError.NoDevice,
        dev.device,
    ) catch |err| {
        std.log.err("opDispatchUnaryPc failed for pipeline '{s}': {s}", .{ pip.name, @errorName(err) });
        return OpError.DispatchFailed;
    };
}

/// Dispatch binary operation with misalignment handling
pub fn opDispatchBinaryPc(
    ctx: *graph.GraphComputeContext,
    pip: *pipeline.VkPipeline,
    src0: *graph.GgmlTensor,
    src1: *graph.GgmlTensor,
    dst: *graph.GgmlTensor,
    pc: *push_constants.OpBinaryPushConstants,
    elements: [3]u32,
) OpError!void {
    const dev = ctx.device orelse return OpError.NoDevice;
    const compute_ctx = ctx.compute_ctx orelse return OpError.NoDevice;

    const a_type_size: u32 = getTypeSize(toVkType(src0.type_));
    const b_type_size: u32 = getTypeSize(toVkType(src1.type_));
    const d_type_size: u32 = getTypeSize(toVkType(dst.type_));

    const a = try computeMisalignInfo(src0, dev, a_type_size);
    const b = try computeMisalignInfo(src1, dev, b_type_size);
    const d = try computeMisalignInfo(dst, dev, d_type_size);
    pc.misalign_offsets = try packBinaryMisalign(a.elem_offset, b.elem_offset, d.elem_offset);

    const desc_infos = [_]vk.DescriptorBufferInfo{ a.info, b.info, d.info };

    const desc_set = try allocDescriptorSet(dev, pip.name);
    const pc_bytes = std.mem.asBytes(pc);
    pipeline.dispatch_pipeline(
        compute_ctx,
        pip,
        &desc_infos,
        pc_bytes,
        elements,
        desc_set,
        dev.vkd orelse return OpError.NoDevice,
        dev.device,
    ) catch |err| {
        std.log.err("opDispatchBinaryPc failed for pipeline '{s}': {s}", .{ pip.name, @errorName(err) });
        return OpError.DispatchFailed;
    };
}

/// Dispatch a compute pipeline
pub fn dispatchPipeline(
    ctx: *graph.GraphComputeContext,
    pip: *pipeline.VkPipeline,
    descriptor_infos: []const vk.DescriptorBufferInfo,
    push_constant_data: []const u8,
    elements: [3]u32,
) OpError!void {
    const dev = ctx.device orelse return OpError.NoDevice;
    const vkd = dev.vkd orelse return OpError.NoDevice;
    const compute_ctx = ctx.compute_ctx orelse return OpError.NoDevice;

    const desc_set = try allocDescriptorSet(dev, pip.name);

    pipeline.dispatch_pipeline(
        compute_ctx,
        pip,
        descriptor_infos,
        push_constant_data,
        elements,
        desc_set,
        vkd,
        dev.device,
    ) catch |err| {
        std.log.err("dispatchPipeline failed for pipeline '{s}': {s}", .{ pip.name, @errorName(err) });
        return OpError.DispatchFailed;
    };
}

// ============================================================================
// Pipeline Lookup Helpers
// ============================================================================

/// Get pipeline for binary op using the pipeline registry
pub fn getPipelineForBinaryOp(
    ctx: *graph.GraphComputeContext,
    op: ops.GgmlOp,
    src0_type: ops.GgmlType,
    src1_type: ops.GgmlType,
    dst_type: ops.GgmlType,
) ?*pipeline.VkPipeline {
    const registry = pipeline_registry.getRegistryFromContext(ctx) orelse return null;
    return registry.getPipelineForBinaryOp(op, src0_type, src1_type, dst_type);
}

/// Get pipeline for unary op using the pipeline registry
pub fn getPipelineForUnaryOp(
    ctx: *graph.GraphComputeContext,
    op: ops.GgmlOp,
    src_type: ops.GgmlType,
    dst_type: ops.GgmlType,
) ?*pipeline.VkPipeline {
    const registry = pipeline_registry.getRegistryFromContext(ctx) orelse return null;
    return registry.getPipelineForUnaryOp(op, src_type, dst_type);
}

/// Get pipeline for normalization op
pub fn getPipelineForNormOp(
    ctx: *graph.GraphComputeContext,
    op: ops.GgmlOp,
    src_type: ops.GgmlType,
    dst_type: ops.GgmlType,
) ?*pipeline.VkPipeline {
    const registry = pipeline_registry.getRegistryFromContext(ctx) orelse return null;
    return registry.getPipelineForNormOp(op, src_type, dst_type);
}

pub fn getPipelineForRmsNorm(
    ctx: *graph.GraphComputeContext,
    src_type: ops.GgmlType,
    dst_type: ops.GgmlType,
    n_cols: u64,
) ?*pipeline.VkPipeline {
    const registry = pipeline_registry.getRegistryFromContext(ctx) orelse return null;
    return registry.getPipelineForRmsNorm(src_type, dst_type, n_cols);
}

/// Get pipeline for matrix multiplication with L/M/S variant selection
pub fn getPipelineForMulMat(
    ctx: *graph.GraphComputeContext,
    src_type: ops.GgmlType,
    src1_type: ops.GgmlType,
    m: u32,
    n: u32,
    k: u32,
    allow_f16acc: bool,
) ?*pipeline.VkPipeline {
    const registry = pipeline_registry.getRegistryFromContext(ctx) orelse return null;
    return registry.getPipelineForMulMat(src_type, src1_type, m, n, k, allow_f16acc);
}

pub fn getPipelineForMulMatSplitKReduce(ctx: *graph.GraphComputeContext) ?*pipeline.VkPipeline {
    const registry = pipeline_registry.getRegistryFromContext(ctx) orelse return null;
    return registry.getPipelineForMulMatSplitKReduce();
}

pub fn getPipelineForMulMatId(
    ctx: *graph.GraphComputeContext,
    src_type: ops.GgmlType,
    src1_type: ops.GgmlType,
    m: u32,
    n: u32,
    k: u32,
    allow_f16acc: bool,
) ?*pipeline.VkPipeline {
    const registry = pipeline_registry.getRegistryFromContext(ctx) orelse return null;
    return registry.getPipelineForMulMatId(src_type, src1_type, m, n, k, allow_f16acc);
}

/// Get pipeline for matrix-vector multiplication
pub fn getPipelineForMulMatVec(
    ctx: *graph.GraphComputeContext,
    src0_type: ops.GgmlType,
    src1_type: ops.GgmlType,
    dst_type: ops.GgmlType,
    n_cols: u32,
    m: u32,
    k: u32,
) ?*pipeline.VkPipeline {
    const registry = pipeline_registry.getRegistryFromContext(ctx) orelse return null;
    return registry.getPipelineForMulMatVec(src0_type, src1_type, dst_type, n_cols, m, k);
}

pub fn getPipelineForMulMatVecWithOverride(
    ctx: *graph.GraphComputeContext,
    src0_type: ops.GgmlType,
    src1_type: ops.GgmlType,
    dst_type: ops.GgmlType,
    n_cols: u32,
    m: u32,
    k: u32,
    tuning_override: pipeline_registry.MatVecTuningOverride,
) ?*pipeline.VkPipeline {
    const registry = pipeline_registry.getRegistryFromContext(ctx) orelse return null;
    return registry.getPipelineForMulMatVecWithOverride(src0_type, src1_type, dst_type, n_cols, m, k, tuning_override);
}

pub fn getPipelineForMulMatVecId(
    ctx: *graph.GraphComputeContext,
    src0_type: ops.GgmlType,
    src1_type: ops.GgmlType,
    dst_type: ops.GgmlType,
    m: u32,
    k: u32,
) ?*pipeline.VkPipeline {
    const registry = pipeline_registry.getRegistryFromContext(ctx) orelse return null;
    return registry.getPipelineForMulMatVecId(src0_type, src1_type, dst_type, m, k);
}

pub fn getPipelineForMulMatVecIdWithOverride(
    ctx: *graph.GraphComputeContext,
    src0_type: ops.GgmlType,
    src1_type: ops.GgmlType,
    dst_type: ops.GgmlType,
    m: u32,
    k: u32,
    tuning_override: pipeline_registry.MatVecTuningOverride,
) ?*pipeline.VkPipeline {
    const registry = pipeline_registry.getRegistryFromContext(ctx) orelse return null;
    return registry.getPipelineForMulMatVecIdWithOverride(src0_type, src1_type, dst_type, m, k, tuning_override);
}

// `ggml_vk_get_quantize_pipeline` for the q8_1 x4 MMVQ helper path.
pub fn getPipelineForQuantizeQ8_1(
    ctx: *graph.GraphComputeContext,
) ?*pipeline.VkPipeline {
    const registry = pipeline_registry.getRegistryFromContext(ctx) orelse return null;
    return registry.getPipelineForQuantizeQ8_1();
}

pub fn getPipelineForMulMatVecP021(
    ctx: *graph.GraphComputeContext,
    gqa_ratio: u32,
) ?*pipeline.VkPipeline {
    const registry = pipeline_registry.getRegistryFromContext(ctx) orelse return null;
    return registry.getPipelineForMulMatVecP021(gqa_ratio);
}

pub fn getPipelineForMulMatVecNC(
    ctx: *graph.GraphComputeContext,
    src0_type: ops.GgmlType,
    src1_type: ops.GgmlType,
) ?*pipeline.VkPipeline {
    const registry = pipeline_registry.getRegistryFromContext(ctx) orelse return null;
    return registry.getPipelineForMulMatVecNC(src0_type, src1_type);
}

/// Get pipeline for attention operations
pub fn getPipelineForAttention(
    ctx: *graph.GraphComputeContext,
    op: ops.GgmlOp,
    src_type: ops.GgmlType,
) ?*pipeline.VkPipeline {
    const registry = pipeline_registry.getRegistryFromContext(ctx) orelse return null;
    return registry.getPipelineForAttention(op, src_type);
}

pub fn getPipelineForRope(
    ctx: *graph.GraphComputeContext,
    mode: i32,
    src_type: ops.GgmlType,
) ?*pipeline.VkPipeline {
    const registry = pipeline_registry.getRegistryFromContext(ctx) orelse return null;
    return registry.getPipelineForRope(mode, src_type);
}

/// Get pipeline for copy operation
pub fn getPipelineForCopy(
    ctx: *graph.GraphComputeContext,
    src_type: ops.GgmlType,
    dst_type: ops.GgmlType,
) ?*pipeline.VkPipeline {
    const registry = pipeline_registry.getRegistryFromContext(ctx) orelse return null;
    return registry.getPipelineForCopy(src_type, dst_type);
}

/// Get flat 1D pipeline for contiguous copy/dup/cont operations.
pub fn getPipelineForCopyContig(
    ctx: *graph.GraphComputeContext,
    src_type: ops.GgmlType,
    dst_type: ops.GgmlType,
) ?*pipeline.VkPipeline {
    const registry = pipeline_registry.getRegistryFromContext(ctx) orelse return null;
    return registry.getPipelineForCopyContig(src_type, dst_type);
}

/// Get 32x32 tiled transpose copy pipeline for same-type 2- or 4-byte tensors.
pub fn getPipelineForCopyTranspose(
    ctx: *graph.GraphComputeContext,
    elem_bytes: u32,
) ?*pipeline.VkPipeline {
    const registry = pipeline_registry.getRegistryFromContext(ctx) orelse return null;
    return registry.getPipelineForCopyTranspose(elem_bytes);
}

/// Get the preferred pipeline for a copy between two tensors, using the flat
/// 1D `contig_cpy` shader when both are non-quantized and contiguous.
pub fn getPipelineForCopyTensors(
    ctx: *graph.GraphComputeContext,
    src: *const graph.GgmlTensor,
    dst: *const graph.GgmlTensor,
) ?*pipeline.VkPipeline {
    const src_vk_type = toVkType(src.type_);
    const dst_vk_type = toVkType(dst.type_);
    const is_contig = !src_vk_type.isQuantized() and !dst_vk_type.isQuantized() and
        @constCast(src).is_contiguous() and @constCast(dst).is_contiguous();
    if (is_contig) {
        if (getPipelineForCopyContig(ctx, src_vk_type, dst_vk_type)) |pip| return pip;
    }
    return getPipelineForCopy(ctx, src_vk_type, dst_vk_type);
}

/// Get pipeline for get_rows operation
pub fn getPipelineForGetRows(
    ctx: *graph.GraphComputeContext,
    src_type: ops.GgmlType,
    dst_type: ops.GgmlType,
) ?*pipeline.VkPipeline {
    const registry = pipeline_registry.getRegistryFromContext(ctx) orelse return null;
    return registry.getPipelineForGetRows(src_type, dst_type);
}

/// Get pipeline for set_rows operation
pub fn getPipelineForSetRows(
    ctx: *graph.GraphComputeContext,
    dst_type: ops.GgmlType,
    idx_type: ops.GgmlType,
) ?*pipeline.VkPipeline {
    const registry = pipeline_registry.getRegistryFromContext(ctx) orelse return null;
    return registry.getPipelineForSetRows(dst_type, idx_type);
}

/// Get pipeline for flash attention
pub fn getPipelineForFlashAttn(
    ctx: *graph.GraphComputeContext,
    kv_type: ops.GgmlType,
) ?*pipeline.VkPipeline {
    const registry = pipeline_registry.getRegistryFromContext(ctx) orelse return null;
    return registry.getPipelineForFlashAttn(kv_type);
}

/// Get or create a shape-specialized flash attention pipeline (scalar, f16acc, or coopmat1).
pub fn getOrCreateFlashAttnPipeline(
    ctx: *graph.GraphComputeContext,
    kv_type: ops.GgmlType,
    hsk: u32,
    hsv: u32,
    n: u32,
    kv: u32,
    f32acc: bool,
) ?*pipeline.VkPipeline {
    const registry = pipeline_registry.getRegistryFromContext(ctx) orelse return null;
    return registry.getOrCreateFlashAttnPipeline(kv_type, hsk, hsv, n, kv, f32acc);
}

/// Get pipeline for general op (fallback)
pub fn getPipelineForOp(
    ctx: *graph.GraphComputeContext,
    op: ops.GgmlOp,
    src_type: ops.GgmlType,
    dst_type: ops.GgmlType,
) ?*pipeline.VkPipeline {
    _ = dst_type;
    const registry = pipeline_registry.getRegistryFromContext(ctx) orelse return null;
    return registry.getPipelineForOp(op, src_type);
}

pub fn getPipelineForUnaryElementwise(
    ctx: *graph.GraphComputeContext,
    op: ops.GgmlUnaryOp,
    src_type: ops.GgmlType,
    dst_type: ops.GgmlType,
) ?*pipeline.VkPipeline {
    const registry = pipeline_registry.getRegistryFromContext(ctx) orelse return null;
    return registry.getPipelineForUnaryElementwise(op, src_type, dst_type);
}

// ============================================================================
// Buffer Access Helpers
// ============================================================================

/// Get buffer from tensor using buffer context
pub fn getTensorBuffer(t: *const graph.GgmlTensor) ?*buffer.VkBuffer {
    if (buffer_context.getGlobalContext()) |ctx| {
        const mutable_t: *graph.GgmlTensor = @constCast(t);
        return ctx.getTensorBuffer(mutable_t);
    }
    return null;
}

fn invalidBufferInfo() vk.DescriptorBufferInfo {
    return .{ .buffer = .null_handle, .offset = 0, .range = 0 };
}

const CachedDescriptorEntry = struct {
    tensor: *const graph.GgmlTensor,
    info: vk.DescriptorBufferInfo,
};

const max_cached_descriptors = 64;
threadlocal var tls_desc_cache_dev: ?*device_mod.VkDevice = null;
threadlocal var tls_desc_buf_ctx: ?*buffer_context.BufferContext = null;
threadlocal var tls_desc_cache_len: usize = 0;
threadlocal var tls_desc_cache: [max_cached_descriptors]CachedDescriptorEntry = undefined;

/// Starts a dispatch-scoped descriptor-info cache for `dev` (disabled when `trace_buffers` is on).
/// `buf_ctx` is retained even with `trace_buffers` so deferred cross-device migrations can
/// resolve destination buffers allocated on `dev` before ownership switches.
pub fn beginBufferInfoCache(dev: *device_mod.VkDevice, buf_ctx: ?*buffer_context.BufferContext) void {
    tls_desc_cache_dev = if (dev.trace_buffers) null else dev;
    tls_desc_buf_ctx = buf_ctx;
    tls_desc_cache_len = 0;
}

/// Clears the dispatch-scoped descriptor-info cache (must be paired via `defer`).
pub fn resetBufferInfoCache() void {
    tls_desc_cache_dev = null;
    tls_desc_buf_ctx = null;
    tls_desc_cache_len = 0;
}

/// Stores a validated descriptor info resolved during hazard tracking for reuse inside op dispatch.
pub fn putBufferInfoCache(
    t: *const graph.GgmlTensor,
    dev: *device_mod.VkDevice,
    buf: *const buffer.VkBuffer,
    offset: u64,
) void {
    if (tls_desc_cache_dev != dev or tls_desc_cache_len >= max_cached_descriptors) return;
    if (buf.device == null or buf.device.? != dev) return;
    if (buf.buffer == .null_handle or buf.size == 0 or t.view_offs < 0 or offset >= buf.size) return;
    tls_desc_cache[tls_desc_cache_len] = .{
        .tensor = t,
        .info = .{
            .buffer = buf.buffer,
            .offset = offset,
            .range = vk.WHOLE_SIZE,
        },
    };
    tls_desc_cache_len += 1;
}

/// Get Vulkan buffer info for a tensor.
/// A VkBuffer can only be bound to a descriptor set created by its parent VkDevice.
/// Return an invalid sentinel so dispatch validation can fail before entering the driver.
pub fn getBufferInfo(t: *const graph.GgmlTensor, dev: *device_mod.VkDevice) vk.DescriptorBufferInfo {
    if (tls_desc_cache_dev == dev) {
        for (tls_desc_cache[0..tls_desc_cache_len]) |entry| {
            if (entry.tensor == t) return entry.info;
        }
    }
    const NameHelper = struct {
        fn slice(tensor: *const graph.GgmlTensor) []const u8 {
            const len = std.mem.indexOfScalar(u8, tensor.name[0..], 0) orelse tensor.name.len;
            return tensor.name[0..len];
        }
    };
    const mutable_t: *graph.GgmlTensor = @constCast(t);
    const active_loc: ?buffer_context.TensorBufferLocation = if (tls_desc_buf_ctx) |bctx| blk: {
        if (bctx.device.idx != dev.idx) break :blk null;
        const resolved = bctx.getTensorBufferAndOffset(mutable_t) orelse break :blk null;
        break :blk .{
            .device_idx = dev.idx,
            .buf = resolved.buf,
            .base_offset = resolved.offset,
        };
    } else null;
    const loc = active_loc orelse buffer_context.getTensorBufferLocation(mutable_t) orelse {
        std.log.err("Vulkan descriptor lookup: tensor='{s}' has no Vulkan owner; dispatch device={}", .{ NameHelper.slice(t), dev.idx });
        return invalidBufferInfo();
    };
    if (loc.device_idx != dev.idx) {
        std.log.err(
            "Vulkan descriptor lookup: tensor='{s}' belongs to device {}, dispatch uses device {}",
            .{ NameHelper.slice(t), loc.device_idx, dev.idx },
        );
        return invalidBufferInfo();
    }

    const buf = loc.buf;
    if (buf.device == null or buf.device.? != dev) {
        std.log.err(
            "Vulkan descriptor lookup: tensor='{s}' buffer device pointer does not match dispatch device {}",
            .{ NameHelper.slice(t), dev.idx },
        );
        return invalidBufferInfo();
    }
    if (buf.buffer == .null_handle or buf.size == 0 or t.view_offs < 0) {
        std.log.err(
            "Vulkan descriptor lookup: tensor='{s}' has invalid buffer/view on device {} (handle={x} size={} view_offs={})",
            .{ NameHelper.slice(t), dev.idx, buf.buffer, buf.size, t.view_offs },
        );
        return invalidBufferInfo();
    }

    const base_off: u64 = loc.base_offset;
    const view_off: u64 = @as(u64, @intCast(t.view_offs));
    if (view_off > std.math.maxInt(u64) - base_off) {
        std.log.err("Vulkan descriptor lookup: tensor='{s}' offset overflows on device {}", .{ NameHelper.slice(t), dev.idx });
        return invalidBufferInfo();
    }
    const offset: u64 = base_off + view_off;
    if (offset >= buf.size) {
        std.log.err(
            "Vulkan descriptor lookup: tensor='{s}' offset exceeds its buffer on device {} (offset={} size={})",
            .{ NameHelper.slice(t), dev.idx, offset, buf.size },
        );
        return invalidBufferInfo();
    }

    // DEBUG: Trace buffer info for logits tensors
    if (dev.trace_buffers and (t.dims[0] == 151936 or t.dims[1] == 151936)) {
        std.debug.print("DEBUG_BUFFER: dims=[{},{},{},{}] type={} buffer={} base_off={} view_off={} raw_off={} buffer_size={}\n", .{
            t.dims[0], t.dims[1],  t.dims[2], t.dims[3],
            t.type_,   buf.buffer, base_off,  view_off,
            offset,    buf.size,
        });
    }

    return vk.DescriptorBufferInfo{
        .buffer = buf.buffer,
        .offset = offset,
        .range = vk.WHOLE_SIZE,
    };
}

pub fn growScratchSize(prev: u64, needed: u64) u64 {
    if (needed == 0) return 0;
    const min_align: u64 = 4096;
    const large_align: u64 = 1024 * 1024;
    const roundUp = struct {
        fn call(val: u64, step: u64) u64 {
            if (val > std.math.maxInt(u64) - (step - 1)) return val;
            return std.mem.alignForward(u64, val, step);
        }
    }.call;

    const needed_aligned = roundUp(needed, if (needed >= large_align) large_align else min_align);
    if (prev == 0) return needed_aligned;
    const grown = prev +| (prev / 2);
    const target = @max(needed_aligned, grown);
    return roundUp(target, if (target >= large_align) large_align else min_align);
}

// ============================================================================
// Tests
// ============================================================================

test "growScratchSize grows geometrically and aligns buckets" {
    try std.testing.expectEqual(@as(u64, 0), growScratchSize(0, 0));
    try std.testing.expectEqual(@as(u64, 4096), growScratchSize(0, 128));
    try std.testing.expectEqual(@as(u64, 8192), growScratchSize(4096, 5000));
    try std.testing.expectEqual(@as(u64, 2 * 1024 * 1024), growScratchSize(1024 * 1024, 1024 * 1024 + 1));
    try std.testing.expectEqual(@as(u64, 4 * 1024 * 1024), growScratchSize(1024 * 1024, 3 * 1024 * 1024 + 5));
    try std.testing.expectEqual(@as(u64, 1024 * 1024), growScratchSize(0, 1024 * 1024));
    try std.testing.expectEqual(std.math.maxInt(u64), growScratchSize(1024 * 1024, std.math.maxInt(u64)));
}

test "getTypeSize" {
    try std.testing.expectEqual(@as(u32, 4), getTypeSize(.f32));
    try std.testing.expectEqual(@as(u32, 2), getTypeSize(.f16));
    try std.testing.expectEqual(@as(u32, 8), getTypeSize(.i64));
}

test "getTypeSize quantized formats" {
    try std.testing.expectEqual(@as(u32, 18), getTypeSize(.q4_0));
    try std.testing.expectEqual(@as(u32, 36), getTypeSize(.q8_1));
    try std.testing.expectEqual(@as(u32, 144), getTypeSize(.q4_k));
    try std.testing.expectEqual(@as(u32, 176), getTypeSize(.q5_k));
    try std.testing.expectEqual(@as(u32, 210), getTypeSize(.q6_k));
    try std.testing.expectEqual(@as(u32, 292), getTypeSize(.q8_k));
    try std.testing.expectEqual(@as(u32, 18), getTypeSize(.iq4_nl));
    try std.testing.expectEqual(@as(u32, 136), getTypeSize(.iq4_xs));
    try std.testing.expectEqual(@as(u32, 17), getTypeSize(.mxfp4));
    try std.testing.expectEqual(@as(u32, 0), getTypeSize(.q4_0_4_4));
    try std.testing.expectEqual(@as(u32, 0), getTypeSize(.count));
}

test "calcStandardElements" {
    const e1 = calcStandardElements(100);
    try std.testing.expectEqual(@as(u32, 100), e1[0]);
    try std.testing.expectEqual(@as(u32, 1), e1[1]);

    const e2 = calcStandardElements(1000);
    try std.testing.expectEqual(@as(u32, 512), e2[0]);
    try std.testing.expectEqual(@as(u32, 2), e2[1]);

    const e3 = calcStandardElements(1000000);
    try std.testing.expectEqual(@as(u32, 512), e3[0]);
    try std.testing.expectEqual(@as(u32, 512), e3[1]);
}

test "packBinaryMisalign" {
    try std.testing.expectEqual(@as(u32, 0x12345678), try packBinaryMisalign(0x1234, 0x56, 0x78));
    try std.testing.expectError(OpError.InvalidTensor, packBinaryMisalign(0x1_0000, 0, 0));
    try std.testing.expectError(OpError.InvalidTensor, packBinaryMisalign(0, 0x100, 0));
    try std.testing.expectError(OpError.InvalidTensor, packBinaryMisalign(0, 0, 0x100));
}

test "packUnaryMisalign" {
    try std.testing.expectEqual(@as(u32, 0x12345678), try packUnaryMisalign(0x1234, 0x5678));
    try std.testing.expectError(OpError.InvalidTensor, packUnaryMisalign(0x1_0000, 0));
    try std.testing.expectError(OpError.InvalidTensor, packUnaryMisalign(0, 0x1_0000));
}

test "minStorageAlignBytes normalizes zero and one" {
    var dev = device_mod.VkDevice.init(std.testing.allocator, 0);
    dev.properties = std.mem.zeroes(vk.PhysicalDeviceProperties);

    dev.properties.limits.min_storage_buffer_offset_alignment = 0;
    try std.testing.expectEqual(@as(u64, 1), minStorageAlignBytes(&dev));

    dev.properties.limits.min_storage_buffer_offset_alignment = 1;
    try std.testing.expectEqual(@as(u64, 1), minStorageAlignBytes(&dev));

    dev.properties.limits.min_storage_buffer_offset_alignment = 256;
    try std.testing.expectEqual(@as(u64, 256), minStorageAlignBytes(&dev));
}

test "initBinaryPushConstants" {
    var src0 = graph.GgmlTensor{
        .dims = .{ 128, 64, 1, 1 },
        .strides = .{ 4, 512, 32768, 32768 },
        .type_ = .F32,
        .buffer = null,
        .op = .NONE,
        .op_params = @as([16]i32, @splat(0)),
        .flags = 0,
        .src = @as([10]?*graph.GgmlTensor, @splat(null)),
        .view_src = null,
        .view_offs = 0,
        .data = null,
        .name = @as([64]u8, @splat(0)),
        .extra = null,
        .padding = @as([8]u8, @splat(0)),
    };
    var src1 = graph.GgmlTensor{
        .dims = .{ 128, 64, 1, 1 },
        .strides = .{ 4, 512, 32768, 32768 },
        .type_ = .F32,
        .buffer = null,
        .op = .NONE,
        .op_params = @as([16]i32, @splat(0)),
        .flags = 0,
        .src = @as([10]?*graph.GgmlTensor, @splat(null)),
        .view_src = null,
        .view_offs = 0,
        .data = null,
        .name = @as([64]u8, @splat(0)),
        .extra = null,
        .padding = @as([8]u8, @splat(0)),
    };
    var dst = graph.GgmlTensor{
        .dims = .{ 128, 64, 1, 1 },
        .strides = .{ 4, 512, 32768, 32768 },
        .type_ = .F32,
        .buffer = null,
        .op = .NONE,
        .op_params = @as([16]i32, @splat(0)),
        .flags = 0,
        .src = @as([10]?*graph.GgmlTensor, @splat(null)),
        .view_src = null,
        .view_offs = 0,
        .data = null,
        .name = @as([64]u8, @splat(0)),
        .extra = null,
        .padding = @as([8]u8, @splat(0)),
    };

    const pc = initBinaryPushConstants(&src0, &src1, &dst);
    try std.testing.expectEqual(@as(u32, 128 * 64), pc.ne);
    try std.testing.expectEqual(@as(u32, 128), pc.ne00);
    try std.testing.expectEqual(@as(u32, 64), pc.ne01);
}
