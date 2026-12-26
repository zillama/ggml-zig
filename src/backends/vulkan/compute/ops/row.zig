// Row Operation Implementations
//
// get_rows, set_rows
//
// Refactor: moved row dispatchers from `src/ggml/backends/vulkan/compute/op_impl.zig` -> `src/ggml/backends/vulkan/compute/ops/row.zig`
// Reason: isolate row-based ops and shrink `op_impl.zig` for incremental extraction.
// Diff: no functional changes; code moved and now uses `ops/helpers.zig` utilities.

const std = @import("std");
const h = @import("helpers.zig");

const graph = h.graph;
const env = h.env;
const buffer = h.buffer;
const buffer_context = h.buffer_context;
const context_mod = h.context_mod;
const push_constants = h.push_constants;
const OpError = h.OpError;

const toVkType = h.toVkType;
const tensorNElements = h.tensorNElements;
const getTypeSize = h.getTypeSize;
const strideInElements = h.strideInElements;
const calcStandardElements = h.calcStandardElements;
const getPipelineForGetRows = h.getPipelineForGetRows;
const getPipelineForSetRows = h.getPipelineForSetRows;
const getBufferInfo = h.getBufferInfo;
const minStorageAlignBytes = h.minStorageAlignBytes;
const opDispatchF32 = h.opDispatchF32;
const opDispatchBinaryPc = h.opDispatchBinaryPc;
const ensureSparseDstClearedOnce = h.ensureSparseDstClearedOnce;

pub const GetRowsScratchStats = struct {
    scratch_s1_host_upload_calls: u64 = 0,
    scratch_s1_host_upload_bytes: u64 = 0,
    scratch_s1_device_copy_calls: u64 = 0,
    scratch_s1_device_copy_bytes: u64 = 0,
    scratch_dst_copyback_calls: u64 = 0,
    scratch_dst_copyback_bytes: u64 = 0,
};

var get_rows_scratch_stats: GetRowsScratchStats = .{};

pub fn resetGetRowsScratchStats() void {
    get_rows_scratch_stats = .{};
}

pub fn snapshotGetRowsScratchStats() GetRowsScratchStats {
    return get_rows_scratch_stats;
}

fn recordGetRowsScratchS1HostUpload(bytes: u64) void {
    get_rows_scratch_stats.scratch_s1_host_upload_calls += 1;
    get_rows_scratch_stats.scratch_s1_host_upload_bytes += bytes;
}

fn recordGetRowsScratchS1DeviceCopy(bytes: u64) void {
    get_rows_scratch_stats.scratch_s1_device_copy_calls += 1;
    get_rows_scratch_stats.scratch_s1_device_copy_bytes += bytes;
}

fn recordGetRowsScratchDstCopyback(bytes: u64) void {
    get_rows_scratch_stats.scratch_dst_copyback_calls += 1;
    get_rows_scratch_stats.scratch_dst_copyback_bytes += bytes;
}

fn calcSetRowsDispatchElements(ne: u64) [3]u32 {
    // `copy_to_quant.comp` handles SET_ROWS with local_size_x = 512 and flattens
    // workgroups as `(z * 262144 + y * 512 + x) * 512 + local_id`.
    //
    // That means the dispatch decomposition must happen in units of 512-thread
    // workgroups, not raw elements. Reusing `calcStandardElements(ne)` incorrectly
    // starts advancing `y` after 512 elements, which skips later rows for wide
    // multi-index writes (the second row begins at flat offset 1024 in the KV case).
    //
    // The SET_ROWS pipelines use `wg_denoms[0] = 512`, matching `copy_to_quant.comp`.
    const groups = std.math.divCeil(u64, ne, 512) catch 1;

    if (groups > 262144) {
        const z = std.math.divCeil(u64, groups, 262144) catch 1;
        return .{ 512 * 512, 512, @intCast(z) };
    }

    if (groups > 512) {
        const y = std.math.divCeil(u64, groups, 512) catch 1;
        return .{ 512 * 512, @intCast(y), 1 };
    }

    return .{ @intCast(groups * 512), 1, 1 };
}

test "calcSetRowsDispatchElements aligns directly to wg_denoms=512" {
    try std.testing.expectEqual([3]u32{ 1024, 1, 1 }, calcSetRowsDispatchElements(1024));
    try std.testing.expectEqual([3]u32{ 512 * 512, 2, 1 }, calcSetRowsDispatchElements(513 * 512));
    try std.testing.expectEqual([3]u32{ 512 * 512, 512, 2 }, calcSetRowsDispatchElements(262145 * 512));
}

/// Dispatch get_rows operation
pub fn dispatchGetRows(
    ctx: *graph.GraphComputeContext,
    src0: ?*graph.GgmlTensor,
    src1: ?*graph.GgmlTensor,
    dst: *graph.GgmlTensor,
) OpError!void {
    const s0 = src0 orelse return OpError.InvalidTensor;
    const s1 = src1 orelse return OpError.InvalidTensor;

    // GET_ROWS kernels do not apply vendor misalign offsets helpers.
    // Ported constraint from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `ggml_vk_get_rows`
    // Vendor requires descriptor offsets to satisfy minStorageBufferOffsetAlignment.
    // Our tensors can be views with non-aligned `view_offs`, which is undefined behavior on Vulkan.
    // We therefore copy misaligned small buffers (indices and/or dst) into aligned scratch buffers.
    const dev = ctx.device orelse return OpError.NoDevice;

    const src0_type_size = getTypeSize(toVkType(s0.type_));
    const src1_type_size = getTypeSize(toVkType(s1.type_));
    const dst_type_size = getTypeSize(toVkType(dst.type_));

    // Debug trace for GET_ROWS
    if (ctx.trace.trace_getrows) {
        std.debug.print("[GET_ROWS] src0 type={s} dims=[{},{},{},{}] strides=[{},{},{},{}]\n", .{
            @tagName(s0.type_), s0.dims[0],    s0.dims[1],    s0.dims[2],    s0.dims[3],
            s0.strides[0],      s0.strides[1], s0.strides[2], s0.strides[3],
        });
        std.debug.print("[GET_ROWS] src0_type_size={} nb01_computed={}\n", .{
            src0_type_size, strideInElements(s0.strides[1], src0_type_size),
        });
        std.debug.print("[GET_ROWS] src1 type={s} dims=[{},{},{},{}] strides=[{},{},{},{}]\n", .{
            @tagName(s1.type_), s1.dims[0],    s1.dims[1],    s1.dims[2],    s1.dims[3],
            s1.strides[0],      s1.strides[1], s1.strides[2], s1.strides[3],
        });
        std.debug.print("[GET_ROWS] src1_type_size={} nb10={} nb11={} nb12={}\n", .{
            src1_type_size,
            strideInElements(s1.strides[0], src1_type_size),
            strideInElements(s1.strides[1], src1_type_size),
            strideInElements(s1.strides[2], src1_type_size),
        });
        std.debug.print("[GET_ROWS] dst type={s} dims=[{},{},{},{}] strides=[{},{},{},{}]\n", .{
            @tagName(dst.type_), dst.dims[0],    dst.dims[1],    dst.dims[2],    dst.dims[3],
            dst.strides[0],      dst.strides[1], dst.strides[2], dst.strides[3],
        });
        std.debug.print("[GET_ROWS] PUSH_CONSTANTS: ne={} ne00={} ne01={} ne02={} ne03={}\n", .{
            @as(u32, @intCast(tensorNElements(s0))),
            @as(u32, @intCast(s0.dims[0])),
            @as(u32, @intCast(s0.dims[1])),
            @as(u32, @intCast(s0.dims[2])),
            @as(u32, @intCast(s0.dims[3])),
        });
        std.debug.print("[GET_ROWS] PUSH_CONSTANTS: nb00={} nb01={} nb02={} nb03={}\n", .{
            strideInElements(s0.strides[0], src0_type_size),
            strideInElements(s0.strides[1], src0_type_size),
            strideInElements(s0.strides[2], src0_type_size),
            strideInElements(s0.strides[3], src0_type_size),
        });
        std.debug.print("[GET_ROWS] PUSH_CONSTANTS: ne10={} ne11={} ne12={} ne13={}\n", .{
            @as(u32, @intCast(s1.dims[0])),
            @as(u32, @intCast(s1.dims[1])),
            @as(u32, @intCast(s1.dims[2])),
            @as(u32, @intCast(s1.dims[3])),
        });
        std.debug.print("[GET_ROWS] PUSH_CONSTANTS: nb10={} nb11={} nb12={} nb13={}\n", .{
            strideInElements(s1.strides[0], src1_type_size),
            strideInElements(s1.strides[1], src1_type_size),
            strideInElements(s1.strides[2], src1_type_size),
            strideInElements(s1.strides[3], src1_type_size),
        });
        std.debug.print("[GET_ROWS] PUSH_CONSTANTS: ne20={} ne21={} ne22={} ne23={}\n", .{
            @as(u32, @intCast(dst.dims[0])),
            @as(u32, @intCast(dst.dims[1])),
            @as(u32, @intCast(dst.dims[2])),
            @as(u32, @intCast(dst.dims[3])),
        });
        std.debug.print("[GET_ROWS] PUSH_CONSTANTS: nb20={} nb21={} nb22={} nb23={}\n", .{
            strideInElements(dst.strides[0], dst_type_size),
            strideInElements(dst.strides[1], dst_type_size),
            strideInElements(dst.strides[2], dst_type_size),
            strideInElements(dst.strides[3], dst_type_size),
        });
        // Trace src1 buffer binding - this is the token index buffer
        if (buffer_context.getGlobalContext()) |buf_ctx| {
            if (buf_ctx.getTensorBuffer(s1)) |buf| {
                const base_off = buf_ctx.getTensorOffset(s1);
                std.debug.print("[GET_ROWS] src1 buffer: handle={x} base_off={} view_offs={}\n", .{
                    @backingInt(buf.buffer), base_off, s1.view_offs,
                });
                // Try to read and print ALL token indices from host data
                if (s1.data) |data_ptr| {
                    const n_tokens: usize = @intCast(s1.dims[0]);
                    std.debug.print("[GET_ROWS] src1 host data ALL {} tokens: ", .{n_tokens});
                    const tokens: [*]const i32 = @ptrCast(@alignCast(data_ptr));
                    for (0..n_tokens) |i| {
                        std.debug.print("{} ", .{tokens[i]});
                    }
                    std.debug.print("\n", .{});
                }
            } else {
                std.debug.print("[GET_ROWS] WARNING: src1 has no GPU buffer!\n", .{});
            }
        }
    }

    var pc = push_constants.OpBinaryPushConstants{
        .ne = @intCast(tensorNElements(s0)),
        .ne00 = @intCast(s0.dims[0]),
        .ne01 = @intCast(s0.dims[1]),
        .ne02 = @intCast(s0.dims[2]),
        .ne03 = @intCast(s0.dims[3]),
        .nb00 = strideInElements(s0.strides[0], src0_type_size),
        .nb01 = strideInElements(s0.strides[1], src0_type_size),
        .nb02 = strideInElements(s0.strides[2], src0_type_size),
        .nb03 = strideInElements(s0.strides[3], src0_type_size),
        .ne10 = @intCast(s1.dims[0]),
        .ne11 = @intCast(s1.dims[1]),
        .ne12 = @intCast(s1.dims[2]),
        .ne13 = @intCast(s1.dims[3]),
        .nb10 = strideInElements(s1.strides[0], src1_type_size),
        .nb11 = strideInElements(s1.strides[1], src1_type_size),
        .nb12 = strideInElements(s1.strides[2], src1_type_size),
        .nb13 = strideInElements(s1.strides[3], src1_type_size),
        .ne20 = @intCast(dst.dims[0]),
        .ne21 = @intCast(dst.dims[1]),
        .ne22 = @intCast(dst.dims[2]),
        .ne23 = @intCast(dst.dims[3]),
        .nb20 = strideInElements(dst.strides[0], dst_type_size),
        .nb21 = strideInElements(dst.strides[1], dst_type_size),
        .nb22 = strideInElements(dst.strides[2], dst_type_size),
        .nb23 = strideInElements(dst.strides[3], dst_type_size),
        // .d_offset = 0,  // TODO: Field not in vendor struct
        .param1 = 0.0,
        .param2 = 0.0,
        .param3 = 0,
    };

    // Match vendor dispatch geometry:
    // elements = { ne00, ne10, ne11*ne12 }
    const ne00: u64 = @intCast(s0.dims[0]);
    const ne10: u64 = @intCast(s1.dims[0]);
    const ne11: u64 = @intCast(s1.dims[1]);
    const ne12: u64 = @intCast(s1.dims[2]);
    const elements: [3]u32 = .{ @intCast(ne00), @intCast(ne10), @intCast(ne11 * ne12) };

    if (ctx.trace.trace_getrows) {
        std.debug.print("[GET_ROWS_LOOKUP] src_type={s} dst_type={s}\n", .{
            @tagName(s0.type_), @tagName(dst.type_),
        });
        std.debug.print("[GET_ROWS_DISPATCH] Dispatching with elements=[{}, {}, {}]\n", .{ elements[0], elements[1], elements[2] });

        // Calculate where columns 1 and 3 should be written
        const n_embd: u64 = @intCast(dst.dims[0]);
        const col1_elem_offset = 1 * n_embd;
        const col3_elem_offset = 3 * n_embd;
        std.debug.print("[GET_ROWS_OFFSETS] Column 1 should write at element offset {} (byte {})\n", .{ col1_elem_offset, col1_elem_offset * 4 });
        std.debug.print("[GET_ROWS_OFFSETS] Column 3 should write at element offset {} (byte {})\n", .{ col3_elem_offset, col3_elem_offset * 4 });
    }

    const pip = getPipelineForGetRows(ctx, toVkType(s0.type_), toVkType(dst.type_)) orelse {
        std.debug.print("ERROR: No GET_ROWS pipeline for src_type={s} dst_type={s}\n", .{
            @tagName(s0.type_), @tagName(dst.type_),
        });
        return OpError.NoPipeline;
    };

    // DEBUG: Show which pipeline is being used
    if (ctx.trace.trace_getrows) {
        std.debug.print("[GET_ROWS] Pipeline selected: '{s}'\n", .{pip.name});
        std.debug.print("[GET_ROWS] dispatch elements: [{d}, {d}, {d}]\n", .{ elements[0], elements[1], elements[2] });
        // Print descriptor buffer info
        if (buffer_context.getGlobalContext()) |buf_ctx| {
            if (buf_ctx.getTensorBuffer(s0)) |buf0| {
                const off0 = buf_ctx.getTensorOffset(s0);
                std.debug.print("[GET_ROWS] desc[0] src0: buf={x} off={d} view_offs={d} desc_off={d}\n", .{
                    @backingInt(buf0.buffer), off0, s0.view_offs, off0 + @as(u64, @intCast(s0.view_offs)),
                });
            }
            if (buf_ctx.getTensorBuffer(s1)) |buf1| {
                const off1 = buf_ctx.getTensorOffset(s1);
                std.debug.print("[GET_ROWS] desc[1] src1: buf={x} off={d} view_offs={d} desc_off={d}\n", .{
                    @backingInt(buf1.buffer), off1, s1.view_offs, off1 + @as(u64, @intCast(s1.view_offs)),
                });
            }
            if (buf_ctx.getTensorBuffer(dst)) |buf2| {
                const off2 = buf_ctx.getTensorOffset(dst);
                std.debug.print("[GET_ROWS] desc[2] dst: buf={x} off={d} view_offs={d} desc_off={d}\n", .{
                    @backingInt(buf2.buffer), off2, dst.view_offs, off2 + @as(u64, @intCast(dst.view_offs)),
                });
            }
        }
    }

    const global_buf_ctx = buffer_context.getGlobalContext();
    var effective_s1: *graph.GgmlTensor = s1;
    var effective_dst: *graph.GgmlTensor = dst;

    var scratch_s1: graph.GgmlTensor = undefined;
    var scratch_dst: graph.GgmlTensor = undefined;
    var scratch_s1_buf: ?*buffer.VkBuffer = null;
    var scratch_dst_buf: ?*buffer.VkBuffer = null;

    var dst_copy_back: struct {
        buf: ?*buffer.VkBuffer = null,
        offset: u64 = 0,
        size: u64 = 0,
    } = .{};
    var resolved_infos: ?[3]vk.DescriptorBufferInfo = null;

    defer if (global_buf_ctx) |buf_ctx| {
        if (scratch_dst_buf != null) buf_ctx.deferFreeTensorBuffer(&scratch_dst);
        if (scratch_s1_buf != null) buf_ctx.deferFreeTensorBuffer(&scratch_s1);
    };

    if (global_buf_ctx) |buf_ctx| {
        const alignment_bytes = minStorageAlignBytes(dev);
        if (!std.math.isPowerOfTwo(alignment_bytes)) return OpError.InvalidTensor;
        const align_mask = alignment_bytes - 1;

        const info0 = getBufferInfo(s0, dev);
        const info1 = getBufferInfo(s1, dev);
        const info2 = getBufferInfo(dst, dev);
        if (info0.buffer == .null_handle or info1.buffer == .null_handle or info2.buffer == .null_handle) {
            return OpError.InvalidTensor;
        }
        resolved_infos = .{ info0, info1, info2 };

        // Avoid doing a huge scratch copy for the embedding weights: treat misalignment as an error.
        if (alignment_bytes != 1 and (info0.offset & align_mask) != 0) {
            return OpError.InvalidTensor;
        }

        const s1_type = toVkType(s1.type_);
        const dst_type = toVkType(dst.type_);
        if (s1_type.isQuantized() or dst_type.isQuantized()) {
            return OpError.InvalidType;
        }

        const s1_bytes: u64 = tensorNElements(s1) * @as(u64, src1_type_size);
        const dst_bytes: u64 = tensorNElements(dst) * @as(u64, dst_type_size);

        // Scratch-copy indices if their effective offset is misaligned.
        if (alignment_bytes != 1 and (info1.offset & align_mask) != 0) {
            scratch_s1 = s1.*;
            scratch_s1.view_src = null;
            scratch_s1.view_offs = 0;
            scratch_s1.buffer = null;

            // Prefer host upload when available (token indices almost always originate on CPU).
            // This avoids relying on implicit visibility between transfer and compute queues.
            if (s1.data) |src_ptr| {
                // Write directly to recyclable scratch so stack `&scratch_s1` never enters `uploaded_params`/`tensor_owner`.
                scratch_s1.data = null;
                recordGetRowsScratchS1HostUpload(s1_bytes);
                scratch_s1_buf = buf_ctx.allocateScratchForTensor(&scratch_s1) catch |err| return h.logAndMapAllocError("get_rows.scratch_s1_alloc", err);
                buffer.bufferWrite(scratch_s1_buf.?, 0, @ptrCast(src_ptr), s1_bytes) catch |err| return h.logAndMapSyncError("get_rows.scratch_s1_upload", err);
            } else {
                scratch_s1.data = null;
                recordGetRowsScratchS1DeviceCopy(s1_bytes);
                scratch_s1_buf = buf_ctx.allocateScratchForTensor(&scratch_s1) catch |err| return h.logAndMapAllocError("get_rows.scratch_s1_alloc", err);
                const src1_buf = buf_ctx.getTensorBuffer(s1) orelse return OpError.InvalidTensor;
                buffer.bufferCopy(scratch_s1_buf.?, 0, src1_buf, info1.offset, s1_bytes) catch |err| return h.logAndMapSyncError("get_rows.copy_s1_scratch", err);
            }
            effective_s1 = &scratch_s1;
        }

        // Scratch-copy dst if its effective offset is misaligned.
        if (alignment_bytes != 1 and (info2.offset & align_mask) != 0) {
            scratch_dst = dst.*;
            scratch_dst.view_src = null;
            scratch_dst.view_offs = 0;
            scratch_dst.buffer = null;
            scratch_dst.data = null;

            scratch_dst_buf = buf_ctx.allocateScratchForTensor(&scratch_dst) catch |err| return h.logAndMapAllocError("get_rows.scratch_dst_alloc", err);
            effective_dst = &scratch_dst;

            dst_copy_back.buf = buf_ctx.getTensorBuffer(dst) orelse return OpError.InvalidTensor;
            dst_copy_back.offset = info2.offset;
            dst_copy_back.size = dst_bytes;
            recordGetRowsScratchDstCopyback(dst_bytes);
        }
    }

    const pc_bytes = std.mem.asBytes(&pc);
    if (resolved_infos) |infos| {
        const eff_info1 = if (scratch_s1_buf == null) infos[1] else getBufferInfo(effective_s1, dev);
        const eff_info2 = if (scratch_dst_buf == null) infos[2] else getBufferInfo(effective_dst, dev);
        if (infos[0].buffer == .null_handle or eff_info1.buffer == .null_handle or eff_info2.buffer == .null_handle) {
            return OpError.InvalidTensor;
        }
        try h.opDispatchInfos(ctx, pip, &.{ infos[0], eff_info1, eff_info2 }, pc_bytes, elements);
    } else {
        try opDispatchF32(ctx, pip, s0, effective_s1, effective_dst, pc_bytes, elements);
    }

    // Copy-back after dispatch has completed (deferred frees run on function exit).
    if (scratch_dst_buf != null) {
        buffer.bufferCopy(dst_copy_back.buf.?, dst_copy_back.offset, scratch_dst_buf.?, 0, dst_copy_back.size) catch |err| return h.logAndMapSyncError("get_rows.copy_dst_back", err);
    }

    // DEBUG: Trace GET_ROWS output
    const trace_post_getrows = struct {
        var count: u32 = 0;
    };
    if (trace_post_getrows.count < 10 and ctx.trace.trace_getrows) {
        trace_post_getrows.count += 1;
        // IMPORTANT: opDispatchF32() records into the currently-active submission command buffer.
        // A bare deviceWaitIdle() does not cause recorded-but-unsubmitted work to execute.
        // For this debug-only trace, flush the current submission so the shader has run.
        const trace_dev = ctx.device orelse return OpError.NoDevice;
        const vkd = trace_dev.vkd orelse return OpError.NoDevice;
        const compute_ctx = ctx.compute_ctx orelse return OpError.NoDevice;
        context_mod.ctx_end(compute_ctx, vkd) catch |err| return h.logAndMapSyncError("get_rows.trace.ctx_end", err);
        // Match the normal backend submit path: apply deferred staging memcpys/memsets
        // before submitting the command buffer.
        context_mod.execute_staging_inputs(compute_ctx);
        context_mod.submit(compute_ctx, .null_handle, vkd, trace_dev.compute_queue.queue) catch |err| return h.logAndMapSyncError("get_rows.trace.submit", err);
        context_mod.deviceWaitIdleSerializedWithMutex(&trace_dev.queue_api_mutex, vkd, trace_dev.device) catch |err| return h.logAndMapSyncError("get_rows.trace.deviceWaitIdle", err);

        // Resume recording for subsequent ops.
        context_mod.ctx_begin(compute_ctx, trace_dev.device, vkd) catch |err| return h.logAndMapSyncError("get_rows.trace.ctx_begin", err);
        context_mod.sync_buffers(null, compute_ctx, false, vkd) catch |err| return h.logAndMapSyncError("get_rows.trace.sync_buffers", err);

        // First check src0 (embedding table) buffer
        if (buffer_context.getGlobalContext()) |buf_ctx| {
            if (buf_ctx.getTensorBuffer(s0)) |buf| {
                const s0_offset = buf_ctx.getTensorOffset(s0);
                std.debug.print("[POST_GET_ROWS] src0 buffer: handle={x} offset={d} size={d} host_visible={}\n", .{
                    @backingInt(buf.buffer), s0_offset, buf.size, buf.isHostVisible(),
                });

                // If possible, compare the first bytes of the selected row on GPU vs host.
                // This helps distinguish an upload/copy issue from a shader indexing issue.
                if (trace_post_getrows.count <= 10) {
                    // Token index will be printed below; we attempt a best-effort readback once available.
                }
            } else {
                std.debug.print("[POST_GET_ROWS] WARNING: src0 has NO GPU buffer!\n", .{});
            }
        }

        // Check src1 (token indices) buffer
        if (buffer_context.getGlobalContext()) |buf_ctx| {
            if (buf_ctx.getTensorBuffer(s1)) |buf| {
                const s1_offset = getBufferInfo(s1, trace_dev).offset;
                std.debug.print("[POST_GET_ROWS] src1 buffer: handle={x} offset={d} size={d} host_visible={}\n", .{
                    @backingInt(buf.buffer), s1_offset, buf.size, buf.isHostVisible(),
                });
                // Try to read token index from buffer
                var readback_idx: [4]u8 align(4) = undefined;
                buffer.bufferRead(buf, s1_offset, &readback_idx, 4) catch |err| {
                    std.debug.print("[POST_GET_ROWS] Failed to read src1 buffer: {}\n", .{err});
                    return OpError.SyncFailed;
                };
                const token_idx: *const i32 = @ptrCast(&readback_idx);
                std.debug.print("[POST_GET_ROWS] src1 token index from GPU: {d}\n", .{token_idx.*});

                // CPU reference for the first few dst elements (Q4_K -> f32 embedding rows)
                // using the same packed-16 dequant bit logic as the shader.
                if (s0.type_ == .Q4_K and token_idx.* >= 0 and s0.data != null) {
                    const BlockQ4K = @import("../../../../types.zig").BlockQ4_K;

                    const Q4K = struct {
                        fn dequantElement(block: *const BlockQ4K, idx: u32) f32 {
                            // Mirrors `dequantFuncQ4_K` in
                            // src/ggml/backends/vulkan/pipeline/shaders/src/dequant_funcs_cm2.glsl
                            const d_base: f32 = @as(f32, @floatCast(block.d));
                            const dmin_base: f32 = @as(f32, @floatCast(block.dmin));

                            const scale0: u32 = std.mem.readInt(u32, block.scales[0..4], .little);
                            const scale4: u32 = std.mem.readInt(u32, block.scales[4..8], .little);
                            const scale8: u32 = std.mem.readInt(u32, block.scales[8..12], .little);

                            const is: u32 = (idx & 0xE0) >> 5;
                            const sc_lo: u32 = scale0;
                            const mb_lo: u32 = scale4;
                            const sc_hi: u32 = (scale8 & 0x0F0F0F0F) | ((scale0 & 0xC0C0C0C0) >> 2);
                            const mb_hi: u32 = ((scale8 & 0xF0F0F0F0) >> 4) | ((scale4 & 0xC0C0C0C0) >> 2);

                            var sc: u32 = if (is < 4) sc_lo else sc_hi;
                            var mbyte: u32 = if (is < 4) mb_lo else mb_hi;
                            const sh: u5 = @intCast(8 * (is & 3));
                            sc = (sc >> sh) & 0x3F;
                            mbyte = (mbyte >> sh) & 0x3F;

                            const d: f32 = d_base * @as(f32, @floatFromInt(sc));
                            const m: f32 = dmin_base * @as(f32, @floatFromInt(mbyte));

                            const b: u32 = (idx & 0x20) >> 5;
                            const q_idx: u32 = ((idx & 0xC0) >> 2) + ((idx & 0x1E) >> 1);
                            const q_bytes = block.qs[@as(usize, @intCast(q_idx)) * 2 ..][0..2];
                            const q16: u32 = @as(u32, std.mem.readInt(u16, q_bytes, .little));
                            const qshift: u5 = @intCast(b * 4 + 8 * (idx & 1));
                            const q: u32 = (q16 >> qshift) & 0xF;

                            return d * @as(f32, @floatFromInt(q)) - m;
                        }
                    };

                    const tid_u64: u64 = @as(u64, @intCast(token_idx.*));
                    const row_bytes_u64: u64 = @as(u64, @intCast(s0.strides[1]));
                    const host_base = @as([*]const u8, @ptrCast(s0.data.?));
                    const row_start: usize = @intCast(tid_u64 * row_bytes_u64);

                    // First block holds indices 0..255.
                    if (row_bytes_u64 >= @sizeOf(BlockQ4K)) {
                        const blk_bytes = host_base[row_start .. row_start + @sizeOf(BlockQ4K)];
                        const blk: BlockQ4K = std.mem.bytesToValue(BlockQ4K, blk_bytes);
                        std.debug.print(
                            "[POST_GET_ROWS] cpu_ref dst[0..3]: [{d:.6}, {d:.6}, {d:.6}, {d:.6}]\n",
                            .{ Q4K.dequantElement(&blk, 0), Q4K.dequantElement(&blk, 1), Q4K.dequantElement(&blk, 2), Q4K.dequantElement(&blk, 3) },
                        );
                    }
                }

                // Read back the first 16 bytes of the embedding row corresponding to this token.
                if (token_idx.* >= 0) {
                    const tid_u64: u64 = @as(u64, @intCast(token_idx.*));
                    const row_bytes_u64: u64 = @as(u64, @intCast(s0.strides[1]));

                    // GPU-side bytes.
                    if (buffer_context.getGlobalContext()) |buf_ctx0| {
                        if (buf_ctx0.getTensorBuffer(s0)) |buf0| {
                            const s0_off = getBufferInfo(s0, trace_dev).offset;
                            const row_off = s0_off + tid_u64 * row_bytes_u64;
                            var row_bytes: [16]u8 = undefined;
                            buffer.bufferRead(buf0, row_off, &row_bytes, row_bytes.len) catch |err| {
                                std.debug.print("[POST_GET_ROWS] src0 row bytes (GPU) readback failed: {s}\n", .{@errorName(err)});
                                return OpError.SyncFailed;
                            };
                            std.debug.print("[POST_GET_ROWS] src0 row bytes (GPU) tid={d} off={d}: {x} {x} {x} {x} {x} {x} {x} {x} {x} {x} {x} {x} {x} {x} {x} {x}\n", .{
                                token_idx.*,   row_off,
                                row_bytes[0],  row_bytes[1],
                                row_bytes[2],  row_bytes[3],
                                row_bytes[4],  row_bytes[5],
                                row_bytes[6],  row_bytes[7],
                                row_bytes[8],  row_bytes[9],
                                row_bytes[10], row_bytes[11],
                                row_bytes[12], row_bytes[13],
                                row_bytes[14], row_bytes[15],
                            });
                        }
                    }

                    // Host-side bytes (if present).
                    if (s0.data) |host_ptr| {
                        const host = @as([*]const u8, @ptrCast(host_ptr));
                        const host_row_off: usize = @intCast(@as(u64, @intCast(token_idx.*)) * row_bytes_u64);
                        std.debug.print("[POST_GET_ROWS] src0 row bytes (HOST) tid={d} off={d}: {x} {x} {x} {x} {x} {x} {x} {x} {x} {x} {x} {x} {x} {x} {x} {x}\n", .{
                            token_idx.*,             host_row_off,
                            host[host_row_off + 0],  host[host_row_off + 1],
                            host[host_row_off + 2],  host[host_row_off + 3],
                            host[host_row_off + 4],  host[host_row_off + 5],
                            host[host_row_off + 6],  host[host_row_off + 7],
                            host[host_row_off + 8],  host[host_row_off + 9],
                            host[host_row_off + 10], host[host_row_off + 11],
                            host[host_row_off + 12], host[host_row_off + 13],
                            host[host_row_off + 14], host[host_row_off + 15],
                        });
                    }
                }
            } else {
                std.debug.print("[POST_GET_ROWS] WARNING: src1 has NO GPU buffer!\n", .{});
            }
        }

        // Read dst buffer
        if (buffer_context.getGlobalContext()) |buf_ctx| {
            if (buf_ctx.getTensorBuffer(dst)) |buf| {
                const offset = getBufferInfo(dst, trace_dev).offset;
                var readback: [16]u8 align(4) = undefined;
                buffer.bufferRead(buf, offset, &readback, 16) catch |err| {
                    std.debug.print("[POST_GET_ROWS] Failed to read dst buffer: {s}\n", .{@errorName(err)});
                    return OpError.SyncFailed;
                };
                const floats: *const [4]f32 = @ptrCast(&readback);
                std.debug.print("[POST_GET_ROWS] dst output: [{d:.6}, {d:.6}, {d:.6}, {d:.6}]\n", .{
                    floats[0], floats[1], floats[2], floats[3],
                });
            }
        }
    }
}

/// Dispatch set_rows operation
pub fn dispatchSetRows(
    ctx: *graph.GraphComputeContext,
    src0: ?*graph.GgmlTensor,
    src1: ?*graph.GgmlTensor,
    dst: *graph.GgmlTensor,
) OpError!void {
    const s0 = src0 orelse return OpError.InvalidTensor;
    const s1 = src1 orelse return OpError.InvalidTensor;

    // ENTRY trace to see call order
    const entry_trace = struct {
        var n: u32 = 0;
    };
    if (ctx.trace.trace_order) {
        entry_trace.n += 1;
        if (entry_trace.n <= 4) {
            // Get command buffer handle to trace
            const compute_ctx = ctx.compute_ctx orelse null;
            const cmd_buf: u64 = if (compute_ctx) |cc| blk: {
                if (cc.s) |submission| {
                    break :blk @backingInt(submission.buffer);
                }
                break :blk 0;
            } else 0;
            std.debug.print("[ORDER] SET_ROWS entry #{} compute_ctx={x} cmd_buf={x}\n", .{ entry_trace.n, @intFromPtr(compute_ctx), cmd_buf });
        }
    }

    // Skip empty set_rows operations
    if (tensorNElements(s0) == 0 or tensorNElements(s1) == 0) {
        return;
    }

    const src0_type_size = getTypeSize(toVkType(s0.type_));
    const src1_type_size = getTypeSize(toVkType(s1.type_));
    const dst_type_size = getTypeSize(toVkType(dst.type_));

    // Debug tracing for SET_ROWS
    const trace_set_rows_detail = struct {
        var count: u32 = 0;
    };
    if (ctx.trace.trace_set_rows) {
        trace_set_rows_detail.count += 1;
        if (trace_set_rows_detail.count <= 100) {
            std.debug.print("[SET_ROWS #{}] src0: type={s} dims=[{},{},{},{}] strides=[{},{},{},{}]\n", .{
                trace_set_rows_detail.count,
                @tagName(s0.type_),
                s0.dims[0],
                s0.dims[1],
                s0.dims[2],
                s0.dims[3],
                s0.strides[0],
                s0.strides[1],
                s0.strides[2],
                s0.strides[3],
            });
            std.debug.print("[SET_ROWS #{}] src1(idx): type={s} dims=[{},{},{},{}] data={x} tensor_ptr={x}\n", .{
                trace_set_rows_detail.count,
                @tagName(s1.type_),
                s1.dims[0],
                s1.dims[1],
                s1.dims[2],
                s1.dims[3],
                if (s1.data != null) @intFromPtr(s1.data.?) else 0,
                @intFromPtr(s1),
            });
            // Read src1 (index) value from GPU
            if (s1.type_ == .I32) {
                const n_indices: usize = @min(@as(usize, @intCast(s1.dims[0])), 10);
                // First check host data pointer
                if (s1.data != null) {
                    const host_ptr: [*]const i32 = @ptrCast(@alignCast(s1.data.?));
                    std.debug.print("[SET_ROWS #{}] index HOST=[", .{trace_set_rows_detail.count});
                    for (0..n_indices) |i| {
                        if (i > 0) std.debug.print(", ", .{});
                        std.debug.print("{}", .{host_ptr[i]});
                    }
                    std.debug.print("] GPU:[", .{});
                }
                // Then check GPU
                if (buffer_context.getGlobalContext()) |buf_ctx| {
                    if (buf_ctx.getTensorBuffer(s1)) |buf| {
                        const base_offset = buf_ctx.getTensorOffset(s1);
                        for (0..n_indices) |i| {
                            if (i > 0) std.debug.print(", ", .{});
                            var idx_val: i32 = -999;
                            const idx_offset = base_offset + i * 4;
                            buffer.bufferRead(buf, idx_offset, @ptrCast(&idx_val), 4) catch |err| return h.logAndMapSyncError("set_rows.detail.read_idx", err);
                            std.debug.print("{}", .{idx_val});
                        }
                        std.debug.print("]\n", .{});
                    }
                }
            }
        }
    }

    // Use binary push constants for set_rows
    var pc = push_constants.OpBinaryPushConstants{
        .ne = @intCast(tensorNElements(s0)),
        .ne00 = @intCast(s0.dims[0]),
        .ne01 = @intCast(s0.dims[1]),
        .ne02 = @intCast(s0.dims[2]),
        .ne03 = @intCast(s0.dims[3]),
        .nb00 = strideInElements(s0.strides[0], src0_type_size),
        .nb01 = strideInElements(s0.strides[1], src0_type_size),
        .nb02 = strideInElements(s0.strides[2], src0_type_size),
        .nb03 = strideInElements(s0.strides[3], src0_type_size),
        .ne10 = @intCast(s1.dims[0]),
        .ne11 = @intCast(s1.dims[1]),
        .ne12 = @intCast(s1.dims[2]),
        .ne13 = @intCast(s1.dims[3]),
        .nb10 = strideInElements(s1.strides[0], src1_type_size),
        .nb11 = strideInElements(s1.strides[1], src1_type_size),
        .nb12 = strideInElements(s1.strides[2], src1_type_size),
        .nb13 = strideInElements(s1.strides[3], src1_type_size),
        .ne20 = @intCast(dst.dims[0]),
        .ne21 = @intCast(dst.dims[1]),
        .ne22 = @intCast(dst.dims[2]),
        .ne23 = @intCast(dst.dims[3]),
        .nb20 = strideInElements(dst.strides[0], dst_type_size),
        .nb21 = strideInElements(dst.strides[1], dst_type_size),
        .nb22 = strideInElements(dst.strides[2], dst_type_size),
        .nb23 = strideInElements(dst.strides[3], dst_type_size),
        // .d_offset = 0,  // TODO: Field not in vendor struct
        .param1 = 0.0,
        .param2 = 0.0,
        .param3 = 0,
    };

    // SET_ROWS uses `copy_to_quant.comp`, whose SET_ROWS entrypoint flattens workgroups
    // in 512-thread chunks rather than using the generic element decomposition.
    const nelems: u64 = tensorNElements(s0);
    const elements = calcSetRowsDispatchElements(nelems);

    const pip = getPipelineForSetRows(ctx, toVkType(dst.type_), toVkType(s1.type_)) orelse {
        return OpError.NoPipeline;
    };

    try ensureSparseDstClearedOnce(ctx, dst);

    // SET_ROWS uses the generic binary header and relies on `misalign_offsets` to
    // compensate for potential view offsets on any of (src0, indices, dst).
    // This is especially important for KV-cache writes where dst is often a view.
    // Ported behavior from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp:
    // `ggml_vk_op_f32` / `get_tensor_offset` + `generic_binary_head.glsl` packing.
    try opDispatchBinaryPc(ctx, pip, s0, s1, dst, &pc, elements);

    // Trace successful dispatch
    if (ctx.trace.trace_order) {
        const dispatch_trace = struct {
            var n: u32 = 0;
        };
        dispatch_trace.n += 1;
        if (dispatch_trace.n <= 4) {
            std.debug.print("[ORDER] SET_ROWS dispatched #{}\n", .{dispatch_trace.n});
        }
    }

    // Debug-only correctness probe for KV-cache writes.
    // This is intentionally expensive (deviceWaitIdle) and must remain opt-in.
    const trace_set_rows_once = struct {
        var count: u32 = 0;
    };
    if (ctx.trace.check_set_rows or ctx.trace.check_set_rows_pos) {
        // Always compute idx0 first (cheap) so we can do a low-noise position trace.
        const dev2 = ctx.device orelse return;
        const vkd2 = dev2.vkd orelse return;
        const compute_ctx2 = ctx.compute_ctx orelse return;

        // Flush recorded work so far so readbacks observe post-dispatch data.
        context_mod.ctx_end(compute_ctx2, vkd2) catch |err| return h.logAndMapSyncError("set_rows.trace.ctx_end", err);
        context_mod.execute_staging_inputs(compute_ctx2);
        context_mod.submit(compute_ctx2, .null_handle, vkd2, dev2.compute_queue.queue) catch |err| return h.logAndMapSyncError("set_rows.trace.submit", err);
        context_mod.deviceWaitIdleSerializedWithMutex(&dev2.queue_api_mutex, vkd2, dev2.device) catch |err| return h.logAndMapSyncError("set_rows.trace.deviceWaitIdle", err);
        context_mod.ctx_begin(compute_ctx2, dev2.device, vkd2) catch |err| return h.logAndMapSyncError("set_rows.trace.ctx_begin", err);
        context_mod.sync_buffers(null, compute_ctx2, false, vkd2) catch |err| return h.logAndMapSyncError("set_rows.trace.sync_buffers", err);

        const buf_ctx = buffer_context.getGlobalContext() orelse return;
        const buf_idx = buf_ctx.getTensorBuffer(s1) orelse return;
        const base_idx: u64 = buf_ctx.getTensorOffset(s1) + @as(u64, @intCast(s1.view_offs));

        var pos_i64: i64 = 0;
        if (s1.type_ == .I32) {
            var tmp: i32 = 0;
            buffer.bufferRead(buf_idx, base_idx, @ptrCast(&tmp), @sizeOf(i32)) catch |err| return h.logAndMapSyncError("set_rows.trace.read_idx_i32", err);
            pos_i64 = tmp;
        } else if (s1.type_ == .I64) {
            buffer.bufferRead(buf_idx, base_idx, @ptrCast(&pos_i64), @sizeOf(i64)) catch |err| return h.logAndMapSyncError("set_rows.trace.read_idx_i64", err);
        } else {
            return;
        }

        // Low-noise trace: only print when idx0 changes (usually once per token step).
        const trace_set_rows_pos = struct {
            var last_pos: i64 = -1;
            var prints: u32 = 0;
        };
        if (ctx.trace.check_set_rows_pos and
            trace_set_rows_pos.prints < 16 and
            pos_i64 != trace_set_rows_pos.last_pos)
        {
            trace_set_rows_pos.last_pos = pos_i64;
            trace_set_rows_pos.prints += 1;
            std.debug.print(
                "[SET_ROWS pos] idx0={} idx_buf={x} base_idx={} (view_offs={})\n",
                .{ pos_i64, @backingInt(buf_idx.buffer), base_idx, s1.view_offs },
            );
        }

        // Full heavy check: keep the original behavior gated and limited.
        // Skip idx0==0 because many models do early constant/row-0 writes; we care most about
        // position-advancing writes (KV cache updates) where idx0 increments.
        if (!ctx.trace.check_set_rows) return;
        if (pos_i64 <= 0) return;

        const trace_set_rows_heavy_once = struct {
            var last_pos: i64 = -1;
        };
        if (pos_i64 == trace_set_rows_heavy_once.last_pos) return;
        trace_set_rows_heavy_once.last_pos = pos_i64;

        if (trace_set_rows_once.count >= 4) return;
        trace_set_rows_once.count += 1;

        const s0_name = std.mem.sliceTo(s0.name[0..], 0);
        const s1_name = std.mem.sliceTo(s1.name[0..], 0);
        const dst_name = std.mem.sliceTo(dst.name[0..], 0);

        std.debug.print(
            "[SET_ROWS check#{d}] entered: src0='{s}' {s} idx='{s}' {s} dst='{s}' {s} src0_dims=({},{},{},{}) idx_dims=({},{},{},{}) dst_dims=({},{},{},{}) dst_view_offs={}\n",
            .{
                trace_set_rows_once.count,
                s0_name,
                @tagName(s0.type_),
                s1_name,
                @tagName(s1.type_),
                dst_name,
                @tagName(dst.type_),
                s0.dims[0],
                s0.dims[1],
                s0.dims[2],
                s0.dims[3],
                s1.dims[0],
                s1.dims[1],
                s1.dims[2],
                s1.dims[3],
                dst.dims[0],
                dst.dims[1],
                dst.dims[2],
                dst.dims[3],
                dst.view_offs,
            },
        );

        const buf_src0 = buf_ctx.getTensorBuffer(s0) orelse {
            std.debug.print("[SET_ROWS check] src0 buffer missing\n", .{});
            return;
        };
        const buf_dst = buf_ctx.getTensorBuffer(dst) orelse {
            std.debug.print("[SET_ROWS check] dst buffer missing\n", .{});
            return;
        };

        const base_src0: u64 = buf_ctx.getTensorOffset(s0) + @as(u64, @intCast(s0.view_offs));
        const base_dst: u64 = buf_ctx.getTensorOffset(dst) + @as(u64, @intCast(dst.view_offs));
        if (pos_i64 < 0) {
            std.debug.print("[SET_ROWS check] idx0 negative: {}\n", .{pos_i64});
            return;
        }
        const pos: usize = @intCast(pos_i64);

        // Read a small slice from src0 (f32) and dst (dst type) at head=0, token=0.
        // Heuristic: SET_ROWS writes along dim1 using indices, so we probe dst[:, pos, 0, 0].
        const k: usize = @intCast(s0.dims[0]);
        const probe_k: usize = @min(k, 32);

        // src0 slice: token i=0, head h=0
        const host_src0 = ctx.allocator.alloc(f32, probe_k) catch |err| {
            std.log.debug("set_rows.trace: alloc host_src0 skipped: {s}", .{@errorName(err)});
            return;
        };
        defer ctx.allocator.free(host_src0);
        const src0_off = base_src0; // i=0,h=0 => +0*nb1 +0*nb2
        buffer.bufferRead(buf_src0, src0_off, @ptrCast(host_src0.ptr), @as(u64, @intCast(probe_k * @sizeOf(f32)))) catch |err| return h.logAndMapSyncError("set_rows.trace.read_src0", err);

        var src0_norm1: f32 = 0;
        var src0_min: f32 = host_src0[0];
        var src0_max: f32 = host_src0[0];
        for (host_src0) |v| {
            src0_norm1 += @abs(v);
            src0_min = @min(src0_min, v);
            src0_max = @max(src0_max, v);
        }

        // dst slice: token=pos, head h=0
        var dst_norm1: f32 = 0;
        var dst_min: f32 = 0;
        var dst_max: f32 = 0;
        var dst0: [4]f32 = .{ 0, 0, 0, 0 };

        const dst_off = base_dst + @as(u64, @intCast(pos)) * @as(u64, @intCast(dst.strides[1]));

        if (dst.type_ == .F16) {
            const host_dst = ctx.allocator.alloc(f16, probe_k) catch |err| {
                std.log.debug("set_rows.trace: alloc host_dst f16 skipped: {s}", .{@errorName(err)});
                return;
            };
            defer ctx.allocator.free(host_dst);
            buffer.bufferRead(buf_dst, dst_off, @ptrCast(host_dst.ptr), @as(u64, @intCast(probe_k * @sizeOf(f16)))) catch |err| return h.logAndMapSyncError("set_rows.trace.read_dst_f16", err);
            dst_min = @as(f32, host_dst[0]);
            dst_max = @as(f32, host_dst[0]);
            for (host_dst, 0..) |hv, i| {
                const fv: f32 = @as(f32, hv);
                dst_norm1 += @abs(fv);
                dst_min = @min(dst_min, fv);
                dst_max = @max(dst_max, fv);
                if (i < 4) dst0[i] = fv;
            }
        } else if (dst.type_ == .F32) {
            const host_dst = ctx.allocator.alloc(f32, probe_k) catch |err| {
                std.log.debug("set_rows.trace: alloc host_dst f32 skipped: {s}", .{@errorName(err)});
                return;
            };
            defer ctx.allocator.free(host_dst);
            buffer.bufferRead(buf_dst, dst_off, @ptrCast(host_dst.ptr), @as(u64, @intCast(probe_k * @sizeOf(f32)))) catch |err| return h.logAndMapSyncError("set_rows.trace.read_dst_f32", err);
            dst_min = host_dst[0];
            dst_max = host_dst[0];
            for (host_dst, 0..) |fv, i| {
                dst_norm1 += @abs(fv);
                dst_min = @min(dst_min, fv);
                dst_max = @max(dst_max, fv);
                if (i < 4) dst0[i] = fv;
            }
        }

        std.debug.print(
            "[SET_ROWS check] dst_type={s} idx0={} | src0_norm1={d:.6} src0_min={d:.6} src0_max={d:.6} src0_0=[{d:.6},{d:.6},{d:.6},{d:.6}] | dst_off={} dst_norm1={d:.6} dst_min={d:.6} dst_max={d:.6} dst0=[{d:.6},{d:.6},{d:.6},{d:.6}] | bufs: src0={x} idx={x} dst={x}\n",
            .{
                @tagName(dst.type_),
                pos,
                src0_norm1,
                src0_min,
                src0_max,
                host_src0[0],
                host_src0[1],
                host_src0[2],
                host_src0[3],
                dst_off,
                dst_norm1,
                dst_min,
                dst_max,
                dst0[0],
                dst0[1],
                dst0[2],
                dst0[3],
                @backingInt(buf_src0.buffer),
                @backingInt(buf_idx.buffer),
                @backingInt(buf_dst.buffer),
            },
        );
    }
}

// ============================================================================
// Tests
// ============================================================================

const testing = std.testing;
const backend_mod = @import("../../backend.zig");
const ggml = @import("../../../../ggml.zig");
const instance = @import("../../device/instance.zig");
const device_init = @import("../../device/device_init.zig");
const vk = h.vk;

const TestContext = struct {
    allocator: std.mem.Allocator,
    buf_ctx: *buffer_context.BufferContext,
    ggml_ctx: *ggml.ggml_context,
    vk_backend: *backend_mod.VkBackendContext,

    fn init(allocator: std.mem.Allocator) !TestContext {
        instance.instanceInit(allocator) catch return error.SkipZigTest;
        errdefer instance.instanceDeinit();

        _ = backend_mod.getRegistry(allocator) catch {
            instance.instanceDeinit();
            return error.SkipZigTest;
        };
        errdefer backend_mod.deinitRegistry();

        if (buffer_context.getGlobalContext() == null) {
            const dev = device_init.getDevice(allocator, 0) catch {
                backend_mod.deinitRegistry();
                instance.instanceDeinit();
                return error.SkipZigTest;
            };
            buffer_context.initGlobalContext(allocator, dev) catch {
                backend_mod.deinitRegistry();
                instance.instanceDeinit();
                return error.SkipZigTest;
            };
        }
        const buf_ctx = buffer_context.getGlobalContext() orelse {
            backend_mod.deinitRegistry();
            instance.instanceDeinit();
            return error.SkipZigTest;
        };

        const ggml_ctx = ggml.ggml_init(allocator, .{
            .mem_size = 64 * 1024 * 1024,
            .no_alloc = false,
            .pool_allocator = null,
        }) catch {
            backend_mod.deinitRegistry();
            instance.instanceDeinit();
            return error.SkipZigTest;
        };
        errdefer ggml.ggml_free(ggml_ctx);

        const vk_backend = backend_mod.backendVkInit(allocator, 0) catch {
            backend_mod.deinitRegistry();
            instance.instanceDeinit();
            return error.SkipZigTest;
        };

        return .{
            .allocator = allocator,
            .buf_ctx = buf_ctx,
            .ggml_ctx = ggml_ctx,
            .vk_backend = vk_backend,
        };
    }

    fn deinit(self: *TestContext) void {
        backend_mod.backendVkFree(self.allocator, self.vk_backend);
        ggml.ggml_free(self.ggml_ctx);
        backend_mod.deinitRegistry();
        instance.instanceDeinit();
    }

    fn executeGraph(self: *TestContext, output: *ggml.ggml_tensor_struct) !void {
        var cgraph = try ggml.ggml_cgraph.init(self.allocator, 64);
        defer cgraph.deinit(self.allocator);
        try cgraph.build_forward_expand(output);
        try backend_mod.backendGraphCompute(self.vk_backend, @ptrCast(&cgraph));
    }

    fn readF32(self: *TestContext, tensor: *ggml.ggml_tensor_struct) ![]f32 {
        const buf = self.buf_ctx.getTensorBuffer(tensor) orelse return error.BufferNotFound;
        const n = @as(usize, @intCast(tensor.dims[0] * tensor.dims[1] * tensor.dims[2] * tensor.dims[3]));
        const result = try self.allocator.alloc(f32, n);
        errdefer self.allocator.free(result);
        const base: u64 = self.buf_ctx.getTensorOffset(tensor) + @as(u64, @intCast(tensor.view_offs));
        buffer.bufferRead(buf, base, @ptrCast(result.ptr), @intCast(n * @sizeOf(f32))) catch return error.ReadFailed;
        return result;
    }

    fn readI32(self: *TestContext, tensor: *ggml.ggml_tensor_struct) ![]i32 {
        const buf = self.buf_ctx.getTensorBuffer(tensor) orelse return error.BufferNotFound;
        const n = @as(usize, @intCast(tensor.dims[0] * tensor.dims[1] * tensor.dims[2] * tensor.dims[3]));
        const result = try self.allocator.alloc(i32, n);
        errdefer self.allocator.free(result);
        const base: u64 = self.buf_ctx.getTensorOffset(tensor) + @as(u64, @intCast(tensor.view_offs));
        buffer.bufferRead(buf, base, @ptrCast(result.ptr), @intCast(n * @sizeOf(i32))) catch return error.ReadFailed;
        return result;
    }

    fn readF16AsF32(self: *TestContext, tensor: *ggml.ggml_tensor_struct) ![]f32 {
        const buf = self.buf_ctx.getTensorBuffer(tensor) orelse return error.BufferNotFound;
        const n = @as(usize, @intCast(tensor.dims[0] * tensor.dims[1] * tensor.dims[2] * tensor.dims[3]));
        const tmp = try self.allocator.alloc(f16, n);
        defer self.allocator.free(tmp);

        const result = try self.allocator.alloc(f32, n);
        errdefer self.allocator.free(result);

        const base: u64 = self.buf_ctx.getTensorOffset(tensor) + @as(u64, @intCast(tensor.view_offs));
        buffer.bufferRead(buf, base, @ptrCast(tmp.ptr), @intCast(n * @sizeOf(f16))) catch return error.ReadFailed;

        for (tmp, 0..) |v, i| {
            result[i] = @as(f32, v);
        }

        return result;
    }
};

// Test get_rows operation - extract rows from a table by indices
test "dispatchGetRows basic" {
    const allocator = testing.allocator;
    var ctx = TestContext.init(allocator) catch |err| {
        if (err == error.VulkanUnavailable or err == error.GgmlInitFailed) return;
        return err;
    };
    defer ctx.deinit();

    // Create embedding table [4, 3] (4-dim embeddings, 3 rows)
    const table = ggml.ggml_new_tensor_2d(ctx.ggml_ctx, .F32, 4, 3);

    var table_host = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0 };
    table.data = @ptrCast(table_host[0..].ptr);
    _ = try ctx.buf_ctx.allocateAndUpload(table);

    // Create indices tensor [2] - get rows 0 and 2
    const indices = ggml.ggml_new_tensor_1d(ctx.ggml_ctx, .I32, 2);
    var indices_host = [_]i32{ 0, 2 };
    indices.data = @ptrCast(indices_host[0..].ptr);
    _ = try ctx.buf_ctx.allocateAndUpload(indices);

    // Get rows
    const output = ggml.ggml_get_rows(ctx.ggml_ctx, table, indices);
    _ = try ctx.buf_ctx.allocateForTensor(output);

    try ctx.executeGraph(output);

    const result = try ctx.readF32(output);
    defer allocator.free(result);

    // Expected output: rows 0 and 2
    // Row 0: [1, 2, 3, 4]
    // Row 2: [9, 10, 11, 12]
    const expected = [_]f32{ 1.0, 2.0, 3.0, 4.0, 9.0, 10.0, 11.0, 12.0 };
    for (expected, 0..) |exp, i| {
        const diff = @abs(result[i] - exp);
        if (diff > 0.01) {
            std.debug.print("GetRows mismatch at {}: got {d:.4}, expected {d:.4}\n", .{ i, result[i], exp });
            return error.TestFailed;
        }
    }
}

test "dispatchGetRows I32 table preserves selected rows" {
    const allocator = testing.allocator;
    var ctx = TestContext.init(allocator) catch |err| {
        if (err == error.VulkanUnavailable or err == error.GgmlInitFailed) return;
        return err;
    };
    defer ctx.deinit();

    const table = ggml.ggml_new_tensor_2d(ctx.ggml_ctx, .I32, 4, 3);
    var table_host = [_]i32{ 10, 11, 12, 13, 20, 21, 22, 23, 30, 31, 32, 33 };
    table.data = @ptrCast(table_host[0..].ptr);
    _ = try ctx.buf_ctx.allocateAndUpload(table);

    const indices = ggml.ggml_new_tensor_1d(ctx.ggml_ctx, .I32, 4);
    var indices_host = [_]i32{ 2, 0, 2, 1 };
    indices.data = @ptrCast(indices_host[0..].ptr);
    _ = try ctx.buf_ctx.allocateAndUpload(indices);

    const output = ggml.ggml_get_rows(ctx.ggml_ctx, table, indices);
    try testing.expectEqual(ggml.ggml_type.I32, output.type_);
    _ = try ctx.buf_ctx.allocateForTensor(output);
    try ctx.executeGraph(output);

    const result = try ctx.readI32(output);
    defer allocator.free(result);

    const expected = [_]i32{
        30, 31, 32, 33,
        10, 11, 12, 13,
        30, 31, 32, 33,
        20, 21, 22, 23,
    };
    try testing.expectEqualSlices(i32, &expected, result);
}

// Test get_rows with single index
test "dispatchGetRows single" {
    const allocator = testing.allocator;
    var ctx = TestContext.init(allocator) catch |err| {
        if (err == error.VulkanUnavailable or err == error.GgmlInitFailed) return;
        return err;
    };
    defer ctx.deinit();

    // Create embedding table [8, 4] (8-dim embeddings, 4 rows)
    const table = ggml.ggml_new_tensor_2d(ctx.ggml_ctx, .F32, 8, 4);

    var table_host: [32]f32 = undefined;
    for (0..4) |row| {
        for (0..8) |col| {
            // Each row has distinct values
            table_host[row * 8 + col] = @as(f32, @floatFromInt(row * 100 + col));
        }
    }
    table.data = @ptrCast(table_host[0..].ptr);
    _ = try ctx.buf_ctx.allocateAndUpload(table);

    // Create single index tensor
    const indices = ggml.ggml_new_tensor_1d(ctx.ggml_ctx, .I32, 1);
    var indices_host = [_]i32{2};
    indices.data = @ptrCast(indices_host[0..].ptr);
    _ = try ctx.buf_ctx.allocateAndUpload(indices);

    const output = ggml.ggml_get_rows(ctx.ggml_ctx, table, indices);
    _ = try ctx.buf_ctx.allocateForTensor(output);

    try ctx.executeGraph(output);

    const result = try ctx.readF32(output);
    defer allocator.free(result);

    // Expected: row 2 values [200, 201, 202, 203, 204, 205, 206, 207]
    for (0..8) |i| {
        const expected: f32 = @floatFromInt(200 + i);
        const diff = @abs(result[i] - expected);
        if (diff > 0.01) {
            std.debug.print("GetRows single mismatch at {}: got {d:.4}, expected {d:.4}\n", .{ i, result[i], expected });
            return error.TestFailed;
        }
    }
}

// Test get_rows with multiple indices including duplicates
test "dispatchGetRows duplicates" {
    const allocator = testing.allocator;
    var ctx = TestContext.init(allocator) catch |err| {
        if (err == error.VulkanUnavailable or err == error.GgmlInitFailed) return;
        return err;
    };
    defer ctx.deinit();

    // Create simple table [2, 3] (2-dim embeddings, 3 rows)
    const table = ggml.ggml_new_tensor_2d(ctx.ggml_ctx, .F32, 2, 3);

    var table_host = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0 };
    table.data = @ptrCast(table_host[0..].ptr);
    _ = try ctx.buf_ctx.allocateAndUpload(table);

    // Indices with duplicates: [1, 0, 1, 2]
    const indices = ggml.ggml_new_tensor_1d(ctx.ggml_ctx, .I32, 4);
    var indices_host = [_]i32{ 1, 0, 1, 2 };
    indices.data = @ptrCast(indices_host[0..].ptr);
    _ = try ctx.buf_ctx.allocateAndUpload(indices);

    const output = ggml.ggml_get_rows(ctx.ggml_ctx, table, indices);
    _ = try ctx.buf_ctx.allocateForTensor(output);

    try ctx.executeGraph(output);

    const result = try ctx.readF32(output);
    defer allocator.free(result);

    // Expected: rows [1, 0, 1, 2]
    // [3, 4, 1, 2, 3, 4, 5, 6]
    const expected = [_]f32{ 3.0, 4.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0 };
    for (expected, 0..) |exp, i| {
        const diff = @abs(result[i] - exp);
        if (diff > 0.01) {
            std.debug.print("GetRows duplicates mismatch at {}: got {d:.4}, expected {d:.4}\n", .{ i, result[i], exp });
            return error.TestFailed;
        }
    }
}

test "get_rows scratch stats capture routes" {
    resetGetRowsScratchStats();

    recordGetRowsScratchS1HostUpload(16);
    recordGetRowsScratchS1DeviceCopy(32);
    recordGetRowsScratchDstCopyback(64);

    const stats = snapshotGetRowsScratchStats();
    try std.testing.expectEqual(@as(u64, 1), stats.scratch_s1_host_upload_calls);
    try std.testing.expectEqual(@as(u64, 16), stats.scratch_s1_host_upload_bytes);
    try std.testing.expectEqual(@as(u64, 1), stats.scratch_s1_device_copy_calls);
    try std.testing.expectEqual(@as(u64, 32), stats.scratch_s1_device_copy_bytes);
    try std.testing.expectEqual(@as(u64, 1), stats.scratch_dst_copyback_calls);
    try std.testing.expectEqual(@as(u64, 64), stats.scratch_dst_copyback_bytes);

    resetGetRowsScratchStats();
    const cleared = snapshotGetRowsScratchStats();
    try std.testing.expectEqual(@as(u64, 0), cleared.scratch_s1_host_upload_calls);
    try std.testing.expectEqual(@as(u64, 0), cleared.scratch_dst_copyback_calls);
}

test "dispatchGetRows f16 table promotes to f32 output" {
    const allocator = testing.allocator;
    var ctx = TestContext.init(allocator) catch |err| {
        if (err == error.VulkanUnavailable or err == error.GgmlInitFailed) return;
        return err;
    };
    defer ctx.deinit();

    const table = ggml.ggml_new_tensor_2d(ctx.ggml_ctx, .F16, 4, 3);
    var table_host = [_]f16{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0 };
    table.data = @ptrCast(table_host[0..].ptr);
    _ = try ctx.buf_ctx.allocateAndUpload(table);

    const indices = ggml.ggml_new_tensor_1d(ctx.ggml_ctx, .I32, 2);
    var indices_host = [_]i32{ 2, 0 };
    indices.data = @ptrCast(indices_host[0..].ptr);
    _ = try ctx.buf_ctx.allocateAndUpload(indices);

    const output = ggml.ggml_get_rows(ctx.ggml_ctx, table, indices);
    try testing.expectEqual(ggml.ggml_type.F32, output.type_);
    _ = try ctx.buf_ctx.allocateForTensor(output);

    try ctx.executeGraph(output);

    const result = try ctx.readF32(output);
    defer allocator.free(result);

    const expected = [_]f32{ 9.0, 10.0, 11.0, 12.0, 1.0, 2.0, 3.0, 4.0 };
    for (expected, 0..) |exp, i| {
        try testing.expectApproxEqAbs(exp, result[i], 0.01);
    }
}

// Test set_rows operation - scatter rows to specific positions
test "dispatchSetRows basic" {
    const allocator = testing.allocator;
    var ctx = TestContext.init(allocator) catch |err| {
        if (err == error.VulkanUnavailable or err == error.GgmlInitFailed) return;
        return err;
    };
    defer ctx.deinit();

    // Create source data [4, 2] (4-dim vectors, 2 rows to write)
    const src = ggml.ggml_new_tensor_2d(ctx.ggml_ctx, .F32, 4, 2);

    var src_host = [_]f32{ 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0 };
    src.data = @ptrCast(src_host[0..].ptr);
    _ = try ctx.buf_ctx.allocateAndUpload(src);

    // Create destination tensor [4, 5] (4-dim vectors, 5 rows)
    const dst = ggml.ggml_new_tensor_2d(ctx.ggml_ctx, .F32, 4, 5);

    var dst_host = @as([20]f32, @splat(0.0));
    dst.data = @ptrCast(dst_host[0..].ptr);
    _ = try ctx.buf_ctx.allocateAndUpload(dst);

    // Create indices: write to rows 1 and 3
    const indices = ggml.ggml_new_tensor_1d(ctx.ggml_ctx, .I32, 2);
    var indices_host = [_]i32{ 1, 3 };
    indices.data = @ptrCast(indices_host[0..].ptr);
    _ = try ctx.buf_ctx.allocateAndUpload(indices);

    // Set rows
    const output = ggml.ggml_set_rows(ctx.ggml_ctx, dst, src, indices);
    _ = try ctx.buf_ctx.allocateForTensor(output);

    try ctx.executeGraph(output);

    const result = try ctx.readF32(output);
    defer allocator.free(result);

    // Expected: rows 0, 2, 4 should be zeros; rows 1, 3 should have src data
    // Row 0: [0, 0, 0, 0]
    // Row 1: [10, 20, 30, 40]
    // Row 2: [0, 0, 0, 0]
    // Row 3: [50, 60, 70, 80]
    // Row 4: [0, 0, 0, 0]
    const expected = [_]f32{
        0.0, 0.0, 0.0, 0.0, // row 0
        10.0, 20.0, 30.0, 40.0, // row 1
        0.0, 0.0, 0.0, 0.0, // row 2
        50.0, 60.0, 70.0, 80.0, // row 3
        0.0, 0.0, 0.0, 0.0, // row 4
    };
    for (expected, 0..) |exp, i| {
        const diff = @abs(result[i] - exp);
        if (diff > 0.01) {
            std.debug.print("SetRows mismatch at {}: got {d:.4}, expected {d:.4}\n", .{ i, result[i], exp });
            return error.TestFailed;
        }
    }
}

// Test set_rows with single index
test "dispatchSetRows single" {
    const allocator = testing.allocator;
    var ctx = TestContext.init(allocator) catch |err| {
        if (err == error.VulkanUnavailable or err == error.GgmlInitFailed) return;
        return err;
    };
    defer ctx.deinit();

    // Create source data [3, 1] (3-dim vector, 1 row)
    const src = ggml.ggml_new_tensor_2d(ctx.ggml_ctx, .F32, 3, 1);

    var src_host = [_]f32{ 100.0, 200.0, 300.0 };
    src.data = @ptrCast(src_host[0..].ptr);
    _ = try ctx.buf_ctx.allocateAndUpload(src);

    // Create destination [3, 4]
    const dst = ggml.ggml_new_tensor_2d(ctx.ggml_ctx, .F32, 3, 4);

    var dst_host = @as([12]f32, @splat(-1.0));
    dst.data = @ptrCast(dst_host[0..].ptr);
    _ = try ctx.buf_ctx.allocateAndUpload(dst);

    // Write to row 2
    const indices = ggml.ggml_new_tensor_1d(ctx.ggml_ctx, .I32, 1);
    var indices_host = [_]i32{2};
    indices.data = @ptrCast(indices_host[0..].ptr);
    _ = try ctx.buf_ctx.allocateAndUpload(indices);

    const output = ggml.ggml_set_rows(ctx.ggml_ctx, dst, src, indices);
    _ = try ctx.buf_ctx.allocateForTensor(output);

    try ctx.executeGraph(output);

    const result = try ctx.readF32(output);
    defer allocator.free(result);

    // Row 2 should have source values, others should be -1
    for (0..4) |row| {
        for (0..3) |col| {
            const idx = row * 3 + col;
            const expected: f32 = if (row == 2) @floatFromInt(100 * (col + 1)) else -1.0;
            const diff = @abs(result[idx] - expected);
            if (diff > 0.01) {
                std.debug.print("SetRows single mismatch at row={}, col={}: got {d:.4}, expected {d:.4}\n", .{ row, col, result[idx], expected });
                return error.TestFailed;
            }
        }
    }
}

test "dispatchSetRows f16 destination accepts f32 rows" {
    const allocator = testing.allocator;
    var ctx = TestContext.init(allocator) catch |err| {
        if (err == error.VulkanUnavailable or err == error.GgmlInitFailed) return;
        return err;
    };
    defer ctx.deinit();

    const src = ggml.ggml_new_tensor_2d(ctx.ggml_ctx, .F32, 2, 2);
    var src_host = [_]f32{ 10.0, 11.0, 20.0, 21.0 };
    src.data = @ptrCast(src_host[0..].ptr);
    _ = try ctx.buf_ctx.allocateAndUpload(src);

    const dst = ggml.ggml_new_tensor_2d(ctx.ggml_ctx, .F16, 2, 4);
    var dst_host = [_]f16{ -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0 };
    dst.data = @ptrCast(dst_host[0..].ptr);
    _ = try ctx.buf_ctx.allocateAndUpload(dst);

    const indices = ggml.ggml_new_tensor_1d(ctx.ggml_ctx, .I32, 2);
    var indices_host = [_]i32{ 0, 2 };
    indices.data = @ptrCast(indices_host[0..].ptr);
    _ = try ctx.buf_ctx.allocateAndUpload(indices);

    const output = ggml.ggml_set_rows(ctx.ggml_ctx, dst, src, indices);
    _ = try ctx.buf_ctx.allocateForTensor(output);

    try ctx.executeGraph(output);

    const result = try ctx.readF16AsF32(output);
    defer allocator.free(result);

    const expected = [_]f32{
        10.0, 11.0,
        -1.0, -1.0,
        20.0, 21.0,
        -1.0, -1.0,
    };
    for (expected, 0..) |exp, i| {
        try testing.expectApproxEqAbs(exp, result[i], 0.01);
    }
}

test "dispatchSetRows wide cache-like f16 destination preserves later indexed rows" {
    const allocator = testing.allocator;
    var ctx = TestContext.init(allocator) catch |err| {
        if (err == error.VulkanUnavailable or err == error.GgmlInitFailed) return;
        return err;
    };
    defer ctx.deinit();

    const cols: i64 = 1024;
    const dst_rows: i64 = 4;
    const src_rows: i64 = 2;

    const src = ggml.ggml_new_tensor_2d(ctx.ggml_ctx, .F32, cols, src_rows);
    const src_count: usize = @intCast(cols * src_rows);
    var src_host = try allocator.alloc(f32, src_count);
    defer allocator.free(src_host);
    for (0..@as(usize, @intCast(cols))) |col| {
        src_host[col] = @floatFromInt(col % 31);
        src_host[@as(usize, @intCast(cols)) + col] = @floatFromInt(1000 + @as(i32, @intCast(col % 31)));
    }
    src.data = @ptrCast(src_host.ptr);
    _ = try ctx.buf_ctx.allocateAndUpload(src);

    const dst = ggml.ggml_new_tensor_3d(ctx.ggml_ctx, .F16, cols, dst_rows, 1);
    const dst_count: usize = @intCast(cols * dst_rows);
    const dst_host = try allocator.alloc(f16, dst_count);
    defer allocator.free(dst_host);
    for (dst_host) |*value| value.* = -1.0;
    dst.data = @ptrCast(dst_host.ptr);
    _ = try ctx.buf_ctx.allocateAndUpload(dst);

    const indices = ggml.ggml_new_tensor_1d(ctx.ggml_ctx, .I32, src_rows);
    var indices_host = [_]i32{ 0, 1 };
    indices.data = @ptrCast(indices_host[0..].ptr);
    _ = try ctx.buf_ctx.allocateAndUpload(indices);

    const output = ggml.ggml_set_rows(ctx.ggml_ctx, dst, src, indices);
    _ = try ctx.buf_ctx.allocateForTensor(output);

    try ctx.executeGraph(output);

    const result = try ctx.readF16AsF32(output);
    defer allocator.free(result);

    for (0..@as(usize, @intCast(dst_rows))) |row| {
        for (0..@as(usize, @intCast(cols))) |col| {
            const flat_idx = row * @as(usize, @intCast(cols)) + col;
            const expected: f32 = switch (row) {
                0 => @floatFromInt(col % 31),
                1 => @floatFromInt(1000 + @as(i32, @intCast(col % 31))),
                else => -1.0,
            };
            try testing.expectApproxEqAbs(expected, result[flat_idx], 0.01);
        }
    }
}

test "dispatchSetRows wide cache-like f32 destination preserves later indexed rows" {
    const allocator = testing.allocator;
    var ctx = TestContext.init(allocator) catch |err| {
        if (err == error.VulkanUnavailable or err == error.GgmlInitFailed) return;
        return err;
    };
    defer ctx.deinit();

    const cols: i64 = 1024;
    const dst_rows: i64 = 4;
    const src_rows: i64 = 2;

    const src = ggml.ggml_new_tensor_2d(ctx.ggml_ctx, .F32, cols, src_rows);
    const src_count: usize = @intCast(cols * src_rows);
    var src_host = try allocator.alloc(f32, src_count);
    defer allocator.free(src_host);
    for (0..@as(usize, @intCast(cols))) |col| {
        src_host[col] = @floatFromInt(col % 31);
        src_host[@as(usize, @intCast(cols)) + col] = @floatFromInt(1000 + @as(i32, @intCast(col % 31)));
    }
    src.data = @ptrCast(src_host.ptr);
    _ = try ctx.buf_ctx.allocateAndUpload(src);

    const dst = ggml.ggml_new_tensor_3d(ctx.ggml_ctx, .F32, cols, dst_rows, 1);
    const dst_count: usize = @intCast(cols * dst_rows);
    const dst_host = try allocator.alloc(f32, dst_count);
    defer allocator.free(dst_host);
    for (dst_host) |*value| value.* = -1.0;
    dst.data = @ptrCast(dst_host.ptr);
    _ = try ctx.buf_ctx.allocateAndUpload(dst);

    const indices = ggml.ggml_new_tensor_1d(ctx.ggml_ctx, .I32, src_rows);
    var indices_host = [_]i32{ 0, 1 };
    indices.data = @ptrCast(indices_host[0..].ptr);
    _ = try ctx.buf_ctx.allocateAndUpload(indices);

    const output = ggml.ggml_set_rows(ctx.ggml_ctx, dst, src, indices);
    _ = try ctx.buf_ctx.allocateForTensor(output);

    try ctx.executeGraph(output);

    const result = try ctx.readF32(output);
    defer allocator.free(result);

    for (0..@as(usize, @intCast(dst_rows))) |row| {
        for (0..@as(usize, @intCast(cols))) |col| {
            const flat_idx = row * @as(usize, @intCast(cols)) + col;
            const expected: f32 = switch (row) {
                0 => @floatFromInt(col % 31),
                1 => @floatFromInt(1000 + @as(i32, @intCast(col % 31))),
                else => -1.0,
            };
            try testing.expectApproxEqAbs(expected, result[flat_idx], 0.01);
        }
    }
}
