// Test Execution Helper - Simplified interface for testing compute operations
//
// Provides a high-level API to execute single operations for testing purposes,
// without needing full graph context setup.

const std = @import("std");
const ggml = @import("../../../../ggml.zig");
const vk_mod = @import("../../core/vk.zig");
const vk = vk_mod.vk;

const device_mod = @import("../../device/device.zig");
const device_init = @import("../../device/device_init.zig");
const buffer_context = @import("../../memory/buffer_context.zig");
const buffer = @import("../../memory/buffer.zig");
const pipeline = @import("../../pipeline/pipeline.zig");
const pipeline_registry = @import("../../pipeline/registry.zig");
const context_mod = @import("../../core/context.zig");
const queue = @import("../../device/queue.zig");
const descriptor = @import("../../pipeline/descriptor.zig");
const ops = @import("../../compute/ops.zig");
const push_constants = @import("../../pipeline/push_constants.zig");
const graph = @import("../../compute/graph.zig");
const op_impl = @import("../../compute/ops/index.zig");

fn toOpsType(t: ggml.ggml_type) ops.GgmlType {
    return switch (t) {
        .F32 => .f32,
        .F16 => .f16,
        .BF16 => .bf16,
        else => .f32,
    };
}

pub const ExecutionError = error{
    DeviceNotFound,
    BufferNotFound,
    PipelineNotFound,
    ContextNotFound,
    CommandBufferFailed,
    SubmitFailed,
    InvalidTensor,
    OutOfMemory,
};

fn mapOpError(err: op_impl.OpError) ExecutionError {
    return switch (err) {
        op_impl.OpError.NoDevice => ExecutionError.DeviceNotFound,
        op_impl.OpError.NoPipeline => ExecutionError.PipelineNotFound,
        op_impl.OpError.InvalidTensor, op_impl.OpError.InvalidType => ExecutionError.InvalidTensor,
        op_impl.OpError.DispatchFailed, op_impl.OpError.NotImplemented => ExecutionError.CommandBufferFailed,
        op_impl.OpError.SyncFailed => ExecutionError.SubmitFailed,
        op_impl.OpError.OutOfMemory => ExecutionError.OutOfMemory,
    };
}

/// Simple execution context for testing
pub const TestExecutionContext = struct {
    device: *device_mod.VkDevice,
    buffer_ctx: *buffer_context.BufferContext,
    allocator: std.mem.Allocator,
    descriptor_pool: ?vk.DescriptorPool = null,
    descriptor_set_layout: ?vk.DescriptorSetLayout = null,
    command_pool: ?vk.CommandPool = null,
    owns_pipeline_registry: bool = false,

    pub fn init(allocator: std.mem.Allocator) !TestExecutionContext {
        const dev = device_mod.getDevice(0) orelse device_init.getDevice(allocator, 0) catch return ExecutionError.DeviceNotFound;

        if (buffer_context.getGlobalContext() == null) {
            try buffer_context.initGlobalContext(allocator, dev);
        }
        const buf_ctx = buffer_context.getGlobalContext() orelse return ExecutionError.ContextNotFound;

        var ctx = TestExecutionContext{
            .device = dev,
            .buffer_ctx = buf_ctx,
            .allocator = allocator,
        };

        try ctx.ensurePipelineRegistry();

        // Create descriptor set layout for testing
        try ctx.createDescriptorSetLayout();
        try ctx.createDescriptorPool();

        return ctx;
    }

    fn ensurePipelineRegistry(self: *TestExecutionContext) !void {
        if (!self.device.pipeline_registry_initialized) {
            self.device.loadVendoredShaders() catch {};
            self.device.pipeline_registry = pipeline_registry.PipelineRegistry.init(self.device.allocator, self.device);
            try self.device.pipeline_registry.loadShaders();
            self.device.pipeline_registry_initialized = true;
            self.owns_pipeline_registry = true;
        }
    }

    fn initGraphDispatchContext(self: *TestExecutionContext) !graph.GraphComputeContext {
        const vkd = self.device.vkd orelse return ExecutionError.DeviceNotFound;

        _ = buffer_context.setActiveDevice(self.device.idx);
        if (buffer_context.getGlobalContext()) |buf_ctx| {
            try buf_ctx.flushDeferredZeros();
        }

        try context_mod.deviceWaitIdleSerializedWithMutex(&self.device.queue_api_mutex, vkd, self.device.device);
        if (self.device.descriptor_pool_initialized) {
            self.device.descriptor_pool.reset();
        }

        var graph_ctx = graph.GraphComputeContext.init(self.allocator);
        graph_ctx.device = self.device;
        const vk_ctx = context_mod.create_temporary_context(self.allocator, &self.device.compute_queue.cmd_pool) catch {
            return ExecutionError.OutOfMemory;
        };
        vk_ctx.device_tuning = &self.device.tuning;
        graph_ctx.compute_ctx = vk_ctx;
        graph_ctx.owns_compute_ctx = true;

        context_mod.ctx_begin(graph_ctx.compute_ctx.?, self.device.device, vkd) catch {
            graph_ctx.deinit();
            return ExecutionError.CommandBufferFailed;
        };

        return graph_ctx;
    }

    fn abortGraphDispatch(self: *TestExecutionContext, graph_ctx: *graph.GraphComputeContext) void {
        const vkd = self.device.vkd orelse return;
        if (graph_ctx.compute_ctx) |compute_ctx| {
            context_mod.ctx_end(compute_ctx, vkd) catch {};
        }
    }

    fn submitGraphDispatch(self: *TestExecutionContext, graph_ctx: *graph.GraphComputeContext) !void {
        const vkd = self.device.vkd orelse return ExecutionError.DeviceNotFound;
        const compute_ctx = graph_ctx.compute_ctx orelse return ExecutionError.ContextNotFound;

        context_mod.ctx_end(compute_ctx, vkd) catch return ExecutionError.CommandBufferFailed;
        context_mod.execute_staging_inputs(compute_ctx);
        context_mod.submit(compute_ctx, .null_handle, vkd, self.device.compute_queue.queue) catch {
            return ExecutionError.SubmitFailed;
        };
        try queue.waitIdleSerializedWithMutex(&self.device.queue_api_mutex, vkd, self.device.compute_queue.queue);
        context_mod.queue_command_pools_cleanup(self.device, vkd) catch {};
    }

    pub fn deinit(self: *TestExecutionContext) void {
        if (self.device.vkd) |vkd| {
            if (self.descriptor_pool) |pool| {
                vkd.destroyDescriptorPool(self.device.device, pool, null);
            }
            if (self.descriptor_set_layout) |layout| {
                vkd.destroyDescriptorSetLayout(self.device.device, layout, null);
            }
            if (self.command_pool) |pool| {
                vkd.destroyCommandPool(self.device.device, pool, null);
            }
        }

        if (self.owns_pipeline_registry) {
            self.device.pipeline_registry.deinit();
            self.device.pipeline_registry_initialized = false;
        }
    }

    fn createDescriptorSetLayout(self: *TestExecutionContext) !void {
        const vkd = self.device.vkd orelse return ExecutionError.DeviceNotFound;

        // Match vendor behavior: fixed descriptor set layout with MAX_PARAMETER_COUNT bindings.
        var bindings: [descriptor.MAX_PARAMETER_COUNT]vk.DescriptorSetLayoutBinding = undefined;
        for (0..descriptor.MAX_PARAMETER_COUNT) |i| {
            bindings[i] = .{
                .binding = @intCast(i),
                .descriptor_type = .storage_buffer,
                .descriptor_count = 1,
                .stage_flags = .{ .compute = true },
                .p_immutable_samplers = null,
            };
        }

        const layout_info = vk.DescriptorSetLayoutCreateInfo{
            .binding_count = descriptor.MAX_PARAMETER_COUNT,
            .p_bindings = &bindings,
            .flags = .{},
        };

        self.descriptor_set_layout = try vkd.createDescriptorSetLayout(self.device.device, &layout_info, null);
    }

    fn createDescriptorPool(self: *TestExecutionContext) !void {
        const vkd = self.device.vkd orelse return ExecutionError.DeviceNotFound;

        const pool_size = vk.DescriptorPoolSize{
            .type = .storage_buffer,
            .descriptor_count = descriptor.MAX_PARAMETER_COUNT * 128, // Enough for multiple test runs
        };

        const pool_info = vk.DescriptorPoolCreateInfo{
            .max_sets = 32,
            .pool_size_count = 1,
            .p_pool_sizes = @ptrCast(&pool_size),
            .flags = .{ .free_descriptor_set = true },
        };

        self.descriptor_pool = try vkd.createDescriptorPool(self.device.device, &pool_info, null);
    }

    fn allocateDescriptorSet(self: *TestExecutionContext) !vk.DescriptorSet {
        const vkd = self.device.vkd orelse return ExecutionError.DeviceNotFound;

        const alloc_info = vk.DescriptorSetAllocateInfo{
            .descriptor_pool = self.descriptor_pool.?,
            .descriptor_set_count = 1,
            .p_set_layouts = @ptrCast(&self.descriptor_set_layout.?),
        };

        var desc_set: vk.DescriptorSet = undefined;
        try vkd.allocateDescriptorSets(self.device.device, &alloc_info, @ptrCast(&desc_set));
        return desc_set;
    }

    fn updateDescriptorSet(
        self: *TestExecutionContext,
        desc_set: vk.DescriptorSet,
        descriptor_infos: []const vk.DescriptorBufferInfo,
    ) !void {
        const vkd = self.device.vkd orelse return ExecutionError.DeviceNotFound;

        std.debug.assert(descriptor_infos.len <= descriptor.MAX_PARAMETER_COUNT);

        var dummy_image_info: vk.DescriptorImageInfo = std.mem.zeroes(vk.DescriptorImageInfo);
        var dummy_texel_view: vk.BufferView = .null_handle;
        var writes: [descriptor.MAX_PARAMETER_COUNT]vk.WriteDescriptorSet = undefined;

        for (descriptor_infos, 0..) |_, i| {
            writes[i] = .{
                .dst_set = desc_set,
                .dst_binding = @intCast(i),
                .dst_array_element = 0,
                .descriptor_count = 1,
                .descriptor_type = .storage_buffer,
                .p_image_info = @ptrCast(&dummy_image_info),
                .p_buffer_info = @ptrCast(&descriptor_infos[i]),
                .p_texel_buffer_view = @ptrCast(&dummy_texel_view),
            };
        }

        vkd.updateDescriptorSets(self.device.device, writes[0..descriptor_infos.len], null);
    }

    fn ensureCommandPool(self: *TestExecutionContext) !void {
        if (self.command_pool != null) return;

        const vkd = self.device.vkd orelse return ExecutionError.DeviceNotFound;
        const pool_info = vk.CommandPoolCreateInfo{
            .queue_family_index = self.device.compute_queue.queue_family_index,
            .flags = .{ .reset_command_buffer = true },
        };
        self.command_pool = try vkd.createCommandPool(self.device.device, &pool_info, null);
    }

    fn descriptorInfoForTensor(
        self: *TestExecutionContext,
        tensor: *ggml.ggml_tensor_struct,
    ) !vk.DescriptorBufferInfo {
        _ = self.buffer_ctx.getTensorBuffer(tensor) orelse return ExecutionError.BufferNotFound;
        return op_impl.getBufferInfo(@ptrCast(tensor), self.device);
    }

    fn dispatchWithPipeline(
        self: *TestExecutionContext,
        pipe: *pipeline.VkPipeline,
        descriptor_infos: []const vk.DescriptorBufferInfo,
        push_constant_bytes: []const u8,
        elements: [3]u32,
    ) !void {
        const vkd = self.device.vkd orelse return ExecutionError.DeviceNotFound;

        try self.ensureCommandPool();

        const cmd_alloc_info = vk.CommandBufferAllocateInfo{
            .command_pool = self.command_pool.?,
            .level = .primary,
            .command_buffer_count = 1,
        };
        var cmd_buffer: vk.CommandBuffer = undefined;
        try vkd.allocateCommandBuffers(self.device.device, &cmd_alloc_info, @ptrCast(&cmd_buffer));

        const desc_set = try self.allocateDescriptorSet();
        try self.updateDescriptorSet(desc_set, descriptor_infos);

        const begin_info = vk.CommandBufferBeginInfo{
            .flags = .{ .one_time_submit = true },
            .p_inheritance_info = null,
        };
        try vkd.beginCommandBuffer(cmd_buffer, &begin_info);

        vkd.cmdBindPipeline(cmd_buffer, .compute, pipe.pipeline);
        vkd.cmdBindDescriptorSets(
            cmd_buffer,
            .compute,
            pipe.layout,
            0,
            &.{desc_set},
            null,
        );

        if (push_constant_bytes.len > 0) {
            vkd.cmdPushConstants(
                cmd_buffer,
                pipe.layout,
                .{ .compute = true },
                0,
                @intCast(push_constant_bytes.len),
                push_constant_bytes.ptr,
            );
        }

        const workgroups = [3]u32{
            if (pipe.wg_denoms[0] == 0) 0 else (elements[0] + pipe.wg_denoms[0] - 1) / pipe.wg_denoms[0],
            if (pipe.wg_denoms[1] == 0) 0 else (elements[1] + pipe.wg_denoms[1] - 1) / pipe.wg_denoms[1],
            if (pipe.wg_denoms[2] == 0) 0 else (elements[2] + pipe.wg_denoms[2] - 1) / pipe.wg_denoms[2],
        };

        vkd.cmdDispatch(cmd_buffer, workgroups[0], workgroups[1], workgroups[2]);

        try vkd.endCommandBuffer(cmd_buffer);

        const submit_info = vk.SubmitInfo{
            .wait_semaphore_count = 0,
            .p_wait_semaphores = undefined,
            .p_wait_dst_stage_mask = undefined,
            .command_buffer_count = 1,
            .p_command_buffers = @ptrCast(&cmd_buffer),
            .signal_semaphore_count = 0,
            .p_signal_semaphores = undefined,
        };
        try queue.submitSerializedWithMutex(&self.device.queue_api_mutex, vkd, self.device.compute_queue.queue, &.{submit_info}, .null_handle);
        try queue.waitIdleSerializedWithMutex(&self.device.queue_api_mutex, vkd, self.device.compute_queue.queue);

        vkd.freeCommandBuffers(self.device.device, self.command_pool.?, &.{cmd_buffer});
        try vkd.freeDescriptorSets(self.device.device, self.descriptor_pool.?, &.{desc_set});
    }

    fn isNormalizationOp(op: ops.GgmlOp) bool {
        return switch (op) {
            .norm, .rms_norm, .l2_norm, .group_norm => true,
            else => false,
        };
    }

    fn tensorParamF32(tensor: *ggml.ggml_tensor_struct, index: usize) f32 {
        return @bitCast(tensor.op_params[index]);
    }

    fn executeNormOp(
        self: *TestExecutionContext,
        op: ops.GgmlOp,
        src: *ggml.ggml_tensor_struct,
        dst: *ggml.ggml_tensor_struct,
        custom_params: ?[2]f32,
    ) !void {
        const pipe_registry = &self.device.pipeline_registry;
        const src_type = toOpsType(src.type_);
        const dst_type = toOpsType(dst.type_);
        const candidate = if (op == .rms_norm)
            pipe_registry.getPipelineForRmsNorm(src_type, dst_type, @intCast(src.dims[0]))
        else
            pipe_registry.getPipelineForNormOp(op, src_type, dst_type);
        const selected_pipe = candidate orelse return ExecutionError.PipelineNotFound;

        switch (op) {
            .norm, .l2_norm => {
                const eps = if (custom_params) |params| params[0] else tensorParamF32(dst, 0);
                // Must match the real dispatchers (dispatchNorm/dispatchL2Norm): the shader
                // guards on `row >= p.KY`, so a zero row count would skip every workgroup.
                const pc = push_constants.OpPushConstants{
                    .KX = @intCast(src.dims[0]),
                    .KY = @intCast(op_impl.tensorNRows(@ptrCast(src))),
                    .param1 = eps,
                    .param2 = 0.0,
                };
                const descriptor_infos = [_]vk.DescriptorBufferInfo{
                    try self.descriptorInfoForTensor(src),
                    try self.descriptorInfoForTensor(dst),
                };
                try self.dispatchWithPipeline(
                    selected_pipe,
                    &descriptor_infos,
                    std.mem.asBytes(&pc),
                    op_impl.calcRowElements(op_impl.tensorNRows(@ptrCast(src))),
                );
            },
            .group_norm => {
                const num_groups: u32 = if (custom_params) |params|
                    @intFromFloat(params[1])
                else
                    @intCast(dst.op_params[0]);
                if (num_groups == 0) return ExecutionError.InvalidTensor;

                const eps = if (custom_params) |params| params[0] else tensorParamF32(dst, 1);
                const ne0: u64 = @intCast(src.dims[0]);
                const ne1: u64 = @intCast(src.dims[1]);
                const ne2: u64 = @intCast(src.dims[2]);
                const ng: u64 = @intCast(num_groups);
                const ne2_per_group: u64 = (ne2 + ng - 1) / ng;
                const group_size: u32 = @intCast(ne0 * ne1 * ne2_per_group);

                const pc = push_constants.OpPushConstants{
                    .KX = group_size,
                    .KY = 0,
                    .param1 = eps,
                    .param2 = @floatFromInt(num_groups),
                };
                const descriptor_infos = [_]vk.DescriptorBufferInfo{
                    try self.descriptorInfoForTensor(src),
                    try self.descriptorInfoForTensor(dst),
                };
                try self.dispatchWithPipeline(
                    selected_pipe,
                    &descriptor_infos,
                    std.mem.asBytes(&pc),
                    .{ num_groups * @as(u32, @intCast(src.dims[3])), 1, 1 },
                );
            },
            .rms_norm => {
                const eps = if (custom_params) |params| params[0] else tensorParamF32(dst, 0);
                var pc = op_impl.initBinaryPushConstants(
                    @ptrCast(src),
                    @ptrCast(src),
                    @ptrCast(dst),
                );
                pc.param1 = eps;

                const src_info = try self.descriptorInfoForTensor(src);
                const dst_info = try self.descriptorInfoForTensor(dst);
                const descriptor_infos = [_]vk.DescriptorBufferInfo{
                    src_info,
                    src_info,
                    dst_info,
                    src_info,
                };
                try self.dispatchWithPipeline(
                    selected_pipe,
                    &descriptor_infos,
                    std.mem.asBytes(&pc),
                    .{
                        @intCast(src.dims[1]),
                        @intCast(src.dims[2]),
                        @intCast(src.dims[3]),
                    },
                );
            },
            else => return ExecutionError.PipelineNotFound,
        }
    }

    pub fn executeUnaryElementwiseOp(
        self: *TestExecutionContext,
        unary_op: ops.GgmlUnaryOp,
        src: *ggml.ggml_tensor_struct,
        dst: *ggml.ggml_tensor_struct,
    ) !void {
        const pipe_registry = &self.device.pipeline_registry;
        const pipe = pipe_registry.getPipelineForUnaryElementwise(
            unary_op,
            toOpsType(src.type_),
            toOpsType(dst.type_),
        ) orelse return ExecutionError.PipelineNotFound;

        var pc = op_impl.initUnaryPushConstants(
            @ptrCast(src),
            @ptrCast(dst),
        );
        const descriptor_infos = [_]vk.DescriptorBufferInfo{
            try self.descriptorInfoForTensor(src),
            try self.descriptorInfoForTensor(dst),
        };
        try self.dispatchWithPipeline(
            pipe,
            &descriptor_infos,
            std.mem.asBytes(&pc),
            op_impl.calcStandardElements(op_impl.tensorNElements(@ptrCast(src))),
        );
    }

    /// Execute a simple binary operation (ADD, MUL, SUB, DIV)
    pub fn executeBinaryOp(
        self: *TestExecutionContext,
        op: ops.GgmlOp,
        src0: *ggml.ggml_tensor_struct,
        src1: *ggml.ggml_tensor_struct,
        dst: *ggml.ggml_tensor_struct,
    ) !void {
        if (op == .solve_tri) {
            var graph_ctx = try self.initGraphDispatchContext();
            defer graph_ctx.deinit();
            errdefer self.abortGraphDispatch(&graph_ctx);

            op_impl.dispatchSolveTri(&graph_ctx, @ptrCast(src0), @ptrCast(src1), @ptrCast(dst)) catch |err| {
                return mapOpError(err);
            };
            return self.submitGraphDispatch(&graph_ctx);
        }

        if (op == .concat) {
            var graph_ctx = try self.initGraphDispatchContext();
            defer graph_ctx.deinit();
            errdefer self.abortGraphDispatch(&graph_ctx);

            op_impl.dispatchConcat(&graph_ctx, @ptrCast(src0), @ptrCast(src1), @ptrCast(dst)) catch |err| {
                return mapOpError(err);
            };
            return self.submitGraphDispatch(&graph_ctx);
        }

        const pipe_registry = &self.device.pipeline_registry;
        const pipe = pipe_registry.getPipelineForBinaryOp(
            op,
            toOpsType(src0.type_),
            toOpsType(src1.type_),
            toOpsType(dst.type_),
        ) orelse return ExecutionError.PipelineNotFound;
        const pc = op_impl.initBinaryPushConstants(
            @ptrCast(src0),
            @ptrCast(src1),
            @ptrCast(dst),
        );

        const descriptor_infos = [_]vk.DescriptorBufferInfo{
            try self.descriptorInfoForTensor(src0),
            try self.descriptorInfoForTensor(src1),
            try self.descriptorInfoForTensor(dst),
        };
        try self.dispatchWithPipeline(
            pipe,
            &descriptor_infos,
            std.mem.asBytes(&pc),
            .{ @intCast(op_impl.tensorNElements(@ptrCast(dst))), 1, 1 },
        );
    }

    /// Execute a unary operation (SQR, SQRT, SIN, COS, LOG, etc.)
    pub fn executeUnaryOp(
        self: *TestExecutionContext,
        op: ops.GgmlOp,
        src: *ggml.ggml_tensor_struct,
        dst: *ggml.ggml_tensor_struct,
    ) !void {
        switch (op) {
            .abs => return self.executeUnaryElementwiseOp(.abs, src, dst),
            .sgn => return self.executeUnaryElementwiseOp(.sgn, src, dst),
            .neg => return self.executeUnaryElementwiseOp(.neg, src, dst),
            .step => return self.executeUnaryElementwiseOp(.step, src, dst),
            .tanh => return self.executeUnaryElementwiseOp(.tanh, src, dst),
            .elu => return self.executeUnaryElementwiseOp(.elu, src, dst),
            else => {},
        }

        switch (op) {
            .soft_max, .diag_mask_inf, .rope, .sum, .sum_rows, .cumsum, .argsort, .top_k, .leaky_relu => {
                var graph_ctx = try self.initGraphDispatchContext();
                defer graph_ctx.deinit();
                errdefer self.abortGraphDispatch(&graph_ctx);

                switch (op) {
                    .soft_max => op_impl.dispatchSoftMax(
                        &graph_ctx,
                        @ptrCast(src),
                        if (dst.src[1]) |tensor| @ptrCast(tensor) else null,
                        if (dst.src[2]) |tensor| @ptrCast(tensor) else null,
                        @ptrCast(dst),
                    ) catch |err| return mapOpError(err),
                    .diag_mask_inf => op_impl.dispatchDiagMaskInf(&graph_ctx, @ptrCast(src), @ptrCast(dst)) catch |err| return mapOpError(err),
                    .rope => op_impl.dispatchRope(
                        &graph_ctx,
                        @ptrCast(src),
                        if (dst.src[1]) |tensor| @ptrCast(tensor) else null,
                        if (dst.src[2]) |tensor| @ptrCast(tensor) else null,
                        @ptrCast(dst),
                    ) catch |err| return mapOpError(err),
                    .sum, .sum_rows => op_impl.dispatchSum(&graph_ctx, @ptrCast(src), @ptrCast(dst)) catch |err| return mapOpError(err),
                    .cumsum => op_impl.dispatchCumsum(&graph_ctx, @ptrCast(src), @ptrCast(dst)) catch |err| return mapOpError(err),
                    .argsort => op_impl.dispatchArgsort(&graph_ctx, @ptrCast(src), @ptrCast(dst)) catch |err| return mapOpError(err),
                    .top_k => op_impl.dispatchTopK(&graph_ctx, @ptrCast(src), @ptrCast(dst)) catch |err| return mapOpError(err),
                    .leaky_relu => op_impl.dispatchLeakyRelu(&graph_ctx, @ptrCast(src), @ptrCast(dst)) catch |err| return mapOpError(err),
                    else => unreachable,
                }

                return self.submitGraphDispatch(&graph_ctx);
            },
            else => {},
        }

        if (isNormalizationOp(op)) {
            return self.executeNormOp(op, src, dst, null);
        }

        const pipe_registry = &self.device.pipeline_registry;
        const pipe = pipe_registry.getPipelineForUnaryOp(
            op,
            toOpsType(src.type_),
            toOpsType(dst.type_),
        ) orelse return ExecutionError.PipelineNotFound;
        const pc = op_impl.initUnaryPushConstants(
            @ptrCast(src),
            @ptrCast(dst),
        );

        const descriptor_infos = [_]vk.DescriptorBufferInfo{
            try self.descriptorInfoForTensor(src),
            try self.descriptorInfoForTensor(dst),
        };
        try self.dispatchWithPipeline(
            pipe,
            &descriptor_infos,
            std.mem.asBytes(&pc),
            .{ @intCast(op_impl.tensorNElements(@ptrCast(dst))), 1, 1 },
        );
    }

    /// Execute a destination-only op (currently ARANGE and FILL).
    pub fn executeDestinationOnlyOp(
        self: *TestExecutionContext,
        op: ops.GgmlOp,
        dst: *ggml.ggml_tensor_struct,
    ) !void {
        var graph_ctx = try self.initGraphDispatchContext();
        defer graph_ctx.deinit();
        errdefer self.abortGraphDispatch(&graph_ctx);

        switch (op) {
            .arange => op_impl.dispatchArange(&graph_ctx, @ptrCast(dst)) catch |err| return mapOpError(err),
            .fill => op_impl.dispatchFill(&graph_ctx, @ptrCast(dst)) catch |err| return mapOpError(err),
            else => return ExecutionError.PipelineNotFound,
        }

        return self.submitGraphDispatch(&graph_ctx);
    }

    pub fn executeIm2Col(
        self: *TestExecutionContext,
        kernel: *ggml.ggml_tensor_struct,
        input: *ggml.ggml_tensor_struct,
        dst: *ggml.ggml_tensor_struct,
    ) !void {
        dst.src[0] = kernel;
        dst.src[1] = input;

        var graph_ctx = try self.initGraphDispatchContext();
        defer graph_ctx.deinit();
        errdefer self.abortGraphDispatch(&graph_ctx);

        op_impl.dispatchIm2Col(&graph_ctx, @ptrCast(kernel), @ptrCast(dst)) catch |err| {
            return mapOpError(err);
        };

        return self.submitGraphDispatch(&graph_ctx);
    }

    pub fn executeTimestepEmbedding(
        self: *TestExecutionContext,
        src: *ggml.ggml_tensor_struct,
        dst: *ggml.ggml_tensor_struct,
    ) !void {
        dst.src[0] = src;

        var graph_ctx = try self.initGraphDispatchContext();
        defer graph_ctx.deinit();
        errdefer self.abortGraphDispatch(&graph_ctx);

        op_impl.dispatchTimestepEmbedding(&graph_ctx, @ptrCast(src), @ptrCast(dst)) catch |err| {
            return mapOpError(err);
        };

        return self.submitGraphDispatch(&graph_ctx);
    }

    pub fn executePool2d(
        self: *TestExecutionContext,
        src: *ggml.ggml_tensor_struct,
        dst: *ggml.ggml_tensor_struct,
    ) !void {
        dst.src[0] = src;

        var graph_ctx = try self.initGraphDispatchContext();
        defer graph_ctx.deinit();
        errdefer self.abortGraphDispatch(&graph_ctx);

        op_impl.dispatchPool(&graph_ctx, @ptrCast(src), @ptrCast(dst)) catch |err| {
            return mapOpError(err);
        };

        return self.submitGraphDispatch(&graph_ctx);
    }

    /// Execute a unary operation with parameters (SCALE, CLAMP, etc.)
    pub fn executeUnaryOpWithParams(
        self: *TestExecutionContext,
        op: ops.GgmlOp,
        src: *ggml.ggml_tensor_struct,
        dst: *ggml.ggml_tensor_struct,
        param1: f32,
        param2: f32,
    ) !void {
        if (isNormalizationOp(op)) {
            return self.executeNormOp(op, src, dst, .{ param1, param2 });
        }

        const pipe_registry = &self.device.pipeline_registry;
        const pipe = pipe_registry.getPipelineForUnaryOp(
            op,
            toOpsType(src.type_),
            toOpsType(dst.type_),
        ) orelse return ExecutionError.PipelineNotFound;
        var pc = op_impl.initUnaryPushConstants(
            @ptrCast(src),
            @ptrCast(dst),
        );
        pc.param1 = param1;
        pc.param2 = param2;

        const descriptor_infos = [_]vk.DescriptorBufferInfo{
            try self.descriptorInfoForTensor(src),
            try self.descriptorInfoForTensor(dst),
        };
        try self.dispatchWithPipeline(
            pipe,
            &descriptor_infos,
            std.mem.asBytes(&pc),
            .{ @intCast(op_impl.tensorNElements(@ptrCast(dst))), 1, 1 },
        );
    }

    /// Synchronize GPU - wait for all operations to complete
    pub fn synchronize(self: *TestExecutionContext) !void {
        const vkd = self.device.vkd orelse return;
        if (self.device.compute_queue.queue != .null_handle) {
            try queue.waitIdleSerializedWithMutex(&self.device.queue_api_mutex, vkd, self.device.compute_queue.queue);
        }
    }
};

// ============================================================================
// Minimal Compute Dispatch for Testing
// ============================================================================

/// Simple compute dispatch for testing - creates command buffer, binds pipeline,
/// dispatches compute, and waits for completion.
/// This is a simplified version for testing only - production code uses the
/// full dispatch.zig infrastructure with batching and optimization.
pub fn dispatchComputeSimple(
    device: *device_mod.VkDevice,
    allocator: std.mem.Allocator,
    pipeline_handle: vk.Pipeline,
    workgroup_count_x: u32,
    workgroup_count_y: u32,
    workgroup_count_z: u32,
) !void {
    _ = allocator;

    const vkd = device.vkd orelse return ExecutionError.DeviceNotFound;

    // 1. Create a temporary command pool
    const pool_info = vk.CommandPoolCreateInfo{
        .queue_family_index = device.compute_queue.queue_family_index,
        .flags = .{ .reset_command_buffer = true },
    };
    const command_pool = try vkd.createCommandPool(device.device, &pool_info, null);
    defer vkd.destroyCommandPool(device.device, command_pool, null);

    // 2. Allocate command buffer
    const cmd_alloc_info = vk.CommandBufferAllocateInfo{
        .command_pool = command_pool,
        .level = .primary,
        .command_buffer_count = 1,
    };
    var cmd_buffer: vk.CommandBuffer = undefined;
    try vkd.allocateCommandBuffers(device.device, &cmd_alloc_info, @ptrCast(&cmd_buffer));

    // 3. Begin command buffer
    const begin_info = vk.CommandBufferBeginInfo{
        .flags = .{ .one_time_submit = true },
        .p_inheritance_info = null,
    };
    try vkd.beginCommandBuffer(cmd_buffer, &begin_info);

    // 4. Bind compute pipeline
    vkd.cmdBindPipeline(cmd_buffer, .compute, pipeline_handle);

    // 5. TODO: Bind descriptor sets (needs descriptor set parameter)
    // 6. TODO: Push constants (needs layout and data parameter)

    // 7. Dispatch compute workgroups
    vkd.cmdDispatch(cmd_buffer, workgroup_count_x, workgroup_count_y, workgroup_count_z);

    // 8. End command buffer
    try vkd.endCommandBuffer(cmd_buffer);

    // 9. Submit to compute queue
    const submit_info = vk.SubmitInfo{
        .wait_semaphore_count = 0,
        .p_wait_semaphores = undefined,
        .p_wait_dst_stage_mask = undefined,
        .command_buffer_count = 1,
        .p_command_buffers = @ptrCast(&cmd_buffer),
        .signal_semaphore_count = 0,
        .p_signal_semaphores = undefined,
    };
    try queue.submitSerializedWithMutex(&device.queue_api_mutex, vkd, device.compute_queue.queue, &.{submit_info}, .null_handle);

    // 10. Wait for completion
    try queue.waitIdleSerializedWithMutex(&device.queue_api_mutex, vkd, device.compute_queue.queue);

    // Free command buffer
    vkd.freeCommandBuffers(device.device, command_pool, &.{cmd_buffer});
}

test "tensorParamF32: preserves negative float bits" {
    var tensor = std.mem.zeroes(ggml.ggml_tensor_struct);
    const values = [_]f32{ -1.5, -0.0, 0.0, 2.5 };
    for (values, 0..) |value, i| {
        tensor.op_params[i] = @bitCast(value);
        try std.testing.expectEqual(@as(u32, @bitCast(value)), @as(u32, @bitCast(TestExecutionContext.tensorParamF32(&tensor, i))));
    }
}
