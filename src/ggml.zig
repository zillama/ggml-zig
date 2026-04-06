const std = @import("std");
const builtin = @import("builtin");
const types = @import("types.zig");
const tensor = @import("tensor.zig");
const graph = @import("graph.zig");

// Backend registry / selection (kept separate to avoid circular deps).
pub const backend = @import("backend.zig");

// Backend modules
pub const backends = struct {
    pub const vulkan = @import("backends/vulkan.zig");
};

// Re-export the vulkan-zig bindings so sub-modules can access them.
// The "vulkan" module is injected by build.zig as an import to the ggml module.
pub const vulkan_bindings = @import("vulkan");

// Re-export the graph evaluation order so other modules (like `tensor.zig`)
// can reference the enum without importing `graph.zig` directly and risk
// creating import cycles.
pub const ggml_cgraph_eval_order = graph.ggml_cgraph_eval_order;

// Memory alignment used for GGML allocations. Mirrors the vendor `GGML_MEM_ALIGN`.
pub const GGML_MEM_ALIGN = types.GGML_MEM_ALIGN;
// Alignment to use when allocating tensor headers/data so casts to `ggml_tensor_struct`
// remain valid across allocators.
pub const GGML_TENSOR_ALIGNMENT: std.mem.Alignment = @as(std.mem.Alignment, @enumFromInt(std.math.log2_int(usize, @alignOf(ggml_tensor_struct))));
// Raw alignment value for use in aligned slice types
pub const GGML_TENSOR_ALIGN_VALUE: comptime_int = @alignOf(ggml_tensor_struct);

// Re-export shared constants and enums from types.zig to avoid circular
// imports and keep the `ggml.*` API surface stable.
pub const GGML_MAX_DIMS = types.GGML_MAX_DIMS;
pub const GGML_MAX_PARAMS = types.GGML_MAX_PARAMS;
pub const GGML_MAX_SRC = types.GGML_MAX_SRC;
pub const GGML_MAX_N_THREADS = types.GGML_MAX_N_THREADS;
pub const GGML_MAX_OP_PARAMS = types.GGML_MAX_OP_PARAMS;
pub const GGML_MAX_NAME = types.GGML_MAX_NAME;
pub const GGML_DEFAULT_N_THREADS = types.GGML_DEFAULT_N_THREADS;
pub const GGML_DEFAULT_GRAPH_SIZE = types.GGML_DEFAULT_GRAPH_SIZE;
pub const GGML_MROPE_SECTIONS = types.GGML_MROPE_SECTIONS;
pub const GGML_TYPE_COUNT = types.GGML_TYPE_COUNT;

pub const ggml_rope_type = types.ggml_rope_type;
pub const ggml_type = types.ggml_type;
pub const ggml_tensor_flag = types.ggml_tensor_flag;
pub const ggml_unary_op = types.ggml_unary_op;
pub const ggml_tri_type = types.ggml_tri_type;
pub const ggml_op = types.ggml_op;
pub const ggml_sort_order = types.ggml_sort_order;
pub const ggml_prec = types.ggml_prec;

// Initialization parameters for a GGML context.
// This is a simplified, Zig-idiomatic version of the vendor `ggml_init_params`:
// - `mem_size` was present in the C API to size a pool; here we accept a
//   general allocator and an optional `FixedBufferAllocator` for pool-backed
//   allocations. `no_alloc` disables data buffer allocation (useful for
//   building graphs without owning memory).
pub const ggml_init_params = struct {
    mem_size: usize,
    no_alloc: bool, // if true, ggml will not allocate memory for tensors
    pool_allocator: ?*std.heap.FixedBufferAllocator,
};

// Simple error set used by a few Zig wrappers. These are not a 1:1 mapping
// to vendor errors but are helpful for early runtime assertions.
pub const Error = error{
    InvalidShape,
    InvalidType,
    InvalidTensor,
    OutOfMemory,
};

// Re-export backend buffer types from `tensor.zig` so the rest of the
// module can refer to the vendor-like names without importing `tensor.zig`
// directly everywhere.
pub const ggml_backend_buffer_struct = tensor.ggml_backend_buffer_struct;
pub const ggml_backend_buffer = tensor.ggml_backend_buffer;

// The `ggml_tensor` ABI-compatible struct is defined in `tensor.zig`.
// We expose it here as `ggml_tensor` to match vendor naming used throughout
// the codebase (e.g., `ggml_new_tensor_*` constructors and op builders).
pub const ggml_tensor_struct = tensor.Tensor(GGML_MAX_DIMS, GGML_MAX_SRC, GGML_MAX_OP_PARAMS, GGML_MAX_NAME);
pub const ggml_tensor = ggml_tensor_struct;

pub const GGMLGraph = graph.Graph(ggml_tensor);

pub const ggml_cgraph = struct {
    // Execution graph wrapper used for forward/backward builds.
    // Mirrors vendor `ggml_cgraph` usage: stores the dependency graph,
    // gradient placeholders, and accumulation tensors produced during
    // backward passes.
    graph: GGMLGraph,
    // Tensors that will receive gradients during autodiff.
    grads: []*ggml_tensor,
    // Accumulators used to sum gradients when multiple contributions exist.
    grad_accs: []*ggml_tensor,

    pub fn init(allocator: std.mem.Allocator, size: i32) !@This() {
        return @This(){
            .graph = .{
                .size = size,
                .n_nodes = 0,
                .n_leafs = 0,
                .nodes = try allocator.alloc(*ggml_tensor, @intCast(size)),
                .leafs = try allocator.alloc(*ggml_tensor, @intCast(size)),
                .use_counts = try allocator.alloc(i32, @intCast(size)),
                .visited_hash_set = std.AutoHashMap(*ggml_tensor, usize).init(allocator),
                .order = .left_to_right,
            },
            .grads = try allocator.alloc(*ggml_tensor, @intCast(size)),
            .grad_accs = try allocator.alloc(*ggml_tensor, @intCast(size)),
        };
    }

    pub fn deinit(self: *@This(), allocator: std.mem.Allocator) void {
        allocator.free(self.graph.nodes);
        allocator.free(self.grads);
        allocator.free(self.grad_accs);
        allocator.free(self.graph.leafs);
        allocator.free(self.graph.use_counts);
        self.graph.visited_hash_set.deinit();
    }

    pub fn visit_parents(self: *@This(), node: *ggml_tensor) !usize {
        return try self.graph.visit_parents(node, ggml_tensor.get_dependencies, ggml_tensor.is_leaf_node);
    }

    pub fn build_forward_impl(self: *@This(), t: *ggml_tensor, expand: bool) !void {
        try self.graph.build_forward_impl(t, ggml_tensor.get_dependencies, ggml_tensor.is_leaf_node, expand);
    }

    pub fn build_forward_expand(self: *@This(), t: *ggml_tensor) !void {
        try self.build_forward_impl(t, true);
    }

    pub fn getNode(self: *const @This(), idx: usize) ?*anyopaque {
        if (idx >= @as(usize, @intCast(self.graph.n_nodes))) return null;
        return @ptrCast(self.graph.nodes[idx]);
    }
};

// Ported from vendor/llama.cpp/ggml/src/ggml-backend-impl.h: `struct ggml_backend_i`
pub const ggml_backend_i = extern struct {
    get_name: ?*anyopaque,
    free: ?*anyopaque,
    set_tensor_async: ?*anyopaque,
    get_tensor_async: ?*anyopaque,
    cpy_tensor_async: ?*anyopaque,
    synchronize: ?*anyopaque,
    graph_plan_create: ?*anyopaque,
    graph_plan_free: ?*anyopaque,
    graph_plan_update: ?*anyopaque,
    graph_plan_compute: ?*anyopaque,
    graph_compute: ?*anyopaque,
    event_record: ?*anyopaque,
    event_wait: ?*anyopaque,
    graph_optimize: ?*anyopaque,
};

// Ported from vendor/llama.cpp/ggml/src/ggml-backend-impl.h: `struct ggml_backend`
pub const ggml_backend_struct = extern struct {
    guid: ?*[16]u8,
    iface: ggml_backend_i,
    device: ?*anyopaque,
    context: ?*anyopaque,
};
pub const ggml_backend_t = *ggml_backend_struct;

// Ported from vendor/llama.cpp/ggml/src/ggml-backend-impl.h: `struct ggml_backend_event`
pub const ggml_backend_event = extern struct {
    device: ?*anyopaque,
    context: ?*anyopaque,
};
pub const ggml_backend_event_t = *ggml_backend_event;

// Minimal callback user-data struct used by scheduler callbacks in Zig.
// The vendor APIs use `void * user_data`; expose a small opaque container
// so Zig code can allocate and pass structured data when needed.
pub const ggml_cb_user_data_struct = extern struct {
    // opaque pointer reserved for user data
    data: ?*anyopaque,
};
pub const ggml_cb_user_data = *ggml_cb_user_data_struct;

pub const ggml_backend_sched_eval_callback = fn (t: *ggml_tensor, ask: bool, user_data: ggml_cb_user_data) bool;
pub const ggml_abort_callback = fn (data: ggml_cb_user_data) bool;

// Ported from vendor/llama.cpp/ggml/include/ggml-backend.h: `typedef struct ggml_backend_sched * ggml_backend_sched_t`
pub const ggml_backend_sched_struct = extern struct {};
pub const ggml_backend_sched_t = *ggml_backend_sched_struct;

// Ported from vendor/llama.cpp/ggml/include/ggml-backend.h: `typedef struct ggml_backend_device * ggml_backend_dev_t`
pub const ggml_backend_device = extern struct {};
pub const ggml_backend_dev_t = *ggml_backend_device;

// Ported from vendor/llama.cpp/ggml/include/ggml-backend.h: `typedef struct ggml_backend_buffer_type * ggml_backend_buffer_type_t`
pub const ggml_backend_buffer_type = extern struct {};
pub const ggml_backend_buffer_type_t = *ggml_backend_buffer_type;

// Ported from vendor/llama.cpp/ggml/include/ggml-backend.h: `struct ggml_backend_dev_caps`
pub const ggml_backend_dev_caps = extern struct {
    async: bool,
    host_buffer: bool,
    buffer_from_host_ptr: bool,
    events: bool,
};

// Ported from vendor/llama.cpp/ggml/include/ggml-backend.h: `struct ggml_backend_dev_props`
pub const ggml_backend_dev_props = extern struct {
    name: ?[*:0]const u8,
    description: ?[*:0]const u8,
    memory_free: usize,
    memory_total: usize,
    type_: ggml_backend_dev_type,
    device_id: ?[*:0]const u8,
    caps: ggml_backend_dev_caps,
};

// Ported from vendor/llama.cpp/ggml/include/ggml-backend.h: `enum ggml_backend_dev_type`
pub const ggml_backend_dev_type = enum(i32) {
    CPU,
    GPU,
    IGPU,
    ACCEL,
};

// Ported from vendor/llama.cpp/ggml/include/ggml-backend.h: `struct ggml_backend_graph_copy`
pub const ggml_backend_graph_copy = extern struct {
    buffer: ggml_backend_buffer,
    ctx_allocated: ?*ggml_context_struct,
    ctx_unallocated: ?*ggml_context_struct,
    graph: ?*ggml_cgraph,
};

// Ported from vendor/llama.cpp/ggml/include/ggml-backend.h: `struct ggml_backend_feature`
pub const ggml_backend_feature = extern struct {
    name: ?[*:0]const u8,
    value: ?[*:0]const u8,
};

// Simple object header used for context-managed allocations.
pub const ggml_object = struct {
    size: usize,
    // pointer to the allocated data (either from pool or own allocation)
    data: ?*anyopaque,
    // if the object owns a separately-allocated slice, keep it here
    // Uses aligned slice type to preserve alignment info for proper deallocation
    data_slice: ?[]align(GGML_TENSOR_ALIGN_VALUE) u8,
};

pub const ggml_context_struct = struct {
    // Context configuration.
    // - `no_alloc` disables allocation of data buffers (graph-only mode).
    // - `objects` is the list of context-owned allocations (matching vendor
    //   object bookkeeping used for deallocation).
    no_alloc: bool,
    // Context-owned objects: the vendor stores all allocations here so the
    // entire context can be freed in one step.
    objects: std.ArrayList(*ggml_object),
    // If the context owns a large blob (e.g. model weights in a single
    // buffer), `owned_slice` holds that slice so `new_object` can carve
    // smaller objects from it.
    owned_slice: ?[]u8,
    // Optional fixed-size pool allocator that backs `new_object` allocations
    // for more efficient aligned allocations (vendor-style pool optimization).
    // Store a pointer to avoid copying the allocator state (copying would
    // duplicate the cursor and corrupt pool bookkeeping).
    pool_allocator: ?*std.heap.FixedBufferAllocator,
    // Fallback allocator used when no pool is present or on pool failures.
    allocator: std.mem.Allocator,

    // Ported from ggml.c: ggml_new_object.
    pub fn new_object(self: *ggml_context, size: usize) !*ggml_object {
        const alloc = self.allocator;
        const padded_size = std.mem.alignForward(usize, size, GGML_MEM_ALIGN);
        const obj = try alloc.create(ggml_object);
        errdefer alloc.destroy(obj);
        obj.* = .{ .size = padded_size, .data = null, .data_slice = null };

        // If `no_alloc` is set we intentionally do not allocate backing data.
        if (self.*.no_alloc) {
            // record the object for later cleanup and return it
            try self.objects.append(alloc, obj);
            return obj;
        }

        var data_slice: ?[]align(GGML_TENSOR_ALIGN_VALUE) u8 = null;
        var data_ptr: ?*anyopaque = null;

        // Prefer pool allocator when available, falling back to the general
        // allocator on any allocation failure.
        if (self.pool_allocator) |pool| {
            const pool_alloc = pool.allocator();
            const slice = pool_alloc.alignedAlloc(u8, GGML_TENSOR_ALIGNMENT, padded_size) catch {
                // fallback to general allocator
                const slice2 = try alloc.alignedAlloc(u8, GGML_TENSOR_ALIGNMENT, padded_size);
                errdefer alloc.free(slice2);
                data_slice = slice2;
                data_ptr = @as(*anyopaque, @ptrCast(slice2.ptr));
                obj.*.data_slice = data_slice;
                obj.*.data = data_ptr;
                try self.objects.append(alloc, obj);
                return obj;
            };

            // success from pool (pool owns slice)
            data_slice = null;
            data_ptr = @as(*anyopaque, @ptrCast(slice.ptr));
        } else {
            const slice = try alloc.alignedAlloc(u8, GGML_TENSOR_ALIGNMENT, padded_size);
            errdefer alloc.free(slice);
            data_slice = slice;
            data_ptr = @as(*anyopaque, @ptrCast(slice.ptr));
        }

        obj.*.data_slice = data_slice;
        obj.*.data = data_ptr;
        try self.objects.append(alloc, obj);
        return obj;
    }

    // Helper method for view tensors.
    // Creates a tensor that shares data with 'src', starting at 'offset'.
    // Used for views, reshapes, etc.
    fn new_view_tensor_impl(self: *ggml_context, t: ggml_type, ne: [4]i64, src: *ggml_tensor, offset: usize) !*ggml_tensor {
        const tensor_obj = try self.new_object(@sizeOf(ggml_tensor_struct));
        if (tensor_obj.*.data == null) return error.OutOfMemory;

        const tt = @as(*ggml_tensor_struct, @ptrCast(@alignCast(tensor_obj.*.data.?)));

        // Zero the whole struct then fill required fields (mirrors C memset).
        tt.* = std.mem.zeroes(@TypeOf(tt.*));
        tt.*.type_ = t;
        tt.*.dims = ne;
        tt.*.view_src = src;
        tt.*.view_offs = offset;

        self.set_nb(tt, t, ne);

        // Views share the underlying buffer with `src`. We compute the pointer
        // to the view's first byte by advancing the source data pointer by
        // `offset` bytes. If `src` has no data (e.g. `no_alloc` mode) the
        // view also has no backing data.
        if (src.*.data) |src_data| {
            tt.*.data = @as(*anyopaque, @ptrCast(@as([*]u8, @ptrCast(src_data)) + offset));
        }

        return tt;
    }

    // Internal helper for regular (non-view) tensor allocation and init.
    fn new_tensor_impl(self: *ggml_context, t: ggml_type, ne: [4]i64) !*ggml_tensor {
        const tensor_obj = try self.new_object(@sizeOf(ggml_tensor_struct));
        const tt = @as(*ggml_tensor_struct, @ptrCast(@alignCast(tensor_obj.*.data.?)));
        // Zero the whole struct then fill specific fields to mirror C memset.
        tt.* = std.mem.zeroes(@TypeOf(tt.*));
        tt.*.type_ = t;
        tt.*.dims = ne;
        self.set_nb(tt, t, ne);
        tt.*.flags = 0;
        tt.*.view_src = null;
        tt.*.view_offs = 0;
        tt.*.data = null;
        return tt;
    }

    fn set_nb(self: *ggml_context, tt: *ggml_tensor_struct, t: ggml_type, ne: [4]i64) void {
        _ = self;
        // Ported from vendor/llama.cpp/ggml/src/ggml.c: `ggml_new_tensor_impl`
        // Stride rules differ for quantized tensors: nb[1] advances by the
        // number of stored blocks in a row (ne0/blck_size) times the block size.
        const nb0 = t.type_size();
        const bs: i64 = t.blck_size();
        std.debug.assert(bs > 0);
        if (bs != 1) std.debug.assert(@rem(ne[0], bs) == 0);

        tt.*.strides[0] = nb0;
        tt.*.strides[1] = nb0 * @as(usize, @intCast(@divExact(ne[0], bs)));
        tt.*.strides[2] = tt.*.strides[1] * @as(usize, @intCast(ne[1]));
        tt.*.strides[3] = tt.*.strides[2] * @as(usize, @intCast(ne[2]));
    }

    pub fn new_tensor_1d(self: *ggml_context, t: ggml_type, ne0: i64) !*ggml_tensor {
        return try self.new_tensor_impl(t, [_]i64{ ne0, 1, 1, 1 });
    }

    // Ported from ggml.c: ggml_new_tensor_2d.
    pub fn new_tensor_2d(self: *ggml_context, t: ggml_type, ne0: i64, ne1: i64) !*ggml_tensor {
        return try self.new_tensor_impl(t, [_]i64{ ne0, ne1, 1, 1 });
    }

    // Ported from ggml.c: ggml_new_tensor_3d.
    pub fn new_tensor_3d(self: *ggml_context, t: ggml_type, ne0: i64, ne1: i64, ne2: i64) !*ggml_tensor {
        return try self.new_tensor_impl(t, [_]i64{ ne0, ne1, ne2, 1 });
    }

    // Ported from ggml.c: ggml_new_tensor_4d.
    pub fn new_tensor_4d(self: *ggml_context, t: ggml_type, ne0: i64, ne1: i64, ne2: i64, ne3: i64) !*ggml_tensor {
        return try self.new_tensor_impl(t, [_]i64{ ne0, ne1, ne2, ne3 });
    }

    // Helper method for new_buffer.
    pub fn new_buffer(self: *ggml_context, nbytes: usize) ?*anyopaque {
        const obj = self.new_object(nbytes) catch return null;
        return obj.*.data;
    }

    // Duplicate a tensor header (graph node only). Mirrors vendor
    // `ggml_dup_tensor`: create a new tensor with the same type and
    // dimensions as `src`.
    pub fn dup_tensor(self: *ggml_context, src: *ggml_tensor) !*ggml_tensor {
        return try self.new_tensor_impl(src.*.type_, src.*.dims);
    }

    // Ported from vendor/llama.cpp/ggml/src/ggml.c: `ggml_view_tensor`
    // Creates a header-only tensor view that preserves strides.
    pub fn view_tensor(self: *ggml_context, src: *ggml_tensor) Error!*ggml_tensor {
        const result = try self.new_view_tensor_impl(src.*.type_, src.*.dims, src, 0);
        result.*.strides[0] = src.*.strides[0];
        result.*.strides[1] = src.*.strides[1];
        result.*.strides[2] = src.*.strides[2];
        result.*.strides[3] = src.*.strides[3];
        return result;
    }

    // GGML builder helpers moved into the context so they live beside the
    // allocation helpers that they rely on.
    pub fn get_rows(self: *ggml_context, a: *ggml_tensor, b: *ggml_tensor) Error!*ggml_tensor {
        const ctx = self;
        std.debug.assert(a.*.dims[2] == b.*.dims[1]);
        std.debug.assert(a.*.dims[3] == b.*.dims[2]);
        std.debug.assert(b.*.dims[3] == 1);
        std.debug.assert(b.*.type_ == ggml_type.I32);
        const result_type = if (a.*.type_ == ggml_type.I32) ggml_type.I32 else ggml_type.F32;
        const result = try ctx.new_tensor_4d(result_type, a.*.dims[0], b.*.dims[0], b.*.dims[1], b.*.dims[2]);
        result.*.op = ggml_op.GET_ROWS;
        result.*.src[0] = a;
        result.*.src[1] = b;
        return result;
    }

    // Ported from vendor/llama.cpp/ggml/src/ggml.c: `ggml_set_rows`
    pub fn set_rows(self: *ggml_context, a: *ggml_tensor, b: *ggml_tensor, c: *ggml_tensor) Error!*ggml_tensor {
        const ctx = self;
        std.debug.assert(a.*.dims[0] == b.*.dims[0]);
        std.debug.assert(a.*.dims[2] == b.*.dims[2]);
        std.debug.assert(a.*.dims[3] == b.*.dims[3]);
        std.debug.assert(b.*.dims[1] == c.*.dims[0]);
        std.debug.assert(@mod(b.*.dims[2], c.*.dims[1]) == 0);
        std.debug.assert(@mod(b.*.dims[3], c.*.dims[2]) == 0);
        std.debug.assert(c.*.dims[3] == 1);
        std.debug.assert(b.*.type_ == ggml_type.F32);
        std.debug.assert(c.*.type_ == ggml_type.I64 or c.*.type_ == ggml_type.I32);

        const result = try ctx.view_tensor(a);
        result.*.op = ggml_op.SET_ROWS;
        result.*.src[0] = b;
        result.*.src[1] = c;
        result.*.src[2] = a; // legacy src order (matches vendor)
        return result;
    }

    pub fn add(self: *ggml_context, a: *ggml_tensor, b: *ggml_tensor) Error!*ggml_tensor {
        std.debug.assert(a.can_repeat(b));
        const result = try self.new_tensor_4d(a.*.type_, a.*.dims[0], a.*.dims[1], a.*.dims[2], a.*.dims[3]);
        result.*.op = ggml_op.ADD;
        result.*.src[0] = a;
        result.*.src[1] = b;
        return result;
    }

    pub fn mul(self: *ggml_context, a: *ggml_tensor, b: *ggml_tensor) Error!*ggml_tensor {
        std.debug.assert(a.can_repeat(b));
        const result = try self.new_tensor_4d(a.*.type_, a.*.dims[0], a.*.dims[1], a.*.dims[2], a.*.dims[3]);
        result.*.op = ggml_op.MUL;
        result.*.src[0] = a;
        result.*.src[1] = b;
        return result;
    }

    pub fn mul_mat(self: *ggml_context, a: *ggml_tensor, b: *ggml_tensor) Error!*ggml_tensor {
        const ctx = self;
        std.debug.assert(a.can_mul_mat(b));
        const result = try ctx.new_tensor_4d(ggml_type.F32, a.*.dims[1], b.*.dims[1], b.*.dims[2], b.*.dims[3]);
        result.*.op = ggml_op.MUL_MAT;
        result.*.src[0] = a;
        result.*.src[1] = b;
        return result;
    }

    pub fn mul_mat_id(self: *ggml_context, as: *ggml_tensor, b: *ggml_tensor, ids: *ggml_tensor) Error!*ggml_tensor {
        const ctx = self;
        // Mul-matrix-with-indices (vendor `ggml_mul_mat_id`): constructs a
        // `GGML_OP_MUL_MAT_ID` node. The `ids` tensor contains int32 indices
        // selecting rows/blocks from `b` to multiply with `as`. We mirror the
        // vendor assertions here to ensure the shapes match backend
        // expectations and then create a 4D result tensor; no data is computed
        // at graph construction time.
        std.debug.assert(!as.is_transposed());
        std.debug.assert(ids.*.type_ == ggml_type.I32);
        std.debug.assert(as.*.dims[3] == 1);
        std.debug.assert(b.*.dims[3] == 1);
        std.debug.assert(ids.*.dims[2] == 1 and ids.*.dims[3] == 1);
        std.debug.assert(ids.*.dims[1] == b.*.dims[2]);
        std.debug.assert(as.*.dims[0] == b.*.dims[0]);
        std.debug.assert(@rem(ids.*.dims[0], b.*.dims[1]) == 0);
        const ne = [_]i64{ as.*.dims[1], ids.*.dims[0], b.*.dims[2], 1 };
        const result = try ctx.new_tensor_4d(ggml_type.F32, ne[0], ne[1], ne[2], ne[3]);
        result.*.op = ggml_op.MUL_MAT_ID;
        result.*.src[0] = as;
        result.*.src[1] = b;
        result.*.src[2] = ids;
        return result;
    }

    pub fn add_id(self: *ggml_context, a: *ggml_tensor, b: *ggml_tensor, ids: *ggml_tensor) Error!*ggml_tensor {
        const ctx = self;
        // Indexed add: builds a node that adds `b` into `a` at positions
        // specified by `ids`. This function duplicates `a` (graph node only)
        // and sets the op to `GGML_OP_ADD_ID`. The vendor uses a similar
        // pattern so backends can identify in-place indexed add operations.
        std.debug.assert(a.*.dims[0] == b.*.dims[0]);
        std.debug.assert(a.*.dims[1] == ids.*.dims[0]);
        std.debug.assert(a.*.dims[2] == ids.*.dims[1]);
        std.debug.assert(ids.*.type_ == ggml_type.I32);
        const result = try ctx.dup_tensor(a);
        result.*.op = ggml_op.ADD_ID;
        result.*.src[0] = a;
        result.*.src[1] = b;
        result.*.src[2] = ids;
        return result;
    }

    pub fn norm(self: *ggml_context, a: *ggml_tensor, eps: f32) Error!*ggml_tensor {
        const ctx = self;
        const result = try ctx.new_tensor_4d(a.*.type_, a.*.dims[0], a.*.dims[1], a.*.dims[2], a.*.dims[3]);
        result.*.op = ggml_op.NORM;
        result.*.src[0] = a;
        // Set eps in op_params (assuming first float is eps)
        result.*.op_params[0] = @bitCast(eps);
        return result;
    }

    pub fn rms_norm(self: *ggml_context, a: *ggml_tensor, eps: f32) Error!*ggml_tensor {
        const ctx = self;
        const result = try ctx.new_tensor_4d(a.*.type_, a.*.dims[0], a.*.dims[1], a.*.dims[2], a.*.dims[3]);
        result.*.op = ggml_op.RMS_NORM;
        result.*.src[0] = a;
        // Set eps in op_params
        result.*.op_params[0] = @bitCast(eps);
        return result;
    }

    pub fn scale(self: *ggml_context, a: *ggml_tensor, scale_value: f32) Error!*ggml_tensor {
        const ctx = self;
        std.debug.assert(a.is_padded_1d());
        const result = try ctx.new_tensor_4d(a.*.type_, a.*.dims[0], a.*.dims[1], a.*.dims[2], a.*.dims[3]);
        result.*.op = ggml_op.SCALE;
        result.*.src[0] = a;
        // Set scale in op_params (first float)
        result.*.op_params[0] = @bitCast(scale_value);
        // Set bias to 0.0 (second float)
        result.*.op_params[1] = @bitCast(@as(f32, 0.0));
        return result;
    }

    pub fn scale_inplace(self: *ggml_context, a: *ggml_tensor, scale_value: f32) Error!*ggml_tensor {
        const ctx = self;
        std.debug.assert(a.is_padded_1d());
        const result = try ctx.view_tensor(a);
        result.*.op = ggml_op.SCALE;
        result.*.src[0] = a;
        result.*.op_params[0] = @bitCast(scale_value);
        result.*.op_params[1] = @bitCast(@as(f32, 0.0));
        return result;
    }

    pub fn cpy(self: *ggml_context, a: *ggml_tensor, b: *ggml_tensor) Error!*ggml_tensor {
        const ctx = self;
        inline for (0..GGML_MAX_DIMS) |i| {
            if (a.*.dims[i] != b.*.dims[i]) return Error.InvalidShape;
        }
        // Ported behavior: `ggml_cpy` can copy between different types (with conversion).
        // The backend selects an appropriate copy/conversion kernel based on src/dst types.

        const result = try ctx.view_tensor(b);
        result.*.op = ggml_op.CPY;
        result.*.src[0] = a;
        result.*.src[1] = b;
        return result;
    }

    pub fn view_4d(self: *ggml_context, a: *ggml_tensor, ne0: i64, ne1: i64, ne2: i64, ne3: i64, nb1: usize, nb2: usize, nb3: usize, offset: usize) Error!*ggml_tensor {
        const ctx = self;
        // Ported from vendor/llama.cpp/ggml/src/ggml.c: ggml_view_4d
        // Creates a 4D view of tensor 'a' with new dimensions and strides, starting at offset.
        const result = try ctx.new_view_tensor_impl(a.*.type_, [_]i64{ ne0, ne1, ne2, ne3 }, a, offset);
        result.*.strides[1] = nb1;
        result.*.strides[2] = nb2;
        result.*.strides[3] = nb3;
        // Set op_params to offset (vendor stores this in the first bytes)
        const op_bytes = std.mem.asBytes(&result.*.op_params);
        std.mem.writeInt(usize, op_bytes[0..@sizeOf(usize)], offset, .little);
        result.*.op = ggml_op.VIEW;
        result.*.src[0] = a;
        return result;
    }

    pub fn transpose(self: *ggml_context, a: *ggml_tensor) Error!*ggml_tensor {
        const ctx = self;
        // Ported from vendor/llama.cpp/ggml/src/ggml.c: ggml_transpose
        // Transposes the first two dimensions of tensor 'a'.
        const result = try ctx.new_view_tensor_impl(a.*.type_, [_]i64{ a.*.dims[1], a.*.dims[0], a.*.dims[2], a.*.dims[3] }, a, 0);
        result.*.strides[0] = a.*.strides[1];
        result.*.strides[1] = a.*.strides[0];
        result.*.strides[2] = a.*.strides[2];
        result.*.strides[3] = a.*.strides[3];
        result.*.op = ggml_op.TRANSPOSE;
        result.*.src[0] = a;
        return result;
    }

    pub fn permute(self: *ggml_context, a: *ggml_tensor, axis0: i32, axis1: i32, axis2: i32, axis3: i32) Error!*ggml_tensor {
        const ctx = self;
        // Ported from vendor/llama.cpp/ggml/src/ggml.c: ggml_permute
        // Permutes the dimensions of tensor 'a' according to the given axes.
        std.debug.assert(axis0 >= 0 and axis0 < GGML_MAX_DIMS);
        std.debug.assert(axis1 >= 0 and axis1 < GGML_MAX_DIMS);
        std.debug.assert(axis2 >= 0 and axis2 < GGML_MAX_DIMS);
        std.debug.assert(axis3 >= 0 and axis3 < GGML_MAX_DIMS);
        std.debug.assert(axis0 != axis1);
        std.debug.assert(axis0 != axis2);
        std.debug.assert(axis0 != axis3);
        std.debug.assert(axis1 != axis2);
        std.debug.assert(axis1 != axis3);
        std.debug.assert(axis2 != axis3);
        const result = try ctx.new_view_tensor_impl(a.*.type_, [_]i64{ a.*.dims[@intCast(axis0)], a.*.dims[@intCast(axis1)], a.*.dims[@intCast(axis2)], a.*.dims[@intCast(axis3)] }, a, 0);
        result.*.strides[0] = a.*.strides[@intCast(axis0)];
        result.*.strides[1] = a.*.strides[@intCast(axis1)];
        result.*.strides[2] = a.*.strides[@intCast(axis2)];
        result.*.strides[3] = a.*.strides[@intCast(axis3)];
        result.*.op = ggml_op.PERMUTE;
        result.*.src[0] = a;
        const params = [_]i32{ axis0, axis1, axis2, axis3 };
        const src_bytes = std.mem.sliceAsBytes(&params);
        const dst_bytes = std.mem.asBytes(&result.*.op_params);
        std.mem.copyForwards(u8, dst_bytes[0..src_bytes.len], src_bytes);
        return result;
    }

    pub fn reshape_3d(self: *ggml_context, a: *ggml_tensor, ne0: i64, ne1: i64, ne2: i64) Error!*ggml_tensor {
        const ctx = self;
        // Ported from vendor/llama.cpp/ggml/src/ggml.c: ggml_reshape_3d
        // Reshapes tensor 'a' to 3D with new dimensions, assuming 'a' is contiguous.
        std.debug.assert(a.is_contiguous());
        std.debug.assert(a.nelements() == ne0 * ne1 * ne2);
        const result = try ctx.new_view_tensor_impl(a.*.type_, [_]i64{ ne0, ne1, ne2, 1 }, a, 0);
        result.*.op = ggml_op.RESHAPE;
        result.*.src[0] = a;
        return result;
    }

    pub fn reshape_4d(self: *ggml_context, a: *ggml_tensor, ne0: i64, ne1: i64, ne2: i64, ne3: i64) Error!*ggml_tensor {
        const ctx = self;
        // Ported from vendor/llama.cpp/ggml/src/ggml.c: ggml_reshape_4d
        std.debug.assert(a.is_contiguous());
        std.debug.assert(a.nelements() == ne0 * ne1 * ne2 * ne3);
        const result = try ctx.new_view_tensor_impl(a.*.type_, [_]i64{ ne0, ne1, ne2, ne3 }, a, 0);
        result.*.op = ggml_op.RESHAPE;
        result.*.src[0] = a;
        return result;
    }

    pub fn reshape_2d(self: *ggml_context, a: *ggml_tensor, ne0: i64, ne1: i64) Error!*ggml_tensor {
        const ctx = self;
        // Ported from vendor/llama.cpp/ggml/src/ggml.c: ggml_reshape_2d
        // Reshapes tensor 'a' to 2D with new dimensions, assuming 'a' is contiguous.
        std.debug.assert(a.is_contiguous());
        std.debug.assert(a.nelements() == ne0 * ne1);
        const result = try ctx.new_view_tensor_impl(a.*.type_, [_]i64{ ne0, ne1, 1, 1 }, a, 0);
        result.*.op = ggml_op.RESHAPE;
        result.*.src[0] = a;
        return result;
    }

    pub fn cont(self: *ggml_context, a: *ggml_tensor) Error!*ggml_tensor {
        const ctx = self;
        // Ported from vendor/llama.cpp/ggml/src/ggml.c: ggml_cont
        // Ensures tensor 'a' is contiguous.
        const result = try ctx.new_tensor_4d(a.*.type_, a.*.dims[0], a.*.dims[1], a.*.dims[2], a.*.dims[3]);
        result.*.op = ggml_op.CONT;
        result.*.src[0] = a;
        return result;
    }

    pub fn cont_1d(self: *ggml_context, a: *ggml_tensor, ne0: i64) Error!*ggml_tensor {
        const ctx = self;
        // Ported from vendor/llama.cpp/ggml/src/ggml.c: ggml_cont_1d
        std.debug.assert(a.nelements() == ne0);
        const result = try ctx.new_tensor_4d(a.*.type_, ne0, 1, 1, 1);
        result.*.op = ggml_op.CONT;
        result.*.src[0] = a;
        return result;
    }

    pub fn cont_2d(self: *ggml_context, a: *ggml_tensor, ne0: i64, ne1: i64) Error!*ggml_tensor {
        const ctx = self;
        // Ported from vendor/llama.cpp/ggml/src/ggml.c: ggml_cont_2d
        // Makes tensor 'a' contiguous with new 2D shape.
        std.debug.assert(a.nelements() == ne0 * ne1);
        const result = try ctx.new_tensor_4d(a.*.type_, ne0, ne1, 1, 1);
        result.*.op = ggml_op.CONT;
        result.*.src[0] = a;
        return result;
    }

    pub fn cont_3d(self: *ggml_context, a: *ggml_tensor, ne0: i64, ne1: i64, ne2: i64) Error!*ggml_tensor {
        const ctx = self;
        // Ported from vendor/llama.cpp/ggml/src/ggml.c: ggml_cont_3d
        std.debug.assert(a.nelements() == ne0 * ne1 * ne2);
        const result = try ctx.new_tensor_4d(a.*.type_, ne0, ne1, ne2, 1);
        result.*.op = ggml_op.CONT;
        result.*.src[0] = a;
        return result;
    }

    pub fn cont_4d(self: *ggml_context, a: *ggml_tensor, ne0: i64, ne1: i64, ne2: i64, ne3: i64) Error!*ggml_tensor {
        const ctx = self;
        // Ported from vendor/llama.cpp/ggml/src/ggml.c: ggml_cont_4d
        std.debug.assert(a.nelements() == ne0 * ne1 * ne2 * ne3);
        const result = try ctx.new_tensor_4d(a.*.type_, ne0, ne1, ne2, ne3);
        result.*.op = ggml_op.CONT;
        result.*.src[0] = a;
        return result;
    }

    pub fn repeat(self: *ggml_context, a: *ggml_tensor, b: *ggml_tensor) Error!*ggml_tensor {
        const ctx = self;
        // Ported from vendor/llama.cpp/ggml/src/ggml.c: ggml_repeat
        std.debug.assert(a.can_repeat(b));
        const result = try ctx.new_tensor_4d(a.*.type_, b.*.dims[0], b.*.dims[1], b.*.dims[2], b.*.dims[3]);
        result.*.op = ggml_op.REPEAT;
        result.*.src[0] = a;
        return result;
    }

    pub fn diag(self: *ggml_context, a: *ggml_tensor) Error!*ggml_tensor {
        const ctx = self;
        // Ported from vendor/llama.cpp/ggml/src/ggml.c: ggml_diag
        std.debug.assert(a.*.dims[1] == 1);
        const result = try ctx.new_tensor_4d(a.*.type_, a.*.dims[0], a.*.dims[0], a.*.dims[2], a.*.dims[3]);
        result.*.op = ggml_op.DIAG;
        result.*.src[0] = a;
        return result;
    }

    pub fn tri(self: *ggml_context, a: *ggml_tensor, tri_type: ggml_tri_type) Error!*ggml_tensor {
        const ctx = self;
        // Ported from vendor/llama.cpp/ggml/src/ggml.c: ggml_tri
        std.debug.assert(a.*.type_ == ggml_type.F32);
        std.debug.assert(a.is_contiguous());
        std.debug.assert(a.*.dims[0] == a.*.dims[1]);

        const result = try ctx.dup_tensor(a);
        set_op_params_i32(&result.*.op_params, 0, @intFromEnum(tri_type));
        result.*.op = ggml_op.TRI;
        result.*.src[0] = a;
        return result;
    }

    pub fn pad(self: *ggml_context, a: *ggml_tensor, p0: i32, p1: i32, p2: i32, p3: i32) Error!*ggml_tensor {
        const ctx = self;
        // Ported from vendor/llama.cpp/ggml/src/ggml.c: ggml_pad (via ggml_pad_ext)
        const ne0 = a.*.dims[0] + @as(i64, @intCast(p0));
        const ne1 = a.*.dims[1] + @as(i64, @intCast(p1));
        const ne2 = a.*.dims[2] + @as(i64, @intCast(p2));
        const ne3 = a.*.dims[3] + @as(i64, @intCast(p3));
        std.debug.assert(ne0 >= 0 and ne1 >= 0 and ne2 >= 0 and ne3 >= 0);
        const result = try ctx.new_tensor_4d(a.*.type_, ne0, ne1, ne2, ne3);
        // Store as lp0,rp0,lp1,rp1,lp2,rp2,lp3,rp3,circular(0)
        set_op_params_i32(&result.*.op_params, 0, 0);
        set_op_params_i32(&result.*.op_params, 1, p0);
        set_op_params_i32(&result.*.op_params, 2, 0);
        set_op_params_i32(&result.*.op_params, 3, p1);
        set_op_params_i32(&result.*.op_params, 4, 0);
        set_op_params_i32(&result.*.op_params, 5, p2);
        set_op_params_i32(&result.*.op_params, 6, 0);
        set_op_params_i32(&result.*.op_params, 7, p3);
        set_op_params_i32(&result.*.op_params, 8, 0);
        result.*.op = ggml_op.PAD;
        result.*.src[0] = a;
        return result;
    }

    pub fn exp(self: *ggml_context, a: *ggml_tensor) Error!*ggml_tensor {
        const result = try self.new_tensor_4d(a.*.type_, a.*.dims[0], a.*.dims[1], a.*.dims[2], a.*.dims[3]);
        result.*.op = ggml_op.UNARY;
        result.*.src[0] = a;
        result.*.op_params[0] = @intFromEnum(ggml_unary_op.EXP);
        return result;
    }

    pub fn cumsum(self: *ggml_context, a: *ggml_tensor) Error!*ggml_tensor {
        const ctx = self;
        // Ported from vendor/llama.cpp/ggml/src/ggml.c: ggml_cumsum
        std.debug.assert(a.*.type_ == ggml_type.F32);
        const result = try ctx.dup_tensor(a);
        result.*.op = ggml_op.CUMSUM;
        result.*.src[0] = a;
        return result;
    }

    pub fn l2_norm(self: *ggml_context, a: *ggml_tensor, eps: f32) Error!*ggml_tensor {
        const ctx = self;
        // Ported from vendor/llama.cpp/ggml/src/ggml.c: ggml_l2_norm
        const result = try ctx.dup_tensor(a);
        set_op_params_f32(&result.*.op_params, 0, eps);
        result.*.op = ggml_op.L2_NORM;
        result.*.src[0] = a;
        return result;
    }

    pub fn solve_tri(self: *ggml_context, a: *ggml_tensor, b: *ggml_tensor, left: bool, lower: bool, uni: bool) Error!*ggml_tensor {
        const ctx = self;
        // Ported from vendor/llama.cpp/ggml/src/ggml.c: ggml_solve_tri
        // Vendor currently asserts: lower && left && !uni
        std.debug.assert(a.*.type_ == ggml_type.F32 and b.*.type_ == ggml_type.F32);
        std.debug.assert(a.*.dims[0] == a.*.dims[1]);
        std.debug.assert(a.*.dims[1] == b.*.dims[1]);
        std.debug.assert(a.*.dims[2] == b.*.dims[2]);
        std.debug.assert(a.*.dims[3] == b.*.dims[3]);
        std.debug.assert(a.is_contiguous() and b.is_contiguous());
        std.debug.assert(lower and left and !uni);

        const result = try ctx.new_tensor_4d(ggml_type.F32, b.*.dims[0], b.*.dims[1], b.*.dims[2], b.*.dims[3]);
        result.*.op = ggml_op.SOLVE_TRI;
        result.*.src[0] = a;
        result.*.src[1] = b;
        return result;
    }

    // Ported from vendor/llama.cpp/ggml/src/ggml.c: ggml_repeat_4d
    pub fn repeat_4d(self: *ggml_context, a: *ggml_tensor, ne0: i64, ne1: i64, ne2: i64, ne3: i64) Error!*ggml_tensor {
        const ctx = self;
        const can_repeat = a.isEmpty() or ((@mod(ne0, a.*.dims[0]) == 0) and (@mod(ne1, a.*.dims[1]) == 0) and (@mod(ne2, a.*.dims[2]) == 0) and (@mod(ne3, a.*.dims[3]) == 0));
        std.debug.assert(can_repeat);

        const result = try ctx.new_tensor_4d(a.*.type_, ne0, ne1, ne2, ne3);
        result.*.op = ggml_op.REPEAT;
        result.*.src[0] = a;
        return result;
    }

    // Ported from vendor/llama.cpp/ggml/src/ggml.c: ggml_concat
    pub fn concat(self: *ggml_context, a: *ggml_tensor, b: *ggml_tensor, dim: i32) Error!*ggml_tensor {
        const ctx = self;
        std.debug.assert(dim >= 0 and dim < 4);
        std.debug.assert(a.*.type_ == b.*.type_);

        var ne = a.*.dims;
        const d: usize = @intCast(dim);
        ne[d] = a.*.dims[d] + b.*.dims[d];
        for (0..4) |i| {
            if (i == d) continue;
            std.debug.assert(a.*.dims[i] == b.*.dims[i]);
        }

        const result = try ctx.new_tensor_4d(a.*.type_, ne[0], ne[1], ne[2], ne[3]);
        result.*.op_params[0] = dim;
        result.*.op = ggml_op.CONCAT;
        result.*.src[0] = a;
        result.*.src[1] = b;
        return result;
    }

    pub fn soft_max_ext(self: *ggml_context, a: *ggml_tensor, mask: ?*ggml_tensor, scale_value: f32, max_bias: f32) Error!*ggml_tensor {
        const ctx = self;
        // Ported from vendor/llama.cpp/ggml/src/ggml.c: ggml_soft_max_ext
        // Softmax with optional mask, scale, and max_bias.
        //
        // Notes:
        // - `mask` (optional) may be F16 or F32 and is broadcast over `a`.
        // - `scale` and `max_bias` are packed into the first two float slots
        //   of `op_params` so backends can decode execution-time parameters.
        std.debug.assert(a.is_contiguous());
        if (mask) |m| {
            std.debug.assert(m.*.type_ == ggml_type.F16 or m.*.type_ == ggml_type.F32);
            std.debug.assert(m.is_contiguous());
            std.debug.assert(m.*.dims[0] == a.*.dims[0]);
            std.debug.assert(m.*.dims[1] >= a.*.dims[1]);
            std.debug.assert(@mod(a.*.dims[2], m.*.dims[2]) == 0);
            std.debug.assert(@mod(a.*.dims[3], m.*.dims[3]) == 0);
        }
        if (max_bias > 0.0) {
            std.debug.assert(mask != null);
        }
        const result = try ctx.new_tensor_4d(a.*.type_, a.*.dims[0], a.*.dims[1], a.*.dims[2], a.*.dims[3]);
        const params = [_]f32{ scale_value, max_bias };
        const src_bytes = std.mem.sliceAsBytes(&params);
        const dst_bytes = std.mem.asBytes(&result.*.op_params);
        std.mem.copyForwards(u8, dst_bytes[0..src_bytes.len], src_bytes);
        result.*.op = ggml_op.SOFT_MAX;
        result.*.src[0] = a;
        result.*.src[1] = mask orelse null;
        return result;
    }

    /// Ported from vendor/llama.cpp/ggml/src/ggml.c: `ggml_diag_mask_inf`
    ///
    /// Applies a causal mask by setting elements above the diagonal to -inf.
    /// The mask offset `n_past` is stored in `op_params[0]`.
    pub fn diag_mask_inf(self: *ggml_context, a: *ggml_tensor, n_past: i32) Error!*ggml_tensor {
        const ctx = self;
        std.debug.assert(a.is_contiguous());

        const result = try ctx.new_tensor_4d(a.*.type_, a.*.dims[0], a.*.dims[1], a.*.dims[2], a.*.dims[3]);
        result.*.op_params[0] = @intCast(n_past);
        result.*.op = ggml_op.DIAG_MASK_INF;
        result.*.src[0] = a;
        return result;
    }

    pub fn get_rows_back(self: *ggml_context, a: *ggml_tensor, b: *ggml_tensor, c: *ggml_tensor) *ggml_tensor {
        const ctx = self;
        // Ported from vendor/llama.cpp/ggml/src/ggml.c: ggml_get_rows_back
        // Backward operation for get_rows.
        std.debug.assert(a.is_matrix() and b.is_vector() and b.*.type_ == ggml_type.I32);
        std.debug.assert(c.is_matrix() and a.*.dims[0] == c.*.dims[0]);
        const result = try ctx.new_tensor_2d(ggml_type.F32, c.*.dims[0], c.*.dims[1]);
        result.*.op = ggml_op.GET_ROWS_BACK;
        result.*.src[0] = a;
        result.*.src[1] = b;
        return result;
    }

    pub fn view_1d(self: *ggml_context, a: *ggml_tensor, ne0: i64, offset: usize) Error!*ggml_tensor {
        const ctx = self;
        // Ported from vendor/llama.cpp/ggml/src/ggml.c: ggml_view_1d
        const result = try ctx.new_view_tensor_impl(a.*.type_, [_]i64{ ne0, 1, 1, 1 }, a, offset);

        // For a 1D view, define the higher-dimension strides conservatively.
        result.*.strides[1] = result.*.strides[0] * @as(usize, @intCast(ne0));
        result.*.strides[2] = result.*.strides[1];
        result.*.strides[3] = result.*.strides[1];

        const op_bytes = std.mem.asBytes(&result.*.op_params);
        std.mem.writeInt(usize, op_bytes[0..@sizeOf(usize)], offset, .little);
        result.*.op = ggml_op.VIEW;
        result.*.src[0] = a;

        return result;
    }

    pub fn view_2d(self: *ggml_context, a: *ggml_tensor, ne0: i64, ne1: i64, nb1: usize, offset: usize) Error!*ggml_tensor {
        const ctx = self;
        // Ported from vendor/llama.cpp/ggml/src/ggml.c: ggml_view_2d
        // Creates a 2D view of tensor 'a'.
        const result = try ctx.new_view_tensor_impl(a.*.type_, [_]i64{ ne0, ne1, 1, 1 }, a, offset);
        result.*.strides[1] = nb1;
        result.*.strides[2] = result.*.strides[1] * @as(usize, @intCast(ne1));
        result.*.strides[3] = result.*.strides[2];
        const op_bytes = std.mem.asBytes(&result.*.op_params);
        std.mem.writeInt(usize, op_bytes[0..@sizeOf(usize)], offset, .little);
        result.*.op = ggml_op.VIEW;
        result.*.src[0] = a;
        return result;
    }

    pub fn view_3d(self: *ggml_context, a: *ggml_tensor, ne0: i64, ne1: i64, ne2: i64, nb1: usize, nb2: usize, offset: usize) Error!*ggml_tensor {
        const ctx = self;
        // Ported from vendor/llama.cpp/ggml/src/ggml.c: ggml_view_3d
        // Creates a 3D view of tensor 'a'.
        const result = try ctx.new_view_tensor_impl(a.*.type_, [_]i64{ ne0, ne1, ne2, 1 }, a, offset);
        result.*.strides[1] = nb1;
        result.*.strides[2] = nb2;
        result.*.strides[3] = result.*.strides[2] * @as(usize, @intCast(ne2));
        const op_bytes = std.mem.asBytes(&result.*.op_params);
        std.mem.writeInt(usize, op_bytes[0..@sizeOf(usize)], offset, .little);
        result.*.op = ggml_op.VIEW;
        result.*.src[0] = a;
        return result;
    }

    pub fn group_norm(self: *ggml_context, a: *ggml_tensor, groups: i32, eps: f32) Error!*ggml_tensor {
        const ctx = self;
        // Ported from vendor/llama.cpp/ggml/src/ggml.c: ggml_group_norm
        // Group normalization.
        // `groups` (i32) and `eps` (f32) are packed into `op_params` for
        // backend kernels to read at execution time.
        const result = try ctx.new_tensor_4d(a.*.type_, a.*.dims[0], a.*.dims[1], a.*.dims[2], a.*.dims[3]);
        result.*.op = ggml_op.GROUP_NORM;
        result.*.src[0] = a;
        // Vendor layout: op_params_i32[0] = groups, op_params_f32[1] = eps
        result.*.op_params[0] = groups;
        result.*.op_params[1] = @bitCast(eps);
        return result;
    }

    pub fn sub(self: *ggml_context, a: *ggml_tensor, b: *ggml_tensor) Error!*ggml_tensor {
        std.debug.assert(a.can_repeat(b));
        const result = try self.new_tensor_4d(a.*.type_, a.*.dims[0], a.*.dims[1], a.*.dims[2], a.*.dims[3]);
        result.*.op = ggml_op.SUB;
        result.*.src[0] = a;
        result.*.src[1] = b;
        return result;
    }

    pub fn div(self: *ggml_context, a: *ggml_tensor, b: *ggml_tensor) Error!*ggml_tensor {
        std.debug.assert(a.can_repeat(b));
        const result = try self.new_tensor_4d(a.*.type_, a.*.dims[0], a.*.dims[1], a.*.dims[2], a.*.dims[3]);
        result.*.op = ggml_op.DIV;
        result.*.src[0] = a;
        result.*.src[1] = b;
        return result;
    }

    pub fn sqr(self: *ggml_context, a: *ggml_tensor) Error!*ggml_tensor {
        const result = try self.new_tensor_4d(a.*.type_, a.*.dims[0], a.*.dims[1], a.*.dims[2], a.*.dims[3]);
        result.*.op = ggml_op.UNARY;
        result.*.src[0] = a;
        result.*.op_params[0] = @intFromEnum(ggml_unary_op.SQR);
        return result;
    }

    pub fn sqrt(self: *ggml_context, a: *ggml_tensor) Error!*ggml_tensor {
        const result = try self.new_tensor_4d(a.*.type_, a.*.dims[0], a.*.dims[1], a.*.dims[2], a.*.dims[3]);
        result.*.op = ggml_op.UNARY;
        result.*.src[0] = a;
        result.*.op_params[0] = @intFromEnum(ggml_unary_op.SQRT);
        return result;
    }

    pub fn abs(self: *ggml_context, a: *ggml_tensor) Error!*ggml_tensor {
        const result = try self.new_tensor_4d(a.*.type_, a.*.dims[0], a.*.dims[1], a.*.dims[2], a.*.dims[3]);
        result.*.op = ggml_op.UNARY;
        result.*.src[0] = a;
        result.*.op_params[0] = @intFromEnum(ggml_unary_op.ABS);
        return result;
    }

    pub fn neg(self: *ggml_context, a: *ggml_tensor) Error!*ggml_tensor {
        const result = try self.new_tensor_4d(a.*.type_, a.*.dims[0], a.*.dims[1], a.*.dims[2], a.*.dims[3]);
        result.*.op = ggml_op.UNARY;
        result.*.src[0] = a;
        result.*.op_params[0] = @intFromEnum(ggml_unary_op.NEG);
        return result;
    }

    pub fn log(self: *ggml_context, a: *ggml_tensor) Error!*ggml_tensor {
        const result = try self.new_tensor_4d(a.*.type_, a.*.dims[0], a.*.dims[1], a.*.dims[2], a.*.dims[3]);
        result.*.op = ggml_op.UNARY;
        result.*.src[0] = a;
        result.*.op_params[0] = @intFromEnum(ggml_unary_op.LOG);
        return result;
    }

    pub fn gelu(self: *ggml_context, a: *ggml_tensor) Error!*ggml_tensor {
        const result = try self.new_tensor_4d(a.*.type_, a.*.dims[0], a.*.dims[1], a.*.dims[2], a.*.dims[3]);
        result.*.op = ggml_op.UNARY;
        result.*.src[0] = a;
        result.*.op_params[0] = @intFromEnum(ggml_unary_op.GELU);
        return result;
    }

    pub fn tanh(self: *ggml_context, a: *ggml_tensor) Error!*ggml_tensor {
        const result = try self.new_tensor_4d(a.*.type_, a.*.dims[0], a.*.dims[1], a.*.dims[2], a.*.dims[3]);
        result.*.op = ggml_op.UNARY;
        result.*.src[0] = a;
        result.*.op_params[0] = @intFromEnum(ggml_unary_op.TANH);
        return result;
    }

    pub fn relu(self: *ggml_context, a: *ggml_tensor) Error!*ggml_tensor {
        const result = try self.new_tensor_4d(a.*.type_, a.*.dims[0], a.*.dims[1], a.*.dims[2], a.*.dims[3]);
        result.*.op = ggml_op.UNARY;
        result.*.src[0] = a;
        result.*.op_params[0] = @intFromEnum(ggml_unary_op.RELU);
        return result;
    }

    pub fn silu(self: *ggml_context, a: *ggml_tensor) Error!*ggml_tensor {
        const result = try self.new_tensor_4d(a.*.type_, a.*.dims[0], a.*.dims[1], a.*.dims[2], a.*.dims[3]);
        result.*.op = ggml_op.UNARY;
        result.*.src[0] = a;
        result.*.op_params[0] = @intFromEnum(ggml_unary_op.SILU);
        return result;
    }

    pub fn sigmoid(self: *ggml_context, a: *ggml_tensor) Error!*ggml_tensor {
        const result = try self.new_tensor_4d(a.*.type_, a.*.dims[0], a.*.dims[1], a.*.dims[2], a.*.dims[3]);
        result.*.op = ggml_op.UNARY;
        result.*.src[0] = a;
        result.*.op_params[0] = @intFromEnum(ggml_unary_op.SIGMOID);
        return result;
    }

    pub fn softplus(self: *ggml_context, a: *ggml_tensor) Error!*ggml_tensor {
        const ctx = self;
        // Not a first-class GGML unary op in this port; implement via primitives.
        // Stable-ish formula: softplus(x) = relu(x) + log(1 + exp(-abs(x)))
        std.debug.assert(a.*.type_ == ggml_type.F32);

        const abs_x = try ctx.abs(a);
        const neg_abs_x = try ctx.neg(abs_x);
        const exp_neg_abs_x = try ctx.exp(neg_abs_x);

        const one_t = try ctx.new_tensor_1d(ggml_type.F32, 1);
        const one = try ctx.fill(one_t, 1.0, true);

        const inner = try ctx.add(exp_neg_abs_x, one);
        const log_inner = try ctx.log(inner);
        const relu_x = try ctx.relu(a);
        return try ctx.add(relu_x, log_inner);
    }

    pub fn cos(self: *ggml_context, a: *ggml_tensor) Error!*ggml_tensor {
        const result = try self.new_tensor_4d(a.*.type_, a.*.dims[0], a.*.dims[1], a.*.dims[2], a.*.dims[3]);
        result.*.op = ggml_op.UNARY;
        result.*.src[0] = a;
        result.*.op_params[0] = @intFromEnum(ggml_unary_op.COS);
        return result;
    }

    pub fn sin(self: *ggml_context, a: *ggml_tensor) Error!*ggml_tensor {
        const result = try self.new_tensor_4d(a.*.type_, a.*.dims[0], a.*.dims[1], a.*.dims[2], a.*.dims[3]);
        result.*.op = ggml_op.UNARY;
        result.*.src[0] = a;
        result.*.op_params[0] = @intFromEnum(ggml_unary_op.SIN);
        return result;
    }

    pub fn ssm_conv(self: *ggml_context, sx: *ggml_tensor, c: *ggml_tensor) Error!*ggml_tensor {
        const ctx = self;
        // Ported from vendor/llama.cpp/ggml/src/ggml.c: `ggml_ssm_conv`
        std.debug.assert(sx.*.type_ == ggml_type.F32);
        std.debug.assert(c.*.type_ == ggml_type.F32);
        std.debug.assert(sx.*.dims[3] == 1);
        std.debug.assert(c.*.dims[2] == 1 and c.*.dims[3] == 1);

        const d_conv: i64 = c.*.dims[0];
        const d_inner: i64 = c.*.dims[1];
        const n_t: i64 = sx.*.dims[0] - d_conv + 1;
        const n_s: i64 = sx.*.dims[2];

        std.debug.assert(sx.*.dims[0] == d_conv - 1 + n_t);
        std.debug.assert(sx.*.dims[1] == d_inner);
        std.debug.assert(n_t >= 0);

        const result = try ctx.new_tensor_3d(ggml_type.F32, d_inner, n_t, n_s);
        result.*.op = ggml_op.SSM_CONV;
        result.*.src[0] = sx;
        result.*.src[1] = c;
        return result;
    }

    pub fn sum(self: *ggml_context, a: *ggml_tensor) Error!*ggml_tensor {
        const ctx = self;
        // Ported from vendor/llama.cpp/ggml/src/ggml.c: ggml_sum
        const result = try ctx.new_tensor_1d(a.*.type_, 1);
        result.*.op = ggml_op.SUM;
        result.*.src[0] = a;
        return result;
    }

    pub fn sum_rows(self: *ggml_context, a: *ggml_tensor) Error!*ggml_tensor {
        const ctx = self;
        // Ported from vendor/llama.cpp/ggml/src/ggml.c: ggml_sum_rows
        const result = try ctx.new_tensor_4d(a.*.type_, 1, a.*.dims[1], a.*.dims[2], a.*.dims[3]);
        result.*.op = ggml_op.SUM_ROWS;
        result.*.src[0] = a;
        return result;
    }

    pub fn mean(self: *ggml_context, a: *ggml_tensor) Error!*ggml_tensor {
        const ctx = self;
        // Ported from vendor/llama.cpp/ggml/src/ggml.c: ggml_mean
        const result = try ctx.new_tensor_4d(ggml_type.F32, 1, a.*.dims[1], a.*.dims[2], a.*.dims[3]);
        result.*.op = ggml_op.MEAN;
        result.*.src[0] = a;
        return result;
    }

    pub fn rope_ext(self: *ggml_context, a: *ggml_tensor, b: *ggml_tensor, c: ?*ggml_tensor, n_dims: i32, rope_type: i32, n_ctx_orig: i32, freq_base: f32, freq_scale: f32, ext_factor: f32, attn_factor: f32, beta_fast: f32, beta_slow: f32) Error!*ggml_tensor {
        const ctx = self;
        // Note: use a primitive integer for `rope_type` here to avoid a circular
        // dependency on the model-specific `llama_rope_type` enum during import.
        //
        // This builder fills `op_params` using the vendor-packed format so the
        // backend kernels can read a fixed layout. See vendor `ggml_rope_impl`
        // for the original packing logic.
        std.debug.assert((rope_type & 1) == 0);
        std.debug.assert(b.is_vector());
        std.debug.assert(b.*.type_ == ggml_type.I32);
        const mrope_used = (rope_type & @intFromEnum(ggml_rope_type.MROPE)) != 0;
        if (mrope_used) {
            std.debug.assert(a.*.dims[2] * 4 == b.*.dims[0]);
        } else {
            std.debug.assert(a.*.dims[2] == b.*.dims[0]);
        }
        if (c) |cc| {
            std.debug.assert(cc.*.type_ == ggml_type.F32);
            std.debug.assert(cc.*.dims[0] >= @as(usize, @intCast(n_dims)) / 2);
        }
        const result = try ctx.dup_tensor(a);
        result.*.op = ggml_op.ROPE;
        result.*.src[0] = a;
        result.*.src[1] = b;
        if (c) |cc| result.*.src[2] = cc;
        // Set op_params in the vendor layout (15 slots): 5 i32, 6 f32, 4 i32.
        // `op_params` is an i32 array on the Zig side; store float slots as raw bits.
        result.*.op_params[0] = 0; // n_past (filled by runtime/scheduler)
        result.*.op_params[1] = n_dims;
        result.*.op_params[2] = rope_type;
        result.*.op_params[3] = 0; // n_ctx (filled later at runtime)
        result.*.op_params[4] = n_ctx_orig;

        const floats = [_]f32{ freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow };
        for (0..6) |i| {
            const bits: u32 = @bitCast(floats[i]);
            result.*.op_params[5 + i] = @as(i32, @bitCast(bits));
        }

        for (11..15) |i| result.*.op_params[i] = 0;
        return result;
    }

    pub fn clamp(self: *ggml_context, a: *ggml_tensor, min: f32, max: f32) Error!*ggml_tensor {
        const ctx = self;
        // Ported from vendor/llama.cpp/ggml/src/ggml.c: ggml_clamp
        // Graph-only: output is a view with clamp params in op_params.
        const result = try ctx.new_view_tensor_impl(a.*.type_, [_]i64{ a.*.dims[0], a.*.dims[1], a.*.dims[2], a.*.dims[3] }, a, 0);
        result.*.strides[0] = a.*.strides[0];
        result.*.strides[1] = a.*.strides[1];
        result.*.strides[2] = a.*.strides[2];
        result.*.strides[3] = a.*.strides[3];

        const params = [_]f32{ min, max };
        const src_bytes = std.mem.sliceAsBytes(&params);
        const dst_bytes = std.mem.asBytes(&result.*.op_params);
        std.mem.copyForwards(u8, dst_bytes[0..src_bytes.len], src_bytes);

        result.*.op = ggml_op.CLAMP;
        result.*.src[0] = a;
        return result;
    }

    pub fn argsort(self: *ggml_context, a: *ggml_tensor, order: ggml_sort_order) Error!*ggml_tensor {
        const ctx = self;
        // Ported from vendor/llama.cpp/ggml/src/ggml.c: ggml_argsort
        const result = try ctx.new_tensor_4d(ggml_type.I32, a.*.dims[0], a.*.dims[1], a.*.dims[2], a.*.dims[3]);
        result.*.op_params[0] = @intFromEnum(order);
        result.*.op = ggml_op.ARGSORT;
        result.*.src[0] = a;
        return result;
    }

    pub fn argsort_top_k(self: *ggml_context, a: *ggml_tensor, k: i32) Error!*ggml_tensor {
        const ctx = self;
        // Ported from vendor/llama.cpp/ggml/src/ggml.c: ggml_argsort_top_k
        std.debug.assert(a.*.dims[0] >= k);
        var result = try ctx.argsort(a, .DESC);
        result = try ctx.view_4d(
            result,
            @as(i64, @intCast(k)),
            result.*.dims[1],
            result.*.dims[2],
            result.*.dims[3],
            result.*.strides[1],
            result.*.strides[2],
            result.*.strides[3],
            0,
        );
        return result;
    }

    pub fn build_lora_mm(self: *ggml_context, w: ?*ggml_tensor, cur: *ggml_tensor) Error!*ggml_tensor {
        const ctx = self;
        if (w == null) return cur;
        return try ctx.mul_mat(w.?, cur);
    }

    pub fn build_lora_mm_id(self: *ggml_context, w: ?*ggml_tensor, cur: *ggml_tensor, ids: ?*ggml_tensor) Error!*ggml_tensor {
        const ctx = self;
        if (w == null) return cur;
        if (ids == null) return try ctx.mul_mat(w.?, cur);
        return ctx.mul_mat_id(w.?, cur, ids.?);
    }

    // Ported from vendor/llama.cpp/ggml/src/ggml.c: ggml_fill / ggml_fill_inplace
    pub fn fill(self: *ggml_context, a: *ggml_tensor, value: f32, inplace: bool) Error!*ggml_tensor {
        const ctx = self;
        std.debug.assert(a.*.type_ == ggml_type.F32);
        std.debug.assert(a.is_contiguous());

        const result = if (inplace) try ctx.view_tensor(a) else try ctx.dup_tensor(a);
        result.*.op_params[0] = @as(i32, @bitCast(@as(u32, @bitCast(value))));
        result.*.op = ggml_op.FILL;
        result.*.src[0] = a;
        return result;
    }
};

pub const ggml_context = ggml_context_struct;

fn set_op_params_i32(dst: *[types.GGML_MAX_OP_PARAMS / @sizeOf(i32)]i32, idx: usize, v: i32) void {
    std.debug.assert(idx < dst.len);
    dst[idx] = v;
}

fn set_op_params_f32(dst: *[types.GGML_MAX_OP_PARAMS / @sizeOf(i32)]i32, idx: usize, v: f32) void {
    std.debug.assert(idx < dst.len);
    dst[idx] = @bitCast(v);
}

// Ported from vendor/llama.cpp/ggml/include/ggml.h: ggml_init
// Initializes a new GGML context with the given parameters.
pub fn ggml_init(allocator: std.mem.Allocator, params: ggml_init_params) !*ggml_context {
    // Allocate the context struct from the provided allocator and
    // initialize its basic fields. This is a lightweight constructor
    // sufficient for creating tensors and building graphs.
    const ctx = try allocator.create(ggml_context_struct);
    ctx.*.no_alloc = params.no_alloc;
    ctx.*.objects = try std.ArrayList(*ggml_object).initCapacity(allocator, 4);
    ctx.*.owned_slice = null;
    ctx.*.pool_allocator = params.pool_allocator;
    ctx.*.allocator = allocator;
    return ctx;
}

// Reserve capacity in the objects ArrayList to avoid reallocation.
// This is important when building multiple graph variants in the same context,
// as reallocation would invalidate all existing tensor pointers (including KV cache).
pub fn ggml_reserve_objects_capacity(ctx: *ggml_context, capacity: usize) !void {
    try ctx.*.objects.ensureTotalCapacity(ctx.*.allocator, capacity);
}

// Ported from vendor/llama.cpp/ggml/include/ggml.h: ggml_free
// Deinitializes and frees the GGML context and its owned objects.
pub fn ggml_free(ctx: *ggml_context) void {
    const alloc = ctx.*.allocator;

    if (ctx.*.owned_slice) |s| alloc.free(s);

    // Destroy owned ggml_object entries and free any data slices they own.
    for (ctx.*.objects.items) |obj| {
        if (obj.*.data_slice) |slice| alloc.free(slice);
        alloc.destroy(obj);
    }
    ctx.*.objects.deinit(alloc);
    // Finally, free the context allocation itself.
    alloc.destroy(ctx);
}

// NOTE: `mul_mat_set_prec` is now implemented as a method on the
// generic `Tensor` type in `src/ggml/tensor.zig`.

// Legacy C-style wrappers expected by other modules.
// These forward to the Zig context methods and preserve the original
// (non-error) signatures by panicking on allocation failures. They are
// transitional and can be removed once callers adopt error propagation.
pub fn ggml_new_tensor_1d(ctx: *ggml_context, t: ggml_type, ne0: i64) *ggml_tensor {
    return ctx.new_tensor_1d(t, ne0) catch unreachable;
}

pub fn ggml_new_tensor_2d(ctx: *ggml_context, t: ggml_type, ne0: i64, ne1: i64) *ggml_tensor {
    return ctx.new_tensor_2d(t, ne0, ne1) catch unreachable;
}

pub fn ggml_new_tensor_3d(ctx: *ggml_context, t: ggml_type, ne0: i64, ne1: i64, ne2: i64) *ggml_tensor {
    return ctx.new_tensor_3d(t, ne0, ne1, ne2) catch unreachable;
}

pub fn ggml_new_tensor_4d(ctx: *ggml_context, t: ggml_type, ne0: i64, ne1: i64, ne2: i64, ne3: i64) *ggml_tensor {
    return ctx.new_tensor_4d(t, ne0, ne1, ne2, ne3) catch unreachable;
}

pub fn ggml_get_rows(ctx: *ggml_context, a: *ggml_tensor, b: *ggml_tensor) *ggml_tensor {
    return ctx.get_rows(a, b) catch unreachable;
}

pub fn ggml_scale(ctx: *ggml_context, a: *ggml_tensor, s: f32) *ggml_tensor {
    return ctx.scale(a, s) catch unreachable;
}

pub fn ggml_scale_inplace(ctx: *ggml_context, a: *ggml_tensor, s: f32) *ggml_tensor {
    return ctx.scale_inplace(a, s) catch unreachable;
}

pub fn ggml_add(ctx: *ggml_context, a: *ggml_tensor, b: *ggml_tensor) *ggml_tensor {
    return ctx.add(a, b) catch unreachable;
}

pub fn ggml_mul(ctx: *ggml_context, a: *ggml_tensor, b: *ggml_tensor) *ggml_tensor {
    return ctx.mul(a, b) catch unreachable;
}

pub fn ggml_neg(ctx: *ggml_context, a: *ggml_tensor) *ggml_tensor {
    return ctx.neg(a) catch unreachable;
}

pub fn ggml_dup(ctx: *ggml_context, a: *ggml_tensor) *ggml_tensor {
    return ctx.dup_tensor(a) catch unreachable;
}

pub fn ggml_cpy(ctx: *ggml_context, a: *ggml_tensor, b: *ggml_tensor) *ggml_tensor {
    return ctx.cpy(a, b) catch unreachable;
}

pub fn ggml_div(ctx: *ggml_context, a: *ggml_tensor, b: *ggml_tensor) *ggml_tensor {
    return ctx.div(a, b) catch unreachable;
}

pub fn ggml_mul_mat(ctx: *ggml_context, a: *ggml_tensor, b: *ggml_tensor) *ggml_tensor {
    return ctx.mul_mat(a, b) catch unreachable;
}

pub fn ggml_mul_mat_id(ctx: *ggml_context, as: *ggml_tensor, b: *ggml_tensor, ids: *ggml_tensor) *ggml_tensor {
    return ctx.mul_mat_id(as, b, ids) catch unreachable;
}

pub fn ggml_permute(ctx: *ggml_context, a: *ggml_tensor, axis0: i32, axis1: i32, axis2: i32, axis3: i32) *ggml_tensor {
    return ctx.permute(a, axis0, axis1, axis2, axis3) catch unreachable;
}

// Tests to validate permute+cont behavior and p021 detection.
test "permute+cont_4d yields permuted-0213 layout" {
    const allocator = std.testing.allocator;
    const ctx = try ggml_init(allocator, .{ .mem_size = 0, .no_alloc = false, .pool_allocator = null });
    defer ggml_free(ctx);

    const base = ggml_new_tensor_4d(ctx, ggml_type.F16, 128, 32, 4096, 1);
    const perm = ggml_permute(ctx, base, 0, 2, 1, 3);
    const cont = ggml_cont_4d(ctx, perm, 128, 4096, 32, 1);

    const nb0 = cont.*.strides[0];
    const nb1 = cont.*.strides[1];
    const nb2 = cont.*.strides[2];
    const nb3 = cont.*.strides[3];

    // Print debug info to help reproduce in CI logs when failing.
    std.debug.print("permute+cont: base.dims=({}, {}, {}, {}) base.nb=({}, {}, {}, {})\n", .{ base.*.dims[0], base.*.dims[1], base.*.dims[2], base.*.dims[3], base.*.strides[0], base.*.strides[1], base.*.strides[2], base.*.strides[3] });
    std.debug.print("permute+cont: perm.dims=({}, {}, {}, {}) perm.nb=({}, {}, {}, {})\n", .{ perm.*.dims[0], perm.*.dims[1], perm.*.dims[2], perm.*.dims[3], perm.*.strides[0], perm.*.strides[1], perm.*.strides[2], perm.*.strides[3] });
    std.debug.print("permute+cont: cont.dims=({}, {}, {}, {}) cont.nb=({}, {}, {}, {}) cont.op={} cont.src0.op={}\n", .{ cont.*.dims[0], cont.*.dims[1], cont.*.dims[2], cont.*.dims[3], nb0, nb1, nb2, nb3, @intFromEnum(cont.*.op), if (cont.*.src[0]) |s| @intFromEnum(s.*.op) else -1 });

    // Evaluate p021-style predicate; if `cont` wraps a `permute` view, use the
    // permuted strides as op_impl does for detection.
    var check_nb0 = nb0;
    var check_nb1 = nb1;
    var check_nb2 = nb2;
    var check_nb3 = nb3;
    if (cont.*.view_src) |vs| {
        if (vs.*.op == types.ggml_op.PERMUTE) {
            check_nb0 = vs.*.strides[0];
            check_nb1 = vs.*.strides[1];
            check_nb2 = vs.*.strides[2];
            check_nb3 = vs.*.strides[3];
        }
    } else if (cont.*.src[0]) |s| {
        if (s.*.op == types.ggml_op.PERMUTE) {
            check_nb0 = s.*.strides[0];
            check_nb1 = s.*.strides[1];
            check_nb2 = s.*.strides[2];
            check_nb3 = s.*.strides[3];
        }
    }

    std.debug.print("permute+cont: check_nb=({}, {}, {}, {})\n", .{ check_nb0, check_nb1, check_nb2, check_nb3 });
    try std.testing.expect(check_nb0 <= check_nb2);
    try std.testing.expect(check_nb2 <= check_nb1);
    try std.testing.expect(check_nb1 <= check_nb3);
    try std.testing.expect(cont.is_contiguous());
}

test "contiguous without permute does not satisfy p021 predicate" {
    const allocator = std.testing.allocator;
    const ctx = try ggml_init(allocator, .{ .mem_size = 0, .no_alloc = false, .pool_allocator = null });
    defer ggml_free(ctx);

    const t = ggml_new_tensor_4d(ctx, ggml_type.F16, 128, 4096, 32, 1);
    const nb0 = t.*.strides[0];
    const nb1 = t.*.strides[1];
    const nb2 = t.*.strides[2];
    const nb3 = t.*.strides[3];

    try std.testing.expect(!(nb0 <= nb2 and nb2 <= nb1 and nb1 <= nb3));
}

// ---------------------- Dispatcher-level p021 decision tests ------------------
const p021 = @import("backends/vulkan/compute/p021_check.zig");

test "p021 dispatch candidate when both tensors are permuted and types match" {
    const allocator = std.testing.allocator;
    const ctx = try ggml_init(allocator, .{ .mem_size = 0, .no_alloc = false, .pool_allocator = null });
    defer ggml_free(ctx);

    const base0 = ggml_new_tensor_4d(ctx, ggml_type.F16, 128, 32, 4096, 1);
    const s0 = ggml_permute(ctx, base0, 0, 2, 1, 3);

    const base1 = ggml_new_tensor_4d(ctx, ggml_type.F32, 8, 32, 1, 1);
    const s1 = ggml_permute(ctx, base1, 0, 2, 1, 3);

    try std.testing.expect(p021.isPermuted0213(s0.*));
    try std.testing.expect(p021.isPermuted0213(s1.*));
    try std.testing.expect(p021.shouldUseP021(s0.*, s1.*));
}

test "p021 dispatch not chosen when second tensor is not permuted" {
    const allocator = std.testing.allocator;
    const ctx = try ggml_init(allocator, .{ .mem_size = 0, .no_alloc = false, .pool_allocator = null });
    defer ggml_free(ctx);

    const base0 = ggml_new_tensor_4d(ctx, ggml_type.F16, 128, 32, 4096, 1);
    const perm0 = ggml_permute(ctx, base0, 0, 2, 1, 3);
    const s0 = perm0;

    const s1 = ggml_new_tensor_4d(ctx, ggml_type.F32, 8, 32, 1, 1);

    try std.testing.expect(p021.isPermuted0213(s0.*));
    try std.testing.expect(!p021.isPermuted0213(s1.*));
    try std.testing.expect(!p021.shouldUseP021(s0.*, s1.*));
}

pub fn ggml_cont_2d(ctx: *ggml_context, a: *ggml_tensor, ne0: i64, ne1: i64) *ggml_tensor {
    return ctx.cont_2d(a, ne0, ne1) catch unreachable;
}

pub fn ggml_cont_1d(ctx: *ggml_context, a: *ggml_tensor, ne0: i64) *ggml_tensor {
    return ctx.cont_1d(a, ne0) catch unreachable;
}

pub fn ggml_cont_3d(ctx: *ggml_context, a: *ggml_tensor, ne0: i64, ne1: i64, ne2: i64) *ggml_tensor {
    return ctx.cont_3d(a, ne0, ne1, ne2) catch unreachable;
}

pub fn ggml_cont_4d(ctx: *ggml_context, a: *ggml_tensor, ne0: i64, ne1: i64, ne2: i64, ne3: i64) *ggml_tensor {
    return ctx.cont_4d(a, ne0, ne1, ne2, ne3) catch unreachable;
}

pub fn ggml_repeat(ctx: *ggml_context, a: *ggml_tensor, b: *ggml_tensor) *ggml_tensor {
    return ctx.repeat(a, b) catch unreachable;
}

pub fn ggml_diag(ctx: *ggml_context, a: *ggml_tensor) *ggml_tensor {
    return ctx.diag(a) catch unreachable;
}

pub fn ggml_tri(ctx: *ggml_context, a: *ggml_tensor, tri_type: ggml_tri_type) *ggml_tensor {
    return ctx.tri(a, tri_type) catch unreachable;
}

pub fn ggml_pad(ctx: *ggml_context, a: *ggml_tensor, p0: i32, p1: i32, p2: i32, p3: i32) *ggml_tensor {
    return ctx.pad(a, p0, p1, p2, p3) catch unreachable;
}

pub fn ggml_exp(ctx: *ggml_context, a: *ggml_tensor) *ggml_tensor {
    return ctx.exp(a) catch unreachable;
}

pub fn ggml_cumsum(ctx: *ggml_context, a: *ggml_tensor) *ggml_tensor {
    return ctx.cumsum(a) catch unreachable;
}

pub fn ggml_l2_norm(ctx: *ggml_context, a: *ggml_tensor, eps: f32) *ggml_tensor {
    return ctx.l2_norm(a, eps) catch unreachable;
}

pub fn ggml_solve_tri(ctx: *ggml_context, a: *ggml_tensor, b: *ggml_tensor, left: bool, lower: bool, uni: bool) *ggml_tensor {
    return ctx.solve_tri(a, b, left, lower, uni) catch unreachable;
}

pub fn ggml_reshape_3d(ctx: *ggml_context, a: *ggml_tensor, ne0: i64, ne1: i64, ne2: i64) *ggml_tensor {
    return ctx.reshape_3d(a, ne0, ne1, ne2) catch unreachable;
}

pub fn ggml_reshape_4d(ctx: *ggml_context, a: *ggml_tensor, ne0: i64, ne1: i64, ne2: i64, ne3: i64) *ggml_tensor {
    return ctx.reshape_4d(a, ne0, ne1, ne2, ne3) catch unreachable;
}

pub fn ggml_reshape_2d(ctx: *ggml_context, a: *ggml_tensor, ne0: i64, ne1: i64) *ggml_tensor {
    return ctx.reshape_2d(a, ne0, ne1) catch unreachable;
}

pub fn ggml_repeat_4d(ctx: *ggml_context, a: *ggml_tensor, ne0: i64, ne1: i64, ne2: i64, ne3: i64) *ggml_tensor {
    return ctx.repeat_4d(a, ne0, ne1, ne2, ne3) catch unreachable;
}

pub fn ggml_concat(ctx: *ggml_context, a: *ggml_tensor, b: *ggml_tensor, dim: i32) *ggml_tensor {
    return ctx.concat(a, b, dim) catch unreachable;
}

pub fn ggml_group_norm(ctx: *ggml_context, a: *ggml_tensor, groups: i32, eps: f32) *ggml_tensor {
    return ctx.group_norm(a, groups, eps) catch unreachable;
}

pub fn ggml_rms_norm(ctx: *ggml_context, a: *ggml_tensor, eps: f32) *ggml_tensor {
    return ctx.rms_norm(a, eps) catch unreachable;
}

pub fn ggml_get_rows_back(ctx: *ggml_context, a: *ggml_tensor, b: *ggml_tensor, c: *ggml_tensor) *ggml_tensor {
    return ctx.get_rows_back(a, b, c) catch unreachable;
}

pub fn ggml_view_3d(ctx: *ggml_context, a: *ggml_tensor, ne0: i64, ne1: i64, ne2: i64, nb1: usize, nb2: usize, offset: usize) *ggml_tensor {
    return ctx.view_3d(a, ne0, ne1, ne2, nb1, nb2, offset) catch unreachable;
}

pub fn ggml_view_1d(ctx: *ggml_context, a: *ggml_tensor, ne0: i64, offset: usize) *ggml_tensor {
    return ctx.view_1d(a, ne0, offset) catch unreachable;
}

pub fn ggml_view_2d(ctx: *ggml_context, a: *ggml_tensor, ne0: i64, ne1: i64, nb1: usize, offset: usize) *ggml_tensor {
    return ctx.view_2d(a, ne0, ne1, nb1, offset) catch unreachable;
}

pub fn ggml_view_4d(ctx: *ggml_context, a: *ggml_tensor, ne0: i64, ne1: i64, ne2: i64, ne3: i64, nb1: usize, nb2: usize, nb3: usize, offset: usize) *ggml_tensor {
    return ctx.view_4d(a, ne0, ne1, ne2, ne3, nb1, nb2, nb3, offset) catch unreachable;
}

pub fn ggml_soft_max(ctx: *ggml_context, a: *ggml_tensor) *ggml_tensor {
    return ctx.soft_max_ext(a, null, 1.0, 0.0) catch unreachable;
}

pub fn ggml_sigmoid(ctx: *ggml_context, a: *ggml_tensor) *ggml_tensor {
    return ctx.sigmoid(a) catch unreachable;
}

pub fn ggml_gelu(ctx: *ggml_context, a: *ggml_tensor) *ggml_tensor {
    return ctx.gelu(a) catch unreachable;
}

pub fn ggml_tanh(ctx: *ggml_context, a: *ggml_tensor) *ggml_tensor {
    return ctx.tanh(a) catch unreachable;
}

pub fn ggml_relu(ctx: *ggml_context, a: *ggml_tensor) *ggml_tensor {
    return ctx.relu(a) catch unreachable;
}

pub fn ggml_sqr(ctx: *ggml_context, a: *ggml_tensor) *ggml_tensor {
    return ctx.sqr(a) catch unreachable;
}

pub fn ggml_sqrt(ctx: *ggml_context, a: *ggml_tensor) *ggml_tensor {
    return ctx.sqrt(a) catch unreachable;
}

pub fn ggml_sub(ctx: *ggml_context, a: *ggml_tensor, b: *ggml_tensor) *ggml_tensor {
    return ctx.sub(a, b) catch unreachable;
}

pub fn ggml_transpose(ctx: *ggml_context, a: *ggml_tensor) *ggml_tensor {
    return ctx.transpose(a) catch unreachable;
}

pub fn ggml_cont(ctx: *ggml_context, a: *ggml_tensor) *ggml_tensor {
    return ctx.cont(a) catch unreachable;
}

pub fn ggml_sum(ctx: *ggml_context, a: *ggml_tensor) *ggml_tensor {
    return ctx.sum(a) catch unreachable;
}

pub fn ggml_sum_rows(ctx: *ggml_context, a: *ggml_tensor) *ggml_tensor {
    return ctx.sum_rows(a) catch unreachable;
}

pub fn ggml_clamp(ctx: *ggml_context, a: *ggml_tensor, min: f32, max: f32) *ggml_tensor {
    return ctx.clamp(a, min, max) catch unreachable;
}

pub fn ggml_argsort(ctx: *ggml_context, a: *ggml_tensor, order: ggml_sort_order) *ggml_tensor {
    return ctx.argsort(a, order) catch unreachable;
}

pub fn ggml_argsort_top_k(ctx: *ggml_context, a: *ggml_tensor, k: i32) *ggml_tensor {
    return ctx.argsort_top_k(a, k) catch unreachable;
}

pub fn ggml_fill(ctx: *ggml_context, a: *ggml_tensor, value: f32) *ggml_tensor {
    return ctx.fill(a, value, false) catch unreachable;
}

pub fn ggml_fill_inplace(ctx: *ggml_context, a: *ggml_tensor, value: f32) *ggml_tensor {
    return ctx.fill(a, value, true) catch unreachable;
}

pub fn ggml_diag_mask_inf(ctx: *ggml_context, a: *ggml_tensor, n_past: i32) *ggml_tensor {
    return ctx.diag_mask_inf(a, n_past) catch unreachable;
}

pub fn ggml_set_rows(ctx: *ggml_context, a: *ggml_tensor, b: *ggml_tensor, c: *ggml_tensor) *ggml_tensor {
    return ctx.set_rows(a, b, c) catch unreachable;
}

pub fn ggml_mean(ctx: *ggml_context, a: *ggml_tensor) *ggml_tensor {
    return ctx.mean(a) catch unreachable;
}

pub fn ggml_sin(ctx: *ggml_context, a: *ggml_tensor) *ggml_tensor {
    return ctx.sin(a) catch unreachable;
}

pub fn ggml_cos(ctx: *ggml_context, a: *ggml_tensor) *ggml_tensor {
    return ctx.cos(a) catch unreachable;
}

pub fn ggml_log(ctx: *ggml_context, a: *ggml_tensor) *ggml_tensor {
    return ctx.log(a) catch unreachable;
}

pub fn ggml_silu(ctx: *ggml_context, a: *ggml_tensor) *ggml_tensor {
    return ctx.silu(a) catch unreachable;
}

pub fn ggml_abs(ctx: *ggml_context, a: *ggml_tensor) *ggml_tensor {
    return ctx.abs(a) catch unreachable;
}

pub fn ggml_norm(ctx: *ggml_context, a: *ggml_tensor, eps: f32) *ggml_tensor {
    return ctx.norm(a, eps) catch unreachable;
}

pub fn ggml_soft_max_ext(ctx: *ggml_context, a: *ggml_tensor, mask: ?*ggml_tensor, scale: f32, max_bias: f32) *ggml_tensor {
    return ctx.soft_max_ext(a, mask, scale, max_bias) catch unreachable;
}
