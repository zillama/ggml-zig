const std = @import("std");
const types = @import("types.zig");
const graph = @import("graph.zig");

pub const ggml_backend_buffer_struct = extern struct {};
pub const ggml_backend_buffer = *ggml_backend_buffer_struct;

pub fn Tensor(comptime MAX_DIMS: usize, comptime MAX_SRC: usize, comptime MAX_OP_PARAMS: usize, comptime MAX_NAME: usize) type {
    return extern struct {
        // `type_` represents the element type; use the `ggml_type` enum
        // for clearer semantics while preserving the underlying i32 ABI.
        type_: types.ggml_type,

        buffer: ?*ggml_backend_buffer_struct,

        // More descriptive names: `dims` (was `ne`) and `strides` (was `nb`).
        // Keep the same shapes and semantics as the vendor layout.
        dims: [MAX_DIMS]i64,
        strides: [MAX_DIMS]usize,

        // Operation id (uses the `ggml_op` enum for clarity).
        op: types.ggml_op,

        // op_params allocated as int32_t for alignment
        op_params: [MAX_OP_PARAMS / @sizeOf(i32)]i32,

        flags: i32,

        src: [MAX_SRC]?*@This(),

        view_src: ?*@This(),
        view_offs: usize,

        // Backend-specific pointer (e.g. used by CUDA/other backends).
        // Not owned by ggml_tensor; lifetime is managed by the backend.
        data: ?*anyopaque,

        name: [MAX_NAME]u8,

        // Reserved for backend-specific extra state (e.g. GPU resources).
        // Keep as an opaque pointer to avoid coupling backend implementations.
        extra: ?*anyopaque,
        padding: [8]u8,

        // Ported from vendor/llama.cpp/ggml/include/ggml.h: `ggml_set_input`
        pub fn set_input(self: ?*@This()) void {
            if (self) |s| s.*.flags |= @backingInt(types.ggml_tensor_flag.INPUT);
        }

        // Ported from vendor/llama.cpp/ggml/include/ggml.h: `ggml_set_output`
        pub fn set_output(self: ?*@This()) void {
            if (self) |s| s.*.flags |= @backingInt(types.ggml_tensor_flag.OUTPUT);
        }

        // Ported from vendor/llama.cpp/ggml/include/ggml.h: `ggml_get_data`
        pub fn get_data(self: ?*@This()) ?*anyopaque {
            if (self) |s| {
                return s.*.data;
            }
            return null;
        }

        // `get_data` returns the raw data pointer; callers can cast to `*f32`
        // when they know the tensor type is `GGML_TYPE_F32`.

        // Ported from vendor/llama.cpp/ggml/include/ggml.h: `ggml_get_name`
        pub fn get_name(self: ?*@This()) ?*const u8 {
            if (self) |s| {
                return &s.*.name[0];
            }
            return null;
        }

        // Ported from vendor/llama.cpp/ggml/include/ggml.h: `ggml_nelements`
        pub fn nelements(self: ?*@This()) i64 {
            if (self) |s| {
                return s.*.dims[0] * s.*.dims[1] * s.*.dims[2] * s.*.dims[3];
            }
            return 0;
        }

        // Ported from vendor/llama.cpp/ggml/include/ggml.h: `ggml_nrows`
        pub fn nrows(self: ?*@This()) i64 {
            if (self) |s| {
                return s.*.dims[1] * s.*.dims[2] * s.*.dims[3];
            }
            return 0;
        }

        // Ported from vendor/llama.cpp/ggml/include/ggml.h: `ggml_nbytes`
        pub fn nbytes(self: ?*@This()) usize {
            if (self) |s| {
                // Ported from vendor/llama.cpp/ggml/src/ggml.c: `ggml_nbytes`
                // This accounts for quantized block layouts.
                inline for (0..MAX_DIMS) |i| {
                    if (s.*.dims[i] <= 0) return 0;
                }

                const bs: i64 = s.*.type_.blck_size();
                if (bs == 1) {
                    var total: usize = s.*.type_.type_size();
                    inline for (0..MAX_DIMS) |i| {
                        total += @as(usize, @intCast(s.*.dims[i] - 1)) * s.*.strides[i];
                    }
                    return total;
                }

                var total: usize = @as(usize, @intCast(s.*.dims[0])) * s.*.strides[0] / @as(usize, @intCast(bs));
                inline for (1..MAX_DIMS) |i| {
                    total += @as(usize, @intCast(s.*.dims[i] - 1)) * s.*.strides[i];
                }
                return total;
            }
            return 0;
        }

        // Ported from vendor/llama.cpp/ggml/include/ggml.h: `ggml_nbytes_pad`
        pub fn nbytes_pad(self: ?*@This()) usize {
            // Ported from vendor/llama.cpp/ggml/src/ggml.c: `ggml_nbytes_pad`
            if (self) |s| {
                return std.mem.alignForward(usize, s.nbytes(), types.GGML_MEM_ALIGN);
            }
            return 0;
        }

        // Ported from vendor/llama.cpp/ggml/include/ggml.h: `ggml_n_dims`
        pub fn n_dims(self: ?*@This()) i32 {
            if (self) |s| {
                var i: usize = MAX_DIMS - 1;
                while (i >= 1) : (i -= 1) {
                    if (s.*.dims[i] > 1) return @as(i32, @intCast(i + 1));
                }
                return 1;
            }
            return 0;
        }

        // Ported from vendor/llama.cpp/ggml/include/ggml.h: `ggml_is_scalar`
        pub fn is_scalar(self: ?*@This()) bool {
            if (self) |s| {
                return s.*.dims[0] == 1 and s.*.dims[1] == 1 and s.*.dims[2] == 1 and s.*.dims[3] == 1;
            }
            return false;
        }

        // Ported from vendor/llama.cpp/ggml/include/ggml.h: `ggml_is_vector`
        pub fn is_vector(self: ?*@This()) bool {
            if (self) |s| {
                return s.*.dims[1] == 1 and s.*.dims[2] == 1 and s.*.dims[3] == 1;
            }
            return false;
        }

        // Check if tensor is empty (any dimension is 0)
        pub fn isEmpty(self: *@This()) bool {
            return self.*.dims[0] == 0 or self.*.dims[1] == 0 or
                self.*.dims[2] == 0 or self.*.dims[3] == 0;
        }

        // Ported from vendor/llama.cpp/ggml/include/ggml.h: `ggml_is_matrix`
        pub fn is_matrix(self: ?*@This()) bool {
            if (self) |s| {
                return s.*.dims[2] == 1 and s.*.dims[3] == 1;
            }
            return false;
        }

        // Ported from vendor/llama.cpp/ggml/include/ggml.h: `ggml_is_3d`
        pub fn is_3d(self: ?*@This()) bool {
            if (self) |s| {
                return s.*.dims[3] == 1;
            }
            return false;
        }

        // Ported from vendor/llama.cpp/ggml/include/ggml.h: `ggml_is_contiguous`
        pub fn is_contiguous(self: ?*@This()) bool {
            if (self) |s| {
                // Ported from vendor/llama.cpp/ggml/src/ggml.c:
                // - `ggml_is_contiguous`
                // - `ggml_is_contiguous_n` with n = 0
                var next_nb: usize = s.*.type_.type_size();
                const bs: i64 = s.*.type_.blck_size();
                if (s.*.dims[0] != bs and s.*.strides[0] != next_nb) {
                    return false;
                }
                next_nb *= @as(usize, @intCast(@divExact(s.*.dims[0], bs)));

                // n = 0: every non-singleton dimension must be contiguous.
                inline for (1..MAX_DIMS) |i| {
                    if (s.*.dims[i] != 1) {
                        if (s.*.strides[i] != next_nb) return false;
                        next_nb *= @as(usize, @intCast(s.*.dims[i]));
                    }
                }
                return true;
            }
            return false;
        }

        // Ported from vendor/llama.cpp/ggml/include/ggml.h: `ggml_is_permuted`
        pub fn is_permuted(self: ?*@This()) bool {
            if (self) |s| {
                return s.*.strides[0] > s.*.strides[1] or s.*.strides[1] > s.*.strides[2] or s.*.strides[2] > s.*.strides[3];
            }
            return false;
        }

        // Ported from vendor/llama.cpp/ggml/include/ggml.h: `ggml_is_transposed`
        pub fn is_transposed(self: ?*@This()) bool {
            if (self) |s| {
                return s.*.strides[0] > s.*.strides[1];
            }
            return false;
        }

        // Set the precision hint for a previously-created `GGML_OP_MUL_MAT`
        // node. This was previously a free function in `ggml.zig` but is
        // more naturally a method on the tensor type itself.
        pub fn mul_mat_set_prec(self: *@This(), prec: types.ggml_prec) void {
            std.debug.assert(self.*.op == types.ggml_op.MUL_MAT);
            const prec_i32 = @backingInt(prec);
            self.*.op_params[0] = prec_i32;
        }

        // Ported from vendor/llama.cpp/ggml/src/ggml.c: `ggml_is_padded_1d`
        pub fn is_padded_1d(self: ?*@This()) bool {
            if (self) |s| {
                const elem_size = s.*.type_.type_size();
                return s.*.strides[0] == elem_size and
                    s.*.strides[2] == s.*.strides[1] * @as(usize, @intCast(s.*.dims[1])) and
                    s.*.strides[3] == s.*.strides[2] * @as(usize, @intCast(s.*.dims[2]));
            }
            return false;
        }

        // Collect non-null `src` pointers in the order specified by `order`.
        //
        // IMPORTANT: We cannot return a slice backed by a local array here
        // (it would dangle). Callers must provide scratch storage.
        pub fn get_dependencies(
            self: *const @This(),
            order: graph.ggml_cgraph_eval_order,
            out: *[MAX_SRC]?*@This(),
        ) []const ?*@This() {
            var count: usize = 0;
            var k: usize = 0;
            while (k < MAX_SRC) : (k += 1) {
                const src_k = if (order == graph.ggml_cgraph_eval_order.left_to_right) k else (MAX_SRC - 1 - k);
                if (self.*.src[src_k]) |src| {
                    out[count] = src;
                    count += 1;
                }
            }
            return out[0..count];
        }

        // Lightweight leaf check that avoids depending on ggml enums to
        // prevent circular imports. `op == 0` means no op assigned; `flags`
        // bit 2 (0x4) is PARAM in the ggml API.
        pub fn is_leaf_node(self: *const @This()) bool {
            return @backingInt(self.*.op) == 0 and (self.*.flags & 0x4) == 0;
        }

        // Helper for broadcasting: check if other can be broadcasted to self
        pub fn can_repeat(self: *@This(), other: *@This()) bool {
            // Follow vendor ggml_can_repeat semantics: each dimension of `self`
            // must be an integer multiple of `other`'s dimension (empty tensors
            // are treated as repeatable only if both sides are empty). This is
            // stricter than simple equality/one checks and matches how the C
            // backend validates broadcastability.
            const dims_repeatable = struct {
                fn check(self_dim: i64, other_dim: i64) bool {
                    if (other_dim == 0) return self_dim == 0;
                    return @rem(self_dim, other_dim) == 0;
                }
            }.check;
            return dims_repeatable(self.*.dims[0], other.*.dims[0]) and
                dims_repeatable(self.*.dims[1], other.*.dims[1]) and
                dims_repeatable(self.*.dims[2], other.*.dims[2]) and
                dims_repeatable(self.*.dims[3], other.*.dims[3]);
        }

        // Compute broadcasted shape with other
        pub fn broadcast_shape(self: *@This(), other: *@This()) [4]i64 {
            return [_]i64{
                @max(self.*.dims[0], other.*.dims[0]),
                @max(self.*.dims[1], other.*.dims[1]),
                @max(self.*.dims[2], other.*.dims[2]),
                @max(self.*.dims[3], other.*.dims[3]),
            };
        }

        // Helper for matrix multiplication check with other
        pub fn can_mul_mat(self: *@This(), other: *@This()) bool {
            return (self.*.dims[0] == other.*.dims[0]) and
                (@rem(other.*.dims[2], self.*.dims[2]) == 0) and
                (@rem(other.*.dims[3], self.*.dims[3]) == 0);
        }
    };
}

const TestTensor = Tensor(types.GGML_MAX_DIMS, types.GGML_MAX_SRC, types.GGML_MAX_OP_PARAMS, types.GGML_MAX_NAME);

fn makeTestTensor(type_: types.ggml_type, dims: [4]i64, strides: [4]usize) TestTensor {
    return TestTensor{
        .type_ = type_,
        .buffer = null,
        .dims = dims,
        .strides = strides,
        .op = @fromBackingInt(@intCast(0)),
        .op_params = @as([(types.GGML_MAX_OP_PARAMS / @sizeOf(i32))]i32, @splat(0)),
        .flags = 0,
        .src = @as([types.GGML_MAX_SRC]?*TestTensor, @splat(null)),
        .view_src = null,
        .view_offs = 0,
        .data = null,
        .name = @as([types.GGML_MAX_NAME]u8, @splat(0)),
        .extra = null,
        .padding = @as([8]u8, @splat(0)),
    };
}

fn contiguousStrides(type_: types.ggml_type, dims: [4]i64) [4]usize {
    var strides = @as([types.GGML_MAX_DIMS]usize, @splat(0));
    strides[0] = type_.type_size();

    var i: usize = 1;
    while (i < types.GGML_MAX_DIMS) : (i += 1) {
        strides[i] = strides[i - 1] * @as(usize, @intCast(@max(dims[i - 1], 1)));
    }

    return strides;
}

fn setTestTensorName(tensor: *TestTensor, name: []const u8) void {
    std.mem.copyForwards(u8, tensor.name[0..name.len], name);
}

test "tensor: shape helpers flags and byte counts" {
    var scalar = makeTestTensor(.F32, .{ 1, 1, 1, 1 }, contiguousStrides(.F32, .{ 1, 1, 1, 1 }));
    var matrix = makeTestTensor(.F32, .{ 4, 3, 1, 1 }, contiguousStrides(.F32, .{ 4, 3, 1, 1 }));
    var raw: u8 = 7;

    scalar.set_input();
    scalar.set_output();
    matrix.data = @ptrCast(&raw);
    setTestTensorName(&matrix, "mat");

    try std.testing.expect((scalar.flags & @backingInt(types.ggml_tensor_flag.INPUT)) != 0);
    try std.testing.expect((scalar.flags & @backingInt(types.ggml_tensor_flag.OUTPUT)) != 0);

    try std.testing.expectEqual(@as(i64, 12), matrix.nelements());
    try std.testing.expectEqual(@as(i64, 3), matrix.nrows());
    try std.testing.expectEqual(@as(usize, 48), matrix.nbytes());
    try std.testing.expectEqual(std.mem.alignForward(usize, @as(usize, 48), types.GGML_MEM_ALIGN), matrix.nbytes_pad());
    try std.testing.expectEqual(@as(i32, 2), matrix.n_dims());
    try std.testing.expect(!matrix.is_scalar());
    try std.testing.expect(!matrix.is_vector());
    try std.testing.expect(matrix.is_matrix());
    try std.testing.expect(matrix.is_3d());
    try std.testing.expect(matrix.get_data() == @as(?*anyopaque, @ptrCast(&raw)));
    try std.testing.expect(matrix.get_name() != null);
    try std.testing.expectEqual(@as(u8, 'm'), matrix.get_name().?.*);
    try std.testing.expect(std.mem.eql(u8, matrix.name[0..3], "mat"));
}

test "tensor: layout helpers distinguish contiguous transposed and empty tensors" {
    var contiguous = makeTestTensor(.F32, .{ 4, 3, 1, 1 }, contiguousStrides(.F32, .{ 4, 3, 1, 1 }));
    var transposed = contiguous;
    var empty = makeTestTensor(.F32, .{ 0, 3, 1, 1 }, .{ 4, 4, 12, 12 });

    transposed.strides = .{ contiguous.strides[1], contiguous.strides[0], contiguous.strides[2], contiguous.strides[3] };

    try std.testing.expect(contiguous.is_contiguous());
    try std.testing.expect(!contiguous.is_permuted());
    try std.testing.expect(!contiguous.is_transposed());
    try std.testing.expect(contiguous.is_padded_1d());

    try std.testing.expect(!transposed.is_contiguous());
    try std.testing.expect(transposed.is_permuted());
    try std.testing.expect(transposed.is_transposed());

    try std.testing.expect(empty.isEmpty());
    try std.testing.expectEqual(@as(usize, 0), empty.nbytes());
}

test "tensor: dependency ordering broadcast and mul_mat helpers" {
    var dep_a = makeTestTensor(.F32, .{ 1, 1, 1, 1 }, contiguousStrides(.F32, .{ 1, 1, 1, 1 }));
    var dep_b = makeTestTensor(.F32, .{ 1, 1, 1, 1 }, contiguousStrides(.F32, .{ 1, 1, 1, 1 }));
    var root = makeTestTensor(.F32, .{ 8, 4, 1, 1 }, contiguousStrides(.F32, .{ 8, 4, 1, 1 }));
    var repeat_src = makeTestTensor(.F32, .{ 4, 1, 1, 1 }, contiguousStrides(.F32, .{ 4, 1, 1, 1 }));
    var bad_repeat = makeTestTensor(.F32, .{ 3, 1, 1, 1 }, contiguousStrides(.F32, .{ 3, 1, 1, 1 }));
    var broadcast_other = makeTestTensor(.F32, .{ 1, 4, 2, 1 }, contiguousStrides(.F32, .{ 1, 4, 2, 1 }));
    var matmul_rhs = makeTestTensor(.F32, .{ 8, 6, 2, 3 }, contiguousStrides(.F32, .{ 8, 6, 2, 3 }));
    var matmul_bad_rhs = makeTestTensor(.F32, .{ 7, 6, 2, 3 }, contiguousStrides(.F32, .{ 7, 6, 2, 3 }));
    var mul_mat_node = makeTestTensor(.F32, .{ 4, 4, 1, 1 }, contiguousStrides(.F32, .{ 4, 4, 1, 1 }));
    var left_buf = @as([types.GGML_MAX_SRC]?*TestTensor, @splat(null));
    var right_buf = @as([types.GGML_MAX_SRC]?*TestTensor, @splat(null));

    root.src[0] = &dep_a;
    root.src[1] = &dep_b;
    root.op = .ADD;
    mul_mat_node.op = .MUL_MAT;

    const left_deps = root.get_dependencies(.left_to_right, &left_buf);
    const right_deps = root.get_dependencies(.right_to_left, &right_buf);

    try std.testing.expectEqual(@as(usize, 2), left_deps.len);
    try std.testing.expect(left_deps[0].? == &dep_a);
    try std.testing.expect(left_deps[1].? == &dep_b);
    try std.testing.expect(right_deps[0].? == &dep_b);
    try std.testing.expect(right_deps[1].? == &dep_a);

    try std.testing.expect(dep_a.is_leaf_node());
    try std.testing.expect(!root.is_leaf_node());
    try std.testing.expect(root.can_repeat(&repeat_src));
    try std.testing.expect(!root.can_repeat(&bad_repeat));
    try std.testing.expectEqual([4]i64{ 8, 4, 2, 1 }, root.broadcast_shape(&broadcast_other));
    try std.testing.expect(root.can_mul_mat(&matmul_rhs));
    try std.testing.expect(!root.can_mul_mat(&matmul_bad_rhs));

    mul_mat_node.mul_mat_set_prec(.F32);
    try std.testing.expectEqual(@backingInt(types.ggml_prec.F32), mul_mat_node.op_params[0]);
}
