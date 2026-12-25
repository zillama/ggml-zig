const std = @import("std");
const types = @import("types.zig");

const MAX_SRC = types.GGML_MAX_SRC;

pub const GGML_Error = error{
    HashSetFull,
    GraphCapacityExceeded,
    InvalidGraphStructure,
};

const GGML_HASHSET_FULL = std.math.maxInt(usize);

const GGML_HASHSET_ALREADY_EXISTS = GGML_HASHSET_FULL - 1;

// Evaluation order for traversing the computation graph.
//
// - `left_to_right`: visit `src[0]` before `src[1]` ... (natural order).
// - `right_to_left`: visit `src[MAX_SRC-1]` first and proceed backwards.
// - `count`: sentinel equal to the number of defined orders. This value
//   is provided for bounds checks or iteration over the enum and is
//   NOT an evaluation order itself — the graph logic only uses the
//   concrete orders above.
pub const ggml_cgraph_eval_order = enum(u32) {
    left_to_right = 0,
    right_to_left,
    count,
};

// Generic hash set for graph operations
pub fn HashSet(comptime T: type) type {
    return std.AutoHashMap(*T, usize);
}

// Alternative implementation using the generic Graph type
// The concrete GGMLGraph type is instantiated by the ggml module to avoid
// circular imports. See `ggml.zig` for the concrete `GGMLGraph` alias.
pub fn Graph(comptime T: type) type {
    return struct {
        size: i32,
        n_nodes: i32,
        n_leafs: i32,
        nodes: []*T,
        leafs: []*T,
        use_counts: []i32,
        visited_hash_set: HashSet(T),
        order: ggml_cgraph_eval_order,

        pub fn visit_parents(
            self: *@This(),
            node: *T,
            get_deps: fn (*const T, ggml_cgraph_eval_order, *[MAX_SRC]?*T) []const ?*T,
            is_leaf: fn (*const T) bool,
        ) !usize {
            if (self.visited_hash_set.get(node)) |pos| {
                return pos;
            } else {
                const pos = self.visited_hash_set.count();
                if (pos >= self.use_counts.len) {
                    return GGML_Error.GraphCapacityExceeded;
                }
                self.visited_hash_set.put(node, pos) catch |err| {
                    std.log.warn("ggml graph visited_hash_set.put failed (pos={d}, capacity={d}): {s}", .{ pos, self.use_counts.len, @errorName(err) });
                    return GGML_Error.HashSetFull;
                };
                self.use_counts[pos] = 0;
            }

            var deps_buf: [MAX_SRC]?*T = undefined;
            const deps = get_deps(node, self.order, &deps_buf);
            for (deps) |dep_opt| {
                if (dep_opt) |dep| {
                    const dep_pos = try self.visit_parents(dep, get_deps, is_leaf);
                    self.use_counts[dep_pos] += 1;
                }
            }

            if (is_leaf(node)) {
                if (self.n_leafs >= self.size) {
                    return GGML_Error.GraphCapacityExceeded;
                }
                self.leafs[@intCast(self.n_leafs)] = node;
                self.n_leafs += 1;
            } else {
                if (self.n_nodes >= self.size) {
                    return GGML_Error.GraphCapacityExceeded;
                }
                self.nodes[@intCast(self.n_nodes)] = node;
                self.n_nodes += 1;
            }

            return self.visited_hash_set.get(node).?;
        }

        pub fn build_forward_impl(
            self: *@This(),
            root: *T,
            get_deps: fn (*const T, ggml_cgraph_eval_order, *[MAX_SRC]?*T) []const ?*T,
            is_leaf: fn (*const T) bool,
            expand: bool,
        ) !void {
            if (!expand) {
                // TODO
            }

            const n0 = self.n_nodes;

            _ = try self.visit_parents(root, get_deps, is_leaf);

            const n_new = self.n_nodes - n0;

            if (n_new > 0) {
                if (self.nodes[@intCast(self.n_nodes - 1)] != root) {
                    return GGML_Error.InvalidGraphStructure;
                }
            }
        }
    };
}

const TestNode = struct {
    id: u8,
    deps: [MAX_SRC]?*@This() = @as([MAX_SRC]?*@This(), @splat(null)),
    leaf: bool = true,
};

fn testNodeDeps(node: *const TestNode, order: ggml_cgraph_eval_order, out: *[MAX_SRC]?*TestNode) []const ?*TestNode {
    var count: usize = 0;
    var k: usize = 0;

    while (k < MAX_SRC) : (k += 1) {
        const idx = if (order == .left_to_right) k else (MAX_SRC - 1 - k);
        if (node.deps[idx]) |dep| {
            out[count] = dep;
            count += 1;
        }
    }

    return out[0..count];
}

fn testNodeIsLeaf(node: *const TestNode) bool {
    return node.leaf;
}

test "graph: build_forward_impl deduplicates shared dependencies and counts uses" {
    var nodes_buf: [4]*TestNode = undefined;
    var leafs_buf: [4]*TestNode = undefined;
    var use_counts: [4]i32 = undefined;

    var g = Graph(TestNode){
        .size = 4,
        .n_nodes = 0,
        .n_leafs = 0,
        .nodes = nodes_buf[0..],
        .leafs = leafs_buf[0..],
        .use_counts = use_counts[0..],
        .visited_hash_set = HashSet(TestNode).init(std.testing.allocator),
        .order = .left_to_right,
    };
    defer g.visited_hash_set.deinit();

    var a = TestNode{ .id = 1 };
    var b = TestNode{ .id = 2 };
    var c = TestNode{ .id = 3, .leaf = false };
    var d = TestNode{ .id = 4, .leaf = false };

    c.deps[0] = &a;
    c.deps[1] = &b;
    d.deps[0] = &c;
    d.deps[1] = &a;

    try g.build_forward_impl(&d, testNodeDeps, testNodeIsLeaf, true);

    try std.testing.expectEqual(@as(i32, 2), g.n_leafs);
    try std.testing.expectEqual(@as(i32, 2), g.n_nodes);
    try std.testing.expect(g.leafs[0] == &a);
    try std.testing.expect(g.leafs[1] == &b);
    try std.testing.expect(g.nodes[0] == &c);
    try std.testing.expect(g.nodes[1] == &d);

    const a_pos = g.visited_hash_set.get(&a).?;
    const b_pos = g.visited_hash_set.get(&b).?;
    const c_pos = g.visited_hash_set.get(&c).?;
    const d_pos = g.visited_hash_set.get(&d).?;

    try std.testing.expectEqual(@as(i32, 2), g.use_counts[a_pos]);
    try std.testing.expectEqual(@as(i32, 1), g.use_counts[b_pos]);
    try std.testing.expectEqual(@as(i32, 1), g.use_counts[c_pos]);
    try std.testing.expectEqual(@as(i32, 0), g.use_counts[d_pos]);
}

test "graph: evaluation order changes leaf visitation order" {
    var left_nodes_buf: [3]*TestNode = undefined;
    var left_leafs_buf: [3]*TestNode = undefined;
    var left_use_counts: [3]i32 = undefined;
    var right_nodes_buf: [3]*TestNode = undefined;
    var right_leafs_buf: [3]*TestNode = undefined;
    var right_use_counts: [3]i32 = undefined;

    var left_graph = Graph(TestNode){
        .size = 3,
        .n_nodes = 0,
        .n_leafs = 0,
        .nodes = left_nodes_buf[0..],
        .leafs = left_leafs_buf[0..],
        .use_counts = left_use_counts[0..],
        .visited_hash_set = HashSet(TestNode).init(std.testing.allocator),
        .order = .left_to_right,
    };
    defer left_graph.visited_hash_set.deinit();

    var right_graph = Graph(TestNode){
        .size = 3,
        .n_nodes = 0,
        .n_leafs = 0,
        .nodes = right_nodes_buf[0..],
        .leafs = right_leafs_buf[0..],
        .use_counts = right_use_counts[0..],
        .visited_hash_set = HashSet(TestNode).init(std.testing.allocator),
        .order = .right_to_left,
    };
    defer right_graph.visited_hash_set.deinit();

    var a = TestNode{ .id = 1 };
    var b = TestNode{ .id = 2 };
    var root = TestNode{ .id = 3, .leaf = false };

    root.deps[0] = &a;
    root.deps[1] = &b;

    try left_graph.build_forward_impl(&root, testNodeDeps, testNodeIsLeaf, true);
    try right_graph.build_forward_impl(&root, testNodeDeps, testNodeIsLeaf, true);

    try std.testing.expect(left_graph.leafs[0] == &a);
    try std.testing.expect(left_graph.leafs[1] == &b);
    try std.testing.expect(right_graph.leafs[0] == &b);
    try std.testing.expect(right_graph.leafs[1] == &a);
}

test "graph: build_forward_impl reports capacity overflow" {
    var nodes_buf: [1]*TestNode = undefined;
    var leafs_buf: [1]*TestNode = undefined;
    var use_counts: [1]i32 = undefined;

    var g = Graph(TestNode){
        .size = 1,
        .n_nodes = 0,
        .n_leafs = 0,
        .nodes = nodes_buf[0..],
        .leafs = leafs_buf[0..],
        .use_counts = use_counts[0..],
        .visited_hash_set = HashSet(TestNode).init(std.testing.allocator),
        .order = .left_to_right,
    };
    defer g.visited_hash_set.deinit();

    var leaf = TestNode{ .id = 1 };
    var root = TestNode{ .id = 2, .leaf = false };
    root.deps[0] = &leaf;

    try std.testing.expectError(GGML_Error.GraphCapacityExceeded, g.build_forward_impl(&root, testNodeDeps, testNodeIsLeaf, true));
}
