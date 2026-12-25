// Operation Error Set
//
// Shared error set used across Vulkan op dispatch code.
//
// Refactor: moved `OpError` from `src/ggml/backends/vulkan/compute/op_impl.zig` -> `src/ggml/backends/vulkan/compute/op_error.zig`
// Reason: share a single error set across `ops/*` modules without duplicating types.
// Diff: no functional changes.

pub const OpError = error{
    NoDevice,
    NoPipeline,
    InvalidTensor,
    InvalidType,
    DispatchFailed,
    SyncFailed,
    OutOfMemory,
    NotImplemented,
};

const std = @import("std");

test "op_error: names stay stable" {
    try std.testing.expectEqualStrings("NoDevice", @errorName(OpError.NoDevice));
    try std.testing.expectEqualStrings("NoPipeline", @errorName(OpError.NoPipeline));
    try std.testing.expectEqualStrings("DispatchFailed", @errorName(OpError.DispatchFailed));
    try std.testing.expectEqualStrings("SyncFailed", @errorName(OpError.SyncFailed));
    try std.testing.expectEqualStrings("NotImplemented", @errorName(OpError.NotImplemented));
}
