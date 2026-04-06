// Aggregated Vulkan backend tests.
//
// Refactor: build-only test entrypoint to make `src/ggml/backends/vulkan/tests/**` runnable
// via the workspace `zig build test` step (module root anchored at this directory).

const std = @import("std");
const backend = @import("backend.zig");

comptime {
    _ = @import("tests/unit/operation_validation_test.zig");
    _ = @import("tests/integration/pipeline_shader_integration_test.zig");
    _ = @import("tests/integration/test_shader_integration.zig");
    _ = @import("tests/integration/generated_shaders_vk_compile_test.zig");
    _ = @import("tests/integration/backend_integration_test.zig");
}

test "vulkan test suite: backend decls reachable" {
    try std.testing.expect(@hasDecl(@TypeOf(backend), "getDeviceCount"));
    try std.testing.expect(@hasDecl(@TypeOf(backend), "deviceSupportsOp"));
}
