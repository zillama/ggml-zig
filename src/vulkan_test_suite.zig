// Aggregated Vulkan backend tests.
//
// Refactor: build-only test entrypoint to make `src/ggml/backends/vulkan/tests/**` runnable
// via the workspace `zig build test` step with a module root anchored at `src/ggml/`.
// This avoids Zig's "import of file outside module path" sandbox when backend sources
// import siblings like `../../tensor.zig`.

const std = @import("std");

comptime {
    // Shared GGML foundation tests.
    _ = @import("backend.zig");
    _ = @import("backend_types.zig");
    _ = @import("graph.zig");
    _ = @import("tensor.zig");
    _ = @import("types.zig");
    _ = @import("backends/vulkan/backend.zig");
    _ = @import("backends/vulkan/env.zig");
    _ = @import("backends/vulkan/core/constants.zig");
    _ = @import("backends/vulkan/core/context.zig");
    _ = @import("backends/vulkan/device/device_init.zig");
    _ = @import("backends/vulkan/device/instance.zig");
    _ = @import("backends/vulkan/device/queue.zig");
    _ = @import("backends/vulkan/memory/buffer_type.zig");
    _ = @import("backends/vulkan/memory/buffer.zig");
    _ = @import("backends/vulkan/memory/buffer_context.zig");
    _ = @import("backends/vulkan/memory/memory.zig");
    _ = @import("backends/vulkan/memory/suballocator.zig");
    _ = @import("backends/vulkan/memory/transfer.zig");
    _ = @import("backends/vulkan/pipeline/cache.zig");
    _ = @import("backends/vulkan/device/profiles.zig");
    _ = @import("backends/vulkan/pipeline/descriptor.zig");
    _ = @import("backends/vulkan/pipeline/pipeline.zig");
    _ = @import("backends/vulkan/pipeline/registry.zig");
    _ = @import("backends/vulkan/pipeline/registry_fields.zig");
    _ = @import("backends/vulkan/pipeline/specs.zig");
    _ = @import("backends/vulkan/pipeline/push_constants.zig");
    _ = @import("backends/vulkan/pipeline/shader.zig");
    _ = @import("backends/vulkan/pipeline/spirv_validate.zig");
    _ = @import("backends/vulkan/pipeline/shaders/embedded.zig");
    _ = @import("backends/vulkan/pipeline/shaders/embedded_vendored.zig");
    _ = @import("backends/vulkan/pipeline/shaders/shader_config.zig");
    _ = @import("backends/vulkan/pipeline/shaders/shader_config_minimal.zig");
    _ = @import("backends/vulkan/compute/dispatch.zig");
    _ = @import("backends/vulkan/compute/fusion.zig");
    _ = @import("backends/vulkan/compute/graph.zig");
    _ = @import("backends/vulkan/compute/op_error.zig");
    _ = @import("backends/vulkan/compute/ops.zig");
    _ = @import("backends/vulkan/compute/p021_check.zig");
    _ = @import("backends/vulkan/compute/ops/helpers.zig");
    _ = @import("backends/vulkan/compute/ops/index.zig");
    _ = @import("backends/vulkan/compute/ops/misc.zig");
    _ = @import("backends/vulkan/compute/ops/tensor.zig");

    _ = @import("backends/vulkan/tests/unit/operation_validation_test.zig");
    _ = @import("backends/vulkan/tests/unit/layer_split_test.zig");
    _ = @import("backends/vulkan/tests/unit/device_creation_test.zig");
    _ = @import("backends/vulkan/tests/unit/p021_dispatch_test.zig");
    _ = @import("backends/vulkan/tests/unit/permute_p021_test.zig");
    _ = @import("backends/vulkan/tests/unit/timestamp_query_test.zig");
    _ = @import("backends/vulkan/tests/unit/tensor_compute_test.zig");
    _ = @import("backends/vulkan/tests/unit/op_execution_test.zig");
    _ = @import("backends/vulkan/tests/integration/pipeline_shader_integration_test.zig");
    _ = @import("backends/vulkan/tests/integration/test_shader_integration.zig");
    _ = @import("backends/vulkan/tests/integration/generated_shaders_vk_compile_test.zig");
    _ = @import("backends/vulkan/tests/integration/backend_integration_test.zig");

    // Vulkan compute ops tests (embedded within implementation files)
    _ = @import("backends/vulkan/compute/ops/binary.zig");
    _ = @import("backends/vulkan/compute/ops/unary.zig");
    _ = @import("backends/vulkan/compute/ops/norm.zig");
    _ = @import("backends/vulkan/compute/ops/matmul.zig");
    _ = @import("backends/vulkan/compute/ops/attention.zig");
    _ = @import("backends/vulkan/compute/ops/row.zig");
}

test "vulkan_test_suite: includes imported tests" {
    // This test exists to ensure test discovery works when running
    // `zig test src/ggml/vulkan_test_suite.zig` directly.
    try std.testing.expect(true);
}
