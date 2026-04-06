// Aggregated Vulkan end-to-end tests.
//
// This suite is intended to be run via a dedicated build step (e.g. `zig build test-e2e`)
// so default `zig build test` remains hermetic/non-flaky.

comptime {
    _ = @import("backends/vulkan/tests/e2e/real_gpu_execution_test.zig");
    _ = @import("backends/vulkan/tests/e2e/inference_test.zig");
}
