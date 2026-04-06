# Vulkan Compute Shaders

This directory contains GLSL compute shaders for the Vulkan backend.

## Structure

- `src/*.comp` - GLSL compute shader sources
- `generated/*.spv` - Compiled SPIR-V bytecode (generated at build time)
- `embedded.zig` - Zig module that embeds compiled SPIR-V from `generated/`
- `vendored/*.spv` - Pre-compiled vendor SPIR-V blobs checked into the repo
- `embedded_vendored.zig` - Zig module that exposes the vendored shader pack as compile-time embedded assets

## Building Shaders

Custom shaders in `generated/` are compiled during `zig build` using `glslangValidator` or `glslc`.
Vendored shaders in `vendored/` are already pre-compiled and are embedded via a build-generated manifest, so library users do not need to configure runtime shader search paths.

### Prerequisites

Install one of:
- glslangValidator (from Vulkan SDK or package manager)
- glslc (from shaderc package)

```bash
# Ubuntu/Debian
sudo apt install glslang-tools

# Arch Linux
sudo pacman -S glslang

# macOS
brew install glslang
```

## Adding New Shaders

1. Create a `.comp` file in `src/`
2. Add it to the shader list in `build.zig`
3. Run `zig build`
4. The shader will be embedded via `embedded.zig`

## Shader Conventions

- Entry point: `main`
- Push constants: `layout(push_constant) uniform ...`
- Storage buffers: `layout(binding = N) buffer ...`
- Workgroup size: `layout(local_size_x = X, ...) in;`

