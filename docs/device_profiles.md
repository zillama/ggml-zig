# Vulkan Device Profiles Architecture (`ggml-zig`)

Status: implemented in `src/backends/vulkan/device/profiles.zig`.

## Design Principles

1. **Conservative baseline (layer 0):** Without any matching profile rule (or with `GGML_VK_PREBUILT_PROFILES=0`), the backend uses safe, vendor-free defaults (`mmvq_types=none`, `matmul_backends=scalar`, `matvec_backends=base`, `rms_backends=base`, `quantize_backends=base`, `p021_backends=none`, `flash_attn_backends=scalar`, `matmul_f16acc=false`, `flash_attn_f16acc=false`, `layer_auto_order=visible`).
2. **No hardcoded vendor logic in compute/pipeline code:** All vendor, form-factor, architecture-generation, and driver knowledge lives declaratively in `device/profiles.zig`. Dispatch and pipeline code reads only resolved `device.tuning` (`env.VkConfig`) and `device.kernel` (`device_profiles.Kernel`).
3. **Structured, portable selectors only:** Naive substring matching (`"Intel"`, `"RTX3060"`) is removed so shared profile strings work unambiguously across machines.
4. **No single-card hacks in the library DB:** `prebuilt_rules` holds only generic vendor, form-factor, architecture, and driver rules. Exact-card tweaks (`10de:2504`, `8086:7d51`, DG1, etc.) belong in user `GGML_VK_DEVICE_TUNE`.
5. **Prebuilt profiles ON by default, opt-out cleanly:** Set `GGML_VK_PREBUILT_PROFILES=0` to run purely on the conservative baseline (plus any explicit `GGML_VK_DEVICE_TUNE` rules).

---

## Components

| File | Responsibility |
|---|---|
| `src/backends/vulkan/device/profiles.zig` | Declarative device architecture mapping and prebuilt rules plus `DeviceConfig`, `QuantTypeMask`, `DeviceIdentity`, structured selectors, `Kernel`, profile resolution, encoding, and layer parsing. |
| `src/backends/vulkan/device/device_init.zig` | Single-pass resolution right after `queryDeviceCaps` + `queryCooperativeMatrixCaps`, `sanitizePrebuiltProfile`, `applyProfileOverridesToDevice`, applied-chain logging, and strict `validateKernelProfile`. |
| `src/backends/vulkan/device/instance.zig` | Builds `[]DeviceIdentity` from enumerated physical devices for `GGML_VK_SPLIT_LAYERS`. |
| `src/backends/vulkan/env.zig` | Global-only flags: `visible_devices`, `prebuilt_profiles`, `device_tune`, `split_layers`, `cache_dir`, validation/logging/`trace_*`/`multi_device_stats*`, and `layer_split`/`layer_auto_*`. |

---

## Identity & Selector Grammar

Each device is represented by:

```zig
pub const DeviceIdentity = struct {
    index: usize,
    vendor_id: u32,
    device_id: u32,
    driver_id: vk.DriverId,
    form: DeviceForm, // .unknown | .igpu | .dgpu (from properties.device_type)
    arch: DeviceArch, // resolved via archFromIds + refineArchByCaps
};
```

### Architecture Matching from `vendor_id:device_id`

`archFromIds(vendor_id, device_id)` scans the ordered comptime `arch_ranges` table (narrower ranges first, e.g., AMD RDNA1 `0x7310..0x731f` before RDNA2 `0x7300..0x73ff`):

- **AMD (`1002`):** `amd_rdna3` (`7400..77ff`, `15bf..15c8`), `amd_rdna1` (`7310..731f`), `amd_rdna2` (`7300..73ff`), `amd_gcn5` (`6860..68ff`).
- **NVIDIA (`10de`):** `nvidia_ada` (`2600..28ff`), `nvidia_ampere` (`2200..25ff`), `nvidia_turing` (`1e00..20ff`), `nvidia_pascal` (`1b00..1cff`).
- **Intel (`8086`):** `intel_alchemist` (`5690..56bf`).

`refineArchByCaps(...)` refines ambiguous AMD entries using subgroup capabilities (`!subgroup_size_control && subgroup_size == 64` → `amd_gcn`, and avoids locking modern APUs as GCN).

### Selector Forms

Selectors support `+`-separated conjunctions (AND). Substring names are rejected with `error.InvalidSelector`.

| Selector | Meaning | Example |
|---|---|---|
| `*` | All devices | `*:disable_split_k=1` |
| `0`..`999` (1–3 decimal digits) | Visible device index | `0:nodes_per_submit=256` |
| `vvvv` or `0xvvvv` (4+ hex or `0x` prefix) | PCI vendor ID | `10de:...`, `8086:...` |
| `vvvv:dddd` (hex:hex, `0x` optional) | Exact PCI vendor:device ID | `10de:2504:...` |
| `type:igpu` / `type:dgpu` (`integrated`/`discrete`) | Form factor | `type:igpu:...` |
| `vvvv:igpu` / `vvvv:dgpu` | Vendor + form factor | `8086:igpu:...` |
| `arch:<name>` | Architecture enum name | `arch:nvidia_ampere:...` |
| `driver:<name>` | `vk.DriverId` enum name | `8086+driver:intel_proprietary_windows:...` |

Rule separator note: `splitRule` parses compound selector terms (`type:...`, `arch:...`, `driver:...`, `vvvv:dddd`, `vvvv:igpu|dgpu`, `+` conjunctions) before splitting on the payload colon, so `10de:2504:mmvq_min_k=1024`, `10de:2504:v1:<base64>`, and `shader_path.foo=C:\...` all parse unambiguously.

---

## Tree Inheritance & Resolution Flow

Rules apply strictly lowest → highest precedence; each rule patches only the fields it mentions:

```text
0. Conservative baseline (layer 0, vendor-free defaults)
   └─ 1. form        (type:igpu / type:dgpu)
      └─ 2. vendor      (10de, 1002, 8086, 106b, 13b5, 5143)
         └─ 3. vendor_form (8086:igpu, ...)
            └─ 4. arch        (arch:nvidia_pascal/turing/ampere/ada, arch:amd_gcn/rdna3, ...)
               └─ 5. driver      (8086+driver:intel_proprietary_windows, 5143+driver:qualcomm_proprietary)
                  └─ 6. device      (reserved for exact-card prebuilt entries if ever needed)
                     └─ 7. user GGML_VK_DEVICE_TUNE (left-to-right; supports `default`/`auto` reset)
```

### Single-Pass Resolution in `device_init.zig`

```text
queryDeviceCaps() + queryCooperativeMatrixCaps()
  └─ Known: driver_id, subgroup_size/min/max, subgroup_size_control, coopmat*, idp_4x8_acc*, limits

Resolve profile once (before queue selection & buildEnabledFeaturesChain)
  ├─ 1. resolvePrebuilt(init_env.config.prebuilt_profiles, full_id)
  ├─ 2. sanitizePrebuiltProfile(device, &profile)      // soft-skips unsupported prebuilt prefs (debug log)
  ├─ 3. applyUserRules(&profile, device_tune, full_id) // strict parse (DeviceConfig + Kernel only)
  ├─ 4. applyProfileOverridesToDevice(device, device.tuning) // narrows caps & applies limit overrides
  ├─ 5. Log applied chain: ggml_vulkan: profile[idx] vvvv:dddd (form, arch=...) applied: [...]
  └─ 6. validateKernelProfile(device) // strict: returns error.InvalidDeviceProfile on bad user config
```

All per-device runtime flags live exclusively in `DeviceConfig` (`device.tuning`); obsolete per-device `GGML_VK_*` env flags (`disable_mmvq`, `force_mmvq`, `disable_f16`, `enable_fusion`, `nodes_per_submit`, `parallel_staging_*`, etc.) are removed from `env.zig`. Global diagnostics/bootstrap flags live exclusively in `env.VkConfig` and are rejected as `UnknownDeviceSetting` if passed inside `GGML_VK_DEVICE_TUNE`.

Why prebuilt and user validation differ:
- **Prebuilt layers** express preferences across many driver versions; missing extensions degrade softly with a debug log rather than breaking device init.
- **User `GGML_VK_DEVICE_TUNE`** expresses explicit intent; invalid selectors, unknown keys, incompatible workgroups, or unsupported capabilities fail loudly with `error.InvalidDeviceProfile`.

---

## Current Prebuilt Tree (`device/profiles.zig`)

| Layer | Selector | Settings |
|---|---|---|
| Vendor | `10de` | backend masks `=all`, `matmul_f16acc/flash_attn_f16acc=auto`, `mmvq_types=all`, `mmvq_min_k=4097`, `mmvq_batch_override=true`, `mmvq_always_types=q2_k+q3_k`, `mmvq_types-=q6_k`, `mmvq_n1_types-=mxfp4+q8_0`, `matvec_wg=large`, `mul_mat_large=true`, `mul_mat_small=true` |
| Vendor | `1002` | backend masks `=all`, `mul_mat_large=false`, `mul_mat_small=true`, `mmvq_types=all`, `mmvq_min_k=2048`, `mmvq_batch_override=true`, `mmvq_types-=q6_k`, `mmvq_n1_types-=q8_0`, `mmvq_id_four_rows=false` |
| Vendor | `8086` | backend masks `=all`, `mul_mat_large=false`, `mul_mat_small=true`, `mmvq_types=all`, `mmvq_min_k=2048`, `mmvq_batch_override=true`, `mmvq_n1_types-=q4_0+q5_1+iq4_xs`, `matvec_wg=large`, `matvec_wg_q8_1=subgroup`, `cm1_large=false` |
| Vendor | `106b` | `mul_mat_large=false`, `mul_mat_small=false` |
| Vendor | `13b5` | `mmvq_types=none` |
| Vendor | `5143` | `rms_backends=base` |
| Arch | `arch:nvidia_pascal` | `matvec_wg=auto`, `mmvq_n1_types=all`, `mmvq_id_four_rows=false` |
| Arch | `arch:nvidia_turing` / `nvidia_ampere` / `nvidia_ada` | `mmvq_id_four_rows=true` |
| Arch | `arch:amd_gcn` | `mmvq_n1_types=all` |
| Arch | `arch:amd_rdna3` | `mmvq_id_four_rows=true` |
| Driver | `8086+driver:intel_proprietary_windows` | `mmvq_types=none` |
| Driver | `5143+driver:qualcomm_proprietary` | `rms_unroll=false` |

---

## Key `Kernel` Fields & Usage

- **Subgroup widths (`8|16|32|64|auto`):** `simd`, `cm1_simd`, `matvec_simd`, `mmvq_simd`, `quantize_simd`, `matmul_id_simd`, `p021_simd`.
- **Backend masks:** `matmul_backends` (`scalar+cm1+cm2`), `matvec_backends` (`base+subgroup+no_shmem`), `flash_attn_backends` (`scalar+cm1`), `rms_backends` (`base+subgroup`), `quantize_backends` (`base+subgroup`), and `p021_backends` (`base+subgroup`; empty means off). A one-bit mask is strict. Multiple bits permit fallback only among those selected, using each operation's normal preference order.
- **Tile / workgroup / fusion:** `matmul_tile` (`auto|small|medium|large`), `mul_mat_large`, `mul_mat_small`, `cm1_large`, `matvec_wg`, `matvec_wg_q8_1` (`auto|subgroup|large`), `rms_unroll`, `matmul_f16`, `matmul_f32`, `matmul_f16acc`, `flash_attn_f16acc`.
- **MMVQ & row tuning:** `mmvq_types` is the enabled quant-type set (empty by default); `mmvq_n1_types` and `mmvq_batch_types` restrict that set for decode (`n=1`) and batched (`n>1`) shapes. These masks default to all types. `mmvq_always_types` and the size thresholds remain additional eligibility rules. Other settings include `mmvq_min_m`, `mmvq_max_m`, `mmvq_min_k`, `mmvq_max_k`, `mmvq_min_n`, `mmvq_batch_override`, `mmvq_id_four_rows`, `matvec_rows`, `matvec_id_rows`, `mmvq_rows`, and `mmvq_id_rows` (`1|2|4|auto`).
- **Packed masks:** `QuantTypeMask` and backend masks accept `+`-separated names, `0x...` raw masks, `all`, or `none`. `matvec_base_types` forces the base matvec path for the selected source types and requires `base` in `matvec_backends`. Bit positions for quant types are verified at `comptime` against `ops.GgmlType` (`0..43`, with `ptq1_0 = 143` outside the 64-bit mask).
- **Runtime toggles in `DeviceConfig`:** `fusion: enum(u2) { off, basic, full } = .basic` and `graph_optimize: bool = false`.
- **Shader overrides:** `shader.<name>=<replacement>` (embedded/vendored name swap) and `shader_path.<name>=/path/to/file.spv` (loaded from disk before pipeline creation, SPIR-V validated).
- **Special values:** `default` resets a field to its layer-0 default; `auto` sets optional/enum fields back to capability selection.

### Mask edit operators

Mask settings support three explicit edits across inheritance layers:

- `name=value` replaces the whole set. For example, `mmvq_types=q6_k+q4_k` drops every inherited type, and `mmvq_types=none` disables MMVQ.
- `name+=value` adds bits to the inherited set.
- `name-=value` removes bits from the inherited set.
- `name=default` resets the set to its layer-0 default. `default` cannot be combined with `+=` or `-=`.

For backend masks, `matmul_backends=cm2` selects CM2 strictly; `matmul_backends=cm2+cm1+scalar` allows those choices and the resolver can fall back within that set. The same rule applies to the other backend masks. `mmvq_types` is the overall MMVQ type set, while the n=1 and n>1 masks are shape-specific filters. For example, `mmvq_types+=q6_k,mmvq_n1_types+=q6_k` enables Q6_K for both shapes when an inherited n=1 profile excluded it.

### Examples

```bash
# Pure conservative baseline (skip prebuilt DB)
GGML_VK_PREBUILT_PROFILES=0

# Per-card tuning on top of prebuilt tree
GGML_VK_DEVICE_TUNE='8086:7d51:mmvq_min_k=1024,mmvq_n1_types=all;10de:2504:mmvq_min_k=2048,mmvq_types+=q6_k'

# Shareable compact v1:<base64> profile
GGML_VK_DEVICE_TUNE='10de:2504:v1:Zm9yY2Vfc3BsaXRfaz00'

# Layer placement with structured selectors
GGML_VK_SPLIT_LAYERS='10de:2504:*;8086:igpu:0-3'
```

---

## Known Gaps & What We Still Lack

### Bugs / Edge Cases to Fix Next

1. **`GGML_VK_SPLIT_LAYERS` lacks `driver_id` and cap-refined `arch`:**
   `instance.zig:330` constructs `DeviceIdentity` from `getPhysicalDeviceProperties` only, so `driver:` selectors and capability-refined `arch:amd_gcn` do not match in `GGML_VK_SPLIT_LAYERS`.
2. **Prebuilt `shaderFor` asymmetry:**
   `create_pipeline_cached_by_name` (`pipeline.zig:872`) bypasses `dev.kernel.shaderFor()`, and swapping a `_subgroup` shader to a base shader via `shader.<name>` still uses subgroup WG/spec constants (use `matvec_base_types` for base fallback).
3. **`pipeline_cache_dirty` over-marks cache hits:**
   `pipeline.zig:415` marks dirty on every non-error `createComputePipelines()` return (use `VK_EXT_pipeline_creation_feedback` or check `.success` if minimizing exit writes).

### Missing Features Worth Considering

1. **Driver version / conformance bounds:**
   `driver:<name>` cannot express ranges like `mesa < 26.4` or `nvidia < 550`, so driver-bug workarounds cannot auto-expire after a fix ships.
2. **File-based profile loading:**
   Sharing long profiles (especially with `shader_path.*` or many card entries) via env vars is unwieldy. Supporting `GGML_VK_PROFILE_FILE` / `$XDG_CONFIG_HOME/ggml-zig/profiles.conf` (same rule syntax, `#` comments) would make community profiles practical.
3. **Per-dtype thresholds and row counts:**
   `mmvq_min_k`, `mmvq_max_k`, `mmvq_id_rows`, and `matvec_wg` are uniform across quant types rather than overridable per dtype or shape bucket.
4. **Newer GPU architectures in `arch_ranges`:**
   Missing NVIDIA Blackwell, AMD RDNA4 / newer APUs, Intel Battlemage / Lunar Lake / Arrow Lake (`8086:7d51` currently inherits `8086` + `8086:igpu` with `arch=unknown`), Qualcomm Adreno generations, and Apple M-series.
5. **Profile inspection / encoding utility:**
   No CLI helper or `dumpResolvedProfile()` helper to print a device's `DeviceIdentity`, applied chain, and effective settings (or decode/encode `v1:<base64>` for sharing).
6. **Schema evolution for `v1:<base64>`:**
   Consider documenting stability guarantees and handling unknown/deprecated keys gracefully in `v1` (warn vs hard-fail option) so old shared profile strings keep working when fields evolve.
