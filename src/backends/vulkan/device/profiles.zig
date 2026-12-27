const std = @import("std");
const vk = @import("../core/vk.zig").vk;
const env = @import("../env.zig");
const ops = @import("../compute/ops.zig");
const constants = @import("../core/constants.zig");

// Refactor: moved device profile resolution from `src/backends/vulkan/core/device_profiles.zig` -> `src/backends/vulkan/device/profiles.zig`
// Reason: profile identity and tuning belong to the device domain.
// Diff: combine the resolver with architecture mappings and prebuilt profile rules.

pub const DeviceForm = enum {
    unknown,
    igpu,
    dgpu,
};

pub const DeviceArch = enum {
    unknown,
    nvidia_pascal,
    nvidia_turing,
    nvidia_ampere,
    nvidia_ada,
    amd_gcn,
    amd_gcn5,
    amd_rdna1,
    amd_rdna2,
    amd_rdna3,
    intel_alchemist,
};

pub const ArchRange = struct {
    vendor_id: u32,
    min_device_id: u32,
    max_device_id: u32,
    arch: DeviceArch,
};

// More specific overlapping ranges must come first.
pub const arch_ranges = [_]ArchRange{
    .{ .vendor_id = constants.VK_VENDOR_ID_AMD, .min_device_id = 0x7400, .max_device_id = 0x77ff, .arch = .amd_rdna3 },
    .{ .vendor_id = constants.VK_VENDOR_ID_AMD, .min_device_id = 0x15bf, .max_device_id = 0x15c8, .arch = .amd_rdna3 },
    .{ .vendor_id = constants.VK_VENDOR_ID_AMD, .min_device_id = 0x7310, .max_device_id = 0x731f, .arch = .amd_rdna1 },
    .{ .vendor_id = constants.VK_VENDOR_ID_AMD, .min_device_id = 0x7300, .max_device_id = 0x73ff, .arch = .amd_rdna2 },
    .{ .vendor_id = constants.VK_VENDOR_ID_AMD, .min_device_id = 0x6860, .max_device_id = 0x68ff, .arch = .amd_gcn5 },
    .{ .vendor_id = constants.VK_VENDOR_ID_NVIDIA, .min_device_id = 0x2600, .max_device_id = 0x28ff, .arch = .nvidia_ada },
    .{ .vendor_id = constants.VK_VENDOR_ID_NVIDIA, .min_device_id = 0x2200, .max_device_id = 0x25ff, .arch = .nvidia_ampere },
    .{ .vendor_id = constants.VK_VENDOR_ID_NVIDIA, .min_device_id = 0x1e00, .max_device_id = 0x20ff, .arch = .nvidia_turing },
    .{ .vendor_id = constants.VK_VENDOR_ID_NVIDIA, .min_device_id = 0x1b00, .max_device_id = 0x1cff, .arch = .nvidia_pascal },
    .{ .vendor_id = constants.VK_VENDOR_ID_INTEL, .min_device_id = 0x5690, .max_device_id = 0x56bf, .arch = .intel_alchemist },
};

pub fn archFromIds(vendor_id: u32, device_id: u32) DeviceArch {
    for (arch_ranges) |range| {
        if (range.vendor_id == vendor_id and device_id >= range.min_device_id and device_id <= range.max_device_id) {
            return range.arch;
        }
    }
    return .unknown;
}

/// Refine ambiguous AMD entries using subgroup capabilities without guessing modern APUs as GCN.
pub fn refineArchByCaps(
    arch: DeviceArch,
    vendor_id: u32,
    subgroup_size_control: bool,
    subgroup_size: u32,
    subgroup_min_size: u32,
) DeviceArch {
    if (vendor_id != constants.VK_VENDOR_ID_AMD) return arch;
    if (arch == .amd_rdna1 or arch == .amd_rdna2 or arch == .amd_rdna3 or arch == .amd_gcn5) {
        if (subgroup_size_control and subgroup_min_size == 64 and subgroup_size == 64) return .amd_gcn;
        return arch;
    }
    if (arch == .unknown and !subgroup_size_control and subgroup_size == 64) return .amd_gcn;
    if (arch == .amd_gcn and subgroup_size_control and subgroup_size > 0 and subgroup_size < 64) return .unknown;
    return arch;
}

pub const Layer = enum(u8) {
    form = 0,
    vendor = 1,
    vendor_form = 2,
    arch = 3,
    driver = 4,
    device = 5,
};

pub const Rule = struct {
    layer: Layer,
    selector: []const u8,
    settings: []const u8,
};

/// Generic local profile rules ordered from lower to higher precedence.
pub const prebuilt_rules = [_]Rule{
    .{ .layer = .vendor, .selector = "10de", .settings = "matmul_backends=all,matvec_backends=all,rms_backends=all,quantize_backends=all,p021_backends=all,flash_attn_backends=all,matmul_f16acc=auto,flash_attn_f16acc=auto,mmvq_types=all,mmvq_min_k=4097,mmvq_batch_override=true,mmvq_always_types=q2_k+q3_k,mmvq_types-=q6_k,mmvq_n1_types-=mxfp4+q8_0,matvec_wg=large,mul_mat_large=true,mul_mat_small=true" },
    .{ .layer = .vendor, .selector = "1002", .settings = "matmul_backends=all,matvec_backends=all,rms_backends=all,quantize_backends=all,p021_backends=all,flash_attn_backends=all,matmul_f16acc=auto,flash_attn_f16acc=auto,mul_mat_large=false,mul_mat_small=true,mmvq_types=all,mmvq_min_k=2048,mmvq_batch_override=true,mmvq_types-=q6_k,mmvq_n1_types-=q8_0,mmvq_id_four_rows=false" },
    .{ .layer = .vendor, .selector = "8086", .settings = "matmul_backends=all,matvec_backends=all,rms_backends=all,quantize_backends=all,p021_backends=all,flash_attn_backends=all,matmul_f16acc=auto,flash_attn_f16acc=auto,mul_mat_large=false,mul_mat_small=true,mmvq_types=all,mmvq_min_k=2048,mmvq_batch_override=true,mmvq_n1_types-=q4_0+q5_1+iq4_xs,matvec_wg=large,matvec_wg_q8_1=subgroup,cm1_large=false" },
    .{ .layer = .vendor, .selector = "106b", .settings = "mul_mat_large=false,mul_mat_small=false" },
    .{ .layer = .vendor, .selector = "13b5", .settings = "mmvq_types=none" },
    .{ .layer = .vendor, .selector = "5143", .settings = "rms_backends=base" },
    .{ .layer = .arch, .selector = "arch:nvidia_pascal", .settings = "matvec_wg=auto,mmvq_n1_types=all,mmvq_id_four_rows=false" },
    .{ .layer = .arch, .selector = "arch:nvidia_turing", .settings = "mmvq_id_four_rows=true" },
    .{ .layer = .arch, .selector = "arch:nvidia_ampere", .settings = "mmvq_id_four_rows=true" },
    .{ .layer = .arch, .selector = "arch:nvidia_ada", .settings = "mmvq_id_four_rows=true" },
    .{ .layer = .arch, .selector = "arch:amd_gcn", .settings = "mmvq_n1_types=all" },
    .{ .layer = .arch, .selector = "arch:amd_rdna3", .settings = "mmvq_id_four_rows=true" },
    .{ .layer = .driver, .selector = "8086+driver:intel_proprietary_windows", .settings = "mmvq_types=none" },
    .{ .layer = .driver, .selector = "5143+driver:qualcomm_proprietary", .settings = "rms_unroll=false" },
};

pub const DeviceIdentity = struct {
    index: usize = 0,
    vendor_id: u32 = 0,
    device_id: u32 = 0,
    driver_id: vk.DriverId = @fromBackingInt(@intCast(0)),
    form: DeviceForm = .unknown,
    arch: DeviceArch = .unknown,

    pub fn fromIds(
        index: usize,
        vendor_id: u32,
        device_id: u32,
        driver_id: vk.DriverId,
        form: DeviceForm,
        subgroup_size_control: bool,
        subgroup_size: u32,
        subgroup_min_size: u32,
    ) DeviceIdentity {
        const base_arch = archFromIds(vendor_id, device_id);
        return .{
            .index = index,
            .vendor_id = vendor_id,
            .device_id = device_id,
            .driver_id = driver_id,
            .form = form,
            .arch = refineArchByCaps(base_arch, vendor_id, subgroup_size_control, subgroup_size, subgroup_min_size),
        };
    }
};

pub const AppliedList = struct {
    items: [24][]const u8 = @splat(""),
    count: usize = 0,

    pub fn append(self: *AppliedList, selector: []const u8) void {
        if (self.count < self.items.len) {
            self.items[self.count] = selector;
            self.count += 1;
        }
    }

    pub fn slice(self: *const AppliedList) []const []const u8 {
        return self.items[0..self.count];
    }
};

fn trim(s: []const u8) []const u8 {
    return std.mem.trim(u8, s, " \t\r\n");
}

fn parseHexId(raw: []const u8) ?u32 {
    const s = if (std.mem.startsWith(u8, raw, "0x") or std.mem.startsWith(u8, raw, "0X"))
        raw[2..]
    else
        raw;
    if (s.len == 0 or s.len > 8) return null;
    for (s) |c| {
        if (!std.ascii.isHex(c)) return null;
    }
    return std.fmt.parseInt(u32, s, 16) catch null;
}

fn parseForm(raw: []const u8) ?DeviceForm {
    if (std.ascii.eqlIgnoreCase(raw, "igpu") or std.ascii.eqlIgnoreCase(raw, "integrated")) return .igpu;
    if (std.ascii.eqlIgnoreCase(raw, "dgpu") or std.ascii.eqlIgnoreCase(raw, "discrete")) return .dgpu;
    return null;
}

fn parseEnumIgnoreCase(comptime T: type, value: []const u8) ?T {
    inline for (@typeInfo(T).@"enum".field_names) |field_name| {
        if (std.ascii.eqlIgnoreCase(value, field_name)) {
            return @field(T, field_name);
        }
    }
    return null;
}

fn matchTerm(term_raw: []const u8, id: DeviceIdentity) !bool {
    const term = trim(term_raw);
    if (term.len == 0) return error.InvalidSelector;
    if (std.mem.eql(u8, term, "*")) return true;

    if (std.mem.indexOfScalar(u8, term, ':')) |colon| {
        const lhs = term[0..colon];
        const rhs = term[colon + 1 ..];
        if (lhs.len == 0 or rhs.len == 0) return error.InvalidSelector;

        if (std.ascii.eqlIgnoreCase(lhs, "type")) {
            const form = parseForm(rhs) orelse return error.InvalidSelector;
            return id.form == form;
        }
        if (std.ascii.eqlIgnoreCase(lhs, "arch")) {
            const arch = parseEnumIgnoreCase(DeviceArch, rhs) orelse return error.UnknownArch;
            return id.arch == arch;
        }
        if (std.ascii.eqlIgnoreCase(lhs, "driver")) {
            const driver = parseEnumIgnoreCase(vk.DriverId, rhs) orelse return error.UnknownDriver;
            return id.driver_id == driver;
        }
        const vendor = parseHexId(lhs) orelse return error.InvalidSelector;
        if (parseForm(rhs)) |form| {
            return id.vendor_id == vendor and id.form == form;
        }
        const device = parseHexId(rhs) orelse return error.InvalidSelector;
        return id.vendor_id == vendor and id.device_id == device;
    }

    // `0x` prefix always means a vendor hex ID; 4-digit bare hex (e.g. `8086`, `1002`, `10de`)
    // also denotes a PCI vendor ID rather than GPU index.
    if (std.mem.startsWith(u8, term, "0x") or std.mem.startsWith(u8, term, "0X")) {
        const vendor = parseHexId(term) orelse return error.InvalidSelector;
        return id.vendor_id == vendor;
    }
    var all_digits = true;
    for (term) |c| {
        if (!std.ascii.isDigit(c)) {
            all_digits = false;
            break;
        }
    }
    if (all_digits and term.len < 4) {
        const idx = std.fmt.parseInt(usize, term, 10) catch return error.InvalidSelector;
        return id.index == idx;
    }
    if (term.len >= 4) {
        const vendor = parseHexId(term) orelse return error.InvalidSelector;
        return id.vendor_id == vendor;
    }
    return error.InvalidSelector;
}

/// Match structured selectors only (no substring device-name matching).
/// Supports `+`-separated conjunctions, e.g. `8086+driver:intel_proprietary_windows`.
pub fn matchSelector(selector_raw: []const u8, id: DeviceIdentity) !bool {
    const selector = trim(selector_raw);
    if (selector.len == 0) return error.MissingSelector;
    var parts = std.mem.splitScalar(u8, selector, '+');
    while (parts.next()) |part| {
        if (!(try matchTerm(part, id))) return false;
    }
    return true;
}

pub const QuantTypeMask = packed struct(u64) {
    f32: bool = false, // 0
    f16: bool = false, // 1
    q4_0: bool = false, // 2
    q4_1: bool = false, // 3
    _legacy_4_5: u2 = 0, // 4..5
    q5_0: bool = false, // 6
    q5_1: bool = false, // 7
    q8_0: bool = false, // 8
    q8_1: bool = false, // 9
    q2_k: bool = false, // 10
    q3_k: bool = false, // 11
    q4_k: bool = false, // 12
    q5_k: bool = false, // 13
    q6_k: bool = false, // 14
    q8_k: bool = false, // 15
    iq2_xxs: bool = false, // 16
    iq2_xs: bool = false, // 17
    iq3_xxs: bool = false, // 18
    iq1_s: bool = false, // 19
    iq4_nl: bool = false, // 20
    iq3_s: bool = false, // 21
    iq2_s: bool = false, // 22
    iq4_xs: bool = false, // 23
    i8: bool = false, // 24
    i16: bool = false, // 25
    i32: bool = false, // 26
    i64: bool = false, // 27
    f64: bool = false, // 28
    iq1_m: bool = false, // 29
    bf16: bool = false, // 30
    q4_0_4_4: bool = false, // 31
    q4_0_4_8: bool = false, // 32
    q4_0_8_8: bool = false, // 33
    tq1_0: bool = false, // 34
    tq2_0: bool = false, // 35
    _reserved_36_38: u3 = 0, // 36..38
    mxfp4: bool = false, // 39
    nvfp4: bool = false, // 40
    q1_0: bool = false, // 41
    q2_0: bool = false, // 42
    f8_e4m3: bool = false, // 43
    _pad: u20 = 0,

    pub const empty: QuantTypeMask = .{};
    pub const all: QuantTypeMask = fromRaw(
        ((@as(u64, 1) << 4) - 1) |
            (((@as(u64, 1) << 30) - 1) << 6) |
            (((@as(u64, 1) << 5) - 1) << 39),
    );

    pub fn fromRaw(raw: u64) QuantTypeMask {
        return @bitCast(raw);
    }

    pub fn toRaw(self: QuantTypeMask) u64 {
        return @bitCast(self);
    }

    pub fn bit(t: ops.GgmlType) QuantTypeMask {
        const idx = @backingInt(t);
        if (idx >= 64) return .{};
        return fromRaw(@as(u64, 1) << @intCast(idx));
    }

    pub fn has(self: QuantTypeMask, t: ops.GgmlType) bool {
        const idx = @backingInt(t);
        if (idx >= 64) return false;
        return (self.toRaw() & (@as(u64, 1) << @intCast(idx))) != 0;
    }

    pub fn eql(self: QuantTypeMask, other: QuantTypeMask) bool {
        return self.toRaw() == other.toRaw();
    }

    pub fn isEmpty(self: QuantTypeMask) bool {
        return self.toRaw() == 0;
    }
};

comptime {
    for (@typeInfo(QuantTypeMask).@"struct".field_names) |name| {
        if (name[0] == '_') continue;
        const expected = @backingInt(@field(ops.GgmlType, name));
        const actual = @bitOffsetOf(QuantTypeMask, name);
        if (actual != expected) {
            @compileError("QuantTypeMask bit offset mismatch for " ++ name);
        }
    }
}

pub const FusionMode = enum(u2) {
    off,
    basic,
    full,
};

pub const MatmulBackend = enum { scalar, cm1, cm2 };
pub const MatmulBackends = packed struct(u3) {
    scalar: bool = false,
    cm1: bool = false,
    cm2: bool = false,

    pub const scalar_only: MatmulBackends = .{ .scalar = true };
    pub const all: MatmulBackends = .{ .scalar = true, .cm1 = true, .cm2 = true };

    pub fn has(self: MatmulBackends, backend: MatmulBackend) bool {
        return switch (backend) {
            .scalar => self.scalar,
            .cm1 => self.cm1,
            .cm2 => self.cm2,
        };
    }

    pub fn toRaw(self: MatmulBackends) u3 {
        return @bitCast(self);
    }
};

pub const MatvecBackend = enum { base, subgroup, no_shmem };
pub const MatvecBackends = packed struct(u3) {
    base: bool = false,
    subgroup: bool = false,
    no_shmem: bool = false,

    pub const base_only: MatvecBackends = .{ .base = true };
    pub const all: MatvecBackends = .{ .base = true, .subgroup = true, .no_shmem = true };

    pub fn has(self: MatvecBackends, backend: MatvecBackend) bool {
        return switch (backend) {
            .base => self.base,
            .subgroup => self.subgroup,
            .no_shmem => self.no_shmem,
        };
    }

    pub fn toRaw(self: MatvecBackends) u3 {
        return @bitCast(self);
    }
};

pub const FlashAttnBackend = enum { scalar, cm1 };
pub const FlashAttnBackends = packed struct(u2) {
    scalar: bool = false,
    cm1: bool = false,

    pub const scalar_only: FlashAttnBackends = .{ .scalar = true };
    pub const all: FlashAttnBackends = .{ .scalar = true, .cm1 = true };

    pub fn has(self: FlashAttnBackends, backend: FlashAttnBackend) bool {
        return switch (backend) {
            .scalar => self.scalar,
            .cm1 => self.cm1,
        };
    }

    pub fn toRaw(self: FlashAttnBackends) u2 {
        return @bitCast(self);
    }
};

pub const RmsBackend = enum { base, subgroup };
pub const RmsBackends = packed struct(u2) {
    base: bool = false,
    subgroup: bool = false,

    pub const base_only: RmsBackends = .{ .base = true };
    pub const all: RmsBackends = .{ .base = true, .subgroup = true };

    pub fn has(self: RmsBackends, backend: RmsBackend) bool {
        return switch (backend) {
            .base => self.base,
            .subgroup => self.subgroup,
        };
    }

    pub fn toRaw(self: RmsBackends) u2 {
        return @bitCast(self);
    }
};

pub const QuantizeBackend = enum { base, subgroup };
pub const QuantizeBackends = packed struct(u2) {
    base: bool = false,
    subgroup: bool = false,

    pub const base_only: QuantizeBackends = .{ .base = true };
    pub const all: QuantizeBackends = .{ .base = true, .subgroup = true };

    pub fn has(self: QuantizeBackends, backend: QuantizeBackend) bool {
        return switch (backend) {
            .base => self.base,
            .subgroup => self.subgroup,
        };
    }

    pub fn toRaw(self: QuantizeBackends) u2 {
        return @bitCast(self);
    }
};

pub const P021Backend = enum { base, subgroup };
pub const P021Backends = packed struct(u2) {
    base: bool = false,
    subgroup: bool = false,

    pub const off: P021Backends = .{};
    pub const base_only: P021Backends = .{ .base = true };
    pub const all: P021Backends = .{ .base = true, .subgroup = true };

    pub fn has(self: P021Backends, backend: P021Backend) bool {
        return switch (backend) {
            .base => self.base,
            .subgroup => self.subgroup,
        };
    }

    pub fn isEmpty(self: P021Backends) bool {
        return !self.base and !self.subgroup;
    }

    pub fn toRaw(self: P021Backends) u2 {
        return @bitCast(self);
    }
};

const SettingOperator = enum { replace, add, remove };

fn isMaskType(comptime T: type) bool {
    return T == QuantTypeMask or T == MatmulBackends or T == MatvecBackends or
        T == FlashAttnBackends or T == RmsBackends or T == QuantizeBackends or T == P021Backends;
}

fn packedMaskRaw(mask: anytype) u64 {
    const T = @TypeOf(mask);
    const Raw = @Int(.unsigned, @bitSizeOf(T));
    return @intCast(@as(Raw, @bitCast(mask)));
}

fn packedMaskFromRaw(comptime T: type, raw: u64) T {
    const Raw = @Int(.unsigned, @bitSizeOf(T));
    const narrowed: Raw = @truncate(raw);
    return @bitCast(narrowed);
}

fn parsePackedMask(comptime T: type, raw: []const u8) !T {
    const value = trim(raw);
    if (value.len == 0 or std.ascii.eqlIgnoreCase(value, "none") or std.mem.eql(u8, value, "0")) return packedMaskFromRaw(T, 0);
    if (std.ascii.eqlIgnoreCase(value, "all")) {
        if (T == QuantTypeMask) return .all;
        const Raw = @Int(.unsigned, @bitSizeOf(T));
        return packedMaskFromRaw(T, @intCast(std.math.maxInt(Raw)));
    }
    if (std.mem.startsWith(u8, value, "0x") or std.mem.startsWith(u8, value, "0X")) {
        const parsed = std.fmt.parseInt(u64, value[2..], 16) catch return error.UnknownMaskValue;
        const max_raw: u64 = if (@bitSizeOf(T) == 64)
            std.math.maxInt(u64)
        else
            (@as(u64, 1) << @intCast(@bitSizeOf(T))) - 1;
        if (parsed & ~max_raw != 0) return error.UnknownMaskValue;
        return packedMaskFromRaw(T, parsed);
    }

    var raw_mask: u64 = 0;
    var items = std.mem.splitScalar(u8, value, '+');
    while (items.next()) |item| {
        const name = trim(item);
        if (name.len == 0) return error.UnknownMaskValue;
        var found = false;
        inline for (@typeInfo(T).@"struct".field_names) |field_name| {
            if (field_name[0] == '_') continue;
            if (std.ascii.eqlIgnoreCase(name, field_name)) {
                raw_mask |= @as(u64, 1) << @intCast(@bitOffsetOf(T, field_name));
                found = true;
            }
        }
        if (!found) return error.UnknownMaskValue;
    }
    return packedMaskFromRaw(T, raw_mask);
}

fn applyPackedMask(comptime T: type, current: T, value: []const u8, operator: SettingOperator) !T {
    const incoming = if (comptime T == QuantTypeMask) try parseQuantMask(value) else try parsePackedMask(T, value);
    const current_raw = packedMaskRaw(current);
    const incoming_raw = packedMaskRaw(incoming);
    const result = switch (operator) {
        .replace => incoming_raw,
        .add => current_raw | incoming_raw,
        .remove => current_raw & ~incoming_raw,
    };
    return packedMaskFromRaw(T, result);
}

pub const MAX_MIGRATION_CHUNK_MIB: u64 = 4096;
pub const MAX_WRITE_BATCH_MIB: u64 = 4096;

/// Per-device runtime, feature, memory, sync, and staging configuration owned by `VkDevice`.
/// Global bootstrap, validation, logging, tracing, and multi-GPU placement stay in `env.VkConfig`.
pub const DeviceConfig = struct {
    // Feature toggles
    disable_f16: bool = false,
    disable_bf16: bool = false,
    disable_coopmat: bool = false,
    disable_coopmat2: bool = false,
    disable_integer_dot_product: bool = false,
    disable_async: bool = false,
    fusion: FusionMode = .basic,
    disable_multi_add: bool = false,
    graph_optimize: bool = false,
    enable_almost_ready_split: bool = false,
    require_compute_only_queue: bool = false,
    disable_pipeline_cache_disk: bool = false,

    // Memory / suballocator / transfer tuning
    prefer_host_memory: bool = false,
    disable_host_visible_vidmem: bool = false,
    allow_sysmem_fallback: bool = false,
    enable_memory_priority: bool = false,
    disable_suballocation: bool = false,
    disable_alloc_zero: bool = false,
    force_max_allocation_size: ?u64 = null,
    force_max_buffer_size: ?u64 = null,
    suballocation_block_size: ?u64 = null,
    migration_max_chunk_mib: u64 = 64,
    migration_pipeline_lanes: u64 = 2,
    write_batch_mib: u64 = 64,
    write_pipeline_lanes: u64 = 2,
    upload_cache_min_kib: u64 = 256,

    // Sync / execution tuning
    sync_per_submit: bool = false,
    sync_log: bool = false,
    submit_with_fence: bool = false,
    legacy_forced_sync: bool = false,
    barrier_every_op: bool = false,
    clear_sparse_dst: bool = false,
    fence_wait_timeout_ms: ?u64 = null,
    nodes_per_submit: ?usize = null,
    disable_split_k: bool = false,
    force_split_k: u64 = 0,

    // Staging tuning
    parallel_staging_memcpy: ?bool = null,
    parallel_staging_memset: ?bool = null,
    parallel_staging_min_bytes: ?u64 = null,
    parallel_staging_max_threads: ?u64 = null,
};

pub fn parseQuantMask(raw: []const u8) !QuantTypeMask {
    return parsePackedMask(QuantTypeMask, raw) catch error.UnknownQuantType;
}

fn parseValue(comptime T: type, value: []const u8) anyerror!T {
    if (comptime T == bool) return parseBool(value);
    if (comptime @typeInfo(T) == .optional) {
        if (std.ascii.eqlIgnoreCase(value, "auto")) return null;
        return try parseValue(@typeInfo(T).optional.child, value);
    }
    if (comptime @typeInfo(T) == .int) return std.fmt.parseInt(T, value, 10);
    if (comptime @typeInfo(T) == .@"enum") return parseEnumIgnoreCase(T, value) orelse error.InvalidVariant;
    return error.UnsupportedSettingType;
}

pub const ShaderOverride = struct {
    key: [96]u8 = @splat(0),
    value: [128]u8 = @splat(0),
    key_len: u8 = 0,
    value_len: u8 = 0,
};

pub const ShaderPathOverride = struct {
    key: [96]u8 = @splat(0),
    path: [512]u8 = @splat(0),
    key_len: u8 = 0,
    path_len: u16 = 0,
};

pub const MatVecWgSetting = enum { auto, subgroup, large };
pub const Kernel = struct {
    simd: ?u32 = null,
    cm1_simd: ?u32 = null,
    matvec_simd: ?u32 = null,
    mmvq_simd: ?u32 = null,
    quantize_simd: ?u32 = null,
    matmul_id_simd: ?u32 = null,
    p021_simd: ?u32 = null,
    matvec_rows: ?u32 = null,
    matvec_id_rows: ?u32 = null,
    mmvq_rows: ?u32 = null,
    mmvq_id_rows: ?u32 = null,
    mmvq_id_four_rows: ?bool = null,
    mmvq_min_k: ?u32 = null,
    mmvq_max_k: ?u32 = null,
    mmvq_min_m: ?u32 = null,
    mmvq_max_m: ?u32 = null,
    mmvq_min_n: ?u32 = null,
    mmvq_batch_override: bool = false,
    mmvq_types: QuantTypeMask = .empty,
    mmvq_n1_types: QuantTypeMask = .all,
    mmvq_batch_types: QuantTypeMask = .all,
    mmvq_always_types: QuantTypeMask = .empty,
    matvec_base_types: QuantTypeMask = .empty,
    matmul_backends: MatmulBackends = MatmulBackends.scalar_only,
    matmul_f16: ?bool = null, // null follows reported Vulkan fp16 feature support
    matmul_f32: bool = true, // retain the scalar-capable base GEMM family unless explicitly disabled
    matmul_f16acc: ?bool = false,
    mul_mat_large: ?bool = null,
    mul_mat_small: ?bool = null,
    cm1_large: ?bool = null,
    matvec_wg: MatVecWgSetting = .auto,
    matvec_wg_q8_1: MatVecWgSetting = .auto,
    matvec_backends: MatvecBackends = MatvecBackends.base_only,
    flash_attn_backends: FlashAttnBackends = FlashAttnBackends.scalar_only,
    rms_backends: RmsBackends = RmsBackends.base_only,
    quantize_backends: QuantizeBackends = QuantizeBackends.base_only,
    p021_backends: P021Backends = P021Backends.off,
    matmul_tile: enum { auto, small, medium, large } = .auto,
    rms_unroll: ?bool = null,
    flash_attn_f16acc: ?bool = false,

    shader_overrides: [32]ShaderOverride = @splat(.{}),
    shader_override_count: u8 = 0,
    shader_paths: [8]ShaderPathOverride = @splat(.{}),
    shader_path_count: u8 = 0,

    pub fn shaderFor(self: *const Kernel, name: []const u8) ?[]const u8 {
        var i: usize = self.shader_override_count;
        while (i > 0) {
            i -= 1;
            const override = &self.shader_overrides[i];
            if (std.mem.eql(u8, name, override.key[0..override.key_len])) {
                if (override.value_len == 0) return null;
                return override.value[0..override.value_len];
            }
        }
        return null;
    }

    fn setShader(self: *Kernel, key: []const u8, value: []const u8) !void {
        if (key.len == 0 or key.len > 96 or value.len > 128) return error.ShaderNameTooLong;
        var i: usize = 0;
        while (i < self.shader_override_count) : (i += 1) {
            const current = &self.shader_overrides[i];
            if (std.mem.eql(u8, key, current.key[0..current.key_len])) {
                current.value = @splat(0);
                @memcpy(current.value[0..value.len], value);
                current.value_len = @intCast(value.len);
                return;
            }
        }
        if (self.shader_override_count == self.shader_overrides.len) return error.TooManyShaderOverrides;
        const current = &self.shader_overrides[self.shader_override_count];
        @memcpy(current.key[0..key.len], key);
        @memcpy(current.value[0..value.len], value);
        current.key_len = @intCast(key.len);
        current.value_len = @intCast(value.len);
        self.shader_override_count += 1;
    }

    fn setShaderPath(self: *Kernel, key: []const u8, path: []const u8) !void {
        if (key.len == 0 or key.len > 96 or path.len > 512) return error.ShaderPathTooLong;
        var i: usize = 0;
        while (i < self.shader_path_count) : (i += 1) {
            const current = &self.shader_paths[i];
            if (std.mem.eql(u8, key, current.key[0..current.key_len])) {
                current.path = @splat(0);
                @memcpy(current.path[0..path.len], path);
                current.path_len = @intCast(path.len);
                return;
            }
        }
        if (self.shader_path_count == self.shader_paths.len) return error.TooManyShaderPaths;
        const current = &self.shader_paths[self.shader_path_count];
        @memcpy(current.key[0..key.len], key);
        @memcpy(current.path[0..path.len], path);
        current.key_len = @intCast(key.len);
        current.path_len = @intCast(path.len);
        self.shader_path_count += 1;
    }
};

fn parseBool(value: []const u8) !bool {
    for ([_][]const u8{ "1", "true", "on", "yes" }) |s| if (std.ascii.eqlIgnoreCase(value, s)) return true;
    for ([_][]const u8{ "0", "false", "off", "no" }) |s| if (std.ascii.eqlIgnoreCase(value, s)) return false;
    return error.InvalidBoolean;
}

fn apply(cfg: *DeviceConfig, kernel: *Kernel, key: []const u8, value: []const u8, operator: SettingOperator) !void {
    @setEvalBranchQuota(12_000);
    if (std.ascii.startsWithIgnoreCase(key, "shader.")) {
        try kernel.setShader(key[7..], if (std.ascii.eqlIgnoreCase(value, "auto")) "" else value);
        return;
    }
    if (std.ascii.startsWithIgnoreCase(key, "shader_path.")) {
        try kernel.setShaderPath(key[12..], if (std.ascii.eqlIgnoreCase(value, "auto")) "" else value);
        return;
    }
    inline for (@typeInfo(Kernel).@"struct".field_names) |name| {
        if (comptime std.mem.eql(u8, name, "shader_overrides") or std.mem.eql(u8, name, "shader_override_count") or
            std.mem.eql(u8, name, "shader_paths") or std.mem.eql(u8, name, "shader_path_count")) continue;
        if (std.ascii.eqlIgnoreCase(key, name)) {
            const dst = &@field(kernel, name);
            const T = @TypeOf(dst.*);
            if (comptime isMaskType(T)) {
                if (std.ascii.eqlIgnoreCase(value, "default")) {
                    if (operator != .replace) return error.InvalidOperator;
                    dst.* = @field(Kernel{}, name);
                } else {
                    dst.* = try applyPackedMask(T, dst.*, value, operator);
                }
                return;
            }
            if (operator != .replace) return error.InvalidOperator;
            if (std.ascii.eqlIgnoreCase(value, "default")) {
                dst.* = @field(Kernel{}, name);
            } else if (std.ascii.eqlIgnoreCase(value, "auto")) {
                if (comptime T == ?u32 or T == ?bool) {
                    dst.* = null;
                } else if (comptime T == bool) {
                    return error.InvalidVariant;
                } else {
                    dst.* = parseEnumIgnoreCase(T, "auto") orelse return error.InvalidVariant;
                }
            } else if (comptime T == ?u32) {
                const n = try std.fmt.parseInt(u32, value, 10);
                if (std.mem.endsWith(u8, name, "simd") and n != 8 and n != 16 and n != 32 and n != 64) return error.InvalidSimd;
                if (std.mem.endsWith(u8, name, "rows") and n != 1 and n != 2 and n != 4) return error.InvalidRows;
                dst.* = n;
            } else if (comptime T == ?bool or T == bool) {
                dst.* = try parseBool(value);
            } else if (comptime @typeInfo(T) == .@"enum") {
                dst.* = parseEnumIgnoreCase(T, value) orelse return error.InvalidVariant;
            } else {
                @compileError("unsupported profile field type");
            }
            return;
        }
    }
    inline for (@typeInfo(DeviceConfig).@"struct".field_names) |name| {
        if (std.ascii.eqlIgnoreCase(key, name)) {
            const dst = &@field(cfg, name);
            if (std.ascii.eqlIgnoreCase(value, "default")) {
                dst.* = @field(DeviceConfig{}, name);
            } else {
                dst.* = try parseValue(@TypeOf(dst.*), value);
            }
            if (comptime std.mem.eql(u8, name, "force_split_k")) {
                if (cfg.force_split_k > 8) return error.InvalidSplitK;
            }
            if (comptime std.mem.eql(u8, name, "migration_pipeline_lanes") or std.mem.eql(u8, name, "write_pipeline_lanes")) {
                if (@field(cfg, name) == 0) return error.InvalidLaneCount;
            }
            if (comptime std.mem.eql(u8, name, "migration_max_chunk_mib")) {
                if (cfg.migration_max_chunk_mib == 0 or cfg.migration_max_chunk_mib > MAX_MIGRATION_CHUNK_MIB) return error.InvalidChunkSize;
            }
            if (comptime std.mem.eql(u8, name, "write_batch_mib")) {
                if (cfg.write_batch_mib == 0 or cfg.write_batch_mib > MAX_WRITE_BATCH_MIB) return error.InvalidChunkSize;
            }
            return;
        }
    }
    return error.UnknownDeviceSetting;
}

/// Resolved per-device configuration and kernel policy.
pub const Profile = struct {
    config: DeviceConfig = .{},
    kernel: Kernel = .{},
    applied: AppliedList = .{},
};

fn applySettings(cfg: *DeviceConfig, kernel: *Kernel, text: []const u8) !void {
    var pairs = std.mem.splitScalar(u8, text, ',');
    while (pairs.next()) |pair| {
        const eq = std.mem.indexOfScalar(u8, pair, '=') orelse return error.ExpectedKeyValue;
        var key = trim(pair[0..eq]);
        var operator: SettingOperator = .replace;
        if (std.mem.endsWith(u8, key, "+")) {
            operator = .add;
            key = trim(key[0 .. key.len - 1]);
        } else if (std.mem.endsWith(u8, key, "-")) {
            operator = .remove;
            key = trim(key[0 .. key.len - 1]);
        }
        if (key.len == 0) return error.ExpectedKeyValue;
        try apply(cfg, kernel, key, trim(pair[eq + 1 ..]), operator);
    }
    const no_shmem_only = kernel.matvec_backends.no_shmem and
        !kernel.matvec_backends.subgroup and !kernel.matvec_backends.base;
    if (no_shmem_only and (kernel.matvec_wg == .large or kernel.matvec_wg_q8_1 == .large)) {
        return error.IncompatibleWorkgroup;
    }
}

/// Apply declarative prebuilt rules matching `id` in tree order (lowest -> highest precedence).
pub fn resolvePrebuilt(prebuilt_profiles: bool, id: DeviceIdentity) Profile {
    var profile = Profile{};
    if (!prebuilt_profiles) return profile;
    for (prebuilt_rules) |rule| {
        const matched = matchSelector(rule.selector, id) catch |err| {
            std.log.warn("ggml_vulkan: invalid prebuilt rule selector '{s}': {s}", .{ rule.selector, @errorName(err) });
            continue;
        };
        if (!matched) continue;
        applySettings(&profile.config, &profile.kernel, rule.settings) catch |err| {
            std.log.warn("ggml_vulkan: invalid prebuilt rule '{s}': {s}", .{ rule.selector, @errorName(err) });
            continue;
        };
        profile.applied.append(rule.selector);
    }
    return profile;
}

fn isKeyedSelectorPrefix(lhs: []const u8) bool {
    return std.ascii.eqlIgnoreCase(lhs, "type") or
        std.ascii.eqlIgnoreCase(lhs, "arch") or
        std.ascii.eqlIgnoreCase(lhs, "driver");
}

fn splitRule(rule: []const u8) !struct { selector: []const u8, payload: []const u8 } {
    var i: usize = 0;
    while (i < rule.len) {
        const term_start = i;
        while (i < rule.len and rule[i] != ':' and rule[i] != '+') : (i += 1) {}
        if (i >= rule.len) return error.MissingSettings;
        if (rule[i] == '+') {
            i += 1;
            continue;
        }
        const lhs = trim(rule[term_start..i]);
        const after_colon = i + 1;
        var next = after_colon;
        while (next < rule.len and rule[next] != ':' and rule[next] != '+') : (next += 1) {}
        const rhs = trim(rule[after_colon..next]);
        const is_compound = isKeyedSelectorPrefix(lhs) or
            (parseHexId(lhs) != null and (parseForm(rhs) != null or parseHexId(rhs) != null));
        if (is_compound) {
            if (next >= rule.len) return error.MissingSettings;
            if (rule[next] == '+') {
                i = next + 1;
                continue;
            }
            const selector = trim(rule[0..next]);
            if (selector.len == 0) return error.MissingSelector;
            return .{ .selector = selector, .payload = trim(rule[next + 1 ..]) };
        }
        const selector = trim(rule[0..i]);
        if (selector.len == 0) return error.MissingSelector;
        return .{ .selector = selector, .payload = trim(rule[after_colon..]) };
    }
    return error.MissingSelector;
}

/// Apply user `GGML_VK_DEVICE_TUNE` rules on top of `profile`.
/// Format: `10de:2504:v1:<standard base64>;0:disable_split_k=1;8086:igpu:mmvq_min_k=1024`.
pub fn applyUserRules(profile: *Profile, device_tune: ?[]const u8, id: DeviceIdentity) !void {
    var rules = std.mem.tokenizeScalar(u8, device_tune orelse return, ';');
    while (rules.next()) |rule| {
        const parts = try splitRule(rule);
        if (!(try matchSelector(parts.selector, id))) continue;
        var text = parts.payload;
        var decoded: [4096]u8 = undefined;
        if (std.mem.startsWith(u8, text, "v1:")) {
            const decoder = std.base64.standard.Decoder;
            const n = try decoder.calcSizeForSlice(text[3..]);
            if (n > decoded.len) return error.ProfileTooLong;
            try decoder.decode(decoded[0..n], text[3..]);
            text = decoded[0..n];
        }
        try applySettings(&profile.config, &profile.kernel, text);
        profile.applied.append(parts.selector);
    }
}

/// Resolve prebuilt tree layers followed by user `GGML_VK_DEVICE_TUNE` rules.
pub fn resolve(base: env.VkConfig, id: DeviceIdentity) !Profile {
    var profile = resolvePrebuilt(base.prebuilt_profiles, id);
    try applyUserRules(&profile, base.device_tune, id);
    return profile;
}

/// Validate `key=value,...` GPU-bench settings and return a `v1:<base64>` string borrowing `out`.
pub fn encode(out: []u8, settings: []const u8) ![]const u8 {
    if (settings.len > 4096) return error.ProfileTooLong;
    var profile = Profile{ .config = .{} };
    try applySettings(&profile.config, &profile.kernel, settings);
    const encoder = std.base64.standard.Encoder;
    const size = 3 + encoder.calcSize(settings.len);
    if (out.len < size) return error.NoSpaceLeft;
    @memcpy(out[0..3], "v1:");
    _ = encoder.encode(out[3..size], settings);
    return out[0..size];
}

pub const LayerRule = struct { first: u32, last: u32, device: usize };

/// GGML_VK_SPLIT_LAYERS='10de:2504:*;8086:igpu:3,7-11;1:8'. Caller owns the returned slice.
pub fn parseLayers(a: std.mem.Allocator, spec: []const u8, devices: []const DeviceIdentity) ![]LayerRule {
    var result: std.ArrayList(LayerRule) = .empty;
    errdefer result.deinit(a);
    var rules = std.mem.tokenizeScalar(u8, spec, ';');
    while (rules.next()) |rule| {
        const colon = std.mem.lastIndexOfScalar(u8, rule, ':') orelse return error.MissingSelector;
        var target: ?usize = null;
        for (devices, 0..) |dev_id, idx| {
            if (!(try matchSelector(trim(rule[0..colon]), dev_id))) continue;
            if (target != null) return error.AmbiguousDevice;
            target = idx;
        }
        const device = target orelse return error.UnknownDevice;
        var list = std.mem.splitScalar(u8, rule[colon + 1 ..], ',');
        while (list.next()) |item| {
            const range = trim(item);
            const all = std.mem.eql(u8, range, "*");
            const dash = std.mem.indexOfScalar(u8, range, '-') orelse range.len;
            const first = if (all) 0 else try std.fmt.parseInt(u32, trim(range[0..dash]), 10);
            const last = if (all) std.math.maxInt(u32) else if (dash < range.len) try std.fmt.parseInt(u32, trim(range[dash + 1 ..]), 10) else first;
            if (last < first) return error.ReversedRange;
            try result.append(a, .{ .first = first, .last = last, .device = device });
        }
    }
    return result.toOwnedSlice(a);
}

pub fn deviceForLayer(rules: []const LayerRule, layer: u32) ?usize {
    var i = rules.len;
    while (i > 0) {
        i -= 1;
        const r = rules[i];
        if (layer >= r.first and layer <= r.last) return r.device;
    }
    return null;
}

test "device profiles: structured selectors match PCI, form, arch, driver and reject substrings" {
    const rtx = DeviceIdentity.fromIds(1, 0x10de, 0x2504, .nvidia_proprietary, .dgpu, true, 32, 32);
    const arl = DeviceIdentity.fromIds(0, 0x8086, 0x7d51, .intel_open_source_mesa, .igpu, true, 32, 8);
    try std.testing.expect(try matchSelector("10de", rtx));
    try std.testing.expect(try matchSelector("0x10DE:2504", rtx));
    try std.testing.expect(!(try matchSelector("10de:2503", rtx)));
    try std.testing.expect(try matchSelector("type:dgpu", rtx));
    try std.testing.expect(try matchSelector("10de:dgpu", rtx));
    try std.testing.expect(try matchSelector("arch:nvidia_ampere", rtx));
    try std.testing.expect(try matchSelector("8086:igpu", arl));
    try std.testing.expect(try matchSelector("8086+driver:intel_open_source_mesa", arl));
    try std.testing.expect(try matchSelector("0", arl));
    try std.testing.expect(try matchSelector("1", rtx));
    try std.testing.expectError(error.InvalidSelector, matchSelector("RTX3060", rtx));
    try std.testing.expectError(error.InvalidSelector, matchSelector("Intel", arl));
    try std.testing.expectError(error.UnknownArch, matchSelector("arch:no_such_arch", rtx));
    try std.testing.expectError(error.UnknownDriver, matchSelector("driver:no_such_driver", rtx));
}

test "device profiles: prebuilt tree inheritance, driver overrides, opt-out and user reset" {
    const rtx = DeviceIdentity.fromIds(0, 0x10de, 0x2504, .nvidia_proprietary, .dgpu, true, 32, 32);
    const pascal = DeviceIdentity.fromIds(0, 0x10de, 0x1b80, .nvidia_proprietary, .dgpu, false, 32, 32);
    const intel_win = DeviceIdentity.fromIds(1, 0x8086, 0x7d51, .intel_proprietary_windows, .igpu, true, 32, 8);
    const qc_prop = DeviceIdentity.fromIds(0, 0x5143, 0x0001, .qualcomm_proprietary, .igpu, false, 64, 64);
    const amd_rdna3 = DeviceIdentity.fromIds(0, 0x1002, 0x744c, .mesa_radv, .dgpu, true, 32, 32);
    const amd_gcn = DeviceIdentity.fromIds(0, 0x1002, 0x67df, .mesa_radv, .dgpu, false, 64, 64);
    const unknown = DeviceIdentity.fromIds(0, 0xdead, 0xbeef, @fromBackingInt(@intCast(0)), .unknown, false, 32, 32);

    const p_rtx = try resolve(.{ .device_tune = "10de:2504:mmvq_min_k=1024,matvec_base_types=q6_k" }, rtx);
    try std.testing.expect(p_rtx.kernel.mmvq_types.has(.q4_0));
    try std.testing.expect(!p_rtx.kernel.mmvq_types.has(.q6_k));
    try std.testing.expectEqual(@as(?bool, true), p_rtx.kernel.mmvq_id_four_rows);
    try std.testing.expectEqual(@as(?u32, 1024), p_rtx.kernel.mmvq_min_k);
    try std.testing.expect(!p_rtx.kernel.mmvq_n1_types.mxfp4);
    try std.testing.expect(p_rtx.kernel.mmvq_always_types.q2_k);
    try std.testing.expect(p_rtx.kernel.matvec_base_types.q6_k);
    try std.testing.expectEqual(@as(usize, 3), p_rtx.applied.count);
    try std.testing.expectEqualStrings("10de", p_rtx.applied.slice()[0]);
    try std.testing.expectEqualStrings("arch:nvidia_ampere", p_rtx.applied.slice()[1]);
    try std.testing.expectEqualStrings("10de:2504", p_rtx.applied.slice()[2]);

    const p_pascal = try resolve(.{}, pascal);
    try std.testing.expectEqual(MatVecWgSetting.auto, p_pascal.kernel.matvec_wg);
    try std.testing.expect(p_pascal.kernel.mmvq_n1_types.eql(QuantTypeMask.all));
    try std.testing.expectEqual(@as(?bool, false), p_pascal.kernel.mmvq_id_four_rows);

    const p_intel_win = try resolve(.{}, intel_win);
    try std.testing.expect(p_intel_win.kernel.mmvq_types.isEmpty());
    try std.testing.expectEqual(@as(?bool, false), p_intel_win.kernel.cm1_large);
    try std.testing.expectEqual(MatVecWgSetting.subgroup, p_intel_win.kernel.matvec_wg_q8_1);

    const p_qc = try resolve(.{}, qc_prop);
    try std.testing.expect(p_qc.kernel.rms_backends.base);
    try std.testing.expect(!p_qc.kernel.rms_backends.subgroup);
    try std.testing.expectEqual(@as(?bool, false), p_qc.kernel.rms_unroll);

    const p_rdna3 = try resolve(.{}, amd_rdna3);
    try std.testing.expectEqual(@as(?bool, true), p_rdna3.kernel.mmvq_id_four_rows);
    try std.testing.expect(!p_rdna3.kernel.mmvq_n1_types.q8_0);
    try std.testing.expectEqual(@as(?bool, false), p_rdna3.kernel.mul_mat_large);

    const p_gcn = try resolve(.{}, amd_gcn);
    try std.testing.expect(p_gcn.kernel.mmvq_n1_types.eql(QuantTypeMask.all));

    const p_unknown = try resolve(.{}, unknown);
    try std.testing.expect(p_unknown.kernel.mmvq_types.isEmpty());
    try std.testing.expect(p_unknown.kernel.matmul_backends.toRaw() == MatmulBackends.scalar_only.toRaw());
    try std.testing.expect(p_unknown.kernel.matvec_backends.toRaw() == MatvecBackends.base_only.toRaw());
    try std.testing.expect(p_unknown.kernel.p021_backends.isEmpty());
    try std.testing.expectEqual(@as(usize, 0), p_unknown.applied.count);

    const p_off = try resolve(.{ .prebuilt_profiles = false }, rtx);
    try std.testing.expect(p_off.kernel.mmvq_types.isEmpty());
    try std.testing.expect(p_off.kernel.matmul_backends.toRaw() == MatmulBackends.scalar_only.toRaw());

    const p_user_disable = try resolve(.{ .device_tune = "10de:2504:mmvq_types=none" }, rtx);
    try std.testing.expect(p_user_disable.kernel.mmvq_types.isEmpty());
    const p_user_replace = try resolve(.{ .device_tune = "10de:2504:mmvq_types=q6_k+q4_k" }, rtx);
    try std.testing.expect(p_user_replace.kernel.mmvq_types.has(.q6_k));
    try std.testing.expect(p_user_replace.kernel.mmvq_types.has(.q4_k));
    try std.testing.expect(!p_user_replace.kernel.mmvq_types.has(.q8_0));

    const p_user_default = try resolve(.{ .device_tune = "10de:2504:mmvq_types=default,matmul_backends=default" }, rtx);
    try std.testing.expect(p_user_default.kernel.mmvq_types.isEmpty());
    try std.testing.expectEqual(MatmulBackends.scalar_only, p_user_default.kernel.matmul_backends);
    try std.testing.expect((try parseQuantMask("0x4000")).eql(QuantTypeMask.bit(.q6_k)));
    try std.testing.expectError(error.MissingSettings, resolve(.{ .device_tune = "10de:2504" }, rtx));
    const p_fusion = try resolve(.{ .device_tune = "10de:2504:fusion=off,graph_optimize=1" }, rtx);
    try std.testing.expectEqual(FusionMode.off, p_fusion.config.fusion);
    try std.testing.expect(p_fusion.config.graph_optimize);
}

test "device profiles: model, index, encoded and readable settings" {
    const base: env.VkConfig = .{
        .prebuilt_profiles = false,
        .device_tune = "*:disable_split_k=1;10de:2504:v1:Zm9yY2Vfc3BsaXRfaz00;1:disable_split_k=off,nodes_per_submit=17,parallel_staging_memcpy=true,write_pipeline_lanes=4",
    };
    const intel = (try resolve(base, .{ .index = 0, .vendor_id = 0x8086, .device_id = 0x7d51, .form = .igpu })).config;
    const rtx = (try resolve(base, .{ .index = 1, .vendor_id = 0x10de, .device_id = 0x2504, .form = .dgpu })).config;
    try std.testing.expect(intel.disable_split_k and !rtx.disable_split_k);
    try std.testing.expectEqual(0, intel.force_split_k);
    try std.testing.expectEqual(4, rtx.force_split_k);
    try std.testing.expectEqual(@as(?usize, 17), rtx.nodes_per_submit);
    try std.testing.expectEqual(@as(?bool, true), rtx.parallel_staging_memcpy);
    try std.testing.expectEqual(@as(u64, 4), rtx.write_pipeline_lanes);
    try std.testing.expectError(error.UnknownDeviceSetting, resolve(.{ .prebuilt_profiles = false, .device_tune = "1:not_a_config=1" }, .{ .index = 1 }));
    try std.testing.expectError(error.UnknownDeviceSetting, resolve(.{ .prebuilt_profiles = false, .device_tune = "0:validation=1" }, .{ .index = 0 }));
    try std.testing.expectError(error.InvalidBoolean, resolve(.{ .prebuilt_profiles = false, .device_tune = "0:disable_f16=maybe" }, .{ .index = 0 }));
    try std.testing.expectError(error.InvalidChunkSize, resolve(.{ .prebuilt_profiles = false, .device_tune = "0:migration_max_chunk_mib=0" }, .{ .index = 0 }));
    try std.testing.expectError(error.InvalidChunkSize, resolve(.{ .prebuilt_profiles = false, .device_tune = "0:write_batch_mib=5000" }, .{ .index = 0 }));
}

test "device profiles: MMVQ masks support replace, add and remove across layers" {
    const edited = try resolve(.{
        .prebuilt_profiles = false,
        .device_tune = "0:mmvq_types=q4_0+q6_k,mmvq_types+=q8_0,mmvq_types-=q6_k,mmvq_n1_types=q4_0+q8_0,mmvq_n1_types+=q6_k,mmvq_n1_types-=q8_0,mmvq_max_m=2048",
    }, .{ .index = 0 });
    try std.testing.expect(edited.kernel.mmvq_types.has(.q4_0));
    try std.testing.expect(!edited.kernel.mmvq_types.has(.q6_k));
    try std.testing.expect(edited.kernel.mmvq_types.has(.q8_0));
    try std.testing.expect(edited.kernel.mmvq_n1_types.has(.q4_0));
    try std.testing.expect(edited.kernel.mmvq_n1_types.has(.q6_k));
    try std.testing.expect(!edited.kernel.mmvq_n1_types.has(.q8_0));
    try std.testing.expectEqual(@as(?u32, 2048), edited.kernel.mmvq_max_m);

    const empty = try resolve(.{
        .prebuilt_profiles = false,
        .device_tune = "0:mmvq_types=none",
    }, .{ .index = 0 });
    try std.testing.expect(empty.kernel.mmvq_types.isEmpty());
    try std.testing.expect((try resolve(.{}, .{ .index = 0 })).kernel.mmvq_types.isEmpty());
    try std.testing.expect((try parseQuantMask("all")).has(.q6_k));

    const backends = try resolve(.{
        .prebuilt_profiles = false,
        .device_tune = "0:matmul_backends=cm2,matmul_backends+=cm1,matmul_backends-=cm2",
    }, .{ .index = 0 });
    try std.testing.expect(backends.kernel.matmul_backends.has(.cm1));
    try std.testing.expect(!backends.kernel.matmul_backends.has(.cm2));
}

test "device profiles: local RTX 3060 and Arrow Lake overrides resolve" {
    const tune = "10de:2504:mmvq_always_types=none,matvec_wg=subgroup;8086:7d51:mmvq_min_k=1024,mmvq_types-=q6_k,mmvq_n1_types=all";
    const rtx = try resolve(.{ .device_tune = tune }, DeviceIdentity.fromIds(
        0,
        0x10de,
        0x2504,
        .nvidia_proprietary,
        .dgpu,
        true,
        32,
        32,
    ));
    const intel = try resolve(.{ .device_tune = tune }, DeviceIdentity.fromIds(
        1,
        0x8086,
        0x7d51,
        .intel_open_source_mesa,
        .igpu,
        true,
        32,
        8,
    ));

    try std.testing.expect(rtx.kernel.mmvq_always_types.isEmpty());
    try std.testing.expectEqual(MatVecWgSetting.subgroup, rtx.kernel.matvec_wg);
    try std.testing.expect(!intel.kernel.mmvq_types.has(.q6_k));
    try std.testing.expect(intel.kernel.mmvq_n1_types.eql(QuantTypeMask.all));
    try std.testing.expectEqual(@as(?u32, 1024), intel.kernel.mmvq_min_k);
}

test "device profiles: GPU-bench settings round trip including shader names and paths" {
    var buf: [512]u8 = undefined;
    @memcpy(buf[0..2], "0:");
    const encoded = try encode(buf[2..], "simd=16,cm1_simd=8,matvec_backends=base+subgroup+no_shmem,mmvq_id_rows=4,matmul_f16=true,matmul_f32=off,mul_mat_small=off,p021_backends=base+subgroup,rms_unroll=off,shader.mul_mat_vec_q4_0_f32_f32=mul_mat_vec_q4_0_f32_f32_subgroup_no_shmem,shader_path.mul_mat_vec_q4_0_f32_f32=/opt/zillama/q4.spv");
    const p = try resolve(.{ .prebuilt_profiles = false, .device_tune = buf[0 .. 2 + encoded.len] }, .{ .index = 0 });
    try std.testing.expectEqual(16, p.kernel.simd.?);
    try std.testing.expectEqual(8, p.kernel.cm1_simd.?);
    try std.testing.expect(p.kernel.matvec_backends.subgroup and p.kernel.matvec_backends.no_shmem);
    try std.testing.expectEqual(@as(?bool, true), p.kernel.matmul_f16);
    try std.testing.expect(!p.kernel.matmul_f32);
    try std.testing.expectEqual(false, p.kernel.mul_mat_small.?);
    try std.testing.expect(p.kernel.p021_backends.base and p.kernel.p021_backends.subgroup);
    try std.testing.expectEqual(@as(?bool, false), p.kernel.rms_unroll);
    try std.testing.expectEqualStrings("mul_mat_vec_q4_0_f32_f32_subgroup_no_shmem", p.kernel.shaderFor("mul_mat_vec_q4_0_f32_f32").?);
    try std.testing.expectEqualStrings("/opt/zillama/q4.spv", p.kernel.shader_paths[0].path[0..p.kernel.shader_paths[0].path_len]);
    try std.testing.expectError(error.InvalidSimd, encode(&buf, "simd=12"));
    try std.testing.expectError(error.InvalidRows, encode(&buf, "matvec_rows=0"));
    try std.testing.expectError(error.IncompatibleWorkgroup, encode(&buf, "matvec_backends=no_shmem,matvec_wg=large"));
    try std.testing.expectError(error.IncompatibleWorkgroup, encode(&buf, "matvec_backends=no_shmem,matvec_wg_q8_1=large"));
    try std.testing.expectError(error.UnknownQuantType, encode(&buf, "mmvq_types=not_a_quant"));
    try std.testing.expectError(error.InvalidOperator, encode(&buf, "mmvq_min_k+=128"));
}

test "device profiles: layer defaults, sparse overrides and invalid selectors" {
    const a = std.testing.allocator;
    const devices = &.{
        DeviceIdentity.fromIds(0, 0x8086, 0x7d51, .intel_open_source_mesa, .igpu, true, 32, 8),
        DeviceIdentity.fromIds(1, 0x10de, 0x2504, .nvidia_proprietary, .dgpu, true, 32, 32),
    };
    const rules = try parseLayers(a, "10de:2504:*;8086:igpu:3,7-11;1:8", devices);
    defer a.free(rules);
    for ([_]usize{ 1, 0, 0, 1, 0, 1 }, [_]u32{ 0, 3, 7, 8, 11, 12 }) |want, layer|
        try std.testing.expectEqual(want, deviceForLayer(rules, layer).?);
    try std.testing.expectEqual(null, deviceForLayer(rules[1..], 12));
    try std.testing.expectError(error.UnknownDevice, parseLayers(a, "0:3;2:4", devices));
    try std.testing.expectError(error.ReversedRange, parseLayers(a, "0:7-3", devices));
    try std.testing.expectError(error.AmbiguousDevice, parseLayers(a, "10de:0", &.{
        DeviceIdentity.fromIds(0, 0x10de, 0x2504, .nvidia_proprietary, .dgpu, true, 32, 32),
        DeviceIdentity.fromIds(1, 0x10de, 0x2684, .nvidia_proprietary, .dgpu, true, 32, 32),
    }));
}

test "device profiles: architecture mapping and AMD capability refinement" {
    try std.testing.expectEqual(DeviceArch.nvidia_pascal, archFromIds(constants.VK_VENDOR_ID_NVIDIA, 0x1b01));
    try std.testing.expectEqual(DeviceArch.nvidia_turing, archFromIds(constants.VK_VENDOR_ID_NVIDIA, 0x1e84));
    try std.testing.expectEqual(DeviceArch.nvidia_ampere, archFromIds(constants.VK_VENDOR_ID_NVIDIA, 0x2504));
    try std.testing.expectEqual(DeviceArch.nvidia_ada, archFromIds(constants.VK_VENDOR_ID_NVIDIA, 0x2684));
    try std.testing.expectEqual(DeviceArch.amd_gcn5, archFromIds(constants.VK_VENDOR_ID_AMD, 0x687f));
    try std.testing.expectEqual(DeviceArch.amd_rdna1, archFromIds(constants.VK_VENDOR_ID_AMD, 0x7310));
    try std.testing.expectEqual(DeviceArch.amd_rdna2, archFromIds(constants.VK_VENDOR_ID_AMD, 0x73bf));
    try std.testing.expectEqual(DeviceArch.amd_rdna3, archFromIds(constants.VK_VENDOR_ID_AMD, 0x744c));
    try std.testing.expectEqual(DeviceArch.amd_rdna3, archFromIds(constants.VK_VENDOR_ID_AMD, 0x15bf));
    try std.testing.expectEqual(DeviceArch.intel_alchemist, archFromIds(constants.VK_VENDOR_ID_INTEL, 0x56a0));
    try std.testing.expectEqual(DeviceArch.unknown, archFromIds(constants.VK_VENDOR_ID_INTEL, 0x7d51));
    try std.testing.expectEqual(DeviceArch.unknown, archFromIds(0xdead, 0xbeef));

    try std.testing.expectEqual(DeviceArch.amd_gcn, refineArchByCaps(.unknown, constants.VK_VENDOR_ID_AMD, false, 64, 64));
    try std.testing.expectEqual(DeviceArch.amd_gcn, refineArchByCaps(.amd_rdna2, constants.VK_VENDOR_ID_AMD, true, 64, 64));
    try std.testing.expectEqual(DeviceArch.unknown, refineArchByCaps(.amd_gcn, constants.VK_VENDOR_ID_AMD, true, 32, 64));
    try std.testing.expectEqual(DeviceArch.amd_gcn, refineArchByCaps(.amd_gcn, constants.VK_VENDOR_ID_AMD, true, 0, 0));
    try std.testing.expectEqual(DeviceArch.unknown, refineArchByCaps(.unknown, constants.VK_VENDOR_ID_INTEL, false, 64, 64));
}

test "device profiles: prebuilt rules stay ordered by layer" {
    var prev: u8 = 0;
    for (prebuilt_rules) |rule| {
        const cur = @backingInt(rule.layer);
        try std.testing.expect(cur >= prev);
        prev = cur;
    }
}
