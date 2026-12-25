const std = @import("std");
const builtin = @import("builtin");

pub const GGML_MAX_DIMS = 4;
pub const GGML_MAX_PARAMS = 2048;
pub const GGML_MAX_SRC = 10;
pub const GGML_MAX_N_THREADS = 512;
pub const GGML_MAX_OP_PARAMS = 64;
pub const GGML_MAX_NAME = 64;
pub const GGML_DEFAULT_N_THREADS = 4;
pub const GGML_DEFAULT_GRAPH_SIZE = 2048;
pub const GGML_MROPE_SECTIONS = 4;

// Note: upstream uses a fixed alignment constant; in Zig we tie this to the
// target ABI stack alignment, which matches how the rest of this repo sizes
// allocations.
pub const GGML_MEM_ALIGN = std.Target.stackAlignment(&builtin.target);

// Quantization block constants.
pub const QK1_0: i64 = 128;
pub const QK2_0: i64 = 64;
pub const QK4_0: i64 = 32;
pub const QK4_1: i64 = 32;
pub const QK5_0: i64 = 32;
pub const QK5_1: i64 = 32;
pub const QK8_0: i64 = 32;
pub const QK8_1: i64 = 32;
pub const QK_MXFP4: i64 = 32;
pub const QK_NVFP4: i64 = 64;
pub const QK_NVFP4_SUB: i64 = 16;
pub const QK_PTQ1_0: i64 = 128;
pub const QK4_NL: i64 = 32;
pub const QK_K: i64 = 256;

pub const K_SCALE_SIZE: i64 = 12;
pub const IQ3S_N_SCALE: i64 = QK_K / 64;

fn qk(comptime value: i64) usize {
    return @as(usize, @intCast(value));
}

fn expectLayoutSize(comptime T: type, comptime expected_size: usize, comptime label: []const u8) void {
    if (@sizeOf(T) != expected_size) {
        @compileError(std.fmt.comptimePrint(
            "{s} size mismatch: expected {}, found {}",
            .{ label, expected_size, @sizeOf(T) },
        ));
    }
}

fn expectFieldOffset(comptime T: type, comptime field_name: []const u8, comptime expected_offset: usize, comptime label: []const u8) void {
    if (@offsetOf(T, field_name) != expected_offset) {
        @compileError(std.fmt.comptimePrint(
            "{s} offset mismatch: expected {}, found {}",
            .{ label, expected_offset, @offsetOf(T, field_name) },
        ));
    }
}

// Vendor block layouts used for compile-time ABI validation of quantized ggml type sizes.
pub const BlockQ1_0 = extern struct {
    d: f16,
    qs: [qk(QK1_0) / 8]u8,
};

pub const BlockQ2_0 = extern struct {
    d: f16,
    qs: [qk(QK2_0) / 4]u8,
};

pub const BlockQ4_0 = extern struct {
    d: f16,
    qs: [qk(QK4_0) / 2]u8,
};

pub const BlockQ4_1 = extern struct {
    d: f16,
    m: f16,
    qs: [qk(QK4_1) / 2]u8,
};

pub const BlockMXFP4 = extern struct {
    e: u8,
    qs: [qk(QK_MXFP4) / 2]u8,
};

pub const BlockNVFP4 = extern struct {
    d: [qk(QK_NVFP4) / qk(QK_NVFP4_SUB)]u8,
    qs: [qk(QK_NVFP4) / 2]u8,
};

pub const BlockQ5_0 = extern struct {
    d: f16,
    qh: [4]u8,
    qs: [qk(QK5_0) / 2]u8,
};

pub const BlockQ5_1 = extern struct {
    d: f16,
    m: f16,
    qh: [4]u8,
    qs: [qk(QK5_1) / 2]u8,
};

pub const BlockQ8_0 = extern struct {
    d: f16,
    qs: [qk(QK8_0)]i8,
};

pub const BlockQ8_1 = extern struct {
    d: f16,
    s: f16,
    qs: [qk(QK8_1)]i8,
};

pub const BlockTQ1_0 = extern struct {
    qs: [(qk(QK_K) - (4 * (qk(QK_K) / 64))) / 5]u8,
    qh: [qk(QK_K) / 64]u8,
    d: f16,
};

pub const BlockTQ2_0 = extern struct {
    qs: [qk(QK_K) / 4]u8,
    d: f16,
};

pub const BlockPTQ1_0 = extern struct {
    qs: [(qk(QK_PTQ1_0) - (4 * (qk(QK_PTQ1_0) / 64))) / 5]u8,
    qh: [qk(QK_PTQ1_0) / 64]u8,
    d: f16,
};

pub const BlockQ2_K = extern struct {
    scales: [qk(QK_K) / 16]u8,
    qs: [qk(QK_K) / 4]u8,
    d: f16,
    dmin: f16,
};

pub const BlockQ3_K = extern struct {
    hmask: [qk(QK_K) / 8]u8,
    qs: [qk(QK_K) / 4]u8,
    scales: [qk(K_SCALE_SIZE)]u8,
    d: f16,
};

pub const BlockQ4_K = extern struct {
    d: f16,
    dmin: f16,
    scales: [qk(K_SCALE_SIZE)]u8,
    qs: [qk(QK_K) / 2]u8,
};

pub const BlockQ5_K = extern struct {
    d: f16,
    dmin: f16,
    scales: [qk(K_SCALE_SIZE)]u8,
    qh: [qk(QK_K) / 8]u8,
    qs: [qk(QK_K) / 2]u8,
};

pub const BlockQ6_K = extern struct {
    ql: [qk(QK_K) / 2]u8,
    qh: [qk(QK_K) / 4]u8,
    scales: [qk(QK_K) / 16]i8,
    d: f16,
};

pub const BlockQ8_K = extern struct {
    d: f32,
    qs: [qk(QK_K)]i8,
    bsums: [qk(QK_K) / 16]i16,
};

pub const BlockIQ2_XXS = extern struct {
    d: f16,
    qs: [qk(QK_K) / 8]u16,
};

pub const BlockIQ2_XS = extern struct {
    d: f16,
    qs: [qk(QK_K) / 8]u16,
    scales: [qk(QK_K) / 32]u8,
};

pub const BlockIQ2_S = extern struct {
    d: f16,
    qs: [qk(QK_K) / 4]u8,
    qh: [qk(QK_K) / 32]u8,
    scales: [qk(QK_K) / 32]u8,
};

pub const BlockIQ3_XXS = extern struct {
    d: f16,
    qs: [(3 * qk(QK_K)) / 8]u8,
};

pub const BlockIQ3_S = extern struct {
    d: f16,
    qs: [qk(QK_K) / 4]u8,
    qh: [qk(QK_K) / 32]u8,
    signs: [qk(QK_K) / 8]u8,
    scales: [qk(IQ3S_N_SCALE)]u8,
};

pub const BlockIQ1_S = extern struct {
    d: f16,
    qs: [qk(QK_K) / 8]u8,
    qh: [qk(QK_K) / 32]u16,
};

pub const BlockIQ1_M = extern struct {
    qs: [qk(QK_K) / 8]u8,
    qh: [qk(QK_K) / 16]u8,
    scales: [qk(QK_K) / 32]u8,
};

pub const BlockIQ4_NL = extern struct {
    d: f16,
    qs: [qk(QK4_NL) / 2]u8,
};

pub const BlockIQ4_XS = extern struct {
    d: f16,
    scales_h: u16,
    scales_l: [qk(QK_K) / 64]u8,
    qs: [qk(QK_K) / 2]u8,
};

comptime {
    expectLayoutSize(BlockQ1_0, @sizeOf(f16) + (qk(QK1_0) / 8), "block_q1_0");
    expectFieldOffset(BlockQ1_0, "qs", @sizeOf(f16), "block_q1_0.qs");

    expectLayoutSize(BlockQ2_0, @sizeOf(f16) + (qk(QK2_0) / 4), "block_q2_0");
    expectFieldOffset(BlockQ2_0, "qs", @sizeOf(f16), "block_q2_0.qs");

    expectLayoutSize(BlockQ4_0, @sizeOf(f16) + (qk(QK4_0) / 2), "block_q4_0");
    expectFieldOffset(BlockQ4_0, "qs", @sizeOf(f16), "block_q4_0.qs");

    expectLayoutSize(BlockQ4_1, (2 * @sizeOf(f16)) + (qk(QK4_1) / 2), "block_q4_1");
    expectFieldOffset(BlockQ4_1, "qs", 2 * @sizeOf(f16), "block_q4_1.qs");

    expectLayoutSize(BlockMXFP4, @sizeOf(u8) + (qk(QK_MXFP4) / 2), "block_mxfp4");
    expectFieldOffset(BlockMXFP4, "qs", @sizeOf(u8), "block_mxfp4.qs");

    expectLayoutSize(BlockNVFP4, (qk(QK_NVFP4) / qk(QK_NVFP4_SUB)) + (qk(QK_NVFP4) / 2), "block_nvfp4");
    expectFieldOffset(BlockNVFP4, "qs", qk(QK_NVFP4) / qk(QK_NVFP4_SUB), "block_nvfp4.qs");

    expectLayoutSize(BlockQ5_0, @sizeOf(f16) + @sizeOf(u32) + (qk(QK5_0) / 2), "block_q5_0");
    expectFieldOffset(BlockQ5_0, "qh", @sizeOf(f16), "block_q5_0.qh");
    expectFieldOffset(BlockQ5_0, "qs", @sizeOf(f16) + @sizeOf([4]u8), "block_q5_0.qs");

    expectLayoutSize(BlockQ5_1, (2 * @sizeOf(f16)) + @sizeOf(u32) + (qk(QK5_1) / 2), "block_q5_1");
    expectFieldOffset(BlockQ5_1, "qh", 2 * @sizeOf(f16), "block_q5_1.qh");
    expectFieldOffset(BlockQ5_1, "qs", (2 * @sizeOf(f16)) + @sizeOf([4]u8), "block_q5_1.qs");

    expectLayoutSize(BlockQ8_0, @sizeOf(f16) + qk(QK8_0), "block_q8_0");
    expectFieldOffset(BlockQ8_0, "qs", @sizeOf(f16), "block_q8_0.qs");

    expectLayoutSize(BlockQ8_1, (2 * @sizeOf(f16)) + qk(QK8_1), "block_q8_1");
    expectFieldOffset(BlockQ8_1, "qs", 2 * @sizeOf(f16), "block_q8_1.qs");

    expectLayoutSize(BlockTQ1_0, @sizeOf(f16) + (qk(QK_K) / 64) + ((qk(QK_K) - (4 * (qk(QK_K) / 64))) / 5), "block_tq1_0");
    expectFieldOffset(BlockTQ1_0, "d", ((qk(QK_K) - (4 * (qk(QK_K) / 64))) / 5) + (qk(QK_K) / 64), "block_tq1_0.d");

    expectLayoutSize(BlockTQ2_0, @sizeOf(f16) + (qk(QK_K) / 4), "block_tq2_0");
    expectFieldOffset(BlockTQ2_0, "d", qk(QK_K) / 4, "block_tq2_0.d");

    expectLayoutSize(BlockPTQ1_0, @sizeOf(f16) + (qk(QK_PTQ1_0) / 64) + ((qk(QK_PTQ1_0) - (4 * (qk(QK_PTQ1_0) / 64))) / 5), "block_ptq1_0");
    expectFieldOffset(BlockPTQ1_0, "d", ((qk(QK_PTQ1_0) - (4 * (qk(QK_PTQ1_0) / 64))) / 5) + (qk(QK_PTQ1_0) / 64), "block_ptq1_0.d");

    expectLayoutSize(BlockQ2_K, (2 * @sizeOf(f16)) + (qk(QK_K) / 16) + (qk(QK_K) / 4), "block_q2_K");
    expectFieldOffset(BlockQ2_K, "d", (qk(QK_K) / 16) + (qk(QK_K) / 4), "block_q2_K.d");
    expectFieldOffset(BlockQ2_K, "dmin", (qk(QK_K) / 16) + (qk(QK_K) / 4) + @sizeOf(f16), "block_q2_K.dmin");

    expectLayoutSize(BlockQ3_K, @sizeOf(f16) + (qk(QK_K) / 4) + (qk(QK_K) / 8) + qk(K_SCALE_SIZE), "block_q3_K");
    expectFieldOffset(BlockQ3_K, "d", (qk(QK_K) / 8) + (qk(QK_K) / 4) + qk(K_SCALE_SIZE), "block_q3_K.d");

    expectLayoutSize(BlockQ4_K, (2 * @sizeOf(f16)) + qk(K_SCALE_SIZE) + (qk(QK_K) / 2), "block_q4_K");
    expectFieldOffset(BlockQ4_K, "scales", 2 * @sizeOf(f16), "block_q4_K.scales");
    expectFieldOffset(BlockQ4_K, "qs", (2 * @sizeOf(f16)) + qk(K_SCALE_SIZE), "block_q4_K.qs");

    expectLayoutSize(BlockQ5_K, (2 * @sizeOf(f16)) + qk(K_SCALE_SIZE) + (qk(QK_K) / 2) + (qk(QK_K) / 8), "block_q5_K");
    expectFieldOffset(BlockQ5_K, "qh", (2 * @sizeOf(f16)) + qk(K_SCALE_SIZE), "block_q5_K.qh");
    expectFieldOffset(BlockQ5_K, "qs", (2 * @sizeOf(f16)) + qk(K_SCALE_SIZE) + (qk(QK_K) / 8), "block_q5_K.qs");

    expectLayoutSize(BlockQ6_K, @sizeOf(f16) + (qk(QK_K) / 16) + ((3 * qk(QK_K)) / 4), "block_q6_K");
    expectFieldOffset(BlockQ6_K, "d", (qk(QK_K) / 2) + (qk(QK_K) / 4) + (qk(QK_K) / 16), "block_q6_K.d");

    expectLayoutSize(BlockQ8_K, @sizeOf(f32) + qk(QK_K) + ((qk(QK_K) / 16) * @sizeOf(i16)), "block_q8_K");
    expectFieldOffset(BlockQ8_K, "qs", @sizeOf(f32), "block_q8_K.qs");
    expectFieldOffset(BlockQ8_K, "bsums", @sizeOf(f32) + qk(QK_K), "block_q8_K.bsums");

    expectLayoutSize(BlockIQ2_XXS, @sizeOf(f16) + ((qk(QK_K) / 8) * @sizeOf(u16)), "block_iq2_xxs");
    expectFieldOffset(BlockIQ2_XXS, "qs", @sizeOf(f16), "block_iq2_xxs.qs");

    expectLayoutSize(BlockIQ2_XS, @sizeOf(f16) + ((qk(QK_K) / 8) * @sizeOf(u16)) + (qk(QK_K) / 32), "block_iq2_xs");
    expectFieldOffset(BlockIQ2_XS, "scales", @sizeOf(f16) + ((qk(QK_K) / 8) * @sizeOf(u16)), "block_iq2_xs.scales");

    expectLayoutSize(BlockIQ2_S, @sizeOf(f16) + (qk(QK_K) / 4) + (qk(QK_K) / 16), "block_iq2_s");
    expectFieldOffset(BlockIQ2_S, "scales", @sizeOf(f16) + (qk(QK_K) / 4) + (qk(QK_K) / 32), "block_iq2_s.scales");

    expectLayoutSize(BlockIQ3_XXS, @sizeOf(f16) + ((3 * qk(QK_K)) / 8), "block_iq3_xxs");
    expectFieldOffset(BlockIQ3_XXS, "qs", @sizeOf(f16), "block_iq3_xxs.qs");

    expectLayoutSize(BlockIQ3_S, @sizeOf(f16) + (13 * (qk(QK_K) / 32)) + qk(IQ3S_N_SCALE), "block_iq3_s");
    expectFieldOffset(BlockIQ3_S, "scales", @sizeOf(f16) + (qk(QK_K) / 4) + (qk(QK_K) / 32) + (qk(QK_K) / 8), "block_iq3_s.scales");

    expectLayoutSize(BlockIQ1_S, @sizeOf(f16) + (qk(QK_K) / 8) + (qk(QK_K) / 16), "block_iq1_s");
    expectFieldOffset(BlockIQ1_S, "qh", @sizeOf(f16) + (qk(QK_K) / 8), "block_iq1_s.qh");

    expectLayoutSize(BlockIQ1_M, (qk(QK_K) / 8) + (qk(QK_K) / 16) + (qk(QK_K) / 32), "block_iq1_m");
    expectFieldOffset(BlockIQ1_M, "scales", (qk(QK_K) / 8) + (qk(QK_K) / 16), "block_iq1_m.scales");

    expectLayoutSize(BlockIQ4_NL, @sizeOf(f16) + (qk(QK4_NL) / 2), "block_iq4_nl");
    expectFieldOffset(BlockIQ4_NL, "qs", @sizeOf(f16), "block_iq4_nl.qs");

    expectLayoutSize(BlockIQ4_XS, @sizeOf(f16) + @sizeOf(u16) + (qk(QK_K) / 64) + (qk(QK_K) / 2), "block_iq4_xs");
    expectFieldOffset(BlockIQ4_XS, "scales_l", @sizeOf(f16) + @sizeOf(u16), "block_iq4_xs.scales_l");
    expectFieldOffset(BlockIQ4_XS, "qs", @sizeOf(f16) + @sizeOf(u16) + (qk(QK_K) / 64), "block_iq4_xs.qs");
}

/// Number of tensor types in ggml_type enum
pub const GGML_TYPE_COUNT = 144;

pub const ggml_rope_type = enum(i32) {
    NORMAL = 0,
    NEOX = 2,
    MROPE = 8,
    VISION = 24,
    IMROPE = 40,
};

pub const ggml_prec = enum(i32) {
    DEFAULT = 0,
    F32 = 10,
};

pub const ggml_type = enum(i32) {
    // Semantics:
    // - `type_size` is the byte-size of a *block* for quantized types.
    // - `blck_size` is the number of elements per stored block.
    // - For non-quantized types, `blck_size == 1` and `type_size` is the
    //   element byte-size.
    pub fn blck_size(t: ggml_type) i64 {
        return switch (t) {
            .Q1_0 => QK1_0,
            .Q2_0 => QK2_0,
            .Q4_0 => QK4_0,
            .Q4_1 => QK4_1,
            .Q5_0 => QK5_0,
            .Q5_1 => QK5_1,
            .Q8_0 => QK8_0,
            .Q8_1 => QK8_1,
            .MXFP4 => QK_MXFP4,
            .NVFP4 => QK_NVFP4,
            .Q2_K, .Q3_K, .Q4_K, .Q5_K, .Q6_K, .Q8_K => QK_K,
            .IQ4_NL => QK4_NL,
            .IQ2_XXS, .IQ2_XS, .IQ3_XXS, .IQ1_S, .IQ3_S, .IQ2_S, .IQ4_XS, .IQ1_M, .TQ1_0, .TQ2_0 => QK_K,
            .PTQ1_0 => QK_PTQ1_0,
            else => 1,
        };
    }

    pub fn type_size(t: ggml_type) usize {
        return switch (t) {
            .I8 => 1,
            .I16 => 2,
            .I32 => 4,
            .I64 => 8,
            .F16 => 2,
            .BF16 => 2,
            .F8_E4M3 => 1,
            .F32 => 4,
            .F64 => 8,

            .Q1_0 => @sizeOf(BlockQ1_0),
            .Q2_0 => @sizeOf(BlockQ2_0),
            .Q4_0 => @sizeOf(BlockQ4_0),
            .Q4_1 => @sizeOf(BlockQ4_1),
            .Q5_0 => @sizeOf(BlockQ5_0),
            .Q5_1 => @sizeOf(BlockQ5_1),
            .Q8_0 => @sizeOf(BlockQ8_0),
            .Q8_1 => @sizeOf(BlockQ8_1),
            .MXFP4 => @sizeOf(BlockMXFP4),
            .NVFP4 => @sizeOf(BlockNVFP4),

            .Q2_K => @sizeOf(BlockQ2_K),
            .Q3_K => @sizeOf(BlockQ3_K),
            .Q4_K => @sizeOf(BlockQ4_K),
            .Q5_K => @sizeOf(BlockQ5_K),
            .Q6_K => @sizeOf(BlockQ6_K),
            .Q8_K => @sizeOf(BlockQ8_K),

            .IQ2_XXS => @sizeOf(BlockIQ2_XXS),
            .IQ2_XS => @sizeOf(BlockIQ2_XS),
            .IQ3_XXS => @sizeOf(BlockIQ3_XXS),
            .IQ3_S => @sizeOf(BlockIQ3_S),
            .IQ2_S => @sizeOf(BlockIQ2_S),
            .IQ1_S => @sizeOf(BlockIQ1_S),
            .IQ1_M => @sizeOf(BlockIQ1_M),
            .IQ4_NL => @sizeOf(BlockIQ4_NL),
            .IQ4_XS => @sizeOf(BlockIQ4_XS),

            .TQ1_0 => @sizeOf(BlockTQ1_0),
            .TQ2_0 => @sizeOf(BlockTQ2_0),
            .PTQ1_0 => @sizeOf(BlockPTQ1_0),

            // Unknown/unsupported types (including removed enum values).
            else => 0,
        };
    }

    pub fn type_sizef(t: ggml_type) f64 {
        const bs: f64 = @floatFromInt(t.blck_size());
        if (bs == 0) return 0;
        return @as(f64, @floatFromInt(t.type_size())) / bs;
    }

    pub fn is_quantized(t: ggml_type) bool {
        return t.blck_size() > 1;
    }

    pub fn row_size(t: ggml_type, ne0: i64) usize {
        const bs = t.blck_size();
        std.debug.assert(bs > 0);
        std.debug.assert(@rem(ne0, bs) == 0);
        return t.type_size() * @as(usize, @intCast(@divExact(ne0, bs)));
    }

    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    Q8_K = 15,
    IQ2_XXS = 16,
    IQ2_XS = 17,
    IQ3_XXS = 18,
    IQ1_S = 19,
    IQ4_NL = 20,
    IQ3_S = 21,
    IQ2_S = 22,
    IQ4_XS = 23,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    IQ1_M = 29,
    BF16 = 30,
    TQ1_0 = 34,
    TQ2_0 = 35,
    MXFP4 = 39,
    NVFP4 = 40,
    Q1_0 = 41,
    Q2_0 = 42,
    F8_E4M3 = 43,
    PTQ1_0 = 143,
    COUNT = 144,
};

pub const ggml_tensor_flag = enum(i32) {
    INPUT = 1,
    OUTPUT = 2,
    PARAM = 4,
};

pub const ggml_tri_type = enum(i32) {
    UPPER_DIAG = 0,
    UPPER = 1,
    LOWER_DIAG = 2,
    LOWER = 3,
};

pub const ggml_unary_op = enum(i32) {
    ABS = 0,
    SGN = 1,
    NEG = 2,
    STEP = 3,
    TANH = 4,
    ELU = 5,
    RELU = 6,
    SIGMOID = 7,
    GELU = 8,
    GELU_QUICK = 9,
    SILU = 10,
    EXP = 11,
    HARDSWISH = 12,
    HARDSIGMOID = 13,
    SOFTPLUS = 14,
    SQRT = 15,
    LOG = 16,
    SIN = 17,
    COS = 18,
    SQR = 19,
    COUNT = 20,
};

pub const ggml_op = enum(i32) {
    NONE = 0,
    DUP = 1,
    ADD = 2,
    // Note: this repo's ggml op enum is a partial mapping; numeric values are internal.
    ADD_ID = 74,
    SUB = 3,
    MUL = 4,
    DIV = 5,
    SQRT = 6,
    LOG = 7,
    SUM = 8,
    SUM_ROWS = 9,
    MEAN = 10,
    ARGMAX = 11,
    COUNT_EQUAL = 12,
    REPEAT = 13,
    REPEAT_BACK = 14,
    CONCAT = 15,
    SILU_BACK = 16,
    NORM = 17,
    RMS_NORM = 18,
    GROUP_NORM = 19,
    MUL_MAT = 20,
    MUL_MAT_ID = 21,
    OUT_PROD = 22,
    SCALE = 23,
    SET = 24,
    CPY = 25,
    CONT = 26,
    RESHAPE = 27,
    VIEW = 28,
    PERMUTE = 29,
    TRANSPOSE = 30,
    GET_ROWS = 31,
    GET_ROWS_BACK = 32,
    SET_ROWS = 76,
    DIAG = 33,
    DIAG_MASK_INF = 34,
    DIAG_MASK_ZERO = 35,
    SOFT_MAX = 36,
    SOFT_MAX_BACK = 37,
    ROPE = 38,
    ROPE_BACK = 39,
    // Used by MoE weight normalization.
    CLAMP = 75,
    CONV_TRANSPOSE_1D = 40,
    IM2COL = 41,
    CONV_TRANSPOSE_2D = 42,
    POOL_1D = 43,
    POOL_2D = 44,
    UPSCALE = 45,
    PAD = 46,
    ARANGE = 47,
    TIMESTEP_EMBEDDING = 48,
    ARGSORT = 49,
    LEAKY_RELU = 50,
    FLASH_ATTN = 51,
    FLASH_ATTN_BACK = 52,
    SSM_CONV = 53,
    SSM_SCAN = 54,
    WIN_PART = 55,
    WIN_UNPART = 56,
    GET_REL_POS = 57,
    ADD_REL_POS = 58,
    RWKV_WKV = 59,
    GATED_LINEAR_ATTN = 60,
    UNARY = 61,
    MAP_UNARY = 62,
    MAP_BINARY = 63,
    MAP_CUSTOM1_F32 = 64,
    MAP_CUSTOM2_F32 = 65,
    MAP_CUSTOM3_F32 = 66,
    MAP_CUSTOM1 = 67,
    MAP_CUSTOM2 = 68,
    MAP_CUSTOM3 = 69,
    CROSS_ENTROPY_LOSS = 70,
    CROSS_ENTROPY_LOSS_BACK = 71,
    OPT_STEP_ADAMW = 72,
    FILL = 77,
    COUNT = 78,

    // Extra ops needed by Qwen3Next and Vulkan tests.
    // Numeric values are internal to this repo; keep them unique.
    CUMSUM = 79,
    L2_NORM = 80,
    SOLVE_TRI = 81,
    TRI = 82,
};

pub const ggml_sort_order = enum(i32) {
    ASC = 0,
    DESC = 1,
};

comptime {
    if (@backingInt(ggml_type.COUNT) != GGML_TYPE_COUNT) {
        @compileError(std.fmt.comptimePrint(
            "ggml_type COUNT mismatch: expected {}, found {}",
            .{ GGML_TYPE_COUNT, @backingInt(ggml_type.COUNT) },
        ));
    }
}

test "types: ggml_type helpers report expected representative sizes" {
    try std.testing.expectEqual(@as(i64, 1), ggml_type.F32.blck_size());
    try std.testing.expectEqual(@as(usize, 4), ggml_type.F32.type_size());
    try std.testing.expectEqual(@as(f64, 4.0), ggml_type.F32.type_sizef());
    try std.testing.expect(!ggml_type.F32.is_quantized());
    try std.testing.expectEqual(@as(usize, 64), ggml_type.F32.row_size(16));

    try std.testing.expectEqual(QK4_NL, ggml_type.IQ4_NL.blck_size());
    try std.testing.expectEqual(@sizeOf(BlockIQ4_NL), ggml_type.IQ4_NL.type_size());
    try std.testing.expectEqual(@sizeOf(BlockIQ4_NL) * 4, ggml_type.IQ4_NL.row_size(QK4_NL * 4));

    try std.testing.expectEqual(QK4_0, ggml_type.Q4_0.blck_size());
    try std.testing.expectEqual(@sizeOf(BlockQ4_0), ggml_type.Q4_0.type_size());
    try std.testing.expect(ggml_type.Q4_0.is_quantized());
    try std.testing.expectEqual(@sizeOf(BlockQ4_0), ggml_type.Q4_0.row_size(QK4_0));
    try std.testing.expectEqual(@as(f64, @floatFromInt(@sizeOf(BlockQ4_0))) / @as(f64, @floatFromInt(QK4_0)), ggml_type.Q4_0.type_sizef());

    try std.testing.expectEqual(QK_K, ggml_type.Q6_K.blck_size());
    try std.testing.expectEqual(@sizeOf(BlockQ6_K), ggml_type.Q6_K.type_size());
    try std.testing.expectEqual(@sizeOf(BlockQ6_K) * 2, ggml_type.Q6_K.row_size(QK_K * 2));
}

test "types: all ggml_type entries match vendor type_traits" {
    // Ground truth from vendor/llama.cpp/ggml/src/ggml.c: `type_traits`
    // and vendor/llama.cpp/ggml/src/ggml-common.h block struct definitions.
    const Expected = struct {
        t: ggml_type,
        blck: i64,
        size: usize,
        quantized: bool,
    };
    const cases = [_]Expected{
        .{ .t = .F32, .blck = 1, .size = 4, .quantized = false },
        .{ .t = .F16, .blck = 1, .size = 2, .quantized = false },
        .{ .t = .Q4_0, .blck = 32, .size = 18, .quantized = true },
        .{ .t = .Q4_1, .blck = 32, .size = 20, .quantized = true },
        .{ .t = .Q5_0, .blck = 32, .size = 22, .quantized = true },
        .{ .t = .Q5_1, .blck = 32, .size = 24, .quantized = true },
        .{ .t = .Q8_0, .blck = 32, .size = 34, .quantized = true },
        .{ .t = .Q8_1, .blck = 32, .size = 36, .quantized = true },
        .{ .t = .Q2_K, .blck = 256, .size = 84, .quantized = true },
        .{ .t = .Q3_K, .blck = 256, .size = 110, .quantized = true },
        .{ .t = .Q4_K, .blck = 256, .size = 144, .quantized = true },
        .{ .t = .Q5_K, .blck = 256, .size = 176, .quantized = true },
        .{ .t = .Q6_K, .blck = 256, .size = 210, .quantized = true },
        .{ .t = .Q8_K, .blck = 256, .size = 292, .quantized = true },
        .{ .t = .IQ2_XXS, .blck = 256, .size = 66, .quantized = true },
        .{ .t = .IQ2_XS, .blck = 256, .size = 74, .quantized = true },
        .{ .t = .IQ3_XXS, .blck = 256, .size = 98, .quantized = true },
        .{ .t = .IQ1_S, .blck = 256, .size = 50, .quantized = true },
        .{ .t = .IQ4_NL, .blck = 32, .size = 18, .quantized = true },
        .{ .t = .IQ3_S, .blck = 256, .size = 110, .quantized = true },
        .{ .t = .IQ2_S, .blck = 256, .size = 82, .quantized = true },
        .{ .t = .IQ4_XS, .blck = 256, .size = 136, .quantized = true },
        .{ .t = .I8, .blck = 1, .size = 1, .quantized = false },
        .{ .t = .I16, .blck = 1, .size = 2, .quantized = false },
        .{ .t = .I32, .blck = 1, .size = 4, .quantized = false },
        .{ .t = .I64, .blck = 1, .size = 8, .quantized = false },
        .{ .t = .F64, .blck = 1, .size = 8, .quantized = false },
        .{ .t = .IQ1_M, .blck = 256, .size = 56, .quantized = true },
        .{ .t = .BF16, .blck = 1, .size = 2, .quantized = false },
        .{ .t = .TQ1_0, .blck = 256, .size = 54, .quantized = true },
        .{ .t = .TQ2_0, .blck = 256, .size = 66, .quantized = true },
        .{ .t = .MXFP4, .blck = 32, .size = 17, .quantized = true },
        .{ .t = .NVFP4, .blck = 64, .size = 36, .quantized = true },
        .{ .t = .Q1_0, .blck = 128, .size = 18, .quantized = true },
        .{ .t = .Q2_0, .blck = 64, .size = 18, .quantized = true },
        .{ .t = .F8_E4M3, .blck = 1, .size = 1, .quantized = false },
        .{ .t = .PTQ1_0, .blck = 128, .size = 28, .quantized = true },
    };

    try std.testing.expectEqual(@typeInfo(ggml_type).@"enum".field_names.len - 1, cases.len);
    inline for (cases) |c| {
        try std.testing.expectEqual(c.blck, c.t.blck_size());
        try std.testing.expectEqual(c.size, c.t.type_size());
        try std.testing.expectEqual(c.quantized, c.t.is_quantized());
        try std.testing.expectEqual(c.size, c.t.row_size(c.blck));
    }
}

test "types: critical enum values remain stable" {
    try std.testing.expectEqual(@as(i32, 1), @backingInt(ggml_tensor_flag.INPUT));
    try std.testing.expectEqual(@as(i32, 2), @backingInt(ggml_tensor_flag.OUTPUT));
    try std.testing.expectEqual(@as(i32, 4), @backingInt(ggml_tensor_flag.PARAM));
    try std.testing.expectEqual(@as(i32, 10), @backingInt(ggml_unary_op.SILU));
    try std.testing.expectEqual(@as(i32, 20), @backingInt(ggml_op.MUL_MAT));
    try std.testing.expectEqual(@as(i32, 34), @backingInt(ggml_op.DIAG_MASK_INF));
    try std.testing.expectEqual(@as(i32, 36), @backingInt(ggml_op.SOFT_MAX));
    try std.testing.expectEqual(@as(i32, 76), @backingInt(ggml_op.SET_ROWS));
    try std.testing.expectEqual(@as(i32, 77), @backingInt(ggml_op.FILL));
    try std.testing.expectEqual(@as(i32, 78), @backingInt(ggml_op.COUNT));
}
