// SPIR-V structural validation helpers
//
// Purpose: catch corrupted/truncated/non-SPIR-V blobs early and deterministically
// without relying on driver behavior.
//
// This intentionally does not attempt full semantic validation.

const std = @import("std");

pub const SpirvValidateError = error{
    TooShort,
    MisalignedLength,
    BadMagic,
    BadHeader,
    InvalidInstructionWordCount,
    InstructionOverrun,
};

/// Minimal structural SPIR-V validation.
///
/// Checks:
/// - length >= 5 words
/// - byte length is multiple of 4
/// - magic == 0x07230203
/// - instruction stream is well-formed (each instruction word_count >= 1 and does not overrun)
pub fn validateSpirVBytes(bytes: []const u8) SpirvValidateError!void {
    if (bytes.len < 20) return error.TooShort;
    if (bytes.len % 4 != 0) return error.MisalignedLength;

    const n_words: usize = bytes.len / 4;
    if (n_words < 5) return error.BadHeader;

    const magic = readWord(bytes, 0);
    if (magic != 0x07230203) return error.BadMagic;

    // Header layout (words):
    // 0: magic
    // 1: version
    // 2: generator
    // 3: bound
    // 4: schema
    const bound = readWord(bytes, 3);
    if (bound == 0) return error.BadHeader;

    var idx: usize = 5;
    while (idx < n_words) {
        const word0 = readWord(bytes, idx);
        const word_count: u16 = @intCast(word0 >> 16);
        // opcode is lower 16 bits; we don't validate opcode range here.
        if (word_count == 0) return error.InvalidInstructionWordCount;
        const next = idx + @as(usize, word_count);
        if (next > n_words) return error.InstructionOverrun;
        idx = next;
    }

    // idx must land exactly on end.
    if (idx != n_words) return error.InstructionOverrun;
}

inline fn readWord(bytes: []const u8, word_index: usize) u32 {
    const off: usize = word_index * 4;
    const ptr: *const [4]u8 = @ptrCast(bytes.ptr + off);
    return std.mem.readInt(u32, ptr, .little);
}

// ============================================================================
// Tests
// ============================================================================

test "validateSpirVBytes: too short" {
    const short = [_]u8{ 0x03, 0x02, 0x23, 0x07, 0x00, 0x00, 0x01, 0x00 }; // Only 8 bytes
    try std.testing.expectError(error.TooShort, validateSpirVBytes(&short));
}

test "validateSpirVBytes: misaligned length" {
    // 21 bytes is not divisible by 4
    var misaligned: [21]u8 = undefined;
    @memset(&misaligned, 0);
    try std.testing.expectError(error.MisalignedLength, validateSpirVBytes(&misaligned));
}

test "validateSpirVBytes: bad magic" {
    // Valid length but wrong magic
    var bad_magic: [20]u8 = undefined;
    @memset(&bad_magic, 0);
    // Set a wrong magic number
    bad_magic[0] = 0xFF;
    bad_magic[1] = 0xFF;
    bad_magic[2] = 0xFF;
    bad_magic[3] = 0xFF;
    // Set bound to non-zero
    bad_magic[12] = 0x01;
    try std.testing.expectError(error.BadMagic, validateSpirVBytes(&bad_magic));
}

test "validateSpirVBytes: valid minimal SPIR-V" {
    // Minimal valid SPIR-V module:
    // Word 0: Magic (0x07230203)
    // Word 1: Version (1.0 = 0x00010000)
    // Word 2: Generator (0)
    // Word 3: Bound (must be non-zero)
    // Word 4: Schema (0)
    // Followed by at least one instruction
    var valid: [24]u8 = undefined;
    // Magic number (little-endian)
    valid[0] = 0x03;
    valid[1] = 0x02;
    valid[2] = 0x23;
    valid[3] = 0x07;
    // Version
    valid[4] = 0x00;
    valid[5] = 0x00;
    valid[6] = 0x01;
    valid[7] = 0x00;
    // Generator
    @memset(valid[8..12], 0);
    // Bound (non-zero)
    valid[12] = 0x01;
    valid[13] = 0x00;
    valid[14] = 0x00;
    valid[15] = 0x00;
    // Schema
    @memset(valid[16..20], 0);
    // Instruction: OpNop (opcode=0, word_count=1) = 0x00010000
    valid[20] = 0x00;
    valid[21] = 0x00;
    valid[22] = 0x01;
    valid[23] = 0x00;

    try validateSpirVBytes(&valid);
}

test "validateSpirVBytes: instruction overrun" {
    var overrun: [24]u8 = undefined;
    // Valid header
    overrun[0] = 0x03;
    overrun[1] = 0x02;
    overrun[2] = 0x23;
    overrun[3] = 0x07;
    overrun[4] = 0x00;
    overrun[5] = 0x00;
    overrun[6] = 0x01;
    overrun[7] = 0x00;
    @memset(overrun[8..12], 0);
    overrun[12] = 0x01;
    overrun[13] = 0x00;
    overrun[14] = 0x00;
    overrun[15] = 0x00;
    @memset(overrun[16..20], 0);
    // Instruction with word_count=2 (0x00020000) but only 1 word available
    overrun[20] = 0x00;
    overrun[21] = 0x00;
    overrun[22] = 0x02;
    overrun[23] = 0x00;

    try std.testing.expectError(error.InstructionOverrun, validateSpirVBytes(&overrun));
}

test "validateSpirVBytes: zero word count" {
    var zero_wc: [24]u8 = undefined;
    // Valid header
    zero_wc[0] = 0x03;
    zero_wc[1] = 0x02;
    zero_wc[2] = 0x23;
    zero_wc[3] = 0x07;
    zero_wc[4] = 0x00;
    zero_wc[5] = 0x00;
    zero_wc[6] = 0x01;
    zero_wc[7] = 0x00;
    @memset(zero_wc[8..12], 0);
    zero_wc[12] = 0x01;
    zero_wc[13] = 0x00;
    zero_wc[14] = 0x00;
    zero_wc[15] = 0x00;
    @memset(zero_wc[16..20], 0);
    // Instruction with word_count=0 (invalid)
    @memset(zero_wc[20..24], 0);

    try std.testing.expectError(error.InvalidInstructionWordCount, validateSpirVBytes(&zero_wc));
}

test "readWord" {
    const bytes = [_]u8{ 0x03, 0x02, 0x23, 0x07, 0x00, 0x00, 0x01, 0x00 };
    try std.testing.expectEqual(@as(u32, 0x07230203), readWord(&bytes, 0));
    try std.testing.expectEqual(@as(u32, 0x00010000), readWord(&bytes, 1));
}
