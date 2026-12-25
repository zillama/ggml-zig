// Operations Module Index
//
// Re-exports all operation implementations from sub-modules.
// This allows gradual migration from the monolithic op_impl.zig

const std = @import("std");

// Common helpers used by all operations
pub const helpers = @import("helpers.zig");

// Binary operations: add, sub, mul, div
pub const binary = @import("binary.zig");

// Unary operations: sqr, sqrt, sin, cos, log, scale, clamp, etc.
pub const unary = @import("unary.zig");

// Normalization operations: rms_norm, norm, l2_norm, group_norm
pub const norm = @import("norm.zig");

// Tensor & shape operations: repeat, concat, cpy, etc.
pub const tensor = @import("tensor.zig");

// Row operations: get_rows, set_rows
pub const row = @import("row.zig");

// Attention operations: diag_mask_inf, softmax, rope, flash_attn
pub const attention = @import("attention.zig");

// Matrix multiplication operations: mul_mat, mul_mat_id
pub const matmul = @import("matmul.zig");

// Miscellaneous operations: sum, argsort, im2col, pool, etc.
pub const misc = @import("misc.zig");

// Re-export commonly used types from helpers
pub const OpError = helpers.OpError;
pub const graph = helpers.graph;

// Re-export all dispatch functions for easy access
pub const dispatchAdd = binary.dispatchAdd;
pub const dispatchSub = binary.dispatchSub;
pub const dispatchMul = binary.dispatchMul;
pub const dispatchDiv = binary.dispatchDiv;

pub const dispatchSqr = unary.dispatchSqr;
pub const dispatchSqrt = unary.dispatchSqrt;
pub const dispatchSin = unary.dispatchSin;
pub const dispatchCos = unary.dispatchCos;
pub const dispatchLog = unary.dispatchLog;
pub const dispatchScale = unary.dispatchScale;
pub const dispatchClamp = unary.dispatchClamp;
pub const dispatchUnary = unary.dispatchUnary;
pub const dispatchGlu = unary.dispatchGlu;

pub const dispatchRmsNorm = norm.dispatchRmsNorm;
pub const dispatchNorm = norm.dispatchNorm;
pub const dispatchL2Norm = norm.dispatchL2Norm;
pub const dispatchGroupNorm = norm.dispatchGroupNorm;

pub const dispatchRepeat = tensor.dispatchRepeat;
pub const dispatchRepeatBack = tensor.dispatchRepeatBack;
pub const dispatchAcc = tensor.dispatchAcc;
pub const dispatchConcat = tensor.dispatchConcat;
pub const dispatchUpscale = tensor.dispatchUpscale;
pub const dispatchPad = tensor.dispatchPad;
pub const dispatchRoll = tensor.dispatchRoll;
pub const dispatchCpy = tensor.dispatchCpy;

pub const dispatchGetRows = row.dispatchGetRows;
pub const dispatchSetRows = row.dispatchSetRows;

pub const dispatchDiagMaskInf = attention.dispatchDiagMaskInf;
pub const dispatchSoftMax = attention.dispatchSoftMax;
pub const dispatchRope = attention.dispatchRope;
pub const dispatchFlashAttn = attention.dispatchFlashAttn;
pub const makeRopePushConstants = attention.makeRopePushConstants;

pub const dispatchMulMat = matmul.dispatchMulMat;
pub const dispatchMulMatId = matmul.dispatchMulMatId;
pub const dispatchMulMatIdFused = matmul.dispatchMulMatIdFused;

pub const dispatchAddId = misc.dispatchAddId;
pub const dispatchSum = misc.dispatchSum;
pub const dispatchCumsum = misc.dispatchCumsum;
pub const dispatchSolveTri = misc.dispatchSolveTri;
pub const dispatchArgsort = misc.dispatchArgsort;
pub const dispatchIm2Col = misc.dispatchIm2Col;
pub const dispatchTimestepEmbedding = misc.dispatchTimestepEmbedding;
pub const dispatchPool = misc.dispatchPool;
pub const dispatchLeakyRelu = misc.dispatchLeakyRelu;
pub const dispatchRwkvWkv6 = misc.dispatchRwkvWkv6;
pub const dispatchRwkvWkv7 = misc.dispatchRwkvWkv7;
pub const dispatchSsmConv = misc.dispatchSsmConv;
pub const dispatchSsmScan = misc.dispatchSsmScan;
pub const dispatchArange = misc.dispatchArange;
pub const dispatchFill = misc.dispatchFill;
pub const dispatchTopK = misc.dispatchTopK;
pub const dispatchTri = misc.dispatchTri;

// Helper functions re-exported for backward compatibility
pub const toVkType = helpers.toVkType;
pub const getTypeSize = helpers.getTypeSize;
pub const tensorNElements = helpers.tensorNElements;
pub const tensorNRows = helpers.tensorNRows;
pub const strideInElements = helpers.strideInElements;
pub const initBinaryPushConstants = helpers.initBinaryPushConstants;
pub const initUnaryPushConstants = helpers.initUnaryPushConstants;
pub const calcStandardElements = helpers.calcStandardElements;
pub const calcRowElements = helpers.calcRowElements;
pub const opDispatchF32 = helpers.opDispatchF32;
pub const opDispatchMultiInput = helpers.opDispatchMultiInput;
pub const opDispatchWithDescriptorBuffers = helpers.opDispatchWithDescriptorBuffers;
pub const opDispatchUnaryPc = helpers.opDispatchUnaryPc;
pub const opDispatchBinaryPc = helpers.opDispatchBinaryPc;
pub const dispatchPipeline = helpers.dispatchPipeline;
pub const ensureSparseDstClearedOnce = helpers.ensureSparseDstClearedOnce;
pub const getTensorBuffer = helpers.getTensorBuffer;
pub const getBufferInfo = helpers.getBufferInfo;
pub const computeMisalignInfo = helpers.computeMisalignInfo;
pub const packBinaryMisalign = helpers.packBinaryMisalign;
pub const packUnaryMisalign = helpers.packUnaryMisalign;

// Pipeline lookup helpers
pub const getPipelineForBinaryOp = helpers.getPipelineForBinaryOp;
pub const getPipelineForUnaryOp = helpers.getPipelineForUnaryOp;
pub const getPipelineForNormOp = helpers.getPipelineForNormOp;
pub const getPipelineForMulMat = helpers.getPipelineForMulMat;
pub const getPipelineForMulMatVec = helpers.getPipelineForMulMatVec;
pub const getPipelineForMulMatVecP021 = helpers.getPipelineForMulMatVecP021;
pub const getPipelineForMulMatVecNC = helpers.getPipelineForMulMatVecNC;
pub const getPipelineForAttention = helpers.getPipelineForAttention;
pub const getPipelineForRope = helpers.getPipelineForRope;
pub const getPipelineForCopy = helpers.getPipelineForCopy;
pub const getPipelineForGetRows = helpers.getPipelineForGetRows;
pub const getPipelineForSetRows = helpers.getPipelineForSetRows;
pub const getPipelineForFlashAttn = helpers.getPipelineForFlashAttn;
pub const getPipelineForOp = helpers.getPipelineForOp;
pub const getPipelineForUnaryElementwise = helpers.getPipelineForUnaryElementwise;

test "ops index: reexports core entrypoints" {
    try std.testing.expect(@TypeOf(dispatchAdd) == @TypeOf(binary.dispatchAdd));
    try std.testing.expect(@TypeOf(dispatchRepeat) == @TypeOf(tensor.dispatchRepeat));
    try std.testing.expect(@TypeOf(dispatchSum) == @TypeOf(misc.dispatchSum));
    try std.testing.expect(@TypeOf(dispatchMulMat) == @TypeOf(matmul.dispatchMulMat));
    try std.testing.expect(@TypeOf(getPipelineForOp) == @TypeOf(helpers.getPipelineForOp));
    try std.testing.expectEqualStrings("InvalidTensor", @errorName(OpError.InvalidTensor));
}
