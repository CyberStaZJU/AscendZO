#include "kernel_operator.h"

using namespace AscendC;

namespace {

constexpr int32_t TILE_LEN = 4096;  // 16 KB per FP32 tile (fits easily in 192KB UB)
constexpr int32_t MAX_TERMS = 64;

// Bitwise XOR on int32 LocalTensor via uint16 Or/And/Sub: a ^ b = (a | b) - (a & b)
__aicore__ inline void VecXorI32(
    const LocalTensor<int32_t>& dst,
    const LocalTensor<int32_t>& a,
    const LocalTensor<int32_t>& b,
    const LocalTensor<int32_t>& tmpOr,
    const LocalTensor<int32_t>& tmpAnd,
    int32_t count) {
    LocalTensor<uint16_t> dst16 = dst.ReinterpretCast<uint16_t>();
    LocalTensor<uint16_t> a16 = a.ReinterpretCast<uint16_t>();
    LocalTensor<uint16_t> b16 = b.ReinterpretCast<uint16_t>();
    LocalTensor<uint16_t> or16 = tmpOr.ReinterpretCast<uint16_t>();
    LocalTensor<uint16_t> and16 = tmpAnd.ReinterpretCast<uint16_t>();
    int32_t count16 = count * 2;
    Or(or16, a16, b16, count16);
    And(and16, a16, b16, count16);
    // DaVinci vsub takes int16_t; (a|b)-(a&b) has zero borrow at every bit so int16_t == uint16_t
    Sub(dst.ReinterpretCast<int16_t>(), tmpOr.ReinterpretCast<int16_t>(), tmpAnd.ReinterpretCast<int16_t>(), count16);
}

// 2-round Murmur3 / SplitMix32 stateless vector hash -> uniform (0, 1) in FP32
__aicore__ inline void HashToUniform01(
    const LocalTensor<float>& outU,
    const LocalTensor<int32_t>& idxLocal,
    int32_t seed32,
    const LocalTensor<int32_t>& x,
    const LocalTensor<int32_t>& shifted,
    const LocalTensor<int32_t>& tmp1,
    const LocalTensor<int32_t>& tmp2,
    const LocalTensor<int32_t>& mask24,
    int32_t count) {
    // x = idx + seed32
    Adds(x, idxLocal, seed32, count);
    // x ^= (x >> 16)  (logical/arith right shift; high bits mixed in next step)
    ShiftRight(shifted, x, 16, count);
    VecXorI32(x, x, shifted, tmp1, tmp2, count);
    // x *= 0x85ebca6b (-2048144789)
    Muls(x, x, static_cast<int32_t>(0x85ebca6bU), count);
    // x ^= (x >> 13)
    ShiftRight(shifted, x, 13, count);
    VecXorI32(x, x, shifted, tmp1, tmp2, count);
    // x *= 0xc2b2ae35 (-1028477387)
    Muls(x, x, static_cast<int32_t>(0xc2b2ae35U), count);
    // x ^= (x >> 16)
    ShiftRight(shifted, x, 16, count);
    VecXorI32(x, x, shifted, tmp1, tmp2, count);
    // Keep low 24 bits -> [0, 2^24 - 1]
    LocalTensor<uint16_t> x16 = x.ReinterpretCast<uint16_t>();
    LocalTensor<uint16_t> m16 = mask24.ReinterpretCast<uint16_t>();
    And(x16, x16, m16, count * 2);
    // Convert to float in (2^-25, 1)
    Cast(outU, x, RoundMode::CAST_NONE, count);
    Muls(outU, outU, 5.9604644775390625e-8f, count);  // 1 / 2^24
    Adds(outU, outU, 2.9802322387695312e-8f, count);  // + 0.5 / 2^24
}

// Fast degree-8 minimax cos(theta) for theta in [-pi, pi], max error < 2e-6
__aicore__ inline void FastCosPoly(
    const LocalTensor<float>& dst,
    const LocalTensor<float>& theta,
    const LocalTensor<float>& t2,
    int32_t count) {
    // t2 = theta * theta
    Mul(t2, theta, theta, count);
    // Horner: 1 + t2*(-0.5 + t2*(1/24 + t2*(-1/720 + t2*(1/40320 - t2/3628800))))
    Muls(dst, t2, -2.755731922e-7f, count);
    Adds(dst, dst, 2.480158730e-5f, count);
    Mul(dst, dst, t2, count);
    Adds(dst, dst, -1.388888889e-3f, count);
    Mul(dst, dst, t2, count);
    Adds(dst, dst, 4.166666667e-2f, count);
    Mul(dst, dst, t2, count);
    Adds(dst, dst, -0.5f, count);
    Mul(dst, dst, t2, count);
    Adds(dst, dst, 1.0f, count);
}

template <typename T>
class ZoApplyKernel {
public:
    __aicore__ inline ZoApplyKernel() {}

    __aicore__ inline void Init(
        GM_ADDR weights,
        GM_ADDR seeds,
        GM_ADDR coeffs,
        int64_t startOffset,
        int64_t totalCount,
        int32_t qTerms) {
        this->startOffset = startOffset;
        this->totalCount = totalCount;
        this->qTerms = qTerms > MAX_TERMS ? MAX_TERMS : qTerms;

        int32_t blockIdx = GetBlockIdx();
        int32_t blockNum = GetBlockNum();

        // Partition totalCount across cores in multiples of 16 elements (32B/64B aligned)
        int64_t align = 16;
        int64_t totalAligned = (totalCount + align - 1) / align;
        int64_t perCoreBlocks = (totalAligned + blockNum - 1) / blockNum;
        this->coreStart = static_cast<int64_t>(blockIdx) * perCoreBlocks * align;
        int64_t coreEnd = this->coreStart + perCoreBlocks * align;
        if (coreEnd > totalCount) {
            coreEnd = totalCount;
        }
        this->coreLen = (coreEnd > this->coreStart) ? (coreEnd - this->coreStart) : 0;

        weightsGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(weights) + startOffset, totalCount);
        seedsGm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(seeds), this->qTerms);
        coeffsGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(coeffs), this->qTerms);

        pipe.InitBuffer(bufW, TILE_LEN * sizeof(T));
        pipe.InitBuffer(bufAcc, TILE_LEN * sizeof(float));
        pipe.InitBuffer(bufU1, TILE_LEN * sizeof(float));
        pipe.InitBuffer(bufU2, TILE_LEN * sizeof(float));
        pipe.InitBuffer(bufIdx, TILE_LEN * sizeof(int32_t));
        pipe.InitBuffer(bufX, TILE_LEN * sizeof(int32_t));
        pipe.InitBuffer(bufShifted, TILE_LEN * sizeof(int32_t));
        pipe.InitBuffer(bufTmp1, TILE_LEN * sizeof(int32_t));
        pipe.InitBuffer(bufTmp2, TILE_LEN * sizeof(int32_t));
        pipe.InitBuffer(bufMask24, TILE_LEN * sizeof(int32_t));
    }

    __aicore__ inline void Process() {
        if (coreLen <= 0 || qTerms <= 0) {
            return;
        }

        // Load small seed/coeff arrays into scalar registers once
        int32_t seedLo[MAX_TERMS];
        int32_t seedHi[MAX_TERMS];
        float coeffVal[MAX_TERMS];
        for (int32_t j = 0; j < qTerms; ++j) {
            int64_t s = seedsGm.GetValue(j);
            seedLo[j] = static_cast<int32_t>((s * 1000003LL) ^ 0x243f6a88LL);
            seedHi[j] = static_cast<int32_t>((s * 2654435761LL) ^ 0x85a308d3LL);
            coeffVal[j] = coeffsGm.GetValue(j);
        }

        LocalTensor<T> wLocal = bufW.Get<T>();
        LocalTensor<float> accLocal = bufAcc.Get<float>();
        LocalTensor<float> u1Local = bufU1.Get<float>();
        LocalTensor<float> u2Local = bufU2.Get<float>();
        LocalTensor<int32_t> idxLocal = bufIdx.Get<int32_t>();
        LocalTensor<int32_t> xLocal = bufX.Get<int32_t>();
        LocalTensor<int32_t> shiftedLocal = bufShifted.Get<int32_t>();
        LocalTensor<int32_t> tmp1Local = bufTmp1.Get<int32_t>();
        LocalTensor<int32_t> tmp2Local = bufTmp2.Get<int32_t>();
        LocalTensor<int32_t> mask24Local = bufMask24.Get<int32_t>();

        Duplicate(mask24Local, static_cast<int32_t>(0x00FFFFFF), TILE_LEN);

        for (int64_t off = 0; off < coreLen; off += TILE_LEN) {
            int32_t n = static_cast<int32_t>((coreLen - off) < TILE_LEN ? (coreLen - off) : TILE_LEN);
            // Pad vector compute count to multiple of 16 (64B) for safe SIMD
            int32_t nPad = ((n + 15) / 16) * 16;
            int64_t globalBase = startOffset + coreStart + off;

            CreateVecIndex(idxLocal, static_cast<int32_t>(globalBase), nPad);
            Duplicate(accLocal, 0.0f, nPad);

            for (int32_t j = 0; j < qTerms; ++j) {
                HashToUniform01(u1Local, idxLocal, seedLo[j], xLocal, shiftedLocal, tmp1Local, tmp2Local, mask24Local, nPad);
                HashToUniform01(u2Local, idxLocal, seedHi[j], xLocal, shiftedLocal, tmp1Local, tmp2Local, mask24Local, nPad);

                // r = sqrt(-2 * ln(u1))
                Ln(u1Local, u1Local, nPad);
                Muls(u1Local, u1Local, -2.0f, nPad);
                Sqrt(u1Local, u1Local, nPad);

                // theta = 2*pi*u2 - pi
                Muls(u2Local, u2Local, 6.283185307179586f, nPad);
                Adds(u2Local, u2Local, -3.141592653589793f, nPad);

                // Reuse tmp1/tmp2 as float scratch for FastCosPoly
                LocalTensor<float> cosLocal = tmp1Local.ReinterpretCast<float>();
                LocalTensor<float> t2Local = tmp2Local.ReinterpretCast<float>();
                FastCosPoly(cosLocal, u2Local, t2Local, nPad);

                // z = r * cos(theta); acc += coeff_j * z
                Mul(u1Local, u1Local, cosLocal, nPad);
                Axpy(accLocal, u1Local, coeffVal[j], nPad);
            }

            // One HBM read -> add in UB -> one HBM write
            DataCopyExtParams copyInParams{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
            DataCopyPadExtParams<T> padParams{false, 0, 0, static_cast<T>(0)};
            DataCopyPad(wLocal, weightsGm[coreStart + off], copyInParams, padParams);
            PipeBarrier<PIPE_ALL>();

            if constexpr (std::is_same<T, float>::value) {
                Add(wLocal, wLocal, accLocal, nPad);
            } else {
                // bfloat16_t: cast to fp32 in u1Local, add accLocal, cast back to bf16
                Cast(u1Local, wLocal, RoundMode::CAST_NONE, nPad);
                Add(u1Local, u1Local, accLocal, nPad);
                Cast(wLocal, u1Local, RoundMode::CAST_RINT, nPad);
            }
            PipeBarrier<PIPE_ALL>();

            DataCopyExtParams copyOutParams{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
            DataCopyPad(weightsGm[coreStart + off], wLocal, copyOutParams);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> bufW, bufAcc, bufU1, bufU2, bufIdx, bufX, bufShifted, bufTmp1, bufTmp2, bufMask24;
    GlobalTensor<T> weightsGm;
    GlobalTensor<int64_t> seedsGm;
    GlobalTensor<float> coeffsGm;
    int64_t startOffset{0};
    int64_t totalCount{0};
    int64_t coreStart{0};
    int64_t coreLen{0};
    int32_t qTerms{0};
};

template <typename T>
class ZoApplyWeightedKernel {
public:
    __aicore__ inline ZoApplyWeightedKernel() {}

    __aicore__ inline void Init(
        GM_ADDR out,
        GM_ADDR coordWeights,
        GM_ADDR seeds,
        GM_ADDR coeffs,
        int64_t startOffset,
        int64_t totalCount,
        int32_t qTerms,
        int32_t addFlag) {
        this->startOffset = startOffset;
        this->totalCount = totalCount;
        this->qTerms = qTerms > MAX_TERMS ? MAX_TERMS : qTerms;
        this->addFlag = addFlag;

        int32_t blockIdx = GetBlockIdx();
        int32_t blockNum = GetBlockNum();

        int64_t align = 16;
        int64_t totalAligned = (totalCount + align - 1) / align;
        int64_t perCoreBlocks = (totalAligned + blockNum - 1) / blockNum;
        this->coreStart = static_cast<int64_t>(blockIdx) * perCoreBlocks * align;
        int64_t coreEnd = this->coreStart + perCoreBlocks * align;
        if (coreEnd > totalCount) {
            coreEnd = totalCount;
        }
        this->coreLen = (coreEnd > this->coreStart) ? (coreEnd - this->coreStart) : 0;

        outGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(out) + startOffset, totalCount);
        cwGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(coordWeights) + startOffset, totalCount);
        seedsGm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(seeds), this->qTerms);
        coeffsGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(coeffs), this->qTerms);

        pipe.InitBuffer(bufW, TILE_LEN * sizeof(T));
        pipe.InitBuffer(bufAcc, TILE_LEN * sizeof(float));
        pipe.InitBuffer(bufU1, TILE_LEN * sizeof(float));
        pipe.InitBuffer(bufU2, TILE_LEN * sizeof(float));
        pipe.InitBuffer(bufIdx, TILE_LEN * sizeof(int32_t));
        pipe.InitBuffer(bufX, TILE_LEN * sizeof(int32_t));
        pipe.InitBuffer(bufShifted, TILE_LEN * sizeof(int32_t));
        pipe.InitBuffer(bufTmp1, TILE_LEN * sizeof(int32_t));
        pipe.InitBuffer(bufTmp2, TILE_LEN * sizeof(int32_t));
        pipe.InitBuffer(bufMask24, TILE_LEN * sizeof(int32_t));
    }

    __aicore__ inline void Process() {
        if (coreLen <= 0 || qTerms <= 0) {
            return;
        }

        int32_t seedLo[MAX_TERMS];
        int32_t seedHi[MAX_TERMS];
        float coeffVal[MAX_TERMS];
        for (int32_t j = 0; j < qTerms; ++j) {
            int64_t s = seedsGm.GetValue(j);
            seedLo[j] = static_cast<int32_t>((s * 1000003LL) ^ 0x243f6a88LL);
            seedHi[j] = static_cast<int32_t>((s * 2654435761LL) ^ 0x85a308d3LL);
            coeffVal[j] = coeffsGm.GetValue(j);
        }

        LocalTensor<T> wLocal = bufW.Get<T>();
        LocalTensor<float> accLocal = bufAcc.Get<float>();
        LocalTensor<float> u1Local = bufU1.Get<float>();
        LocalTensor<float> u2Local = bufU2.Get<float>();
        LocalTensor<int32_t> idxLocal = bufIdx.Get<int32_t>();
        LocalTensor<int32_t> xLocal = bufX.Get<int32_t>();
        LocalTensor<int32_t> shiftedLocal = bufShifted.Get<int32_t>();
        LocalTensor<int32_t> tmp1Local = bufTmp1.Get<int32_t>();
        LocalTensor<int32_t> tmp2Local = bufTmp2.Get<int32_t>();
        LocalTensor<int32_t> mask24Local = bufMask24.Get<int32_t>();

        Duplicate(mask24Local, static_cast<int32_t>(0x00FFFFFF), TILE_LEN);

        for (int64_t off = 0; off < coreLen; off += TILE_LEN) {
            int32_t n = static_cast<int32_t>((coreLen - off) < TILE_LEN ? (coreLen - off) : TILE_LEN);
            int32_t nPad = ((n + 15) / 16) * 16;
            int64_t globalBase = startOffset + coreStart + off;

            CreateVecIndex(idxLocal, static_cast<int32_t>(globalBase), nPad);
            Duplicate(accLocal, 0.0f, nPad);

            for (int32_t j = 0; j < qTerms; ++j) {
                HashToUniform01(u1Local, idxLocal, seedLo[j], xLocal, shiftedLocal, tmp1Local, tmp2Local, mask24Local, nPad);
                HashToUniform01(u2Local, idxLocal, seedHi[j], xLocal, shiftedLocal, tmp1Local, tmp2Local, mask24Local, nPad);

                Ln(u1Local, u1Local, nPad);
                Muls(u1Local, u1Local, -2.0f, nPad);
                Sqrt(u1Local, u1Local, nPad);

                Muls(u2Local, u2Local, 6.283185307179586f, nPad);
                Adds(u2Local, u2Local, -3.141592653589793f, nPad);

                LocalTensor<float> cosLocal = tmp1Local.ReinterpretCast<float>();
                LocalTensor<float> t2Local = tmp2Local.ReinterpretCast<float>();
                FastCosPoly(cosLocal, u2Local, t2Local, nPad);

                Mul(u1Local, u1Local, cosLocal, nPad);
                Axpy(accLocal, u1Local, coeffVal[j], nPad);
            }
            PipeBarrier<PIPE_ALL>();

            // Load coordinate weights (FP32) into u2Local and multiply in UB
            DataCopyExtParams cwInParams{1, static_cast<uint32_t>(n * sizeof(float)), 0, 0, 0};
            DataCopyPadExtParams<float> cwPadParams{false, 0, 0, 0.0f};
            DataCopyPad(u2Local, cwGm[coreStart + off], cwInParams, cwPadParams);
            PipeBarrier<PIPE_ALL>();
            Mul(accLocal, accLocal, u2Local, nPad);

            if (addFlag != 0) {
                DataCopyExtParams copyInParams{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
                DataCopyPadExtParams<T> padParams{false, 0, 0, static_cast<T>(0)};
                DataCopyPad(wLocal, outGm[coreStart + off], copyInParams, padParams);
                PipeBarrier<PIPE_ALL>();
                if constexpr (std::is_same<T, float>::value) {
                    Add(wLocal, wLocal, accLocal, nPad);
                } else {
                    Cast(u1Local, wLocal, RoundMode::CAST_NONE, nPad);
                    Add(u1Local, u1Local, accLocal, nPad);
                    Cast(wLocal, u1Local, RoundMode::CAST_RINT, nPad);
                }
            } else {
                if constexpr (std::is_same<T, float>::value) {
                    Adds(wLocal, accLocal, 0.0f, nPad);
                } else {
                    Cast(wLocal, accLocal, RoundMode::CAST_RINT, nPad);
                }
            }
            PipeBarrier<PIPE_ALL>();

            DataCopyExtParams copyOutParams{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
            DataCopyPad(outGm[coreStart + off], wLocal, copyOutParams);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> bufW, bufAcc, bufU1, bufU2, bufIdx, bufX, bufShifted, bufTmp1, bufTmp2, bufMask24;
    GlobalTensor<T> outGm;
    GlobalTensor<float> cwGm;
    GlobalTensor<int64_t> seedsGm;
    GlobalTensor<float> coeffsGm;
    int64_t startOffset{0};
    int64_t totalCount{0};
    int64_t coreStart{0};
    int64_t coreLen{0};
    int32_t qTerms{0};
    int32_t addFlag{1};
};

}  // namespace

extern "C" __global__ __aicore__ void zo_apply_fp32_kernel(
    GM_ADDR weights, GM_ADDR seeds, GM_ADDR coeffs,
    int64_t startOffset, int64_t totalCount, int32_t qTerms) {
    ZoApplyKernel<float> op;
    op.Init(weights, seeds, coeffs, startOffset, totalCount, qTerms);
    op.Process();
}

extern "C" __global__ __aicore__ void zo_apply_bf16_kernel(
    GM_ADDR weights, GM_ADDR seeds, GM_ADDR coeffs,
    int64_t startOffset, int64_t totalCount, int32_t qTerms) {
    ZoApplyKernel<bfloat16_t> op;
    op.Init(weights, seeds, coeffs, startOffset, totalCount, qTerms);
    op.Process();
}

extern "C" __global__ __aicore__ void zo_apply_weighted_fp32_kernel(
    GM_ADDR out, GM_ADDR coordWeights, GM_ADDR seeds, GM_ADDR coeffs,
    int64_t startOffset, int64_t totalCount, int32_t qTerms, int32_t addFlag) {
    ZoApplyWeightedKernel<float> op;
    op.Init(out, coordWeights, seeds, coeffs, startOffset, totalCount, qTerms, addFlag);
    op.Process();
}

extern "C" __global__ __aicore__ void zo_apply_weighted_bf16_kernel(
    GM_ADDR out, GM_ADDR coordWeights, GM_ADDR seeds, GM_ADDR coeffs,
    int64_t startOffset, int64_t totalCount, int32_t qTerms, int32_t addFlag) {
    ZoApplyWeightedKernel<bfloat16_t> op;
    op.Init(out, coordWeights, seeds, coeffs, startOffset, totalCount, qTerms, addFlag);
    op.Process();
}

#ifndef ASCENDC_CPU_DEBUG
extern "C" void launch_zo_apply_fp32(
    uint32_t blockDim, void* stream,
    void* weights, void* seeds, void* coeffs,
    int64_t startOffset, int64_t totalCount, int32_t qTerms) {
    zo_apply_fp32_kernel<<<blockDim, nullptr, stream>>>(
        weights, seeds, coeffs, startOffset, totalCount, qTerms);
}

extern "C" void launch_zo_apply_bf16(
    uint32_t blockDim, void* stream,
    void* weights, void* seeds, void* coeffs,
    int64_t startOffset, int64_t totalCount, int32_t qTerms) {
    zo_apply_bf16_kernel<<<blockDim, nullptr, stream>>>(
        weights, seeds, coeffs, startOffset, totalCount, qTerms);
}

extern "C" void launch_zo_apply_weighted_fp32(
    uint32_t blockDim, void* stream,
    void* out, void* coordWeights, void* seeds, void* coeffs,
    int64_t startOffset, int64_t totalCount, int32_t qTerms, int32_t addFlag) {
    zo_apply_weighted_fp32_kernel<<<blockDim, nullptr, stream>>>(
        out, coordWeights, seeds, coeffs, startOffset, totalCount, qTerms, addFlag);
}

extern "C" void launch_zo_apply_weighted_bf16(
    uint32_t blockDim, void* stream,
    void* out, void* coordWeights, void* seeds, void* coeffs,
    int64_t startOffset, int64_t totalCount, int32_t qTerms, int32_t addFlag) {
    zo_apply_weighted_bf16_kernel<<<blockDim, nullptr, stream>>>(
        out, coordWeights, seeds, coeffs, startOffset, totalCount, qTerms, addFlag);
}
#endif
