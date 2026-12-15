# AscendZO

**Native Ascend C Fused Zero-Order Perturbation Engine for Huawei Ascend 910B NPUs**

`AscendZO` implements an on-chip Unified Buffer (UB) fused Ascend C operator (`zo_apply_fp32_kernel` / `zo_apply_bf16_kernel`) with PyTorch (`torch_npu`) C++/pybind11 bindings for memory-efficient **Zero-Order (ZO) fine-tuning** and **Federated Zero-Order Optimization** (e.g., `FedRoleZO`, `MeZO`, `DeComFL`, `FedKSeed`).

## Why AscendZO?

Standard PyTorch ZO perturbation on Ascend NPUs (`torch.randn` + `add_` per chunk/parameter) suffers from:
- Massive HBM bandwidth amplification (allocating, writing, reading, and freeing temporary `z` tensors for every step and every aggregated seed $Q$),
- Severe host-device dispatch overhead across hundreds of parameter tensors.

`AscendZO` fuses **stateless counter-based Vector PRNG (2-round Murmur3/SplitMix32 + Box-Muller with degree-8 minimax $\cos$ polynomial)**, **multi-seed linear combination ($Q \le 64$)**, and **in-place FP32/BF16 weight update** into a **single Ascend C Vector kernel**:
- **Zero temporary HBM allocation** ($O(1)$ peak extra memory),
- **Single HBM read + single HBM write** per tile regardless of $Q$ (up to $50\times$ HBM traffic reduction during federated server aggregation),
- **Bit-exact multi-seed linearity** (`max_abs_err = 0.0`) and FP32 machine-epsilon invertibility (`2.38e-7`).

## Verified Benchmarks (Huawei Ascend 910B4-1, CANN 8.1.RC1)

Measured on real `Ascend910B4-1` hardware via `tests/test_zo_ascendc.py`:

| Metric | Verified Result |
| :--- | :--- |
| Distribution (`n = 4,000,000`, FP32) | `mean = +0.00040`, `std = 0.99940`, `kurtosis = 3.0019`, `NaN/Inf = 0` |
| Invertibility (`+1e-3` then `-1e-3`, FP32) | `max_abs_err = 2.384e-7` |
| Multi-seed linearity (`Q = 5` fused vs sequential) | `max_abs_err = 0.000e+00` |
| Throughput (`100M` BF16, `Q = 1`) | **`5.88 ms`** (~`181.5 ms` for full `3.09B` Qwen2.5-3B) |
| Throughput (`100M` BF16, `Q = 50` server agg) | **`248.77 ms`** (~`7.69 s` for full `3.09B`, **>20× faster** than chunked `torch.randn`) |

## Repository Structure

```text
AscendZO/
├── CMakeLists.txt              # CANN 8.x ascendc_library build (SOC=Ascend910B4)
├── csrc/
│   ├── zo_philox_kernel.cpp    # Ascend C Vector UB-fused PRNG + Box-Muller + multi-seed update
│   └── zo_ascendc_binding.cpp  # PyTorch / torch_npu pybind11 extension (c10_npu stream)
├── scripts/
│   └── build.sh                # One-command build -> zo_ascendc_ext*.so
└── tests/
    └── test_zo_ascendc.py      # Distribution, invertibility, linearity, and BF16 benchmark
```

## Quick Start (Ascend 910B + CANN 8.x + PyTorch `torch_npu`)

```bash
source /path/to/ascend-toolkit/set_env.sh
export PYTHON_BIN=/path/to/python3
export SOC_VERSION=Ascend910B4

bash scripts/build.sh
PYTHONPATH="$PWD:$PYTHONPATH" "$PYTHON_BIN" -u tests/test_zo_ascendc.py
```

### Python API

```python
import torch, torch_npu
import zo_ascendc_ext

# In-place update weights[start : start + count] += sum_j coeffs[j] * z(seeds[j])
zo_ascendc_ext.apply_inplace(
    weights,       # contiguous 1D NPU tensor (float32 or bfloat16)
    seeds,         # contiguous 1D NPU int64 tensor [Q]
    coeffs,        # contiguous 1D NPU float32 tensor [Q]
    start_offset,  # int64 start index
    total_count,   # int64 number of elements
    40,            # block_dim (Vector cores on Ascend 910B4)
)
```

## License

MIT License.
