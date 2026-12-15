#include <torch/extension.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <cstdint>

extern "C" {
void launch_zo_apply_fp32(
    uint32_t blockDim, void* stream,
    void* weights, void* seeds, void* coeffs,
    int64_t startOffset, int64_t totalCount, int32_t qTerms);

void launch_zo_apply_bf16(
    uint32_t blockDim, void* stream,
    void* weights, void* seeds, void* coeffs,
    int64_t startOffset, int64_t totalCount, int32_t qTerms);

void launch_zo_apply_weighted_fp32(
    uint32_t blockDim, void* stream,
    void* out, void* coordWeights, void* seeds, void* coeffs,
    int64_t startOffset, int64_t totalCount, int32_t qTerms, int32_t addFlag);

void launch_zo_apply_weighted_bf16(
    uint32_t blockDim, void* stream,
    void* out, void* coordWeights, void* seeds, void* coeffs,
    int64_t startOffset, int64_t totalCount, int32_t qTerms, int32_t addFlag);
}

void zo_apply_inplace(
    torch::Tensor weights,
    torch::Tensor seeds,
    torch::Tensor coeffs,
    int64_t start_offset,
    int64_t total_count,
    int32_t block_dim = 40) {
    TORCH_CHECK(weights.is_contiguous(), "weights must be contiguous");
    TORCH_CHECK(seeds.is_contiguous() && seeds.scalar_type() == torch::kInt64, "seeds must be contiguous int64");
    TORCH_CHECK(coeffs.is_contiguous() && coeffs.scalar_type() == torch::kFloat32, "coeffs must be contiguous float32");
    TORCH_CHECK(seeds.numel() == coeffs.numel(), "seeds and coeffs length mismatch");
    TORCH_CHECK(start_offset >= 0 && total_count >= 0 && start_offset + total_count <= weights.numel(),
                "slice [start_offset, start_offset + total_count) out of range");

    int32_t q = static_cast<int32_t>(seeds.numel());
    if (q == 0 || total_count == 0) {
        return;
    }
    auto stream = c10_npu::getCurrentNPUStream().stream();
    if (weights.scalar_type() == torch::kFloat32) {
        launch_zo_apply_fp32(
            static_cast<uint32_t>(block_dim), stream,
            weights.data_ptr(), seeds.data_ptr(), coeffs.data_ptr(),
            start_offset, total_count, q);
    } else if (weights.scalar_type() == torch::kBFloat16) {
        launch_zo_apply_bf16(
            static_cast<uint32_t>(block_dim), stream,
            weights.data_ptr(), seeds.data_ptr(), coeffs.data_ptr(),
            start_offset, total_count, q);
    } else {
        TORCH_CHECK(false, "zo_apply_inplace only supports float32 and bfloat16");
    }
}

void zo_apply_weighted(
    torch::Tensor out,
    torch::Tensor coord_weights,
    torch::Tensor seeds,
    torch::Tensor coeffs,
    int64_t start_offset,
    int64_t total_count,
    bool add = true,
    int32_t block_dim = 40) {
    TORCH_CHECK(out.is_contiguous(), "out must be contiguous");
    TORCH_CHECK(coord_weights.is_contiguous() && coord_weights.scalar_type() == torch::kFloat32,
                "coord_weights must be contiguous float32");
    TORCH_CHECK(seeds.is_contiguous() && seeds.scalar_type() == torch::kInt64, "seeds must be contiguous int64");
    TORCH_CHECK(coeffs.is_contiguous() && coeffs.scalar_type() == torch::kFloat32, "coeffs must be contiguous float32");
    TORCH_CHECK(seeds.numel() == coeffs.numel(), "seeds and coeffs length mismatch");
    TORCH_CHECK(start_offset >= 0 && total_count >= 0 && start_offset + total_count <= out.numel() &&
                start_offset + total_count <= coord_weights.numel(),
                "slice out of range");

    int32_t q = static_cast<int32_t>(seeds.numel());
    if (q == 0 || total_count == 0) {
        return;
    }
    auto stream = c10_npu::getCurrentNPUStream().stream();
    int32_t add_flag = add ? 1 : 0;
    if (out.scalar_type() == torch::kFloat32) {
        launch_zo_apply_weighted_fp32(
            static_cast<uint32_t>(block_dim), stream,
            out.data_ptr(), coord_weights.data_ptr(), seeds.data_ptr(), coeffs.data_ptr(),
            start_offset, total_count, q, add_flag);
    } else if (out.scalar_type() == torch::kBFloat16) {
        launch_zo_apply_weighted_bf16(
            static_cast<uint32_t>(block_dim), stream,
            out.data_ptr(), coord_weights.data_ptr(), seeds.data_ptr(), coeffs.data_ptr(),
            start_offset, total_count, q, add_flag);
    } else {
        TORCH_CHECK(false, "zo_apply_weighted only supports float32 and bfloat16");
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("apply_inplace", &zo_apply_inplace, "Fused Ascend C ZO stateless Gaussian perturbation",
          py::arg("weights"), py::arg("seeds"), py::arg("coeffs"),
          py::arg("start_offset"), py::arg("total_count"), py::arg("block_dim") = 40);
    m.def("apply_weighted", &zo_apply_weighted, "Fused Ascend C ZO coordinate-weighted perturbation (HiSo)",
          py::arg("out"), py::arg("coord_weights"), py::arg("seeds"), py::arg("coeffs"),
          py::arg("start_offset"), py::arg("total_count"), py::arg("add") = true, py::arg("block_dim") = 40);
}
