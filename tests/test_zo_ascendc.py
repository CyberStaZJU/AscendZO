import time
import torch
import torch_npu
import zo_ascendc_ext


def main():
    dev = torch.device("npu:4")
    torch.npu.set_device(dev)

    # 1. Distribution quality test (4M elements, FP32)
    n = 4_000_000
    w = torch.zeros(n, device=dev, dtype=torch.float32)
    seeds = torch.tensor([12345], device=dev, dtype=torch.int64)
    coeffs = torch.tensor([1.0], device=dev, dtype=torch.float32)
    zo_ascendc_ext.apply_inplace(w, seeds, coeffs, 0, n, 40)
    torch.npu.synchronize()

    w_cpu = w.cpu()
    mean = float(w_cpu.mean())
    std = float(w_cpu.std())
    kurt = float(((w_cpu - mean) ** 4).mean() / (std ** 4))
    has_bad = bool(torch.isnan(w_cpu).any() or torch.isinf(w_cpu).any())
    print(f"[DIST] n={n} mean={mean:+.5f} std={std:.5f} kurtosis={kurt:.4f} nan_inf={has_bad}")
    assert not has_bad, "Found NaN/Inf!"
    assert abs(mean) < 0.01 and abs(std - 1.0) < 0.01 and abs(kurt - 3.0) < 0.05, "Distribution check failed!"

    # 2. Invertibility (+eps then -eps restores weights)
    orig = torch.randn(1_000_000, device=dev, dtype=torch.float32)
    w2 = orig.clone()
    zo_ascendc_ext.apply_inplace(
        w2,
        torch.tensor([987654321], device=dev, dtype=torch.int64),
        torch.tensor([1e-3], device=dev, dtype=torch.float32),
        1000, 500_000, 40,
    )
    zo_ascendc_ext.apply_inplace(
        w2,
        torch.tensor([987654321], device=dev, dtype=torch.int64),
        torch.tensor([-1e-3], device=dev, dtype=torch.float32),
        1000, 500_000, 40,
    )
    torch.npu.synchronize()
    max_err = float((w2 - orig).abs().max().item())
    print(f"[INVERT] max_abs_err={max_err:.3e}")
    assert max_err < 1e-6, f"Invertibility failed: {max_err}"

    # 3. Multi-seed linearity (Q=5 fused vs 5 sequential calls)
    w_fused = torch.zeros(500_000, device=dev, dtype=torch.float32)
    w_seq = torch.zeros(500_000, device=dev, dtype=torch.float32)
    s_list = [11, 22, 33, 44, 55]
    c_list = [0.2, -0.5, 0.3, 0.1, -0.4]
    zo_ascendc_ext.apply_inplace(
        w_fused,
        torch.tensor(s_list, device=dev, dtype=torch.int64),
        torch.tensor(c_list, device=dev, dtype=torch.float32),
        0, 500_000, 40,
    )
    for s, c in zip(s_list, c_list):
        zo_ascendc_ext.apply_inplace(
            w_seq,
            torch.tensor([s], device=dev, dtype=torch.int64),
            torch.tensor([c], device=dev, dtype=torch.float32),
            0, 500_000, 40,
        )
    torch.npu.synchronize()
    lin_err = float((w_fused - w_seq).abs().max().item())
    print(f"[LINEARITY] Q=5 max_abs_err={lin_err:.3e}")
    assert lin_err < 1e-5, f"Linearity failed: {lin_err}"

    # 4. apply_weighted (HiSo) exactness check (add=False and add=True)
    cw = torch.linspace(0.5, 2.5, 500_000, device=dev, dtype=torch.float32)
    w_ref = w_fused * cw
    w_w0 = torch.full((500_000,), 99.0, device=dev, dtype=torch.float32)
    zo_ascendc_ext.apply_weighted(
        w_w0, cw,
        torch.tensor(s_list, device=dev, dtype=torch.int64),
        torch.tensor(c_list, device=dev, dtype=torch.float32),
        0, 500_000, False, 40,
    )
    w_w1 = torch.ones(500_000, device=dev, dtype=torch.float32)
    zo_ascendc_ext.apply_weighted(
        w_w1, cw,
        torch.tensor(s_list, device=dev, dtype=torch.int64),
        torch.tensor(c_list, device=dev, dtype=torch.float32),
        0, 500_000, True, 40,
    )
    torch.npu.synchronize()
    err_w0 = float((w_w0 - w_ref).abs().max().item())
    err_w1 = float((w_w1 - (1.0 + w_ref)).abs().max().item())
    print(f"[WEIGHTED] add=False max_err={err_w0:.3e} | add=True max_err={err_w1:.3e}")
    assert err_w0 < 1e-5 and err_w1 < 1e-5, f"apply_weighted failed: {err_w0}, {err_w1}"

    # 5. BF16 speed benchmark (100M params, Q=1 and Q=50 -> extrapolate to 3.09B Qwen)
    nb = 100_000_000
    wb = torch.zeros(nb, device=dev, dtype=torch.bfloat16)
    s1 = torch.tensor([42], device=dev, dtype=torch.int64)
    c1 = torch.tensor([1e-3], device=dev, dtype=torch.float32)
    s50 = torch.arange(1, 51, device=dev, dtype=torch.int64)
    c50 = torch.full((50,), 1e-4, device=dev, dtype=torch.float32)

    # Warmup
    zo_ascendc_ext.apply_inplace(wb, s1, c1, 0, nb, 40)
    torch.npu.synchronize()

    t0 = time.perf_counter()
    for _ in range(10):
        zo_ascendc_ext.apply_inplace(wb, s1, c1, 0, nb, 40)
    torch.npu.synchronize()
    ms_q1 = (time.perf_counter() - t0) / 10 * 1000.0

    t0 = time.perf_counter()
    for _ in range(5):
        zo_ascendc_ext.apply_inplace(wb, s50, c50, 0, nb, 40)
    torch.npu.synchronize()
    ms_q50 = (time.perf_counter() - t0) / 5 * 1000.0

    print(f"[BENCH BF16 100M] Q=1: {ms_q1:.2f} ms (3.09B est: {ms_q1*30.9:.1f} ms) | Q=50: {ms_q50:.2f} ms (3.09B est: {ms_q50*30.9:.1f} ms)")
    print("ALL_ASCENDC_TESTS_PASSED")


if __name__ == "__main__":
    main()
