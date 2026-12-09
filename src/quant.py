"""per-output-channel 对称权重量化（QDQ 模拟）。

设计原则
--------
1. 只量化权重，bias 保 FP32。这是 weight-only PTQ 的定义，不是简化。
2. 逐输出通道算 scale：`amax_o = max|W[o]|`。per-tensor 会被单个大通道毁掉，
   这也是 onnxruntime 对 conv 权重默认做 per-channel 的原因。
3. QDQ 模拟：先量化到整数、再反量化回浮点，然后正常 forward。
   这样不需要真的整型算子，只要 `torch.clamp(round(w/s), -qmax, qmax) * s`。
4. 两套实现（PyTorch / NumPy）必须 allclose。这不是洁癖：方案里的量化器最终要被
   ONNX Runtime 的真实 INT8 对照，如果两套实现对不上，后面所有差异都说不清是谁的。

易错点（每一条都有自检）
------------------------
- amax = 0 的通道（全零权重 / 全零卷积核）→ scale = 0 → 除零得 inf/nan。
- `round` 的银行家舍入：`torch.round` 与 `np.round` 在 .5 处行为一致（都是 round-half-even），
  但如果换成 `floor(x+0.5)` 就变成 round-half-up，两者在 0.5 边界会差 1 个量化级。
- 裁剪因子 alpha：scale 用 alpha*amax 时，超出范围的权重必须 clamp，否则反量化后
  的值会超出 alpha*amax，等于没裁。
"""

from __future__ import annotations

import numpy as np
import torch


def qmax_of(bits: int) -> int:
    """对称量化的最大整数值。2-bit -> 1, 8-bit -> 127。"""
    if bits < 2:
        raise ValueError(f"bits 必须 >= 2，收到 {bits}")
    return 2 ** (bits - 1) - 1


# --------------------------------------------------------------------------- #
# 实现 1：PyTorch（主线用这个，因为训练/推理都在 torch 里）
# --------------------------------------------------------------------------- #
def quantize_per_channel_torch(w: torch.Tensor, bits: int, alpha: float | torch.Tensor = 1.0) -> torch.Tensor:
    """逐输出通道对称量化 + 反量化。w: [out, ...]，按 dim 0 分通道。

    alpha 可以是标量，也可以是 [out, 1, 1] 形状的逐通道裁剪因子。
    """
    qmax = qmax_of(bits)
    reduce_dims = tuple(range(1, w.dim()))
    amax = w.abs().amax(dim=reduce_dims, keepdim=True) * alpha
    scale = amax / qmax
    # 全零通道保护：scale=0 会让 w/scale 变成 inf，round 之后是 nan
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    q = torch.clamp(torch.round(w / scale), -qmax, qmax)
    return q * scale


# --------------------------------------------------------------------------- #
# 实现 2：NumPy（对拍用，也是以后写 C++ 推理时的参考实现）
# --------------------------------------------------------------------------- #
def quantize_per_channel_numpy(w: np.ndarray, bits: int, alpha: float = 1.0) -> np.ndarray:
    qmax = qmax_of(bits)
    reduce_axes = tuple(range(1, w.ndim))
    amax = np.abs(w).max(axis=reduce_axes, keepdims=True) * alpha
    scale = amax / qmax
    scale = np.where(scale > 0, scale, 1.0)
    q = np.clip(np.round(w / scale), -qmax, qmax)
    return q * scale


# --------------------------------------------------------------------------- #
# 逐通道 MSE 最优裁剪因子
# --------------------------------------------------------------------------- #
def best_alpha_per_channel_torch(
    w: torch.Tensor,
    bits: int,
    grid: tuple[float, float, float] = (0.60, 1.00, 0.02),
) -> torch.Tensor:
    """逐输出通道搜使 ||W[o] - W_dq[o]||_2 最小的裁剪因子 alpha。

    返回 [out, 1, ...] 形状，可直接传给 quantize_per_channel_torch。

    为什么值得做：MinMax 的 scale 被单通道里的离群权重撑大，绝大多数权重只用到
    少数几个量化级。裁掉离群点换取更细的分辨率，通常比"加比特"便宜。
    """
    lo, hi, step = grid
    n = int(round((hi - lo) / step)) + 1
    alphas = torch.linspace(lo, hi, n)
    reduce_dims = tuple(range(1, w.dim()))
    best_err = torch.full((w.shape[0],), float("inf"))
    best_alpha = torch.ones(w.shape[0])

    for a in alphas:
        w_dq = quantize_per_channel_torch(w, bits, float(a))
        err = ((w - w_dq) ** 2).sum(dim=reduce_dims)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_alpha = torch.where(better, torch.full_like(best_alpha, float(a)), best_alpha)

    return best_alpha.view(-1, *([1] * len(reduce_dims)))


# --------------------------------------------------------------------------- #
# 自检：正例 + 负例，缺一不可
# --------------------------------------------------------------------------- #
def _self_test() -> None:
    torch.manual_seed(0)
    results: list[tuple[str, bool, str]] = []

    # ---- 1. torch 与 numpy 必须 allclose ----
    w = torch.randn(8, 4, 5) * 0.3
    for bits in (8, 6, 4, 3, 2):
        tq = quantize_per_channel_torch(w, bits).numpy()
        nq = quantize_per_channel_numpy(w.numpy(), bits)
        d = np.abs(tq - nq).max()
        results.append((f"torch/numpy allclose @{bits}bit", d < 1e-6, f"max|Δ|={d:.2e}"))

    # ---- 2. 8-bit 的相对误差应远小于 2-bit（单调性） ----
    rel = {}
    for bits in (8, 4, 2):
        w_dq = quantize_per_channel_torch(w, bits)
        rel[bits] = ((w - w_dq).norm() / w.norm()).item()
    ok = rel[8] < rel[4] < rel[2]
    results.append(("量化误差随位宽单调上升", ok,
                    f"8bit={rel[8]:.4f} < 4bit={rel[4]:.4f} < 2bit={rel[2]:.4f}"))

    # ---- 3. 负例：把 round 换成 floor(x+0.5) 必须被抓出来 ----
    # 注意：随机高斯权重几乎不可能落在浮点 .5 边界上（概率 ~0），
    # 直接拿随机权重做这个测试会「通过」但什么也没验证。所以必须人工构造 .5 边界：
    # 让 scale 恰为 1（amax == qmax），则 w 本身的小数部分就是待舍入的部分。
    bits, qmax = 3, qmax_of(3)
    w_edge = torch.tensor([[[0.5, 1.5, 2.5, 3.0]]])      # amax=3=qmax -> scale=1
    scale_edge = w_edge.abs().amax(dim=(1, 2), keepdim=True) / qmax
    correct_q = torch.clamp(torch.round(w_edge / scale_edge), -qmax, qmax)
    buggy_q = torch.clamp(torch.floor(w_edge / scale_edge + 0.5), -qmax, qmax)
    n_diff = int((correct_q != buggy_q).sum())
    results.append(("负例：round-half-up 被检出", n_diff == 2,
                    f"{n_diff} 个 .5 边界元素被舍到不同侧（期望 2）"))

    # ---- 4. 负例：per-tensor 量化必须比 per-channel 差 ----
    # per-channel 是 per-tensor 的松弛下界（每通道独立最小化），所以误差必然 <= 。
    # 阈值定 1.5 而不是 3：这里只要求「显著」，不要求某个具体倍数。
    w_asym = torch.randn(16, 3, 5)
    w_asym[0] *= 50.0                      # 一个大通道
    pc = quantize_per_channel_torch(w_asym, 4)
    amax_all = w_asym.abs().amax()
    s = amax_all / qmax_of(4)
    pt = torch.clamp(torch.round(w_asym / s), -qmax_of(4), qmax_of(4)) * s
    e_pc, e_pt = (w_asym - pc).norm(), (w_asym - pt).norm()
    results.append(("负例：per-tensor 误差显著更大", e_pt > e_pc * 1.5,
                    f"per-channel={e_pc:.2f} vs per-tensor={e_pt:.2f} ({e_pt/e_pc:.1f}×)"))

    # ---- 5. 全零通道不得产生 nan ----
    w_zero = torch.randn(4, 3, 5)
    w_zero[2] = 0.0
    out = quantize_per_channel_torch(w_zero, 2)
    ok = bool(torch.isfinite(out).all()) and float(out[2].abs().max()) == 0.0
    results.append(("全零通道不产生 nan", ok, f"通道 2 max|w_dq|={float(out[2].abs().max()):.1e}"))

    # ---- 6. 裁剪 alpha<1 必须真的裁到 ----
    w_c = torch.randn(6, 3, 5)
    out_a = quantize_per_channel_torch(w_c, 4, alpha=0.7)
    amax_o = w_c.abs().amax(dim=(1, 2), keepdim=True)
    over = (out_a.abs() > 0.7 * amax_o + 1e-6).sum().item()
    results.append(("alpha 裁剪后无值超出 alpha*amax", over == 0, f"越界元素 {over} 个"))

    # ---- 7. best_alpha 的 MSE 必须不劣于 alpha=1 ----
    w_m = torch.randn(6, 3, 5) * 0.2
    w_m[1, 1, 2] = 2.0                     # 人为放一个离群点
    a_opt = best_alpha_per_channel_torch(w_m, 3)
    mse_minmax = ((w_m - quantize_per_channel_torch(w_m, 3)) ** 2).sum().item()
    mse_clip = ((w_m - quantize_per_channel_torch(w_m, 3, a_opt)) ** 2).sum().item()
    results.append(("MSE-clip 不劣于 MinMax", mse_clip <= mse_minmax * 1.0001,
                    f"MinMax={mse_minmax:.5f} vs clip={mse_clip:.5f}"))

    print("quant.py 自检")
    for name, passed, info in results:
        print(f"  [{'PASS' if passed else 'FAIL'}] {name:38s} {info}")
    if not all(p for _, p, _ in results):
        raise SystemExit("自检未通过")


if __name__ == "__main__":
    _self_test()
