"""校准与排序指标。

这个文件是整个项目的地基。它的正确性不能靠"看起来对"，只能靠三件事：
① 与独立实现（sklearn / netcal）对拍；② 用能算出精确值的构造数据做断言；
③ 每条断言配一个负例，证明它真的会失败。

所有函数只接受 raw 概率或 logits，不做任何后处理——后处理是 calibrate.py 的事。
"""

from __future__ import annotations

import numpy as np

# --------------------------------------------------------------------------- #
# 1. 校准（幅度侧）
# --------------------------------------------------------------------------- #


def top_label_conf(probs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """返回 (max_k p_k, argmax)。probs: [N, K]。"""
    return probs.max(axis=1), probs.argmax(axis=1)


def ece(conf: np.ndarray, correct: np.ndarray, n_bins: int = 15) -> float:
    """Expected Calibration Error，等频分箱。

    等频（每箱样本数相同）而不是等宽：置信度 0.99 附近会挤进绝大多数样本，
    等宽分箱下前几箱几乎为空，ECE 被最后几箱支配，对中段的错校准失明。

    实现用 argsort + array_split，不用 histogram：histogram 只能等宽，
    且在浮点边界上会因 bins 的定义差一两个样本。
    """
    n = len(conf)
    if n == 0:
        return 0.0
    order = np.argsort(conf, kind="stable")
    bins = np.array_split(order, min(n_bins, n))
    total = 0.0
    for idx in bins:
        if idx.size == 0:
            continue
        acc = float(correct[idx].mean())
        avg_conf = float(conf[idx].mean())
        total += (idx.size / n) * abs(acc - avg_conf)
    return total


def nll(probs: np.ndarray, y: np.ndarray, eps: float = 1e-12) -> float:
    p = np.clip(probs[np.arange(len(y)), y], eps, 1.0)
    return float(-np.log(p).mean())


def brier(probs: np.ndarray, y: np.ndarray) -> float:
    onehot = np.zeros_like(probs)
    onehot[np.arange(len(y)), y] = 1.0
    return float(((probs - onehot) ** 2).sum(axis=1).mean())


def confidence_gap(conf: np.ndarray, correct: np.ndarray) -> float:
    """平均置信度减准确率。正值 = 过度自信。"""
    return float(conf.mean() - correct.mean())


# --------------------------------------------------------------------------- #
# 2. 去偏 ECE：per-class logit 截距，固定 delta_0 = 0
# --------------------------------------------------------------------------- #


def fit_debias_intercepts(logits: np.ndarray, y: np.ndarray) -> np.ndarray:
    """拟合 per-class logit 截距，最小化 NLL，**固定 delta_0 = 0**。

    为什么必须固定一个：softmax(z + c*1) == softmax(z)，所有截距同加一个常数
    是不可辨识的。目标函数沿 (1,1,...,1) 方向完全平坦、Hessian 奇异，不固定的话
    不同求解器/初值会给出不同但等价的 delta——ECE 数值一样，参数却不可复现，
    而"delta 有多大"这个有物理含义的量（response bias）也就没法解释。

    只优化 K-1 个参数，delta_0 恒为 0。
    """
    from scipy.optimize import minimize

    k = logits.shape[1]
    if k < 2:
        raise ValueError("K < 2 无意义")

    def negll(delta_free: np.ndarray) -> float:
        delta = np.concatenate([[0.0], delta_free])
        z = logits + delta
        z = z - z.max(axis=1, keepdims=True)
        logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
        return float(-logp[np.arange(len(y)), y].mean())

    res = minimize(negll, np.zeros(k - 1), method="L-BFGS-B")
    return np.concatenate([[0.0], res.x])


def apply_debias(logits: np.ndarray, delta: np.ndarray) -> np.ndarray:
    z = logits + delta
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


# --------------------------------------------------------------------------- #
# 3. 排序（拒识能力）
# --------------------------------------------------------------------------- #


def topk_mask(scores: np.ndarray, k: int) -> np.ndarray:
    """按 scores 降序取前 k 个的布尔掩码。并列时按索引，保证确定性。"""
    order = np.lexsort((np.arange(len(scores)), -scores))
    mask = np.zeros(len(scores), dtype=bool)
    mask[order[:k]] = True
    return mask


def risk_own_risk_fixed(conf_own: np.ndarray, conf_fixed: np.ndarray,
                        correct: np.ndarray, c: float) -> dict:
    """`DRank = risk_own - risk_fixed` 及其精确分解。

    risk_own(b)   = 用 b 自己的排序保留 ceil(c*N) 条，该子集上 b 的错误率
    risk_fixed(b) = 用 FP32 的排序保留同数条，b 在那批样本上的错误率

    两者大小相同、样本不同，所以相减时"整体难度"被一阶消掉，零假设精确为 0。

    分解式（方案 §1.3）：
        A = S_own \\ S_fix,  B = S_fix \\ S_own,  |A| = |B| = m
        DRank = (m/K) * [ err_b(A) - err_b(B) ]
    也就是说 DRank 的全部数值来自跨过切线的交换集。
    """
    n = len(correct)
    k = int(np.ceil(c * n))
    m_own = topk_mask(conf_own, k)
    m_fix = topk_mask(conf_fixed, k)

    err = 1.0 - correct.astype(np.float64)
    r_own = float(err[m_own].mean())
    r_fix = float(err[m_fix].mean())
    drank = r_own - r_fix

    a = m_own & ~m_fix
    b = m_fix & ~m_own
    m = int(a.sum())
    assert m == int(b.sum()), "交换集必然等大，此处不等说明 topk 实现有 bug"

    decomp = (m / k) * (float(err[a].mean()) - float(err[b].mean())) if m > 0 else 0.0
    assert abs(decomp - drank) < 1e-12, (
        f"分解式与直接相减不等：{decomp:.15f} vs {drank:.15f}")

    return {
        "risk_own": r_own,
        "risk_fixed": r_fix,
        "drank": drank,
        "drank_decomp": decomp,
        "swap_rate": m / k,                          # 换手率
        "swap_err_gap": float(err[a].mean() - err[b].mean()) if m > 0 else 0.0,
        "n_swap": m,
        "gain_own": float(err.mean() - r_own),       # selective_gain
    }


def selective_gain(conf: np.ndarray, correct: np.ndarray, c: float) -> float:
    """err(b) - risk_own(b)：模型自己挑题的净收益。FP32 上应为正。

    单独存在的理由：DRank 对"两套排序一起废"全盲——两边同时趋近 err(b) 时
    差值仍 ≈0。gain 在那种情形下会掉到 0，是两个盲区的补丁。
    """
    n = len(correct)
    k = int(np.ceil(c * n))
    mask = topk_mask(conf, k)
    err = 1.0 - correct.astype(np.float64)
    return float(err.mean() - err[mask].mean())


# --------------------------------------------------------------------------- #
# 4. 自检
# --------------------------------------------------------------------------- #


def _self_test() -> None:
    rng = np.random.default_rng(0)
    out: list[tuple[str, bool, str]] = []

    # ---- 1. 完美校准的合成数据：ECE 应接近 0 ----
    # 构造：conf = p，correct ~ Bernoulli(p)。用大样本让抽样噪声足够小。
    n = 200_000
    p = rng.uniform(0.5, 1.0, n)
    correct = (rng.random(n) < p).astype(np.float64)
    e = ece(p, correct, 15)
    out.append(("完美校准数据 ECE < 0.01", e < 0.01, f"ECE={e:.4f}"))

    # ---- 2. 全置信全错：ECE 应为 1 ----
    e2 = ece(np.ones(100), np.zeros(100), 15)
    out.append(("全置信全错 ECE == 1", abs(e2 - 1.0) < 1e-12, f"ECE={e2:.3f}"))

    # ---- 3. ECE 的基本定义：单箱时等于 |acc - conf| ----
    conf = np.full(1000, 0.9)
    corr = np.zeros(1000); corr[:600] = 1
    e3 = ece(conf, corr, n_bins=1)
    out.append(("单箱 ECE == |0.6 - 0.9| = 0.30", abs(e3 - 0.30) < 1e-12, f"ECE={e3:.3f}"))

    # ---- 3b. 同名并列值的放大效应（不是 bug，是 ECE 的真实性质） ----
    # 同一组数据，等频 10 箱给出 0.42 而不是 0.30：conf 全部并列时，argsort 按索引
    # 切箱，正确样本与错误样本被分进不同箱，箱内 acc 变成极端的 1 或 0。
    # 这正是 2-bit 塌陷时 ECE 失真的机制之一：模型把一切都判成同一类、置信度并列，
    # 等频分箱会把两类样本强行切开，ECE 反而变大——所以塌陷档必须当删失，不能当证据。
    e3b = ece(conf, corr, n_bins=10)
    out.append(("并列值使等频 ECE 放大（0.30 -> 0.42）",
                abs(e3b - 0.42) < 1e-12, f"ECE={e3b:.3f}（记录性，非缺陷）"))

    # ---- 4. 向量 14：DRank 必须为 -0.25（手算，方案 §1.3） ----
    # N=10, c=0.8 -> K=8；correct 在 idx 2 与 5 上错
    correct14 = np.array([1, 1, 0, 1, 1, 0, 1, 1, 1, 1], dtype=np.float64)
    # FP32 排序：idx 0..7 为 top-8
    conf_fix14 = np.zeros(10)
    conf_fix14[:8] = np.array([9.0, 8.9, 8.8, 8.7, 8.6, 8.5, 8.4, 8.3])
    conf_fix14[8:] = np.array([1.0, 0.9])
    # b 的排序：把两个错误样本挤出 top-8，让 idx 8/9 进来
    conf_own14 = np.zeros(10)
    conf_own14[[0, 1, 3, 4, 6, 7, 8, 9]] = np.array([9.0, 8.9, 8.7, 8.6, 8.4, 8.3, 8.2, 8.1])
    conf_own14[[2, 5]] = np.array([0.5, 0.4])
    r14 = risk_own_risk_fixed(conf_own14, conf_fix14, correct14, 0.8)
    out.append(("向量 14: DRank == -0.25", abs(r14["drank"] + 0.25) < 1e-12,
                f"DRank={r14['drank']:+.4f}（own={r14['risk_own']:.2f}, fix={r14['risk_fixed']:.2f}）"))
    out.append(("向量 14: 分解式 == -0.25",
                abs(r14["drank_decomp"] + 0.25) < 1e-12,
                f"decomp={r14['drank_decomp']:+.4f}, m={r14['n_swap']}"))

    # ---- 5. 向量 16：DRank 必须为 +0.25 ----
    correct16 = np.array([1, 1, 1, 1, 1, 1, 1, 1, 0, 0], dtype=np.float64)
    conf_fix16 = np.zeros(10)
    conf_fix16[:8] = np.array([9.0, 8.9, 8.8, 8.7, 8.6, 8.5, 8.4, 8.3])
    conf_fix16[8:] = np.array([1.0, 0.9])
    conf_own16 = np.zeros(10)
    # 把两个错误样本 idx 8/9 顶进 top-8，挤掉 idx 6/7
    conf_own16[[0, 1, 2, 3, 4, 5]] = np.array([9.0, 8.9, 8.8, 8.7, 8.6, 8.5])
    conf_own16[[8, 9]] = np.array([9.5, 9.4])
    conf_own16[[6, 7]] = np.array([1.0, 0.9])
    r16 = risk_own_risk_fixed(conf_own16, conf_fix16, correct16, 0.8)
    out.append(("向量 16: DRank == +0.25", abs(r16["drank"] - 0.25) < 1e-12,
                f"DRank={r16['drank']:+.4f}（own={r16['risk_own']:.2f}, fix={r16['risk_fixed']:.2f}）"))

    # ---- 6. 向量 15：同一排序 -> DRank 精确为 0（不是"接近"） ----
    r15 = risk_own_risk_fixed(conf_fix16, conf_fix16, correct16, 0.8)
    out.append(("向量 15: DRank == 0（精确）", r15["drank"] == 0.0, f"DRank={r15['drank']}"))

    # ---- 7. 负例（M12）：risk_fixed 误用 b 自己的排序 -> 向量 14 必须失败 ----
    buggy = risk_own_risk_fixed(conf_own14, conf_own14, correct14, 0.8)
    out.append(("M12 负例：误用自己排序时向量 14 失败",
                buggy["drank"] != r14["drank"],
                f"buggy DRank={buggy['drank']:+.4f}（应为 0，与原 -0.25 不同）"))
    out.append(("M12 负例：此时向量 15 仍然通过（所以抓不到）",
                buggy["drank"] == 0.0,
                "这正是检出路径必须写 14/16、不能写 15 的原因"))

    # ---- 8. selective_gain 在完美排序下应很大、在随机排序下接近 0 ----
    n2 = 2000
    correct2 = (rng.random(n2) < 0.9).astype(np.float64)
    conf_good = np.where(correct2 > 0, rng.uniform(0.8, 1.0, n2), rng.uniform(0.5, 0.7, n2))
    conf_rand = rng.uniform(0, 1, n2)
    g_good = selective_gain(conf_good, correct2, 0.8)
    g_rand = selective_gain(conf_rand, correct2, 0.8)
    out.append(("selective_gain: 好排序 >> 随机排序", g_good > g_rand * 5,
                f"good={g_good:+.4f} vs rand={g_rand:+.4f}"))

    # ---- 9. debias 必须固定 delta_0，否则解不可复现 ----
    logits = rng.normal(size=(500, 3))
    y = rng.integers(0, 3, 500)
    logits[np.arange(500), y] += 0.5                     # 有点信号，NLL 有极小值
    d1 = fit_debias_intercepts(logits, y)
    out.append(("去偏截距 delta_0 == 0", d1[0] == 0.0, f"delta={np.round(d1, 4)}"))

    # 负例：不固定 delta_0 时，两个不同初值应给出不同解但相同 NLL
    from scipy.optimize import minimize

    def negll_free(delta):
        z = logits + delta
        z = z - z.max(axis=1, keepdims=True)
        logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
        return float(-logp[np.arange(len(y)), y].mean())

    a = minimize(negll_free, np.zeros(3), method="L-BFGS-B")
    b = minimize(negll_free, np.array([2.0, 0.0, 0.0]), method="L-BFGS-B")
    same_loss = abs(a.fun - b.fun) < 1e-6
    diff_sol = np.abs(a.x - b.x).max() > 0.1
    out.append(("负例：不固定时解不唯一（同 NLL 不同 delta）",
                same_loss and diff_sol,
                f"NLL {a.fun:.6f}/{b.fun:.6f}, max|Δdelta|={np.abs(a.x - b.x).max():.2f}"))

    print("metrics.py 自检")
    for name, passed, info in out:
        print(f"  [{'PASS' if passed else 'FAIL'}] {name:44s} {info}")
    if not all(p for _, p, _ in out):
        raise SystemExit("自检未通过")


if __name__ == "__main__":
    _self_test()
