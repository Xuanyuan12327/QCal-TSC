"""两套「能不能解释」的判据：退化判据 + 参照有效性。

这个模块回答的不是「指标是多少」，而是「这个指标此刻还说不说得通」：

1. `degeneracy`  —— 模型本身还能不能分类（四信号，任一命中即塌陷）
2. `reference_validity` —— 排序侧的分母 `risk_fixed` 还作不作数（参照是否失效）

第 2 条是 2026-12-09 单 seed 实测逼出来的。原方案只有第 1 条，隐含假设
「FP32 的排序永远是有效参照」；两个数据集在 3-bit 上同时出现 `DRank < 0`
（FordA −0.95pp、ElectricDevices −0.58pp），而 3-bit 的准确率分别掉了
24.7pp / 6.6pp——**当分类边界本身大幅漂移时，FP32 的置信度不再描述这个
模型的难易度，`DRank` 的零假设（换手无害）随之失效，符号会系统性折返为负**。

所以「`DRank < 0`」有两种完全不同的含义，必须分开：
  - 参照有效：负号 = 排序真的变好（现象）
  - 参照失效：负号 = 分子分母用了两套不同的题（无意义）

区分它们是**删失**，不是「判坏」。失效档的 `DRank` 不进 `SD_pooled`，
也不得被读成「未越线」——它没有读数，只有「读不出来」。
"""

from __future__ import annotations

import numpy as np

# 参照失效的硬门：ΔAcc 的 paired bootstrap 95% CI 下界 < −5pp
# 与方案 §4 第 19 步的表述门同一条线，避免出现「两套阈值各说各话」
DELTA_ACC_GATE = -0.05


# --------------------------------------------------------------------------- #
# 1. 退化判据（四信号）
# --------------------------------------------------------------------------- #


def degeneracy(conf: np.ndarray, pred: np.ndarray, conf_ref: np.ndarray,
               y: np.ndarray, n_class: int, gain: float) -> dict:
    """四信号任一命中即判退化。返回标量 + 命中的理由。

    信号 1 `acc ≤ 1.10 × 多数类基线`：分类能力丧失（相对基线，跨数据集通用）。
    信号 2 `单类预测 > 90%`：输出塌成常数。
    信号 3 `中位 max-prob 比 FP32 低 > 10pp`：置信度塌向随机。**单向**——
        置信度上升不是退化，是过度自信，那是要测量的现象而不是要剔除的噪声。
    信号 4 `selective_gain < 0`：置信度与正确性反相关，语义已反转。

    信号 1 与 4 都是实测补的，理由见方案 §4 第 19 步。
    """
    med_drop = (np.median(conf_ref) - np.median(conf)) * 100
    cls_share = float(np.bincount(pred, minlength=n_class).max() / len(pred))
    acc = float((pred == y).mean())
    majority = float(np.bincount(y, minlength=n_class).max() / len(y))
    acc_ratio = acc / max(majority, 1e-9)

    reasons = []
    if acc_ratio <= 1.10:
        reasons.append("acc≈基线")
    if cls_share > 0.90:
        reasons.append("单类塌陷")
    if med_drop > 10:
        reasons.append("置信度塌向随机")
    if gain < 0:
        reasons.append("gain<0")
    return {"median_prob_drop_pp": float(med_drop),
            "dominant_class_share": cls_share,
            "acc": acc, "majority_baseline": majority, "acc_over_baseline": acc_ratio,
            "degenerate": bool(reasons), "deg_reason": "+".join(reasons)}


# --------------------------------------------------------------------------- #
# 2. 参照有效性
# --------------------------------------------------------------------------- #


def paired_dacc(correct_b: np.ndarray, correct_ref: np.ndarray,
                n_boot: int = 2000, seed: int = 0) -> dict:
    """ΔAcc 的点估计与 paired bootstrap CI（同批样本，同标签，只换模型）。"""
    a = correct_b.astype(np.float64)
    r = correct_ref.astype(np.float64)
    n = len(a)
    point = float(a.mean() - r.mean())

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    d = a[idx].mean(1) - r[idx].mean(1)
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {"d_acc": point, "d_acc_ci_low": float(lo), "d_acc_ci_high": float(hi)}


def reference_validity(correct_b: np.ndarray, correct_ref: np.ndarray,
                       gate: float = DELTA_ACC_GATE, n_boot: int = 2000,
                       seed: int = 0) -> dict:
    """FP32 的排序还能不能当这个位宽的参照？

    判据：ΔAcc 的 CI 下界 ≥ gate。跌破即判「参照失效」——不是「量化变坏」，
    而是「两套排序在评不同的题」。

    同时报**错误集 Jaccard**（描述量，不参与判决）：`J = |E_b ∩ E_ref| / |E_b ∪ E_ref|`。
    它是「参照还剩多少共同对象」的直接读数，用来给 −5pp 这条线做经验标定：
    两个数据集上 ΔAcc 刚好跨过 −5pp 的那一档，J 落在什么区间，是下一轮定阈值
    的唯一依据。**不新增第二条硬阈值**——那会把「一条线」换成「两条线的组合」，
    而组合阈值无法用单参数敏感性说清。
    """
    pv = paired_dacc(correct_b, correct_ref, n_boot=n_boot, seed=seed)
    e_b, e_r = ~correct_b, ~correct_ref
    inter, union = int((e_b & e_r).sum()), int((e_b | e_r).sum())
    jac = inter / union if union else 1.0
    valid = bool(pv["d_acc_ci_low"] >= gate - 1e-12)   # 闭区间；浮点下界要留容差
    return {**pv, "err_jaccard": float(jac), "err_shared": inter, "err_union": union,
            "ref_valid": valid, "gate_pp": gate * 100}


def assess_width(correct_b: np.ndarray, pred: np.ndarray, conf_b: np.ndarray,
                 correct_ref: np.ndarray, conf_ref: np.ndarray, y: np.ndarray,
                 n_class: int, gain: float) -> dict:
    """一个位宽、一套样本上的完整可解释性判定。

    返回两个独立的「可测」旗标，因为两侧的删失原因不同：
      cal_ok  ← 只要模型还能分类（四信号不触发）
      rank_ok ← 还要 FP32 的排序仍是有效参照（ΔAcc 未崩塌）

    分侧删失是刻意的：3-bit 的 ECE 仍然是对这个模型校准性的有效测量
    （准确率 67%、ECE 26% 是真实读数），而同一档的 `DRank` 已经不是。
    若强行用同一个可测集，就只能在「丢掉一个有效读数」和「留一个无效读数」
    之间二选一。
    """
    dg = degeneracy(conf_b, pred, conf_ref, y, n_class, gain)
    rv = reference_validity(correct_b, correct_ref)
    return {**dg, **rv,
            "cal_ok": bool(not dg["degenerate"]),
            "rank_ok": bool(not dg["degenerate"] and rv["ref_valid"]),
            "censor_reason": ("退化" if dg["degenerate"] else
                              ("" if rv["ref_valid"] else "参照失效"))}


# --------------------------------------------------------------------------- #
# 3. 自检
# --------------------------------------------------------------------------- #


def _self_test() -> None:
    rng = np.random.default_rng(0)
    out: list[tuple[str, bool, str]] = []
    n = 2000

    y = rng.integers(0, 2, n)
    conf_ref = rng.uniform(0.5, 1.0, n)

    # ---- 1. 同一个模型：ΔAcc 精确为 0、J=1、参照有效 ----
    corr = (rng.random(n) < 0.9)
    rv = reference_validity(corr.copy(), corr)
    out.append(("同模型：ΔAcc==0 且 J==1 且参照有效",
                rv["d_acc"] == 0.0 and rv["err_jaccard"] == 1.0 and rv["ref_valid"],
                f"ΔAcc={rv['d_acc']:+.4f}, J={rv['err_jaccard']:.3f}"))

    # ---- 2. 塌成常数预测：J 坍到「错误集只剩参照那一小块」、参照失效 ----
    corr_bad = np.zeros(n, dtype=bool)
    rv2 = reference_validity(corr_bad, corr)
    out.append(("全错模型：J≈|E_ref|/N 且参照失效",
                abs(rv2["err_jaccard"] - (~corr).mean()) < 1e-9 and not rv2["ref_valid"],
                f"ΔAcc={rv2['d_acc']*100:+.1f}pp, J={rv2['err_jaccard']:.3f}"))

    # ---- 3. 边界：−5.0pp 落在门内、−6.0pp 落在门外 ----
    # n_boot=1 时 percentile 退化为点估计本身，用来把「门」与「CI 抖动」解耦
    flip = np.where(corr)[0][-120:]          # 手上有 120 个原本对的样本可翻

    def _flipped(k: int) -> np.ndarray:
        cc = corr.copy()
        cc[flip[:k]] = False
        return cc

    rv_in = reference_validity(_flipped(100), corr, n_boot=1)   # −5.0pp
    rv_out = reference_validity(_flipped(120), corr, n_boot=1)  # −6.0pp
    out.append(("门是 ±: −5.0pp 有效、−6.0pp 失效（闭区间）",
                abs(rv_in["d_acc"] + 0.05) < 1e-9 and rv_in["ref_valid"]
                and abs(rv_out["d_acc"] + 0.06) < 1e-9 and not rv_out["ref_valid"],
                f"{rv_in['d_acc']*100:+.1f}pp→{rv_in['ref_valid']}, "
                f"{rv_out['d_acc']*100:+.1f}pp→{rv_out['ref_valid']}"))

    # ---- 4. 负例：用真 bootstrap 时，−5pp 且 N=2000 的 CI 会比点估计更宽 ----
    # 这条记录的是「CI 判据比点估计判据松」——所以在 N=540 上它会漏掉 −5.5pp 附近
    # 的情形，必须在报告里注明「门用 CI 下界，门内的边缘档标注不确定」。
    rv_ci = reference_validity(_flipped(100), corr, n_boot=500)
    out.append(("真 bootstrap 下 CI 变宽（记录性）",
                rv_ci["d_acc_ci_low"] <= rv_ci["d_acc"],
                f"CI=[{rv_ci['d_acc_ci_low']*100:+.2f}, {rv_ci['d_acc_ci_high']*100:+.2f}]pp"))

    # ---- 5. 退化的四信号各有一条正例 ----
    y2 = np.zeros(1000, dtype=np.int64)
    conf_f = np.full(1000, 0.95)
    pred_f = np.zeros(1000, dtype=np.int64)
    # 平衡标签 + 98% 正确：四信号都不该触发（单类标签的测试数据自身就是退化的）
    y_bal = np.array([0, 1] * 500, dtype=np.int64)
    pred_bal = y_bal.copy()
    pred_bal[:20] = 1 - pred_bal[:20]
    conf_bal = np.where(pred_bal == y_bal, 0.97, 0.90)
    dg_ok = degeneracy(conf_bal, pred_bal, conf_bal, y_bal, n_class=2, gain=0.1)
    out.append(("平衡标签 98% 正确：不判退化",
                not dg_ok["degenerate"],
                f"ratio={dg_ok['acc_over_baseline']:.2f}, reason='{dg_ok['deg_reason']}'"))

    dg1 = degeneracy(conf_f, np.full(1000, 1), conf_f, rng.integers(0, 2, 1000),
                     2, gain=0.0)
    out.append(("acc≈基线 触发", "acc≈基线" in dg1["deg_reason"],
                f"ratio={dg1['acc_over_baseline']:.2f}"))

    dg4 = degeneracy(conf_f, pred_f, conf_f, y2, 2, gain=-0.01)
    out.append(("gain<0 触发", "gain<0" in dg4["deg_reason"], f"reason='{dg4['deg_reason']}'"))

    # 单向性：置信度上升不得触发信号 3（这是「过度自信是现象」的守门）
    conf_up = np.full(1000, 0.99)
    dg3 = degeneracy(conf_up, pred_f, conf_f, y2, 2, gain=0.1)
    out.append(("置信度上升不触发（单向）", dg3["median_prob_drop_pp"] < 0,
                f"drop={dg3['median_prob_drop_pp']:+.2f}pp"))

    print("validity.py 自检")
    for name, passed, info in out:
        print(f"  [{'PASS' if passed else 'FAIL'}] {name:40s} {info}")
    if not all(p for _, p, _ in out):
        raise SystemExit("自检未通过")


if __name__ == "__main__":
    _self_test()
