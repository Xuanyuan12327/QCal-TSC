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
# 3. 噪声地板与边界求解（方案 §1.4）
# --------------------------------------------------------------------------- #

# 相关度地板：低于它的差异没有工程含义（N=1320、c=0.8 时约 2.6 条样本）。
# **与 N 无关**——随 N 变的是抽样噪声，由 `2×se_pp` 承担。
DEFAULT_FLOOR_PP = 0.2

# 相关度地板的敏感性网格。**第三个被扫的参数**（前两个是 `k` 与 seed 数）。
# 为什么必须扫：`b_fail` 取「越线的最高位宽」，而最高位宽恰好是效应最小的那一档，
# 于是地板的十分位就能把 `b_cal` 从 8 推到 4（见 `results/slice_electricdevices_test`）。
# 一个常数决定结论，就是把结论交给阈值——这正是 `k` 扫描要防的事，地板同理。
FLOOR_SWEEP_PP = (0.2, 0.5, 1.0, 2.0)


def sesoi(sd_pp: float | None, se_pp: float | None,
          floor_pp: float = DEFAULT_FLOOR_PP) -> float:
    """三层地板逐档取 `max`（单位 pp）。方案 §1.4 的 `SESOI_side(b)`。

    | 项 | 管什么 | 何时可估 |
    |---|---|---|
    | `2 × sd_pp` | **训练噪声**：换初始化/数据顺序，这个位宽的 `D` 漂多少 | 10 seeds 后 |
    | `2 × se_pp` | **抽样噪声**：同批评估样本上的重采样抖动 | 任何时候 |
    | `floor_pp` | **相关度地板**：低到没有工程含义 | 常数 |

    **必须逐档 `max`，不能用 `median_b`。**FordA 的 8/6-bit 的 `SE` 很小，
    三档中位数会落到 `0.2pp` 以下，`z(4-bit)` 因此虚高，`b_rank` 会留在 5——
    门槛被「没效应的档」投了票。逐档取 max 让每一档只受自己那份噪声约束。

    ⚠️ **不要把「8/6-bit 的 `SE≈0`」解释成「因为 `DRank≈0`」**——那是旧版
    `paired_se_drank` 的估计量假象（掩码固定时 `m_own ≡ m_fix`，两次求和之差
    恒为 0）。重选 top-k 之后这两档的真实 SE 是 0.09 / 0.12pp 量级，被
    `0.2pp` 相关度地板吸收。**结论不变，但解释必须换**：不是「没效应所以没噪声」，
    而是「有噪声，只是小于相关度地板」。

    `sd_pp=None` 表示还没有 10-seed 结果（单 seed 探索阶段），此时只剩两层。
    这不是「地板更松」而是「有一层还没测」，报告须标注。
    """
    parts = [float(floor_pp)]
    if se_pp is not None and np.isfinite(se_pp):
        parts.append(2.0 * float(se_pp))
    if sd_pp is not None and np.isfinite(sd_pp):
        parts.append(2.0 * float(sd_pp))
    return float(max(parts))


def width_boundary(bits, d_pp, se_pp, measurable, degenerate,
                   sd_pp=None, k: float = 1.0,
                   floor_pp: float = DEFAULT_FLOOR_PP) -> dict:
    """解出 `b_fail / b_deg / b_upper / b_usable`。方案 §1.2 的定义落地。

    参数都是**按位宽的并列列表**（只传量化位宽，不要传 FP32=32 那一档，
    否则 `b_upper` 会被抬到 31）：

    - `bits`        位宽，降序
    - `d_pp`        该侧的 `D`（pp；删失档可填 `nan`）
    - `se_pp`       paired bootstrap SE（pp）
    - `measurable`  该侧可测（`cal_ok` / `rank_ok`）
    - `degenerate`  模型已塌（四信号）
    - `sd_pp`       逐位宽 `sd_seed`（pp），单 seed 时传 `None`

    三条容易写错的语义，都在这里钉住：

    1. **`b_fail` 是「越线的最高位宽」**，位宽越大越早坏，所以取 `max`。
    2. **`b_fail` 为空集时只断言 `b_fail ≤ b_upper`**，返回 `b_fail=None` 且
       `fail_censored=True`。报告写「`b_rank ≤ 3`」，不写「`= −∞`」——
       后者把「没测」写成「测了且没坏」。
    3. **`b_deg` 与 `b_upper` 是两件事**：前者说模型塌了，后者说这个指标
       在这档读不出来。校准侧通常能读到更低位宽，所以两者不该合并。
    """
    bits = list(bits)
    n = len(bits)
    for name, seq in (("d_pp", d_pp), ("se_pp", se_pp),
                      ("measurable", measurable), ("degenerate", degenerate)):
        if len(seq) != n:
            raise ValueError(f"{name} 长度 {len(seq)} != bits 长度 {n}")
    sd_list = [None] * n if sd_pp is None else list(sd_pp)

    per_width = []
    for i, b in enumerate(bits):
        floor_b = sesoi(sd_list[i], se_pp[i], floor_pp)
        d = float(d_pp[i])
        z = d / floor_b if np.isfinite(d) and floor_b > 0 else float("nan")
        failed = bool(measurable[i]) and np.isfinite(z) and z > k
        per_width.append({"bits": b, "d_pp": d, "se_pp": float(se_pp[i]),
                          "sesoi_pp": floor_b, "z": z,
                          "measurable": bool(measurable[i]),
                          "degenerate": bool(degenerate[i]), "failed": failed})

    m = [b for b, ok in zip(bits, measurable) if ok]
    failed_bits = [r["bits"] for r in per_width if r["failed"]]
    deg_bits = [b for b, dg in zip(bits, degenerate) if dg]

    b_fail = max(failed_bits) if failed_bits else None
    b_deg = max(deg_bits) if deg_bits else None
    # 只断言 b_fail ≤ b_upper：可测集之外没有读数，那是右删失不是确认安全
    b_upper = (min(m) - 1) if m else (min(bits) if bits else None)

    anchor = b_fail if b_fail is not None else b_upper
    if anchor is None and b_deg is None:
        b_usable = None
    else:
        b_usable = max([x for x in (anchor, b_deg) if x is not None])

    return {"per_width": per_width, "b_fail": b_fail, "b_deg": b_deg,
            "b_upper": b_upper, "b_usable": b_usable,
            "fail_censored": b_fail is None, "measurable_bits": m}


# --------------------------------------------------------------------------- #
# 3.5 k 扫描：把「单一 Δb 点值」换成「Δb(k) 的整条阶梯线」
# --------------------------------------------------------------------------- #

# 方案 §1.4 / 预注册第 4 条声明的扫描区间。**这是主结论的形态，不是可选装饰**：
# 「不报单一 Δb 点值作主结论」「Δb(k) 多次变号 → 报整条曲线，不取 k*」。
K_GRID = tuple(float(round(x, 2)) for x in np.arange(0.25, 4.0 + 1e-9, 0.05))


def _eval_at(per_width: list[dict], k: float) -> dict:
    """在给定 `k` 上取这一侧的阶梯读数（`z > k` 即越线，越线的最高位宽为 `b_fail`）。"""
    meas = [r for r in per_width if r["measurable"]]
    fail = [r for r in meas if np.isfinite(r["z"]) and float(r["z"]) > k]
    top = max(fail, key=lambda r: r["bits"]) if fail else None
    return {"k": float(k),
            "b_fail": top["bits"] if top is not None else None,
            "b_upper": (min(r["bits"] for r in meas) - 1) if meas else None,
            "driver": top["bits"] if top is not None else None,
            "z_driver": float(top["z"]) if top is not None else None,
            "d_driver": float(top.get("d_pp", float("nan"))) if top is not None else None,
            "margin": (float(top["z"]) - k) if top is not None else None}


def boundary_curve(per_width: list[dict], k_grid=K_GRID) -> list[dict]:
    """在给定网格上采样阶梯线（出图 / 落盘用）。

    `SESOI` 与 `k` 无关（地板只由噪声定），所以扫 `k` **不需要重算 `z`**，
    只要在每个 `k` 上重新取「越线集的最高位宽」。曲线因此必然是阶梯。

    ⚠️ **网格只是采样，不是断点。**0.05 步长会把真实断点量化到最近的格点，
    报「`Δb` 在 `k ∈ [0.50, 0.85]` 为正」比真实区间窄一档。要报区间请用
    `compare_boundaries`——它直接在 `z` 上取精确断点。
    """
    return [_eval_at(per_width, float(k)) for k in k_grid]


def _verdict(bc, br, bu_c, bu_r) -> tuple:
    """两侧各自的 `b_fail`（可为 `None` = 右删失）-> (`Δb`, 界, 结论)。"""
    if bc is not None and br is not None:
        db = br - bc
        return db, None, ("排序先失效" if db > 0 else
                          ("校准先失效" if db < 0 else "同档失效"))
    if bc is not None:
        bound = (bu_r - bc) if bu_r is not None else None
        if bound is None:
            return None, None, "不可判（排序侧无可测位宽）"
        if bound < 0:
            return None, bound, f"排序不早于校准（Δb ≤ {bound}）"
        if bound == 0:
            return None, bound, "不可判（Δb ≤ 0，零与负不可分）"
        return None, bound, f"不可判（Δb ≤ {bound} > 0）"
    if br is not None:
        bound = (br - bu_c) if bu_c is not None else None
        if bound is None:
            return None, None, "不可判（校准侧无可测位宽）"
        if bound > 0:
            return None, bound, f"校准不早于排序（Δb ≥ {bound}）"
        if bound == 0:
            return None, bound, "不可判（Δb ≥ 0，零与正不可分）"
        return None, bound, f"不可判（Δb ≥ {bound} < 0）"
    return None, None, "不可判（两侧皆删失）"


def compare_boundaries(per_width_cal: list[dict], per_width_rank: list[dict],
                       k_grid=K_GRID) -> dict:
    """`Δb(k)` 的**精确**分段表。方案 §1.4「扫 `k` 求 `k*`」的落地。

    **为什么不用网格步长当区间端点。**`b_fail(k) = max{ b : z_b > k }` 是
    右连续的阶梯，跳变点只可能是某个 `z_b` 本身。0.05 的网格会把断点量化到
    最近的格点（把 `[0.25, 0.486)` 报成 `[0.25, 0.45]`），区间宽度因此系统性
    偏窄一档。所以这里取**两侧全部 `z` 的并集**当断点，在相邻断点的中点求值——
    区间端点精确，且不依赖步长。网格采样仍然保留（`boundary_curve`，出图用）。

    三种情形必须分开报（见 `_verdict`）：两侧都有读数时给 `Δb` 点值；某一侧
    右删失时**只能给界**（`Δb ≤ b_upper − b_cal`），且界为 0 时「零与负不可分」，
    不能写成「排序不早于校准」这种肯定句。

    `k* = sup{ k : Δb(k) > 0 }` 只在整条曲线上 `Δb` 符号稳定时才配叫 `k*`；
    多次变号时方案判读规则是「报整条曲线，不取 `k*`」，`sign_changes` 就是
    用来触发这条规则的。
    """
    kmin, kmax = float(min(k_grid)), float(max(k_grid))
    bps = set()
    for pw in (per_width_cal, per_width_rank):
        for r in pw:
            z = float(r["z"])
            if r["measurable"] and np.isfinite(z) and kmin < z < kmax:
                bps.add(round(z, 6))
    edges = [kmin] + sorted(bps) + [kmax]

    regions = []
    for lo, hi in zip(edges, edges[1:]):
        if hi <= lo:
            continue
        mid = 0.5 * (lo + hi)
        c, r = _eval_at(per_width_cal, mid), _eval_at(per_width_rank, mid)
        db, bound, verdict = _verdict(c["b_fail"], r["b_fail"], c["b_upper"], r["b_upper"])
        regions.append({"k_lo": lo, "k_hi": hi, "k_mid": round(mid, 6),
                        "b_cal": c["b_fail"], "b_rank": r["b_fail"],
                        "b_upper_cal": c["b_upper"], "b_upper_rank": r["b_upper"],
                        "db": db, "db_bound": bound, "verdict": verdict,
                        "driver_cal": c["driver"], "z_driver_cal": c["z_driver"],
                        "d_driver_cal": c["d_driver"],
                        "driver_rank": r["driver"], "z_driver_rank": r["z_driver"],
                        "d_driver_rank": r["d_driver"],
                        "width": round(hi - lo, 6),
                        "share": round((hi - lo) / (kmax - kmin), 4)})

    # 相邻区间结论相同就合并：断点是 `z`，但某个 `z` 未必改变 `b_fail`
    # （被同侧更高位宽盖住），不合并会报出「同一结论的两个区间」这种噪声。
    merged: list[dict] = []
    for reg in regions:
        key = (reg["b_cal"], reg["b_rank"], reg["db"], reg["db_bound"], reg["verdict"])
        if merged and merged[-1]["_key"] == key:
            merged[-1]["k_hi"] = reg["k_hi"]
            merged[-1]["width"] = round(reg["k_hi"] - merged[-1]["k_lo"], 6)
            merged[-1]["share"] = round(merged[-1]["width"] / (kmax - kmin), 4)
            continue
        reg["_key"] = key
        merged.append(reg)
    for reg in merged:
        reg.pop("_key")
    regions = merged

    span = kmax - kmin
    pos = sum(reg["width"] for reg in regions if reg["db"] is not None and reg["db"] > 0)
    neg = sum(reg["width"] for reg in regions if reg["db"] is not None and reg["db"] < 0)
    pos_regs = [reg for reg in regions if reg["db"] is not None and reg["db"] > 0]

    # 网格采样（落盘/出图；不参与区间端点）
    grid = []
    for k in k_grid:
        c, r = _eval_at(per_width_cal, float(k)), _eval_at(per_width_rank, float(k))
        db, bound, verdict = _verdict(c["b_fail"], r["b_fail"], c["b_upper"], r["b_upper"])
        grid.append({"k": float(k), "b_cal": c["b_fail"], "b_rank": r["b_fail"],
                     "db": db, "db_bound": bound, "verdict": verdict})

    cls = [-1 if reg["db"] is not None and reg["db"] < 0 else
           (1 if reg["db"] is not None and reg["db"] > 0 else 0) for reg in regions]
    changes = sum(1 for a, b in zip(cls, cls[1:]) if a != b)

    at_one = next((reg for reg in regions if reg["k_lo"] <= 1.0 < reg["k_hi"]), None)

    # ---- `k*` 只在符号稳定时才配叫 `k*`（2026-12-10 评审 S2）----
    # 方案 §1.4 明文：「Δb(k) 多次变号 → 报整条曲线，不取 k*」。旧实现照样返回
    # `k_star`，于是输出同时含「sign_changes=2」与「k_star=1.0438」，规则与实现冲突。
    # 另外 `k*` 从来不是「两条阶梯线的交点」，它等于**越线那一侧的驱动档的 z**
    # （FordA：k*=z_rank(4)=1.0438），即单侧量，不能读成「两侧界限的交点」。
    pos_edge = max(reg["k_hi"] for reg in pos_regs) if pos_regs else None
    k_star = pos_edge if (changes < 2 and pos_edge is not None) else None

    # ---- 主结论的资格线：`k=1` 所在区间占满 20% 吗（评审 S3）----
    if at_one is None:
        grade, conclusion = "越界", "k=1 不在任何区间内"
    else:
        sh = at_one["share"]
        if sh < SHARE_MIN_FOR_CONCLUSION:
            grade = "阈值依赖"
            conclusion = (f"阈值依赖：k=1 所在区间只占 {sh*100:.1f}%（<"
                          f"{SHARE_MIN_FOR_CONCLUSION*100:.0f}%），"
                          f"不作主结论，只报整条曲线")
        elif at_one["db"] is None:
            grade = "不可判"
            conclusion = (f"不可判：k=1 所在区间占 {sh*100:.1f}%，"
                          f"该侧右删失，只能报界 {at_one['db_bound']:+d}" if
                          at_one["db_bound"] is not None else
                          f"不可判：k=1 所在区间占 {sh*100:.1f}%")
        else:
            grade = "主结论"
            conclusion = (f"{at_one['verdict']}（k=1 所在区间占 {sh*100:.1f}%）")

    return {"regions": regions, "grid": grid,
            "k_min": kmin, "k_max": kmax, "breakpoints": edges,
            "share_positive": round(pos / span, 4),
            "share_negative": round(neg / span, 4),
            "share_undecidable": round(1.0 - pos / span - neg / span, 4),
            "sign_changes": changes,
            "k_star": k_star,
            "k_star_positive_edge": pos_edge,
            "k_star_suppressed": k_star is None and pos_edge is not None,
            "k_star_note": ("多次变号，按方案规则不取 k*；pos_edge 只是排序侧"
                            "驱动档的 z（单侧量），不是两侧交点"
                            if k_star is None else
                            "符号稳定，k* 可用；它等于驱动档的 z，不是两侧交点"),
            "at_k1": at_one,
            "conclusion_grade": grade,
            "conclusion": conclusion,
            "uses_complete_sd": False}


# 信号 5（可选判据，默认**不**启用）：ECE 是不是准确率的镜像。
# `|DCal − |ΔAcc||` 小说明 ECE 的位移全部由准确率崩塌解释（`residual≈0` 时它是恒等式），
# `|ΔAcc| ≥ 10pp` 保证「崩塌」这个前提成立。FordA 3-bit 命中（0.14 / 24.70），
# ED 3-bit 不命中（1.16 / 6.56 < 10）——两个数据集自动分流。
MIRROR_GAP_PP = 2.0
MIRROR_MIN_DACC_PP = 10.0

# 「主结论」所需的 `k` 轴占比。低于它只能是「阈值依赖」，不能是结论。
# 为什么是 0.20：`k` 的声明区间 `[0.25, 4.0]` 里 20% 是 0.75，已经宽到
# 可以容纳「阈值差一倍」，比它更窄的区间不叫稳健。
SHARE_MIN_FOR_CONCLUSION = 0.20


def mirror_of_accuracy(dcal_pp: float, dacc_pp: float,
                       gap_pp: float = MIRROR_GAP_PP,
                       min_dacc_pp: float = MIRROR_MIN_DACC_PP) -> bool:
    """信号 5：这一档的 `DCal` 是否只是 `|ΔAcc|` 的镜像。

    **默认不启用**，只作为「判据切换」的第二种约定算了报出来。理由：
    温度缩放的读数是它没被删掉的直接证据——FordA 3-bit 拟出 `T=5.32`，
    剔掉这个标量后 ECE 仍有 15.59%，对 FP32 的 2.99% 是 +12.6pp。所以
    「ECE 位移由准确率崩塌解释」不等于「ECE 不含校准信息」。

    但它确实成立的部分必须承认：`residual≡0` 时 `DCal = −ΔAcc + Δmean_conf`
    是**恒等式**，此时 `DCal` 作为「校准证据」是重复计数。所以正确做法是
    **两种约定都算**，让结论的形态差变成可见的产物，而不是二选一。
    """
    return (abs(float(dcal_pp) - abs(float(dacc_pp))) <= gap_pp
            and abs(float(dacc_pp)) >= min_dacc_pp)


def floor_sweep(per_width_cal: list[dict], per_width_rank: list[dict],
                ece_ref: float, floors=FLOOR_SWEEP_PP) -> dict:
    """相关度地板 × `b_fail` 的敏感性表（`ece_ref` 传 FP32 的 ECE，小数）。

    报 `b_fail` 与 `b_upper` 两列：某些地板下某侧会变成右删失，此时 `b_fail=None`
    必须与「真的没坏」区分开，所以 `b_upper` 一起给。

    另附一条**相对地板** `0.10 × ECE_FP32`（ECE 变化不到基线的 10% 不构成校准结论）。
    它只作参照，不参与默认判决——默认仍是绝对 `0.2pp`，理由是那两条判据
    （`acc ≤ 1.10×基线`、`−5pp` 参照门）已经在本项目里固定，不希望再引入
    第四个未经检验的常数。**但相对地板的数必须报出来**，否则「ED 的 `b_cal`
    是 8」会被读成一个事实，而它其实是「0.2pp 恰好是 8-bit 那 0.205pp 效应的
    1.02 倍」这一算术巧合。
    """
    def _one(per_width, f):
        bits = [r["bits"] for r in per_width]
        bw = width_boundary(bits,
                            d_pp=[r["d_pp"] for r in per_width],
                            se_pp=[r["se_pp"] for r in per_width],
                            measurable=[r["measurable"] for r in per_width],
                            degenerate=[r["degenerate"] for r in per_width],
                            floor_pp=f)
        return bw["b_fail"], bw["b_upper"]

    rows = []
    for f in floors:
        bc, bcu = _one(per_width_cal, f)
        br, bru = _one(per_width_rank, f)
        rows.append({"floor_pp": float(f), "b_cal": bc, "b_cal_upper": bcu,
                     "b_rank": br, "b_rank_upper": bru})
    rel = max(float(ece_ref) * 100.0 * 0.10, DEFAULT_FLOOR_PP)
    bc, bcu = _one(per_width_cal, rel)
    br, bru = _one(per_width_rank, rel)
    rows.append({"floor_pp": round(rel, 3), "b_cal": bc, "b_cal_upper": bcu,
                 "b_rank": br, "b_rank_upper": bru, "is_relative": True})

    cals = [r["b_cal"] for r in rows if not r.get("is_relative")]
    ranks = [r["b_rank"] for r in rows if not r.get("is_relative")]
    return {"rows": rows, "ece_ref_pp": float(ece_ref) * 100.0,
            "rel_floor_pp": round(rel, 3),
            "b_cal_stable": len(set(cals)) == 1,
            "b_rank_stable": len(set(ranks)) == 1,
            "b_cal_values": cals, "b_rank_values": ranks}


# --------------------------------------------------------------------------- #
# 4. 自检
# --------------------------------------------------------------------------- #


def _self_test() -> list[tuple[str, bool, str]]:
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

    # ---- 6. 三层地板：用 FordA 的实测数字（单 seed，se 来自 paired bootstrap）----
    # d_pp=0.66/0.95、se_pp=0.34/0.46 → SESOI 逐档 0.68/0.92
    bits = [8, 6, 5, 4]
    d_pp = [0.0, 0.0, 0.66, 0.95]
    se_pp = [0.0, 0.0, 0.34, 0.46]
    meas = [True] * 4
    deg = [False] * 4
    bw = width_boundary(bits, d_pp, se_pp, meas, deg)
    z = {r["bits"]: r["z"] for r in bw["per_width"]}
    out.append(("逐档 max：4-bit 以 z=1.03 越线、5-bit 以 0.97 不越",
                bw["b_fail"] == 4 and z[4] > 1.0 > z[5],
                f"z(5)={z[5]:.3f}, z(4)={z[4]:.3f} -> b_fail={bw['b_fail']}"))

    # 反例（纯合成，不含任何实测值）：median 地板会把「SE 大的那一档」判失效，
    # 逐档 max 不会。这正是不能跨档取中位数的理由，与数据结论无关。
    #   se = [0.01, 0.01, 0.01, 0.46]  -> median(2·se)=0.02 -> floor=0.2
    #   同一档 d=0.5：median 版 z=2.5（判失效），逐档版 SESOI=0.92 -> z=0.54（不判）
    synth_bits, synth_se = [8, 6, 5, 4], [0.01, 0.01, 0.01, 0.46]
    synth_d = [0.0, 0.0, 0.0, 0.5]
    per_ok = {r["bits"]: r["z"] for r in width_boundary(
        synth_bits, synth_d, synth_se, [True] * 4, [False] * 4)["per_width"]}
    med_floor = max(DEFAULT_FLOOR_PP, float(np.median([2 * x for x in synth_se])))
    out.append(("反例（合成）：median 地板把 4-bit 判失效，逐档 max 不会",
                (0.5 / med_floor > 1.0) and per_ok[4] < 1.0,
                f"median 地板={med_floor:.2f}pp -> z={0.5 / med_floor:.2f}；"
                f"逐档 z={per_ok[4]:.2f}"))

    # ---- 7. 右删失：全未越线时 b_fail 是 None，不是 −∞ ----
    bw2 = width_boundary(bits, [0.0, 0.0, 0.0, 0.5], [0.0, 0.0, 0.2, 0.3], meas, deg)
    out.append(("全未越线 -> b_fail=None、b_upper=3、fail_censored=True",
                bw2["b_fail"] is None and bw2["b_upper"] == 3 and bw2["fail_censored"],
                f"b_upper={bw2['b_upper']}, b_usable={bw2['b_usable']}"))

    # ---- 8. 2-bit 退化不进 b_fail 而进 b_deg；3-bit 校准侧仍可测 -> b_upper=2 ----
    bw3 = width_boundary([8, 6, 5, 4, 3, 2],
                         [0.0, 0.0, 0.66, 0.95, np.nan, np.nan],
                         [0.0, 0.0, 0.34, 0.46, np.nan, np.nan],
                         [True, True, True, True, True, False],
                         [False, False, False, False, False, True])
    out.append(("退化档只进 b_deg：b_fail=4, b_deg=2, b_usable=4",
                bw3["b_fail"] == 4 and bw3["b_deg"] == 2 and bw3["b_usable"] == 4,
                f"b_fail={bw3['b_fail']}, b_deg={bw3['b_deg']}"))

    # ---- 9. 分侧：参照失效把 rank 侧的可测集截到 4-bit -> b_upper=3 ----
    # 刻意让 d 全为 0（不越线），单看 measurable 对 b_upper 的影响：
    # 3/2-bit 参照失效 -> M={8,6,5,4} -> 只能断言 b_fail ≤ 3，
    # 而同样这批数据在 cal 侧（bw3）能读到 3-bit -> b_upper=2。
    nan4 = [np.nan] * 2
    bw4 = width_boundary([8, 6, 5, 4, 3, 2],
                         [0.0] * 4 + nan4, [0.0] * 4 + nan4,
                         [True, True, True, True, False, False],
                         [False] * 6)
    out.append(("参照失效档：rank 侧 b_upper=3，cal 侧同数据可到 2",
                bw4["b_upper"] == 3 and bw4["b_fail"] is None
                and bw3["b_upper"] == 2,
                f"rank b_upper={bw4['b_upper']} vs cal b_upper={bw3['b_upper']}"))

    # ---- 10. k 扫描：用 FordA TEST 的实测 per_width 复现四段阶梯 ----
    # 固定向量直接取自 `results/slice_forda_test/slice_table.json` 的 `boundary.per_width`
    # （2026-12-10 重跑版），所以这条测试同时守「代码能算」与「文档那四段与代码同源」。
    cal_rows = [{"bits": 8, "z": 0.4856, "measurable": True},
                {"bits": 6, "z": -0.2167, "measurable": True},
                {"bits": 5, "z": 0.2100, "measurable": True},
                {"bits": 4, "z": 0.3275, "measurable": True},
                {"bits": 3, "z": 9.1233, "measurable": True},
                {"bits": 2, "z": 15.4264, "measurable": False}]
    rank_rows = [{"bits": 8, "z": 0.0000, "measurable": True},
                 {"bits": 6, "z": 0.0000, "measurable": True},
                 {"bits": 5, "z": 0.8872, "measurable": True},
                 {"bits": 4, "z": 1.0438, "measurable": True},
                 {"bits": 3, "z": -0.4341, "measurable": False},
                 {"bits": 2, "z": -1.0294, "measurable": False}]
    cmp5 = compare_boundaries(cal_rows, rank_rows)
    segs = [(r["b_cal"], r["b_rank"], r["db"]) for r in cmp5["regions"]]
    out.append(("k 扫描：FordA TEST 复现四段（8/5 → 3/5 → 3/4 → 3/删失）",
                segs == [(8, 5, -3), (3, 5, 2), (3, 4, 1), (3, None, None)],
                f"{segs}"))
    out.append(("断点是 z 本身，不是 0.05 网格（0.4856 而非 0.45）",
                abs(cmp5["regions"][0]["k_hi"] - 0.4856) < 1e-9
                and abs(cmp5["regions"][1]["k_hi"] - 0.8872) < 1e-9,
                f"断点={[round(r['k_hi'], 4) for r in cmp5['regions'][:3]]}"))
    out.append(("Δb<0 只占 6.3%，且成因是 8-bit 擦线（1σ）",
                abs(cmp5["share_negative"] - 0.0628) < 5e-3
                and cmp5["regions"][0]["driver_cal"] == 8
                and cmp5["regions"][0]["z_driver_cal"] < 0.5,
                f"share<0={cmp5['share_negative']:.1%}, driver=8, "
                f"z={cmp5['regions'][0]['z_driver_cal']:.3f}"))
    out.append(("多次变号 -> k_star 被抑制（不是照样输出）",
                cmp5["sign_changes"] == 2 and cmp5["k_star"] is None
                and cmp5["k_star_suppressed"]
                and abs(cmp5["k_star_positive_edge"] - 1.0438) < 1e-3,
                f"sign={cmp5['sign_changes']}, k*=None, pos_edge="
                f"{cmp5['k_star_positive_edge']:.4f}（= z_rank(4)，单侧量）"))
    out.append(("主结论资格线：4.2% < 20% -> 「阈值依赖」",
                cmp5["conclusion_grade"] == "阈值依赖"
                and cmp5["at_k1"]["share"] < SHARE_MIN_FOR_CONCLUSION,
                f"share={cmp5['at_k1']['share']:.1%} -> {cmp5['conclusion']}"))

    # ---- 11. 阶梯的不变量：k 越大越松，b_fail 必须单调不增 ----
    curve = boundary_curve(cal_rows)
    bs = [r["b_fail"] if r["b_fail"] is not None else -np.inf for r in curve]
    out.append(("阶梯不变量：b_fail(k) 单调不增",
                all(x >= y for x, y in zip(bs, bs[1:])),
                f"{curve[0]['b_fail']} -> {curve[-1]['b_fail']}"))

    # ---- 12. 删失侧只能给区间：k=4.0 时 b_rank≤3、b_cal=3 -> Δb≤0 ----
    last = cmp5["regions"][-1]
    out.append(("删失侧降级为区间断言：Δb ≤ 0，不写点值",
                last["db"] is None and last["db_bound"] == 0
                and "不可判" in last["verdict"],
                f"Δb_bound={last['db_bound']}, verdict='{last['verdict']}'"))
    out.append(("k=1.0 落在 +1 段（b_cal=3 / b_rank=4），与 json 的 k=1.0 一致",
                cmp5["at_k1"]["db"] == 1 and cmp5["at_k1"]["b_cal"] == 3,
                f"at k=1: {cmp5['at_k1']['verdict']}"))

    # ---- 13. 地板敏感性：稳健侧不动、擦线侧滑动 ----
    # FordA 的 cal 侧：8/6/5/4-bit 最大 D 只有 0.51pp，任何地板下都不越线 -> b_cal 恒为 3
    fcal_stable = [{"bits": 8, "d_pp": 0.2827, "se_pp": 0.2910, "measurable": True,
                    "degenerate": False},
                   {"bits": 6, "d_pp": -0.1848, "se_pp": 0.4263, "measurable": True,
                    "degenerate": False},
                   {"bits": 5, "d_pp": 0.3368, "se_pp": 0.8019, "measurable": True,
                    "degenerate": False},
                   {"bits": 4, "d_pp": 0.5115, "se_pp": 0.7809, "measurable": True,
                    "degenerate": False},
                   {"bits": 3, "d_pp": 24.8328, "se_pp": 1.3610, "measurable": True,
                    "degenerate": False},
                   {"bits": 2, "d_pp": 47.0355, "se_pp": 1.5245, "measurable": False,
                    "degenerate": True}]
    frank = [{"bits": 8, "d_pp": 0.0, "se_pp": 0.0915, "measurable": True, "degenerate": False},
             {"bits": 6, "d_pp": 0.0, "se_pp": 0.1241, "measurable": True, "degenerate": False},
             {"bits": 5, "d_pp": 0.6629, "se_pp": 0.3736, "measurable": True, "degenerate": False},
             {"bits": 4, "d_pp": 0.9470, "se_pp": 0.4536, "measurable": True, "degenerate": False},
             {"bits": 3, "d_pp": -0.9470, "se_pp": 1.0905, "measurable": False, "degenerate": False},
             {"bits": 2, "d_pp": -1.7045, "se_pp": 0.8360, "measurable": False, "degenerate": True}]
    fs1 = floor_sweep(fcal_stable, frank, 0.0137)
    out.append(("地板敏感性：FordA 的 b_cal=3 四种地板一致「稳」",
                fs1["b_cal_stable"] and set(fs1["b_cal_values"]) == {3},
                f"{fs1['b_cal_values']}"))

    # ED 的 cal 侧：8-bit D=0.205pp 恰好是 0.2pp 地板的 1.02 倍 -> 0.2 判失效、0.5 起不判
    ecal = [{"bits": 8, "d_pp": 0.205, "se_pp": 0.066, "measurable": True, "degenerate": False},
            {"bits": 6, "d_pp": 1.033, "se_pp": 0.112, "measurable": True, "degenerate": False},
            {"bits": 5, "d_pp": -0.798, "se_pp": 0.135, "measurable": True, "degenerate": False},
            {"bits": 4, "d_pp": 2.063, "se_pp": 0.232, "measurable": True, "degenerate": False},
            {"bits": 3, "d_pp": 5.396, "se_pp": 0.396, "measurable": True, "degenerate": False},
            {"bits": 2, "d_pp": 40.935, "se_pp": 0.616, "measurable": False, "degenerate": True}]
    erank = [{"bits": 8, "d_pp": 0.032, "se_pp": 0.069, "measurable": True, "degenerate": False},
             {"bits": 6, "d_pp": 0.000, "se_pp": 0.128, "measurable": True, "degenerate": False},
             {"bits": 5, "d_pp": 0.097, "se_pp": 0.157, "measurable": True, "degenerate": False},
             {"bits": 4, "d_pp": -0.130, "se_pp": 0.210, "measurable": True, "degenerate": False},
             {"bits": 3, "d_pp": -9.368, "se_pp": 0.686, "measurable": False, "degenerate": False},
             {"bits": 2, "d_pp": 19.417, "se_pp": 0.921, "measurable": False, "degenerate": False}]
    fs2 = floor_sweep(ecal, erank, 0.1300)
    out.append(("地板敏感性：ED 的 b_cal 从 8 滑到 4（故不可当结论）",
                (not fs2["b_cal_stable"]) and fs2["b_cal_values"][0] == 8
                and fs2["b_cal_values"][-1] == 4,
                f"{fs2['b_cal_values']}，相对地板={fs2['rel_floor_pp']}pp"))
    out.append(("地板敏感性：ED 的排序侧四种地板全删失（≤3）",
                fs2["b_rank_stable"] and set(fs2["b_rank_values"]) == {None},
                f"{fs2['b_rank_values']}"))

    return out


if __name__ == "__main__":
    from _selftest import report
    raise SystemExit(report(_self_test(), "validity"))
