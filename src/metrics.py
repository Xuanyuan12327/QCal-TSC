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


def ece_parts(conf: np.ndarray, correct: np.ndarray, n_bins: int = 15) -> dict:
    """把 ECE 拆成两片：`基线差距 (mean_conf − acc)` 与 `箱级残余 residual`。

    恒等式（无近似）：

        ECE = (mean_conf − acc) + residual
        residual = Σ_bin w · [ |acc_b − conf_b| + (acc_b − conf_b) ]
                 = 2 · Σ_{conf_b < acc_b} w · (acc_b − conf_b)  ≥ 0

    ⚠️ 上面那行括号里是 **`+`**，不是 `−`。2026-12-10 评审 S4 抓到过写法；
    机制：`|d| + d = 2·max(d, 0)`，只在 `d = acc_b − conf_b > 0`（欠自信箱）
    时贡献，正好是「欠自信质量的两倍」；写成 `|d| − d = 2·max(−d, 0)` 会把
    过度自信箱算进去，与下面那句结论正好相反。验算（脚本可复现）：

        全箱一致过度自信 25pp：  |d|−d 写法 = +0.4983   |d|+d 写法 = 0.0000
        `ece_parts` 实际返回    residual = 0.0000

    也就是说 `residual` 恰好是**箱级欠自信质量的两倍**，只在某些箱的置信度
    低于实际正确率时才非零。反之若模型在每一箱都过度自信，`residual ≡ 0`，
    于是 `ECE = mean_conf − acc` 精确成立——**ECE 退化成「置信度与准确率之差」
    这一个一阶量，不再携带任何箱级形状信息**。

    为什么必须报这个分解（2026-12-10 实测）：
      FordA 3-bit：`DCal = 24.83pp`，其中 `−ΔAcc = 24.70pp` 占 **99.45%**；
      ElectricDevices：`residual` 在 32/8/6/5/4/3-bit 上**逐档精确为 0**
      （唯一非零是 2-bit 的 5.3pp），即它的 `DCal` 在全部可测位宽上同样只是
      `−ΔAcc + Δmean_conf`。所以「ECE 变差」在这两个数据集上都不是独立的
      校准证据，除非残余项本身够大。

    用途：`DCal` 仍是主终点（§1.3 ① 只用 raw 概率），但**报告必须并列分解**，
    否则「校准在 4-bit 撑住了」这句话会把准确率崩塌读成校准耐用。
    """
    n = len(conf)
    acc = float(correct.mean())
    mc = float(conf.mean())
    gap = mc - acc
    e = ece(conf, correct, n_bins=n_bins)
    return {"ece": e, "mean_conf": mc, "acc": acc, "gap": gap,
            "residual": e - gap, "gap_share": (gap / e) if e > 1e-12 else float("nan")}


def paired_se_drank(conf_own: np.ndarray, conf_fixed: np.ndarray,
                    correct: np.ndarray, c: float,
                    n_boot: int = 2000, seed: int = 0) -> float:
    """`DRank` 的 paired bootstrap 标准误——**seed 平均压不下去的那部分噪声**。

    为什么它是 `SESOI` 的必要下界：10 个 seed 共用**同一批评估样本**，样本抽样
    噪声对所有 seed 是共同的，不会因为 seed 变多而变小。若 `SESOI` 只由
    `sd_seed` 定，就会声称一个「10 seeds 带来的精度」而那个精度不存在。

    **每次重采样内必须重选 top-k**（2026-12-10 评审 S5 修）。原先的写法在
    bootstrap 之外算好掩码、循环里只重采样 `err`，等于把「谁被保留」当成已知
    常数——而 top-k 本身就是**依赖样本**的估计量。实测低估倍数（FordA TEST）：

    | 位宽 | 固定掩码 | 重选 top-k | 倍数 |
    |---|---|---|---|
    | 8 | 0.0042 | 0.0915 | **21.6×** |
    | 6 | 0.0065 | 0.1241 | **19.2×** |
    | 5 | 0.3399 | 0.3736 | 1.10× |
    | 4 | 0.4587 | 0.4536 | 0.99× |

    `DRank≈0` 的档（8/6-bit）低估两千倍量的原因是**估计量假象**：掩码固定时
    `m_own ≡ m_fix`，两次求和的差恒为 0，SE 被压成数值噪声。所以旧版
    `sesoi` 里那句「8/6-bit 的 `SE≈0` 是因为 `DRank≈0`」也是错的——真实 SE
    是 0.09pp 量级。方向性后果：排序侧 SESOI 偏小 → `z` 偏大 → `b_rank`
    偏高，**偏向项目自己的假设**。当前 4/5-bit 上两个版本几乎一致（结论未变），
    但那是运气，不是设计。

    分块实现：`n_boot × n` 的矩阵在 ED（n=7711）上约 123 MB/个，一次开四个
    会爆内存，所以按 200 次一批处理。
    """
    n = len(correct)
    kk = int(np.ceil(c * n))
    err = 1.0 - correct.astype(np.float64)

    rng = np.random.default_rng(seed)
    d = np.empty(n_boot, dtype=np.float64)
    CHUNK = 200
    done = 0
    while done < n_boot:
        m = min(CHUNK, n_boot - done)
        idx = rng.integers(0, n, size=(m, n))
        e = err[idx]
        sel_own = np.argpartition(-conf_own[idx], kth=kk - 1, axis=1)[:, :kk]
        sel_fix = np.argpartition(-conf_fixed[idx], kth=kk - 1, axis=1)[:, :kk]
        rows = np.arange(m)[:, None]
        d[done:done + m] = (e[rows, sel_own].mean(1) - e[rows, sel_fix].mean(1))
        done += m
    return float(d.std(ddof=1))


def paired_se_dcal(conf_b: np.ndarray, corr_b: np.ndarray,
                   conf_ref: np.ndarray, corr_ref: np.ndarray,
                   n_boot: int = 500, seed: int = 0) -> float:
    """`DCal` 的 paired bootstrap 标准误（**单位 pp**）。

    为什么校准侧也必须有这一项（2026-12-10 被代码直接抓出来）：
    校准侧的 `SESOI` 若只有 `0.2pp` 相关度地板，FordA 8-bit 的
    `DCal = +0.54pp` 就会以 `z = 2.7` 越线，`b_cal` 停在 **8**——
    等于宣布「8-bit 起校准就失效」，荒谬到一眼能看出来，但在自动报告里
    它会静静躺在那里。抽样噪声不因为「这一侧叫校准」就消失。

    实现上必须**配对**：同一次重采样里，`b` 与参照用同一批索引，
    否则估的是「两个独立样本的差」，会把方差抬高约 √2。
    每次重采样要重算 ECE（分箱依赖被抽到的样本），所以是 O(n_boot) 次
    分箱，不是解析式——500 次 × 6 档在 540 条上约 2 s。
    """
    n = len(conf_b)
    rng = np.random.default_rng(seed)
    d = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        d[i] = ece(conf_b[idx], corr_b[idx]) - ece(conf_ref[idx], corr_ref[idx])
    return float(d.std(ddof=1) * 100.0)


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


def _self_test() -> list[tuple[str, bool, str]]:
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

    # ---- 7b. ECE 分解：每箱都过度自信 -> residual == 0（ECE 就是 mean_conf − acc）----
    conf_oc = rng.uniform(0.6, 1.0, 4000)
    corr_oc = (rng.random(4000) < conf_oc - 0.25).astype(np.float64)   # 每箱都低 25pp
    pt = ece_parts(conf_oc, corr_oc)
    out.append(("每箱同等过度自信 -> residual≈0",
                abs(pt["residual"]) < 0.02 and abs(pt["ece"] - pt["gap"]) < 0.02,
                f"ECE={pt['ece']:.4f}, gap={pt['gap']:.4f}, resid={pt['residual']:+.4f}"))

    # 负例：构造一块欠自信的样本，residual 必须明显 > 0（否则分解是假的）
    conf_mix = np.concatenate([conf_oc[:3000], np.full(1000, 0.55)])
    corr_mix = np.concatenate([corr_oc[:3000], np.ones(1000)])
    pm = ece_parts(conf_mix, corr_mix)
    out.append(("负例：存在欠自信箱时 residual > 0",
                pm["residual"] > 0.05,
                f"ECE={pm['ece']:.4f}, resid={pm['residual']:+.4f}"))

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

    # ---- 9b. paired_se_drank：与排序完全一致时为 0，随机排序下为正 ----
    n3 = 1200
    corr3 = (rng.random(n3) < 0.9).astype(np.float64)
    cf = np.where(corr3 > 0, rng.uniform(0.85, 1.0, n3), rng.uniform(0.5, 0.8, n3))
    se_same = paired_se_drank(cf, cf, corr3, 0.8, n_boot=300)
    se_rand = paired_se_drank(rng.uniform(0, 1, n3), cf, corr3, 0.8, n_boot=300)
    out.append(("paired SE：同一排序 ==0，打乱后 >0",
                se_same == 0.0 and se_rand > 0.0,
                f"same={se_same:.2e}, rand={se_rand*100:.2f}pp"))

    # ---- 9c. paired_se_dcal：同一模型应为 0；0.5pp 的假效应必须被噪声盖住 ----
    # 这条守的是 2026-12-10 的真事故：校准侧若只有 0.2pp 地板，
    # FordA 8-bit 的 DCal=+0.54pp 会以 z=2.7 越线，b_cal 停在 8。
    se_d0 = paired_se_dcal(cf, corr3, cf, corr3, n_boot=200)
    out.append(("paired_se_dcal：同一模型 == 0",
                se_d0 == 0.0, f"SE={se_d0:.3e}pp"))

    # 把 5% 的样本翻转成错：ΔAcc=−5pp，ECE 随之动。**注意 `DCal` 的符号
    # 在这里是负的**（模型本来接近完美校准，准确率下降让 `gap` 更负、
    # ECE 反而降）——所以判据只能看 `|DCal|/SE`，不能看带符号的 `DCal`。
    corr_shift = corr3.copy()
    corr_shift[np.where(corr3 > 0)[0][:60]] = 0.0
    se_d1 = paired_se_dcal(cf, corr_shift, cf, corr3, n_boot=200)
    e_shift = (ece(cf, corr_shift) - ece(cf, corr3)) * 100
    out.append(("paired_se_dcal：5pp 的准确率扰动 >> 其 SE（|z|>3）",
                abs(e_shift) / se_d1 > 3.0,
                f"DCal={e_shift:+.2f}pp, SE={se_d1:.2f}pp, |z|={abs(e_shift)/se_d1:.1f}"))

    return out


if __name__ == "__main__":
    from _selftest import report
    raise SystemExit(report(_self_test(), "metrics"))
