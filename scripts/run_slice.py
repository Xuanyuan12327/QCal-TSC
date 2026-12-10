"""垂直切片：一个 seed、一条命令、从张量跑到图。

这一步的目的不是「得到结论」，而是**让整条链路第一次真的通**：
数据 → 训练 → BN 折叠 → 逐通道量化 → logits → ECE/DRank → 图。

跑通之后再谈 10 seeds、bootstrap、变异测试。顺序反了会拿一堆没验证过的数字
去做统计，最后不知道错在哪一环。

用法：
    python scripts/run_slice.py            # 训练 seed 0 并出图
    python scripts/run_slice.py --epochs 60
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data import load_dataset                                   # noqa: E402
from metrics import (confidence_gap, ece, ece_parts, nll,             # noqa: E402
                     paired_se_dcal, paired_se_drank, risk_own_risk_fixed,
                     top_label_conf)
from model import FCN, fold_bn                                  # noqa: E402
from quant import quantize_per_channel_torch                    # noqa: E402
from train import _logits_of, _softmax, train_one               # noqa: E402
from validity import (assess_width, boundary_curve, compare_boundaries,  # noqa: E402
                      floor_sweep, mirror_of_accuracy, width_boundary)

WIDTHS = [32, 8, 6, 5, 4, 3, 2]          # 32 = FP32 基线
OUT = ROOT / "results" / "slice"


def quantize_model(model: torch.nn.Module, bits: int) -> torch.nn.Module:
    """对折叠后模型的 conv / linear 权重做逐通道 QDQ。bias 保 FP32。"""
    import copy
    m = copy.deepcopy(model)
    if bits >= 32:
        return m
    with torch.no_grad():
        for mod in m.modules():
            if isinstance(mod, (torch.nn.Conv1d, torch.nn.Linear)):
                mod.weight.copy_(quantize_per_channel_torch(mod.weight, bits))
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="forda", choices=["forda", "electricdevices"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--c", type=float, default=0.80)
    ap.add_argument("--split", default="val", choices=["val", "cal", "test"],
                    help="默认只读 validation；test 需显式指定并写访问日志")
    ap.add_argument("--force", action="store_true", help="忽略已有 checkpoint 重新训练")
    a = ap.parse_args()

    global OUT
    # 目录必须区分子集：2026-12-10 踩过——先跑 val 再跑 test，
    # 后者把前者的 slice_table.json 直接覆盖，于是「val 与 test 的对比」
    # 只剩一个文件。默认 val 沿用旧路径，test 加后缀。
    OUT = ROOT / "results" / (f"slice_{a.dataset}" if a.split == "val"
                              else f"slice_{a.dataset}_{a.split}")
    OUT.mkdir(parents=True, exist_ok=True)
    print("=" * 70)
    print(f"垂直切片 | {a.dataset} | seed={a.seed} | c={a.c} | split={a.split} "
          f"| max_epochs={a.epochs}")
    print("=" * 70)
    if a.split == "test":
        print("  !! 正在读 TEST —— 本次访问将写入 results/test_access_log.md")

    print("\n[1/6] 数据")
    d = load_dataset(a.dataset)
    K = d["n_class"]

    print("\n[2/6] 训练")
    ck = ROOT / "results" / "checkpoints" / f"{a.dataset}_s{a.seed}.pt"
    if ck.exists() and not a.force:
        print(f"    复用 {ck.name}")
        blob = torch.load(ck, weights_only=False)
        model = FCN(n_class=K); model.load_state_dict(blob["state_dict"]); model.eval()
        hist = blob.get("hist", {}) | {"reused": True}
    else:
        model, hist = train_one(d, seed=a.seed, cfg={"max_epochs": a.epochs})
    be, ba = hist.get("best_epoch"), hist.get("best_val_acc")
    print(f"    best epoch={be}  val_acc={ba:.4f}" if ba is not None else f"    best epoch={be}")

    print("\n[3/6] BN 折叠")
    folded = fold_bn(model)
    with torch.no_grad():
        a1 = model(torch.from_numpy(d["xval"][:32]))
        a2 = folded(torch.from_numpy(d["xval"][:32]))
    print(f"    折叠前后 max|Δlogit|={(a1-a2).abs().max().item():.2e}")

    print("\n[3.5/6] T 保序检查（拟合 T，看 max_k p_k 的序变不变）")
    tc = t_order_check(folded, d, K, a.c, split=a.split)
    print(f"    T = {tc['T']:.3f}   NLL {tc['nll_raw']:.4f} -> {tc['nll_T']:.4f}")
    print(f"    argmax 一致率 {tc['argmax_same']*100:.1f}%   "
          f"top-{a.c:.0%} 集合换手率 {tc['topc_swap']*100:.2f}%   "
          f"Spearman {tc['spearman']:.5f}")
    verdict = ("严格保序（换手 0）" if tc["topc_swap"] == 0
               else "序被改写（换手 > 0）")
    print(f"    -> {verdict}；K={K} 时理论预期 "
          f"{'保序' if K == 2 else '可能改写'}")

    print("\n[4/6] 逐位宽推理")
    _sk = _split_key(a.split)
    xs, yte = d[f"x{_sk}"], d[f"y{_sk}"]
    logits, rows = {}, []
    for b in WIDTHS:
        qm = quantize_model(folded, b)
        logits[b] = _logits_of(qm, xs)
        p = _softmax(logits[b])
        conf, pred = top_label_conf(p)
        correct = (pred == yte).astype(np.float64)
        rows.append({"bits": b, **{"nll": nll(p, yte), "brier": float(
            ((p - np.eye(K)[yte]) ** 2).sum(1).mean())},
            "ece": ece(conf, correct), "acc": float(correct.mean()),
            "gap": confidence_gap(conf, correct),
            "conf": conf, "correct": correct, "pred": pred})

    conf_fix = rows[0]["conf"]                    # FP32 的排序，对所有位宽是同一批
    corr_fix = rows[0]["correct"] > 0.5
    print(f"    {'bit':>4} {'acc':>7} {'ECE':>7} {'DCal':>7} {'-ΔAcc':>7} {'Δmean':>7} "
          f"{'Δresid':>7} {'DRank':>7} {'SE':>6} {'SEc':>5} {'D/SE':>5} {'gain':>7} {'ΔAcc':>7} "
          f"{'校准':>4} {'排序':>4}  理由")
    for r in rows:
        rr = risk_own_risk_fixed(r["conf"], conf_fix, r["correct"], a.c)
        r.update(rr)                     # gain_own 必须在判退化之前就位
        aw = assess_width(r["correct"] > 0.5, r["pred"], r["conf"], corr_fix,
                          conf_fix, yte, K, r["gain_own"])
        r.update(aw)
        r["dcal"] = (r["ece"] - rows[0]["ece"]) * 100
        # ECE 三分解：DCal = -ΔAcc + Δmean_conf + Δresidual（恒等式，误差 <1e-12）
        r["d_acc_pp"] = -r["d_acc"] * 100
        r["d_meanconf_pp"] = r["gap_pp"] = (r["gap"] - rows[0]["gap"]) * 100
        r["d_resid_pp"] = r["dcal"] - r["d_acc_pp"] - r["d_meanconf_pp"]
        r["resid"] = r["ece"] - r["gap"]
        # 两侧的分辨率：paired SE 是 seed 平均压不下去的那部分噪声
        r["se_rank"] = paired_se_drank(r["conf"], conf_fix, r["correct"], a.c)
        r["se_cal"] = paired_se_dcal(r["conf"], r["correct"], conf_fix,
                                     rows[0]["correct"])
        r["z_se"] = (r["drank"] / (2 * r["se_rank"])) if r["se_rank"] > 0 else float("nan")
        print(f"    {r['bits']:>4} {r['acc']*100:6.2f}% {r['ece']*100:6.2f}% "
              f"{r['dcal']:+6.2f} {r['d_acc_pp']:+6.2f} {r['d_meanconf_pp']:+6.2f} "
              f"{r['d_resid_pp']:+6.2f} {r['drank']*100:+6.2f} "
              f"{r['se_rank']*100:6.2f} {r['se_cal']:5.2f} {r['z_se']:5.2f} "
              f"{r['gain_own']*100:+6.2f} {r['d_acc']*100:+6.2f} "
              f"{'ok' if r['cal_ok'] else '删失':>4} {'ok' if r['rank_ok'] else '删失':>4}"
              f"  {r['deg_reason'] or r['censor_reason']}")

    # ---- 边界求解：把 b_cal / b_rank 从「文档里的定义」变成「跑出来的数」----
    # 两侧都必须带自己的 paired SE。校准侧若只给 0.2pp 地板，FordA 8-bit 的
    # DCal=+0.54pp 会以 z=2.7 越线、b_cal 停在 8——这是 2026-12-10 一接上
    # 边界求解就撞出来的假阳性，也是「抽样噪声不因指标换名字而消失」的实证。
    q = [r for r in rows if r["bits"] != 32]
    bw_cal = width_boundary(d_pp=[r["dcal"] for r in q],
                            se_pp=[r["se_cal"] for r in q],       # 已是 pp（函数内已 ×100）
                            measurable=[r["cal_ok"] for r in q],
                            degenerate=[r["degenerate"] for r in q],
                            bits=[r["bits"] for r in q])
    bw_rank = width_boundary(bits=[r["bits"] for r in q],
                             d_pp=[r["drank"] * 100 for r in q],
                             se_pp=[r["se_rank"] * 100 for r in q],
                             measurable=[r["rank_ok"] for r in q],
                             degenerate=[r["degenerate"] for r in q])

    def _fmt(bw: dict) -> str:
        return (f"{bw['b_fail']}" if bw["b_fail"] is not None
                else f"≤{bw['b_upper']}（删失）")

    # ---- 判据切换：信号 5（ECE 是否只是 |ΔAcc| 的镜像）----
    # **默认不启用**（温度缩放证明 3-bit 剔掉标量后仍有 +12.6pp），但两种约定
    # 都算：因为「删一个点，结论换一种形态」本身就是这批数据能支撑的结论之一。
    mirror = [mirror_of_accuracy(r["dcal"], r["d_acc_pp"]) for r in q]
    bw_cal_m = width_boundary(bits=[r["bits"] for r in q],
                              d_pp=[r["dcal"] for r in q],
                              se_pp=[r["se_cal"] for r in q],
                              measurable=[r["cal_ok"] and not mk
                                          for r, mk in zip(q, mirror)],
                              degenerate=[r["degenerate"] for r in q])
    kcmp_m = compare_boundaries(bw_cal_m["per_width"], bw_rank["per_width"])

    # ---- k 扫描：方案 §1.4 明文规定「不报单一 Δb 点值作主结论」----
    # k=1.0 那一行只是一个采样点，不是结论。主结论的形态是整条 Δb(k) 曲线：
    # 在 k ∈ [0.25, 4.0] 上「排序先失效」占多少、反向占多少、删失占多少。
    kcmp = compare_boundaries(bw_cal["per_width"], bw_rank["per_width"])

    print(f"\n[5/6] 边界（SESOI=max(2·sd, 2·SE, 0.2pp) 逐档；sd 层单 seed 缺失）")
    print(f"    k=1.0:  校准侧 b_cal = {_fmt(bw_cal)}   排序侧 b_rank = {_fmt(bw_rank)}")
    print(f"    校准侧分辨率：SESOI 最窄 {min(r['sesoi_pp'] for r in bw_cal['per_width'] if r['measurable']):.2f}pp"
          f"  vs FP32 ECE {rows[0]['ece']*100:.2f}pp"
          f"  → {'地板比被测量还大，只能检出「大崩」' if min(r['sesoi_pp'] for r in bw_cal['per_width'] if r['measurable']) > rows[0]['ece']*100 else '地板小于被测量，可检出细位移'}")
    hit = [r["bits"] for r, mk in zip(q, mirror) if mk]
    print(f"\n    判据切换（信号 5：|DCal−|ΔAcc||≤2pp 且 |ΔAcc|≥10pp → 该档 ECE 视为镜像）")
    print(f"    命中档：{hit if hit else '无'}")
    print(f"    校准侧 b_cal：{_fmt(bw_cal)}（保留）  →  {_fmt(bw_cal_m)}（删失后）")
    print(f"    Δb(k=1)：{kcmp['at_k1']['verdict'] if kcmp['at_k1'] else '—'}"
          f"  →  {kcmp_m['at_k1']['verdict'] if kcmp_m['at_k1'] else '—'}")
    if bw_cal["fail_censored"] and bw_rank["fail_censored"]:
        print("    两侧均为右删失：「全程未越线」只等于「b_fail ≤ b_upper」，"
              "不是「确认安全」")

    print(f"\n    Δb(k) 精确分段（断点 = 两侧 z 本身，不是 0.05 网格）")
    print(f"    {'k 区间':>19} {'b_cal':>7} {'b_rank':>8} {'Δb':>6}  结论")
    for reg in kcmp["regions"]:
        bc = "—" if reg["b_cal"] is None else str(reg["b_cal"])
        br = "—" if reg["b_rank"] is None else str(reg["b_rank"])
        db = ("—" if reg["db"] is None else f"{reg['db']:+d}")
        print(f"    [{reg['k_lo']:.3f},{reg['k_hi']:.3f}) {bc:>7} {br:>8} {db:>6}  "
              f"{reg['verdict']}（{reg['share']*100:.1f}%）")
    print(f"    结论资格：{kcmp['conclusion_grade']} — {kcmp['conclusion']}")
    if kcmp["k_star_suppressed"]:
        print(f"    k_star：已抑制（{kcmp['k_star_note']}）")
    print(f"    汇总：Δb>0 占 {kcmp['share_positive']*100:.1f}%，Δb<0 占 "
          f"{kcmp['share_negative']*100:.1f}%，不可判占 "
          f"{kcmp['share_undecidable']*100:.1f}%，变号 {kcmp['sign_changes']} 次")
    if kcmp["sign_changes"] >= 2:
        print("    ⚠ 多次变号 → 按方案判读规则「报整条曲线，不取 k*」，"
              "主结论不得写成单一 Δb")
    # ---- 地板敏感性：第三个被扫的参数（k、seed 数之后）----
    # `b_fail` 取越线的最高位宽，而最高位宽恰是效应最小的那一档，所以地板的
    # 十分位就能把 b_cal 从 8 推到 4。一个常数决定结论 = 把结论交给阈值。
    fs = floor_sweep(bw_cal["per_width"], bw_rank["per_width"], rows[0]["ece"])

    def _side(v, up) -> str:
        return str(v) if v is not None else f"≤{up}"

    print(f"\n    地板敏感性（相关度地板 pp → b_cal / b_rank）")
    cells = []
    for x in fs["rows"]:
        tag = f"相对({x['floor_pp']:.2f})" if x.get("is_relative") else f"{x['floor_pp']:.2f}"
        cells.append(f"{tag}→{_side(x['b_cal'], x['b_cal_upper'])}/{_side(x['b_rank'], x['b_rank_upper'])}")
    print("    " + "   ".join(cells))
    if not fs["b_cal_stable"]:
        print(f"    ⚠ b_cal 对地板敏感（{fs['b_cal_values']}）——只能报最稳固的那一段，"
              f"不能把 k=1、floor=0.2 的那个数当结论")
    if not fs["b_rank_stable"]:
        print(f"    ⚠ b_rank 对地板敏感（{fs['b_rank_values']}）")

    neg_reg = next((r for r in kcmp["regions"] if r["db"] is not None and r["db"] < 0), None)
    if neg_reg is not None and neg_reg["driver_cal"] is not None:
        print(f"    ⚠ 反向段（Δb<0）的成因是 {neg_reg['driver_cal']}-bit 校准侧擦线："
              f"D={neg_reg['d_driver_cal']:+.2f}pp、z={neg_reg['z_driver_cal']:.3f}，"
              f"即 {neg_reg['z_driver_cal']:.1f}σ 的效应——"
              f"不是「校准先坏」，是 1σ 级噪声被压低阈值放大")
    print("\n[6/6] 出图")
    _plot(rows, OUT, a.c, title=f"{a.dataset} seed {a.seed}")

    # 落盘：只存标量，向量另存 npz
    table = [{k: v for k, v in r.items() if not isinstance(v, np.ndarray)} for r in rows]
    (OUT / "slice_table.json").write_text(
        json.dumps({"dataset": a.dataset, "seed": a.seed, "c": a.c, "k_class": K,
                    "split": a.split, "n_eval": int(len(yte)),
                    "testable": {"cal": [r["bits"] for r in rows if r["cal_ok"]],
                                 "rank": [r["bits"] for r in rows if r["rank_ok"]]},
                    "boundary": {"k": 1.0,
                                 "k_scan": {"k_min": kcmp["k_min"], "k_max": kcmp["k_max"],
                                            "regions": kcmp["regions"],
                                            "share_positive": kcmp["share_positive"],
                                            "share_negative": kcmp["share_negative"],
                                            "share_undecidable": kcmp["share_undecidable"],
                                            "sign_changes": kcmp["sign_changes"],
                                            "k_star": kcmp["k_star"],
                                            "breakpoints": kcmp["breakpoints"],
                                            "at_k1": kcmp["at_k1"],
                                            "uses_complete_sd": kcmp["uses_complete_sd"]},
                                 "cal": {k: bw_cal[k] for k in
                                         ("b_fail", "b_deg", "b_upper", "b_usable",
                                          "fail_censored", "measurable_bits")},
                                 "rank": {k: bw_rank[k] for k in
                                          ("b_fail", "b_deg", "b_upper", "b_usable",
                                           "fail_censored", "measurable_bits")},
                                 "per_width": {"cal": bw_cal["per_width"],
                                               "rank": bw_rank["per_width"]},
                                 "floor_sweep": fs,
                                 "mirror_switch": {
                                     "rule": {"gap_pp": 2.0, "min_dacc_pp": 10.0},
                                     "hit_bits": hit,
                                     "b_cal": bw_cal_m["b_fail"],
                                     "b_cal_upper": bw_cal_m["b_upper"],
                                     "conclusion_grade": kcmp_m["conclusion_grade"],
                                     "conclusion": kcmp_m["conclusion"],
                                     "at_k1": kcmp_m["at_k1"],
                                     "share_positive": kcmp_m["share_positive"],
                                     "regions": kcmp_m["regions"]}},
                    "t_order": tc, "rows": table}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    if a.split == "test":
        log_test_access(a.dataset, a.seed, a.c, len(yte),
                        [r["bits"] for r in rows if r["rank_ok"]],
                        purpose="边界 + k 扫描重跑（paired_se_drank 改重选 top-k）")
    np.savez_compressed(OUT / "slice_logits.npz",
                        **{f"logits_{b}": logits[b] for b in WIDTHS}, y=yte)
    (OUT / "k_scan.json").write_text(
        json.dumps(kcmp, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n    表 -> {OUT/'slice_table.json'}")
    print(f"    k 扫描 -> {OUT/'k_scan.json'}")
    print(f"    图 -> {OUT/'slice.png'}")
    print(f"    logits -> {OUT/'slice_logits.npz'}")


def _split_key(split: str) -> str:
    """`--split test` 对应的字典键是 `te`，不是 `test`。

    2026-12-10 踩过：支持 `--split` 之后 `val` 分支跑通了，
    `test` 分支一直没人跑，一跑就在 `d["xtest"]` 上 KeyError。
    **新增分支必须每个分支都真跑一次**，否则「支持了」只是一句声明。
    """
    return "te" if split == "test" else split


def log_test_access(dataset: str, seed: int, c: float, n: int, rank_ok: list,
                    purpose: str = "run_slice 全链路") -> None:
    """每次读 TEST 必须留痕（方案 §3.3）。

    2026-12-10 评审 S8 修两处：
      ① 原先 `open("a")` 直接追加到文件末尾，而文件末尾是「偏差声明」正文，
         于是两行记录脱离表格、渲染成正文（纪律写在文件里，记录却不在表里）。
         改成**插到表格最后一行之后**。
      ② 时间只到分钟 + 「目的」写死，同分钟跑两次会得到两行完全相同的记录，
         无法区分差在哪。时间精确到秒，`purpose` 变成形参。
    """
    from datetime import datetime
    p = ROOT / "results" / "test_access_log.md"
    p.parent.mkdir(parents=True, exist_ok=True)
    head = ("| 时间 | 数据集 | seed | c | N | 排序侧可测位宽 | 目的 | 是否已看指标 |\n"
            "|---|---|---|---|---|---|---|---|\n")
    if not p.exists():
        p.write_text("# TEST 访问日志\n\n" + head, encoding="utf-8")

    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    row = (f"| {ts} | {dataset} | {seed} | {c} | {n} | {rank_ok} | {purpose} | 是 |")
    lines = p.read_text(encoding="utf-8").splitlines()
    last = max((i for i, ln in enumerate(lines) if ln.startswith("|")), default=None)
    if last is None:
        lines.extend(head.splitlines())
        last = len(lines) - 1
    lines.insert(last + 1, row)
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")


def t_order_check(model, d: dict, k: int, c: float, split: str = "val") -> dict:
    """温度缩放保不保 `max_k p_k` 的序？

    理论：二分类下 `max p = σ(|z1−z0|/T)`，T 单调，序不变。
          `K≥3` 下 `max p` 取决于 `z_max − logsumexp(z)`，各候选的 logsumexp
          缩减速度不同，序可以反转（反例见方案 §1.3）。

    这里把它变成数字：拟合 T，比较 raw 与 T 之后 top-`c·N` 集合的换手率。
    FordA 应恰为 0，ElectricDevices 应大于 0。若两者都是 0，说明采样点没落进
    反例区间——那也是信息，不能当成「理论错了」。
    """
    from scipy.optimize import minimize_scalar

    z_cal = _logits_of(model, d["xcal"])
    _sk = _split_key(split)
    z_te = _logits_of(model, d[f"x{_sk}"])

    def f(T: float) -> float:
        return nll(_softmax(z_cal / T), d["ycal"])

    T = float(minimize_scalar(f, bounds=(0.05, 20.0), method="bounded").x)

    p_raw, p_t = _softmax(z_te), _softmax(z_te / T)
    conf_raw, conf_t = p_raw.max(1), p_t.max(1)
    argmax_same = float((p_raw.argmax(1) == p_t.argmax(1)).mean())

    kk = int(np.ceil(c * len(conf_raw)))
    from metrics import topk_mask
    m_raw, m_t = topk_mask(conf_raw, kk), topk_mask(conf_t, kk)
    swap = 1.0 - float((m_raw & m_t).sum()) / kk

    # 逐样本的 conf 序是否被改写（换个角度看同一个现象）
    from scipy.stats import spearmanr
    rho = float(spearmanr(conf_raw, conf_t).statistic)

    return {"T": T, "argmax_same": argmax_same, "topc_swap": swap, "spearman": rho,
            f"nll_raw": nll(p_raw, d[f'y{_sk}']), "nll_T": nll(p_t, d[f'y{_sk}'])}


def _plot(rows: list[dict], out: Path, c: float, title: str = "") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    # 左：可靠性图（挑 3 档，避免糊成一团）
    ax = axes[0]
    for r, col in [(rows[0], "black"), (rows[4], "tab:orange"), (rows[-1], "tab:red")]:
        conf, corr = r["conf"], r["correct"]
        edges = np.linspace(0.5, 1.0, 11)
        xs, ys = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (conf >= lo) & (conf < hi)
            if m.sum() >= 5:
                xs.append(conf[m].mean()); ys.append(corr[m].mean())
        ax.plot([0.5, 1], [0.5, 1], "k--", lw=1, alpha=0.5)
        ax.plot(xs, ys, "o-", color=col, ms=3,
                label=f"{'FP32' if r['bits'] == 32 else str(r['bits'])+'-bit'}  ECE={r['ece']*100:.1f}%")
    ax.set_xlabel("mean confidence"); ax.set_ylabel("empirical accuracy")
    ax.set_title("Reliability"); ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # 中：DCal 与 DRank 随位宽（越大越坏）
    ax = axes[1]
    bits = [r["bits"] for r in rows]
    dcal = [r["dcal"] for r in rows]
    drank = [r["drank"] * 100 for r in rows]
    ax.axhline(0, color="k", lw=1)
    ax.plot(range(len(bits)), dcal, "o-", label="DCal (ECE shift)")
    ax.plot(range(len(bits)), drank, "s--", label="DRank (ranking)")
    ax.set_xticks(range(len(bits)))
    ax.set_xticklabels(["FP32" if b == 32 else f"{b}" for b in bits])
    ax.set_xlabel("bits"); ax.set_ylabel("pp  (positive = worse)")
    ax.set_title("Both sides, same unit"); ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # 右：换手率与换手错误率差（DRank 的分解）
    ax = axes[2]
    ax.plot(range(len(bits)), [r["swap_rate"] * 100 for r in rows], "o-", label="swap rate m/K (%)")
    ax2 = ax.twinx()
    ax2.plot(range(len(bits)), [r["swap_err_gap"] * 100 for r in rows], "s--",
             color="tab:red", label="err gap (pp)")
    ax.set_xticks(range(len(bits)))
    ax.set_xticklabels(["FP32" if b == 32 else f"{b}" for b in bits])
    ax.set_xlabel("bits"); ax.set_ylabel("swap rate (%)")
    ax2.set_ylabel("err(A) - err(B) (pp)", color="tab:red")
    ax.set_title("DRank decomposition"); ax.grid(alpha=0.3)
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [l.get_label() for l in lines], fontsize=8, loc="upper left")

    fig.suptitle(f"Vertical slice — {title}, c={c}", y=1.02)
    fig.tight_layout()
    fig.savefig(out / "slice.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
