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

from data import load_forda                                    # noqa: E402
from metrics import (confidence_gap, ece, fit_debias_intercepts,  # noqa: E402
                     apply_debias, nll, risk_own_risk_fixed, top_label_conf)
from model import FCN, fold_bn                                  # noqa: E402
from quant import quantize_per_channel_torch                    # noqa: E402
from train import _logits_of, _softmax, train_one               # noqa: E402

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


def degradation(conf: np.ndarray, pred: np.ndarray, conf_ref: np.ndarray,
                y: np.ndarray) -> dict:
    """退化判据：三个互补信号，任一命中即判退化。

    **为什么必须有 acc 信号（实测定标后补的）**：原判据只看「中位 max-prob 掉 >10pp」
    与「单类预测 >90%」。单 seed 实测发现 3-bit 的 acc 从 92% 掉到 67.6%、
    ECE 从 1.37% 涨到 26.2%，但中位 max-prob 反而**上升** 1.2pp、单类占比只有 83.9%
    ——两个信号都不触发。塌陷有两种形态：置信度塌向 0.5（2-bit，单类 100%），
    和**置信度不降反升的过度自信乱判**（3-bit）。只看前者会漏掉后者。

    三个信号分别对应：
      acc 接近多数类基线 -> 分类能力丧失（跨数据集通用，用相对基线而非绝对阈值）
      单类占比 >90%     -> 输出塌成常数
      中位 max-prob 掉 >10pp -> 置信度塌向随机（单向，不取绝对值：置信度上升不是退化）
    """
    med_drop = (np.median(conf_ref) - np.median(conf)) * 100
    cls_share = float(np.bincount(pred, minlength=2).max() / len(pred))
    acc = float((pred == y).mean())
    majority = float(np.bincount(y, minlength=2).max() / len(y))
    acc_ratio = acc / max(majority, 1e-9)

    deg = bool(acc_ratio <= 1.10 or cls_share > 0.90 or med_drop > 10)
    return {"median_prob_drop_pp": float(med_drop),
            "dominant_class_share": cls_share,
            "acc": acc, "majority_baseline": majority, "acc_over_baseline": acc_ratio,
            "degenerate": deg}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--c", type=float, default=0.80)
    ap.add_argument("--force", action="store_true", help="忽略已有 checkpoint 重新训练")
    a = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    print("=" * 70)
    print(f"垂直切片 | seed={a.seed} | c={a.c} | max_epochs={a.epochs}")
    print("=" * 70)

    print("\n[1/5] 数据")
    d = load_forda()

    print("\n[2/5] 训练")
    ck = ROOT / "results" / "checkpoints" / f"forda_s{a.seed}.pt"
    if ck.exists() and not a.force:
        print(f"    复用 {ck.name}")
        blob = torch.load(ck, weights_only=False)
        model = FCN(); model.load_state_dict(blob["state_dict"]); model.eval()
        hist = blob.get("hist", {}) | {"reused": True}
    else:
        model, hist = train_one(d, seed=a.seed, cfg={"max_epochs": a.epochs})
    be, ba = hist.get("best_epoch"), hist.get("best_val_acc")
    print(f"    best epoch={be}  val_acc={ba:.4f}" if ba is not None else f"    best epoch={be}")

    print("\n[3/5] BN 折叠")
    folded = fold_bn(model)
    with torch.no_grad():
        a1 = model(torch.from_numpy(d["xte"][:32]))
        a2 = folded(torch.from_numpy(d["xte"][:32]))
    print(f"    折叠前后 max|Δlogit|={(a1-a2).abs().max().item():.2e}")

    print("\n[4/5] 逐位宽推理")
    yte = d["yte"]
    logits, rows = {}, []
    for b in WIDTHS:
        qm = quantize_model(folded, b)
        logits[b] = _logits_of(qm, d["xte"])
        p = _softmax(logits[b])
        conf, pred = top_label_conf(p)
        correct = (pred == yte).astype(np.float64)
        rows.append({"bits": b, **{"nll": nll(p, yte), "brier": float(
            ((p - np.eye(2)[yte]) ** 2).sum(1).mean())},
            "ece": ece(conf, correct), "acc": float(correct.mean()),
            "gap": confidence_gap(conf, correct),
            "conf": conf, "correct": correct, "pred": pred})

    conf_fix = rows[0]["conf"]                    # FP32 的排序，对所有位宽是同一批
    print(f"    {'bit':>4} {'acc':>7} {'ECE':>7} {'DCal':>7} {'DRank':>7} {'gain':>7} {'acc/基线':>8} {'退化':>4}")
    for r in rows:
        rr = risk_own_risk_fixed(r["conf"], conf_fix, r["correct"], a.c)
        dg = degradation(r["conf"], r["pred"], conf_fix, yte)
        r.update(rr); r.update(dg)
        r["dcal"] = (r["ece"] - rows[0]["ece"]) * 100
        flag = "YES" if dg["degenerate"] else ""
        print(f"    {r['bits']:>4} {r['acc']*100:6.2f}% {r['ece']*100:6.2f}% "
              f"{r['dcal']:+6.2f} {r['drank']*100:+6.2f} {r['gain_own']*100:+6.2f} "
              f"{r['acc_over_baseline']:7.2f}x {flag:>4}")

    print("\n[5/5] 出图")
    _plot(rows, OUT, a.c)

    # 落盘：只存标量，向量另存 npz
    table = [{k: v for k, v in r.items() if not isinstance(v, np.ndarray)} for r in rows]
    (OUT / "slice_table.json").write_text(
        json.dumps({"seed": a.seed, "c": a.c, "rows": table}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    np.savez_compressed(OUT / "slice_logits.npz",
                        **{f"logits_{b}": logits[b] for b in WIDTHS}, y=yte)
    print(f"\n    表 -> {OUT/'slice_table.json'}")
    print(f"    图 -> {OUT/'slice.png'}")
    print(f"    logits -> {OUT/'slice_logits.npz'}")


def _plot(rows: list[dict], out: Path, c: float) -> None:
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

    fig.suptitle(f"Vertical slice, seed 0, FordA, c={c}", y=1.02)
    fig.tight_layout()
    fig.savefig(out / "slice.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
