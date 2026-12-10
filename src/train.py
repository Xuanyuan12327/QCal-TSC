"""训练循环。

配置与方案 §2 一致：Adam lr=1e-3、batch 64、max_epochs 200、patience 20、
按 validation NLL 早停并选最优 epoch。

两个容易被忽略的点
------------------
1. **早停看 NLL 而不是准确率。** 准确率在 90% 附近是阶梯状的，几十个 epoch 不动，
   用它早停会多跑很多轮且选到的 epoch 不稳定。NLL 是连续的，对「概率质量往正确类
   挪了一点」有响应——而本项目的因变量正是概率。
2. **保存 state_dict 而不是 model 对象。** 之后要做 BN 折叠、量化、ONNX 导出，
   全都从 state_dict 重建，避免任何「训练时的模型对象带着额外状态」的隐患。
"""

from __future__ import annotations

import copy
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from metrics import nll

ROOT = Path(__file__).resolve().parents[1]
CKPT_DIR = ROOT / "results" / "checkpoints"

CFG = dict(lr=1e-3, batch=64, max_epochs=200, patience=20, threads=16, weight_decay=0.0)


def set_determinism(seed: int = 0, threads: int = 16) -> None:
    torch.set_num_threads(threads)          # 4 线程会比 16 慢约 1.5×，见 reports/env.md
    torch.manual_seed(seed)
    np.random.seed(seed)
    import random
    random.seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def _logits_of(model: nn.Module, x: np.ndarray, batch: int = 256) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            xb = torch.from_numpy(x[i:i + batch])
            out.append(model(xb).numpy())
    return np.concatenate(out, axis=0)


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def train_one(data: dict, seed: int = 0, cfg: dict | None = None,
              verbose: bool = True, ckpt_dir: Path | None = None
              ) -> tuple[nn.Module, dict]:
    """`ckpt_dir=None` 时写生产目录；**自检必须传临时目录**。

    2026-12-10 踩过：`_self_test` 用 12 epoch 跑一遍，直接把 200 epoch 的
    `forda_s0.pt` 覆盖成 12 epoch 版本，而后来所有分析都从那个文件读权重。
    测试污染生产状态是比算错更坏的错——它不改数字，只改「下次读到的数字」。
    """
    from model import FCN

    c = {**CFG, **(cfg or {})}
    set_determinism(seed, c["threads"])
    rng = np.random.default_rng(seed)

    model = FCN(n_class=int(data.get("n_class", 2)))
    opt = torch.optim.Adam(model.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
    lossf = nn.CrossEntropyLoss()

    xtr = torch.from_numpy(data["xtr"])
    ytr = torch.from_numpy(data["ytr"]).long()
    n = len(xtr)

    best = dict(nll=float("inf"), acc=0.0, epoch=-1, state=None)
    hist = {"ep": [], "tr_loss": [], "val_nll": [], "val_acc": []}
    t0 = time.time()

    for ep in range(1, c["max_epochs"] + 1):
        model.train()
        perm = rng.permutation(n)
        tot = 0.0
        for i in range(0, n, c["batch"]):
            idx = perm[i:i + c["batch"]]
            xb, yb = xtr[idx], ytr[idx]
            opt.zero_grad(set_to_none=True)
            loss = lossf(model(xb), yb)
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        tr_loss = tot / n

        zval = _logits_of(model, data["xval"])
        pval = _softmax(zval)
        vnll = nll(pval, data["yval"])
        vacc = float((zval.argmax(1) == data["yval"]).mean())

        hist["ep"].append(ep)
        hist["tr_loss"].append(tr_loss)
        hist["val_nll"].append(vnll)
        hist["val_acc"].append(vacc)

        if vnll < best["nll"] - 1e-6:
            best = dict(nll=vnll, acc=vacc, epoch=ep,
                        state=copy.deepcopy(model.state_dict()))
        elif ep - best["epoch"] >= c["patience"]:
            if verbose:
                print(f"    early stop @ep{ep}（最优 ep{best['epoch']}）")
            break

        if verbose and (ep % 10 == 0 or ep == 1):
            print(f"    ep{ep:3d}  tr_loss={tr_loss:.4f}  val_nll={vnll:.4f}  "
                  f"val_acc={vacc:.4f}  ({time.time()-t0:.0f}s)")

    model.load_state_dict(best["state"])
    model.eval()
    hist["best_epoch"] = best["epoch"]
    hist["best_val_nll"] = best["nll"]
    hist["best_val_acc"] = best["acc"]
    hist["seconds"] = time.time() - t0

    out_dir = Path(ckpt_dir) if ckpt_dir is not None else CKPT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = data.get("name", "forda")
    torch.save({"state_dict": model.state_dict(), "cfg": c, "seed": seed, "dataset": tag,
                "hist": {k: v for k, v in hist.items() if isinstance(v, list)} | {
                    "best_epoch": best["epoch"], "best_val_acc": best["acc"]}},
               out_dir / f"{tag}_s{seed}.pt")
    return model, hist


def _self_test() -> None:
    """小规模冒烟测试：30 个 epoch 内必须把 val 准确率拉到明显高于随机。"""
    from data import load_forda

    import tempfile
    d = load_forda(verbose=False)
    tmp = Path(tempfile.mkdtemp(prefix="qcal_selftest_"))
    model, h = train_one(d, seed=0, cfg={"max_epochs": 12, "patience": 20},
                         verbose=False, ckpt_dir=tmp)
    ok = []
    ok.append(("val 准确率 > 0.70（12 ep 冒烟）", h["best_val_acc"] > 0.70,
               f"best_val_acc={h['best_val_acc']:.4f} @ep{h['best_epoch']}"))
    ok.append(("val NLL 有限", np.isfinite(h["best_val_nll"]), f"{h['best_val_nll']:.4f}"))
    ck = tmp / "forda_s0.pt"   # 只在临时目录里找，绝不碰生产文件
    ok.append(("checkpoint 落盘", ck.exists(), f"{ck.stat().st_size//1024} KB" if ck.exists() else "缺失"))

    # 重载后必须给出完全相同的 logits（这是「checkpoint 能用」的定义）
    sd = torch.load(ck, weights_only=False)["state_dict"]
    from model import FCN
    m2 = FCN(); m2.load_state_dict(sd); m2.eval()
    a = _logits_of(model, d["xte"][:64])
    b = _logits_of(m2, d["xte"][:64])
    ok.append(("重载后 logits 一致", np.abs(a - b).max() < 1e-6, f"max|Δ|={np.abs(a-b).max():.1e}"))

    print("train.py 冒烟测试")
    for name, passed, info in ok:
        print(f"  [{'PASS' if passed else 'FAIL'}] {name:32s} {info}")
    if not all(p for _, p, _ in ok):
        raise SystemExit("冒烟测试未通过")


if __name__ == "__main__":
    _self_test()
