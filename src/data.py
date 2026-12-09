"""数据加载与切分。

FordA：二元分类，L=500，官方 train 3601 / test 1320。

切分策略（写死，不随机重切）
----------------------------
官方 train 3601 → train 2520 / validation 540 / calibration 540（70/15/15）
官方 test 1320 → test（固定，只用于最终评估）

三条约束：
1. 切分索引存盘（`data/splits/forda.npz`），任何一次运行都用同一份，
   否则「同一 seed 复现」是假的。
2. z-normalize **逐序列**（用该序列自己的 mean/std），不是全数据集统一。
   UCR 惯例如此；FordA 是发动机噪声，序列间绝对幅度不可比，用全局统计量
   会把「这段特别响」编码成特征。z-norm 必须在切分**之后**想让它在 train 上
   拟合也行，但逐序列 z-norm 没有跨集泄漏，直接全量做。
3. 标签 `-1/1` → `0/1`。aeon 给的是字符串，转 int 时别直接 `int("-1")` 就完事。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "raw" / "forda.npz"
SPLIT = ROOT / "data" / "splits" / "forda.npz"

N_TRAIN, N_VAL = 2520, 541   # 3601-2520-541 = 540 给 calibration，与方案一致
SPLIT_SEED = 42


def _znorm(x: np.ndarray) -> np.ndarray:
    """x: [N, 1, L] -> 逐序列 z-normalize。零方差序列（理论上不存在）保护。"""
    m = x.mean(axis=2, keepdims=True)
    s = x.std(axis=2, keepdims=True)
    s = np.where(s > 1e-8, s, 1.0)
    return ((x - m) / s).astype(np.float32)


def _download() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    from aeon.datasets import load_classification

    xtr, ytr = load_classification("FordA", split="train")
    xte, yte = load_classification("FordA", split="test")
    ytr = (ytr.astype(np.int64) + 1) // 2          # -1 -> 0, 1 -> 1
    yte = (yte.astype(np.int64) + 1) // 2
    xtr = xtr.astype(np.float32)
    xte = xte.astype(np.float32)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE, xtr=xtr, ytr=ytr, xte=xte, yte=yte)
    return xtr, ytr, xte, yte


def load_forda(verbose: bool = True) -> dict:
    """返回 dict，键：xtr, ytr, xval, yval, xcal, ycal, xte, yte。"""
    if CACHE.exists():
        z = np.load(CACHE)
        xtr, ytr, xte, yte = z["xtr"], z["ytr"], z["xte"], z["yte"]
    else:
        xtr, ytr, xte, yte = _download()

    if SPLIT.exists():
        sp = np.load(SPLIT)
        idx_tr, idx_val, idx_cal = sp["idx_tr"], sp["idx_val"], sp["idx_cal"]
    else:
        # 不重切：第一次运行定下来，之后永远复用
        rng = np.random.default_rng(SPLIT_SEED)
        perm = rng.permutation(len(xtr))
        idx_tr = perm[:N_TRAIN]
        idx_val = perm[N_TRAIN:N_TRAIN + N_VAL]
        idx_cal = perm[N_TRAIN + N_VAL:]
        SPLIT.parent.mkdir(parents=True, exist_ok=True)
        np.savez(SPLIT, idx_tr=idx_tr, idx_val=idx_val, idx_cal=idx_cal)

    out = {
        "xtr": _znorm(xtr[idx_tr]), "ytr": ytr[idx_tr],
        "xval": _znorm(xtr[idx_val]), "yval": ytr[idx_val],
        "xcal": _znorm(xtr[idx_cal]), "ycal": ytr[idx_cal],
        "xte": _znorm(xte), "yte": yte,
    }

    if verbose:
        for k in ("tr", "val", "cal", "te"):
            x, y = out[f"x{k}"], out[f"y{k}"]
            print(f"  {k:4s} X={tuple(x.shape)}  类别分布 {np.bincount(y).tolist()}")
    return out


def _self_test() -> None:
    d = load_forda(verbose=False)
    ok = []

    # 1. 形状与类别数
    ok.append(("train/val/cal/test 尺寸", (len(d["ytr"]), len(d["yval"]), len(d["ycal"]), len(d["yte"]))
               == (N_TRAIN, N_VAL, 540, 1320),
               f"{len(d['ytr'])}/{len(d['yval'])}/{len(d['ycal'])}/{len(d['yte'])}"))

    # 2. 无重叠：三个子集索引不相交
    sets = [set(map(tuple, d["xtr"][:, 0, :5])), set(map(tuple, d["xval"][:, 0, :5])),
            set(map(tuple, d["xcal"][:, 0, :5]))]
    ov = len(sets[0] & sets[1]) + len(sets[0] & sets[2]) + len(sets[1] & sets[2])
    ok.append(("train/val/cal 无样本重叠", ov == 0, f"重叠 {ov} 条"))

    # 3. z-norm 生效：逐序列均值≈0 方差≈1
    m = np.abs(d["xtr"].mean(axis=2)).max()
    s = d["xtr"].std(axis=2)
    ok.append(("z-norm 后均值≈0、方差≈1", m < 1e-5 and abs(s.mean() - 1) < 1e-3,
               f"max|mean|={m:.1e}, std均值={s.mean():.4f}"))

    # 4. 标签只有 0/1
    all_y = np.concatenate([d[k] for k in ("ytr", "yval", "ycal", "yte")])
    ok.append(("标签仅 {0,1}", set(np.unique(all_y).tolist()) == {0, 1},
               f"{np.unique(all_y).tolist()}"))

    # 5. 复跑切分必须完全一致（切分存盘的验证）
    again = load_forda(verbose=False)
    same = np.array_equal(d["xtr"], again["xtr"]) and np.array_equal(d["yte"], again["yte"])
    ok.append(("重载后切分完全一致", same, "逐元素相等"))

    print("data.py 自检")
    for name, passed, info in ok:
        print(f"  [{'PASS' if passed else 'FAIL'}] {name:28s} {info}")
    if not all(p for _, p, _ in ok):
        raise SystemExit("自检未通过")


if __name__ == "__main__":
    _self_test()
