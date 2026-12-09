"""数据加载与切分：FordA（2 类）与 ElectricDevices（7 类）。

两个数据集的工作点完全不同，所以切分与 `c` 都不能照抄：

| | FordA | ElectricDevices |
|---|---|---|
| 类别 | 2 | 7 |
| 长度 | 500 | 96 |
| 官方 train / test | 3601 / 1320 | 8926 / 7711 |
| 多数类基线（test） | 51.6% | 25.4% |
| 预期准确率 | ~92% | ~85% |

错误率 `E/N` 差一倍以上，覆盖率 `c` 必须按各自实测重定，不能沿用 0.80。

三条约束：
1. 切分索引存盘（`data/splits/<name>.npz`），任何一次运行都用同一份，
   否则「同一 seed 复现」是假的。
2. z-normalize **逐序列**（用该序列自己的 mean/std），不是全数据集统一。
   UCR 惯例如此；FordA 是发动机噪声、ElectricDevices 是设备功耗，
   序列间绝对幅度不可比，用全局统计量会把「这段特别响」编码成特征。
3. 标签统一转成 0..K-1。aeon 给的是字符串（FordA 是 `-1/1`，ElectricDevices 是 `1..7`）。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SPLIT_SEED = 42

DATASETS = {
    "forda": dict(aeon_name="FordA", n_train=2520, n_val=541, n_class=2, length=500),
    "electricdevices": dict(aeon_name="ElectricDevices", n_train=6248, n_val=1339,
                            n_class=7, length=96),
}


def _znorm(x: np.ndarray) -> np.ndarray:
    m = x.mean(axis=2, keepdims=True)
    s = x.std(axis=2, keepdims=True)
    s = np.where(s > 1e-8, s, 1.0)
    return ((x - m) / s).astype(np.float32)


def _encode_labels(y: np.ndarray, name: str) -> np.ndarray:
    """统一转 0..K-1。FordA 是 '-1'/'1'，ElectricDevices 是 '1'..'7'。"""
    if name == "forda":
        return (y.astype(np.int64) + 1) // 2
    uniq = sorted(np.unique(y.astype(np.int64)).tolist())
    mapping = {v: i for i, v in enumerate(uniq)}
    return np.array([mapping[int(v)] for v in y], dtype=np.int64)


def _download(name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    from aeon.datasets import load_classification

    cfg = DATASETS[name]
    xtr, ytr = load_classification(cfg["aeon_name"], split="train")
    xte, yte = load_classification(cfg["aeon_name"], split="test")
    xtr, xte = xtr.astype(np.float32), xte.astype(np.float32)
    ytr, yte = _encode_labels(ytr, name), _encode_labels(yte, name)

    cache = ROOT / "data" / "raw" / f"{name}.npz"
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, xtr=xtr, ytr=ytr, xte=xte, yte=yte)
    return xtr, ytr, xte, yte


def load_dataset(name: str = "forda", verbose: bool = True) -> dict:
    """返回 dict：xtr, ytr, xval, yval, xcal, ycal, xte, yte, n_class, name。"""
    if name not in DATASETS:
        raise ValueError(f"未知数据集 {name}，可选 {list(DATASETS)}")
    cfg = DATASETS[name]

    cache = ROOT / "data" / "raw" / f"{name}.npz"
    if cache.exists():
        z = np.load(cache)
        xtr, ytr, xte, yte = z["xtr"], z["ytr"], z["xte"], z["yte"]
    else:
        xtr, ytr, xte, yte = _download(name)

    split_path = ROOT / "data" / "splits" / f"{name}.npz"
    if split_path.exists():
        sp = np.load(split_path)
        idx_tr, idx_val, idx_cal = sp["idx_tr"], sp["idx_val"], sp["idx_cal"]
    else:
        rng = np.random.default_rng(SPLIT_SEED)
        perm = rng.permutation(len(xtr))
        a, b = cfg["n_train"], cfg["n_train"] + cfg["n_val"]
        idx_tr, idx_val, idx_cal = perm[:a], perm[a:b], perm[b:]
        split_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(split_path, idx_tr=idx_tr, idx_val=idx_val, idx_cal=idx_cal)

    out = {
        "name": name, "n_class": cfg["n_class"],
        "xtr": _znorm(xtr[idx_tr]), "ytr": ytr[idx_tr],
        "xval": _znorm(xtr[idx_val]), "yval": ytr[idx_val],
        "xcal": _znorm(xtr[idx_cal]), "ycal": ytr[idx_cal],
        "xte": _znorm(xte), "yte": yte,
    }
    if verbose:
        print(f"  {name}: K={cfg['n_class']}  L={xtr.shape[2]}")
        for k in ("tr", "val", "cal", "te"):
            x, y = out[f"x{k}"], out[f"y{k}"]
            dist = np.bincount(y, minlength=cfg["n_class"]).tolist()
            print(f"  {k:4s} X={tuple(x.shape)}  类别分布 {dist}")
    return out


def load_forda(verbose: bool = True) -> dict:
    """向后兼容入口。"""
    return load_dataset("forda", verbose=verbose)


def _self_test() -> None:
    ok = []
    for name in ("forda", "electricdevices"):
        d = load_dataset(name, verbose=False)
        cfg = DATASETS[name]
        n = (len(d["ytr"]), len(d["yval"]), len(d["ycal"]), len(d["yte"]))
        ok.append((f"{name} 尺寸", n[0] == cfg["n_train"] and n[1] == cfg["n_val"], f"{n}"))

        all_y = np.concatenate([d[k] for k in ("ytr", "yval", "ycal", "yte")])
        ok.append((f"{name} 标签 0..K-1",
                   all_y.min() == 0 and all_y.max() == cfg["n_class"] - 1,
                   f"[{all_y.min()}, {all_y.max()}] K={cfg['n_class']}"))

        # 无重叠必须在**索引层**验证：用序列内容做指纹会碰撞
        # （ElectricDevices 的 L=96 前几个点常常相同，指纹法报出 56 条假重叠）
        sp = np.load(ROOT / "data" / "splits" / f"{name}.npz")
        a, bb, c = set(sp["idx_tr"].tolist()), set(sp["idx_val"].tolist()), set(sp["idx_cal"].tolist())
        ov = len(a & bb) + len(a & c) + len(bb & c)
        ok.append((f"{name} 子集无重叠（索引级）", ov == 0, f"重叠 {ov}"))

        m = np.abs(d["xtr"].mean(axis=2)).max()
        ok.append((f"{name} z-norm 生效", m < 1e-5, f"max|mean|={m:.1e}"))

    print("data.py 自检")
    for nm, passed, info in ok:
        print(f"  [{'PASS' if passed else 'FAIL'}] {nm:32s} {info}")
    if not all(p for _, p, _ in ok):
        raise SystemExit("自检未通过")


if __name__ == "__main__":
    _self_test()
