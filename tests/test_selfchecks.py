"""把六个模块的 `_self_test()` 冻进 pytest。

`model` 是 2026-12-10 评审 S3 补进列表的：它此前叫 `selftest()`、返回 `bool`，
不在 `MODULES` 里，于是 `run_all --verify` 走 pytest 时 BN 折叠那三条断言
（含 `max|Δ|=0.37 vs tol=1e-5` 的负例）被静默跳过。

**为什么需要这一层。** 这些断言原本只在 `python src/x.py` 时跑，
而没有任何东西会去跑它——于是「有了测试」只是一句声明。2026-12-10
之前 `tests/` 只有一个 `.gitkeep`，同时项目里已经有 57KB 代码和
一批要写进报告的结论数字。这层薄壳把「跑过自检」变成「每次改动都必须跑过」。

`_self_test()` 现在返回 `list[tuple[名称, 是否通过, 说明]]`，不再是
`raise SystemExit`——`SystemExit` 在 pytest 里是收集期错误，失败信息
里看不到是哪一条挂了。

`train` 单列：它既慢（12 epoch）又要额外守一条「不许写生产目录」的约束，
两条断言共用同一次训练（session 级缓存），避免跑两遍。
"""

import importlib

import pytest

from conftest import ROOT

MODULES = ["data", "metrics", "model", "quant", "train", "validity"]


@pytest.fixture(scope="session")
def run_selfcheck():
    """模块名 -> `_self_test()` 的结果，session 内只跑一次。"""
    cache = {}

    def get(name):
        if name not in cache:
            cache[name] = importlib.import_module(name)._self_test()
        return cache[name]

    return get


def _failures(out):
    return [(n, i) for n, p, i in out if not p]


@pytest.mark.parametrize("mod", [m for m in MODULES if m != "train"])
def test_module_selfcheck(mod, run_selfcheck):
    out = run_selfcheck(mod)
    assert out, f"{mod}._self_test() 返回空列表——断言被静默删掉了"
    fails = _failures(out)
    assert not fails, (
        f"{mod}: {len(fails)}/{len(out)} 项失败\n"
        + "\n".join(f"    {n} | {i}" for n, i in fails)
    )


@pytest.fixture(scope="session")
def train_selftest():
    """跑一次 train 自检，返回 (结果, 跑之前的生产目录快照, 跑之后的)。

    快照用 (mtime_ns, size) 而不是只看文件名：自检覆盖同名文件时
    文件名不变，只有 mtime 和大小会变。
    """
    ckpt = ROOT / "results" / "checkpoints"

    def snap():
        return {p.name: (p.stat().st_mtime_ns, p.stat().st_size)
                for p in sorted(ckpt.glob("*.pt"))}

    before = snap()
    out = importlib.import_module("train")._self_test()
    after = snap()
    return out, before, after


def test_train_selfcheck_passes(train_selftest):
    out, _, _ = train_selftest
    assert out, "train._self_test() 返回空列表"
    fails = _failures(out)
    assert not fails, (
        f"train: {len(fails)}/{len(out)} 项失败\n"
        + "\n".join(f"    {n} | {i}" for n, i in fails)
    )


def test_train_selfcheck_leaves_production_checkpoints_alone(train_selftest):
    """自检不得改写 `results/checkpoints/`——2026-12-10 真踩过。

    `train._self_test()` 用 12 epoch 跑一遍后直接写 `forda_s0.pt`，
    把 200 epoch 的生产 checkpoint 覆盖成 12 epoch 版本
    （`best_epoch 11 / val_acc 0.8965`，原 `72 / 0.9168`）。
    它不改任何已有的数字，只改「下次读到的数字」——比算错更隐蔽。
    """
    _, before, after = train_selftest
    added = sorted(set(after) - set(before))
    removed = sorted(set(before) - set(after))
    changed = sorted(k for k in set(before) & set(after) if before[k] != after[k])
    assert not (added or removed or changed), (
        "自检改动了生产 checkpoint："
        f"新增={added} 删除={removed} 改写={changed}"
    )
