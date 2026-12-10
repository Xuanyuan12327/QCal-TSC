"""自检报告器：把各模块 `_self_test()` 的返回值统一打印。

为什么要有这一层：`_self_test()` 原先各自打印 + `raise SystemExit`，
于是「跑自检」和「pytest 收集测试」是两套互不相通的路径。改成返回
`list[tuple[名称, 是否通过, 说明]]` 之后，同一批断言可以同时被
命令行（`python src/x.py`）和 pytest（`tests/test_selfchecks.py`）消费。

一个物理上的好处：`raise SystemExit` 不是 `AssertionError`，pytest
会把它当收集期错误而不是测试失败——失败信息里看不到是哪一条挂了。
"""

from __future__ import annotations

import sys
from typing import Iterable


def report(results: Iterable[tuple[str, bool, str]], title: str = "自检",
           stream=None) -> int:
    """打印结果并返回退出码（0 全绿 / 1 有失败）。"""
    stream = stream or sys.stdout
    items = list(results)
    print(f"{title} 自检（{len(items)} 项）", file=stream)
    for name, passed, info in items:
        print(f"  [{'PASS' if passed else 'FAIL'}] {name:44s} {info}", file=stream)
    n_fail = sum(1 for _, p, _ in items if not p)
    if n_fail:
        print(f"  {n_fail}/{len(items)} 项未通过", file=stream)
        return 1
    return 0
