"""边界求解（方案 §1.2 / §1.4）的接口契约。

与 `validity._self_test()` 有意重叠一部分断言，但守的是不同的事：
自检守「函数算得对不对」，这里守「调用方会不会用错」——
长度不匹配、位宽顺序、`k` 的单调性、删失语义，都在这一层挡下来。

**这几条一红，就意味着报告里的 `b_cal = 3` / `b_rank ≤ 3` 不再成立。**
"""

import numpy as np
import pytest

from validity import DEFAULT_FLOOR_PP, sesoi, width_boundary

BITS = [8, 6, 5, 4]


def test_sesoi_takes_whichever_layer_is_largest():
    """三层各接管一次，确认不是「取平均」也不是「只看一层」。"""
    assert sesoi(None, None) == pytest.approx(DEFAULT_FLOOR_PP)      # 只剩相关度地板
    assert sesoi(None, 0.05) == pytest.approx(DEFAULT_FLOOR_PP)      # 抽样噪声太小
    assert sesoi(None, 0.46) == pytest.approx(0.92)                  # 抽样噪声接管
    assert sesoi(0.30, 0.10) == pytest.approx(0.60)                  # 训练噪声接管
    assert sesoi(0.10, 0.10) == pytest.approx(DEFAULT_FLOOR_PP)      # 两层都小


def test_sesoi_ignores_nan_layers():
    """`nan` 表示「这一层还没测」，不是「这一层等于 0」。"""
    assert sesoi(np.nan, 0.46) == pytest.approx(0.92)
    assert sesoi(None, np.nan) == pytest.approx(DEFAULT_FLOOR_PP)


def test_floor_is_per_width_not_median():
    """逐档 max 让 4-bit 越线、5-bit 不越；median 会让 5-bit 也越线。

    FordA 单 seed 实测：`d = [0, 0, 0.66, 0.95]`、`se = [0, 0, 0.34, 0.46]`。
    若把三层压成 `median_b(2×se) = 0.34pp`，`z(5-bit) = 1.94` 会判失效，
    `b_rank` 落到 5；逐档 max 给出 `z(5-bit) = 0.97`，`b_rank = 4`。
    **一位宽之差就是这么来的，所以这条要钉死。**
    """
    bw = width_boundary(BITS, [0.0, 0.0, 0.66, 0.95], [0.0, 0.0, 0.34, 0.46],
                        [True] * 4, [False] * 4)
    z = {r["bits"]: r["z"] for r in bw["per_width"]}
    assert bw["b_fail"] == 4
    assert z[4] > 1.0 > z[5]
    assert z[5] == pytest.approx(0.66 / 0.68, rel=1e-6)


def test_ragged_inputs_raise():
    """并列列表长度不齐必须炸，不能靠 `zip` 静默截断。"""
    with pytest.raises(ValueError):
        width_boundary([8, 6], [0.0, 0.0], [0.0], [True, True], [False, False])
    with pytest.raises(ValueError):
        width_boundary([8, 6], [0.0, 0.0], [0.0, 0.0], [True], [False, False])


def test_b_fail_is_the_highest_failing_width():
    """位宽越大越早坏，所以 `b_fail` 取 `max`，与传入顺序无关。

    注意这条同时是对齐契约的检查：只反转 `bits` 而不反转 `d`/`se`
    会让 8-bit 拿到 4-bit 的读数——列表是**按位对齐**的，不是按位宽索引的。
    """
    kw = dict(d_pp=[0.0, 0.0, 0.66, 0.95], se_pp=[0.0, 0.0, 0.34, 0.46],
              measurable=[True] * 4, degenerate=[False] * 4)
    assert width_boundary(BITS, **kw)["b_fail"] == 4

    rev = dict(d_pp=list(reversed(kw["d_pp"])), se_pp=list(reversed(kw["se_pp"])),
               measurable=kw["measurable"], degenerate=kw["degenerate"])
    assert width_boundary(list(reversed(BITS)), **rev)["b_fail"] == 4

    # 反例：只反转 bits 不反转对齐的数据 -> 读数错位，b_fail 变成 8
    assert width_boundary(list(reversed(BITS)), **kw)["b_fail"] == 8


def test_k_is_monotone():
    """`k` 越大越难越线——`k*` 扫描的全部意义建立在这条上。"""
    d = [0.0, 0.0, 0.66, 0.95]
    se = [0.0, 0.0, 0.34, 0.46]
    args = (BITS, d, se, [True] * 4, [False] * 4)
    prev = 33          # 比任何位宽都大
    for k in (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0):
        bf = width_boundary(*args, k=k)["b_fail"]
        cur = bf if bf is not None else -1
        assert cur <= prev, f"k={k} 时 b_fail={bf} 反而更高（单调性破了）"
        prev = cur
    assert width_boundary(*args, k=0.5)["b_fail"] == 5
    assert width_boundary(*args, k=2.0)["b_fail"] is None


def test_censored_boundary_is_not_minus_infinity():
    """全程未越线 → 只能断言 `b_fail ≤ b_upper`，不能写 `b_fail = −∞`。

    `b_upper = min(M) − 1`：可测集是 8–4 时，3-bit 以下没有读数，
    「从未越线」只是右删失（right-censoring），不是「确认安全」。
    """
    bw = width_boundary(BITS, [0.0] * 4, [0.0] * 4, [True] * 4, [False] * 4)
    assert bw["b_fail"] is None
    assert bw["fail_censored"] is True
    assert bw["b_upper"] == min(BITS) - 1 == 3
    assert bw["b_usable"] == 3


def test_side_specific_censoring_moves_b_upper():
    """同一批数据，参照失效让排序侧只截到 4-bit，而校准侧能读到 3-bit。"""
    cal = width_boundary([8, 6, 5, 4, 3, 2], [0.0] * 4 + [np.nan] * 2,
                         [0.0] * 4 + [np.nan] * 2,
                         [True] * 5 + [False], [False, False, False, False, False, True])
    rank = width_boundary([8, 6, 5, 4, 3, 2], [0.0] * 4 + [np.nan] * 2,
                          [0.0] * 4 + [np.nan] * 2,
                          [True] * 4 + [False] * 2, [False] * 6)
    assert cal["b_upper"] == 2 and rank["b_upper"] == 3
    # 两侧的 b_fail 都是删失态，但 b_usable 由各自的可测集决定
    assert cal["b_usable"] == 2 and rank["b_usable"] == 3


def test_degenerate_widths_stay_out_of_the_measurable_set():
    """退化档不进 `b_fail`（它没有读数），但必须进 `b_deg`（工程下限要用）。"""
    bw = width_boundary([8, 6, 5, 4, 3, 2],
                        [0.0, 0.0, 0.66, 0.95, np.nan, np.nan],
                        [0.0, 0.0, 0.34, 0.46, np.nan, np.nan],
                        [True] * 5 + [False],
                        [False, False, False, False, False, True])
    assert bw["b_fail"] == 4
    assert bw["b_deg"] == 2
    assert bw["b_usable"] == 4          # max(b_fail, b_deg)
    assert bw["measurable_bits"] == [8, 6, 5, 4, 3]
