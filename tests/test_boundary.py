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


# --------------------------------------------------------------------------- #
# k 扫描 / 判据切换的契约（2026-12-10 评审 S2/S3/S5 逼出来的三条）
# --------------------------------------------------------------------------- #


def _rows(pairs, measurable=None):
    """(bits, d_pp, se_pp) -> per_width 形状的列表（`width_boundary` 的输出接口）。"""
    out = []
    for i, (b, d, se) in enumerate(pairs):
        out.append({"bits": b, "d_pp": d, "se_pp": se, "z": d / max(se * 2, 0.2),
                    "sesoi_pp": max(se * 2, 0.2),
                    "measurable": True if measurable is None else measurable[i],
                    "degenerate": False})
    return out


def test_k_star_is_none_when_it_changes_sign_twice():
    """多次变号时 `k_star` 必须是 `None`，不能照样返回一个数。

    旧实现的 bug：输出里同时有 `sign_changes=2` 和 `k_star=1.0438`——
    规则（方案 §1.4「不取 k*」）与实现直接冲突，而读者只看得见那个数。
    """
    from validity import compare_boundaries

    # cal 侧一个 8-bit 的大 z（低 k 时越线）+ 3-bit 的更大 z；rank 侧一个 4-bit 的 z
    cal = _rows([(8, 0.5, 0.5), (6, 0.0, 0.4), (5, 0.0, 0.4), (4, 0.0, 0.4), (3, 20.0, 1.0)])
    rank = _rows([(8, 0.0, 0.5), (6, 0.0, 0.4), (5, 0.0, 0.4), (4, 1.0, 0.45), (3, -1.0, 1.0)],
                 measurable=[True, True, True, True, False])
    cmp5 = compare_boundaries(cal, rank)
    assert cmp5["sign_changes"] >= 2
    assert cmp5["k_star"] is None
    assert cmp5["k_star_positive_edge"] is not None      # 留作备查，但不能叫 k*
    assert cmp5["k_star_suppressed"] is True


def test_k_star_is_kept_when_sign_is_stable():
    """符号稳定时才配叫 `k*`——否则上一条会退化成「永远返回 None」。"""
    from validity import compare_boundaries

    cal = _rows([(8, 0.0, 0.5), (6, 0.0, 0.4), (5, 0.0, 0.4), (4, 0.0, 0.4), (3, 20.0, 1.0)])
    rank = _rows([(8, 0.0, 0.5), (6, 0.0, 0.4), (5, 0.0, 0.4), (4, 1.0, 0.45), (3, -1.0, 1.0)],
                 measurable=[True, True, True, True, False])
    cmp5 = compare_boundaries(cal, rank)
    assert cmp5["sign_changes"] < 2
    assert cmp5["k_star"] is not None


def test_narrow_window_is_downgraded_not_a_conclusion():
    """`k=1` 所在区间占不到 20% 时，结论必须降级为「阈值依赖」。

    这条挡的是「4.18% 的轴段被写成核心结论」——一个可能撑不住的点估计
    被当成发现，比算错更难被发现，因为它长得像好消息。
    """
    from validity import SHARE_MIN_FOR_CONCLUSION, compare_boundaries

    # 区间端点就是 z 本身：把两侧的 z 顶到 1.0 附近，区间自然变窄
    # rank 5-bit z=0.98、4-bit z=1.04 -> 「+1」段只有 [0.98, 1.04)
    cal = [{"bits": 8, "z": 0.10, "measurable": True},
           {"bits": 6, "z": 0.0, "measurable": True},
           {"bits": 5, "z": 0.0, "measurable": True},
           {"bits": 4, "z": 0.20, "measurable": True},
           {"bits": 3, "z": 20.0, "measurable": True}]
    rank = [{"bits": 8, "z": 0.0, "measurable": True},
            {"bits": 6, "z": 0.0, "measurable": True},
            {"bits": 5, "z": 0.98, "measurable": True},
            {"bits": 4, "z": 1.04, "measurable": True},
            {"bits": 3, "z": -1.0, "measurable": False}]
    cmp5 = compare_boundaries(cal, rank)
    assert cmp5["at_k1"]["share"] < SHARE_MIN_FOR_CONCLUSION
    assert cmp5["conclusion_grade"] == "阈值依赖"


def test_mirror_rule_splits_the_two_datasets():
    """信号 5 必须在 FordA 3-bit 命中、在 ED 3-bit 不命中。

    这是「一个删失决定控制三种结论」的守门人：若它把 ED 也命中，
    ED 唯一能硬说的 3-bit 校准退化就没了。
    """
    from validity import mirror_of_accuracy

    assert mirror_of_accuracy(24.83, 24.70)          # FordA 3-bit
    assert not mirror_of_accuracy(5.40, 6.56)        # ED 3-bit（|ΔAcc| 不够 10pp）
    assert not mirror_of_accuracy(0.51, 2.27)        # FordA 4-bit（崩塌程度不够）
