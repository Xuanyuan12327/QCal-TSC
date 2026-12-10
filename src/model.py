"""FCN-1D 与 BN 折叠。

两条约束必须同时满足，否则量化对象是错的模型：

1. **建模型时 Conv1d 用 `bias=False`** —— 后接 BN 时多一个 bias 是冗余参数，
   而且它会被 BN 的 μ 吸收，量化它没有意义。
2. **折叠后每个 conv 必须 `bias=True`** —— BN 的 `β − γμ/σ` 需要一个落点。
   若折叠函数照抄 `bias=False`，这个位移量就丢了，`eval()` 输出会整体偏移，
   而折叠前后都是「能跑、不报错、准确率看着还行」的状态。

第 2 条由 `selftest()` 锁死，且带一个**负例**：故意丢掉 bias 的折叠必须被抓到。
只测正例的测试证明不了自己有检出能力。

运行：
    python src/model.py
"""

import torch
import torch.nn as nn

CH = (128, 256, 128)
N_CLASS = 2
LEN = 500


class FCN(nn.Module):
    """1→128→256→128→2，三个 conv-bn-relu 块 + 全局平均池化。"""

    def __init__(self, ch=CH, n_class=N_CLASS):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, ch[0], 8, bias=False), nn.BatchNorm1d(ch[0]), nn.ReLU(),
            nn.Conv1d(ch[0], ch[1], 5, bias=False), nn.BatchNorm1d(ch[1]), nn.ReLU(),
            nn.Conv1d(ch[1], ch[2], 3, bias=False), nn.BatchNorm1d(ch[2]), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(ch[2], n_class),
        )

    def forward(self, x):
        return self.net(x)


def _split_parts(model):
    net = model.net
    convs = [m for m in net if isinstance(m, nn.Conv1d)]
    bns = [m for m in net if isinstance(m, nn.BatchNorm1d)]
    linear = [m for m in net if isinstance(m, nn.Linear)][0]
    return convs, bns, linear


def _fold_one(conv, bn, keep_bias=True):
    """把一个 conv + bn 折成单个 conv。keep_bias=False 是故意的错误版本。"""
    scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    w = conv.weight * scale.view(-1, 1, 1)
    b = bn.bias - bn.running_mean * scale          # conv 原本无 bias，只有这一项

    folded = nn.Conv1d(conv.in_channels, conv.out_channels,
                       conv.kernel_size[0], bias=keep_bias)
    with torch.no_grad():
        folded.weight.copy_(w)
        if keep_bias:
            folded.bias.copy_(b)
    return folded


def fold_bn(model, keep_bias=True):
    """返回等效模型：BN 吸收进前置 conv。不修改原模型。

    keep_bias=False 只用于 selftest 的负例，正常调用不要传。
    """
    model.eval()
    convs, bns, linear = _split_parts(model)

    layers = []
    for conv, bn in zip(convs, bns):
        layers += [_fold_one(conv, bn, keep_bias), nn.ReLU()]
    layers += [nn.AdaptiveAvgPool1d(1), nn.Flatten(), linear]

    out = nn.Sequential(*layers)
    out.eval()
    return out


def _make_nontrivial(ch=CH, seed=0):
    """造一个 BN 统计量非平凡的模型。

    新建的 BN 是 running_mean=0 / running_var=1，此时折叠前后恒等且 bias 恰好为 0，
    测试会通过但抓不到任何错。必须把统计量扰动到非平凡位置。
    """
    torch.manual_seed(seed)
    model = FCN(ch).eval()
    _, bns, _ = _split_parts(model)
    with torch.no_grad():
        for bn in bns:
            n = bn.num_features
            bn.running_mean.copy_(torch.randn(n) * 0.5)
            bn.running_var.copy_(torch.rand(n) * 2.0 + 0.5)
            bn.weight.copy_(torch.rand(n) * 0.5 + 0.75)
            bn.bias.copy_(torch.randn(n) * 0.2)
    return model


def _self_test(tol=1e-5) -> list[tuple[str, bool, str]]:
    """BN 折叠的三条断言。**签名与其余五个模块统一**（返回结果列表）。

    2026-12-10 评审 S3 抓到：这里原本叫 `selftest()`、返回 `bool`，于是
    `tests/test_selfchecks.py` 的 `MODULES` 里没有它，`run_all.py --verify`
    走 pytest 时**三条断言被静默跳过**——包括全项目最漂亮的那个负例
    （丢掉 bias 的折叠必须被同一个 tol 抓住，`max|Δ|=0.37` vs `tol=1e-5`）。
    「一键验证」给了绿灯，但验的是旧东西。
    """
    torch.manual_seed(1)
    x = torch.randn(8, 1, LEN)
    model = _make_nontrivial()

    with torch.no_grad():
        ref = model(x)

    out = []

    # 正例：折叠后必须与 eval() 输出一致
    folded = fold_bn(model)
    with torch.no_grad():
        got = folded(x)
    d = (got - ref).abs().max().item()
    out.append(("折叠前后 allclose(1e-5)", d < tol,
                f"max|Δ|={d:.2e}, 参数={sum(p.numel() for p in model.parameters()):,}"))

    # 结构：每个 conv 都必须有 bias（b_folded 的落点）
    convs_f = [m for m in folded if isinstance(m, nn.Conv1d)]
    has_bias = all(c.bias is not None for c in convs_f)
    out.append(("折叠后 conv 全部 bias=True", has_bias,
               f"{sum(c.bias is not None for c in convs_f)}/{len(convs_f)}"))

    # 负例：故意丢掉 bias 的折叠必须被同一个 tol 抓出来
    bad = fold_bn(model, keep_bias=False)
    with torch.no_grad():
        got_bad = bad(x)
    d_bad = (got_bad - ref).abs().max().item()
    out.append(("负例（丢 bias）被同一 tol 抓住", d_bad > tol, f"max|Δ|={d_bad:.2e}"))

    return out


if __name__ == "__main__":
    from _selftest import report
    raise SystemExit(report(_self_test(), "model"))
