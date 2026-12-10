# QCal-TSC

**时序分类模型的权重压到几位时，「报出的概率」与「挑自己会做的题」这两种本事会失效？谁先失效？**

固定 FCN-1D（26 万参数），做 per-output-channel 权重量化，在两个工作点完全不同的数据集上测两条互不替代的曲线：

- **FordA**：2 类，L=500，准确率 ~92%
- **ElectricDevices**：7 类，L=96，准确率 ~72%，多数类只占 25%

![FordA 垂直切片](results/slice_forda/slice.png)

> 单 seed 试跑（seed 0，c=0.80），用于验证链路，**不是主结果**。主实验为 10 seeds。
> **这批数字读的是 TEST 集（N=1320），已在 `results/test_access_log.md` 记为预注册前探索，只能用于定参数量级，不能进确认性结论。**
> 同一 checkpoint 在 validation（N=541）上重跑，`b_cal` 仍是 3，但 `b_rank` 从 4 变成「≤4（删失）」——**小样本的方向是漏报，不是误报**。两侧都在 `results/slice_forda{,_test}/slice_table.json` 的 `boundary` 字段里。

## 三个实测数字

| 量 | 结果 | 口径 |
|---|---|---|
| 模型体积 | **1044 KB → 271 KB（25.9%）** | FP32 ONNX → QOperator INT8（`per_channel=True`、激活 QUInt8，**W8A8 静态**）；理论下限 25%，多出 0.9% 是 scale/zero_point |
| CPU 延迟 | **0.46 ms → 0.14 ms（3.3×）** | 同一 onnxruntime CPU EP，batch=1，p50 |
| 可靠性代价 | ECE **1.37% → 1.55%**，`DRank` **0 → +0.19pp** | INT8（W8A8）vs FP32 |

顺带回答一个模拟做不出来的问题：**纯 weight-only 8-bit 模拟与真 INT8 差多少** —— ECE 差 0.11pp、`DRank` 差 0.19pp。8-bit 上激活量化的额外代价基本可忽略。
> 口径注意：这一列是**含激活量化的 W8A8 静态量化**，与主线（weight-only QDQ）不是同一个方案，只能并列成「部署对照」，不能并列成「同一件事的真实版本」。

## 两个指标，量级差 26 倍

| | 测什么 | 单位 | FordA 峰值 | ElectricDevices 峰值 |
|---|---|---|---|---|
| `DCal = ECE(b) − ECE(FP32)` | 报出的概率准不准 | 百分点 | **+24.8**（3-bit） | **+40.9**（2-bit） |
| `DRank = risk_own(b) − risk_fixed(b)` | 还挑不挑得动题 | 百分点 | **+0.95**（4-bit） | **+14.8**（2-bit） |

`risk_own` 用 b 自己的排序保留 top-`c`，`risk_fixed` 用 FP32 的排序保留**同一批数量**、交给同一个 b——两版相减，整体难度被一阶消掉，零假设精确为 0。

两者在 FordA 上差 26 倍，在 ElectricDevices 上只差 2.8 倍。这个比值本身就是结论的一部分：**「同一单位」不等于「同一含义」**。

## 两个数据集的崩法不一样

| 位宽 | FordA `DRank` | ED `DRank` | 机制（用 `(m/K)×Δerr` 分解） |
|---|---|---|---|
| 5/4-bit | +0.66 / +0.95 | +0.18 / +1.13 | 换手 4–6%，错误率差 +15~22pp：**少数高错样本冲进保留集** |
| 3-bit | −0.95 | −0.58 | **不是机制读数**：`ΔAcc` 已跌到 −24.7 / −6.6pp，FP32 的排序失去参照资格，`DRank` 归零/转负是定义域越界 |
| 2-bit | −1.70 | **+14.8** | FordA 单类塌陷；ED 换手 24% 且差 **+61.8pp**，拒识能力反转（`gain = −7.2pp`） |

**`DRank` 的符号不是好坏的方向键，也不是永远可读。** 它成立的前提是「FP32 的排序仍是有效参照」；`ΔAcc` 跌破 −5pp 后这个前提消失，`DRank` 会系统性折返为 0 或负——那是**定义域边界**，不是「排序变好」。所以 `DRank` 必须与 `ΔAcc`、`selective_gain` 同表，且分侧删失（见方案 §1.2 `可测_rank`）。

## 一个被实测证实的理论断言

温度缩放对 `max_k p_k` 的排序，二分类下严格保持、`K≥3` 下不保证。实测：

| 数据集 | `K` | argmax 一致率 | top-80% 集合换手率 | Spearman |
|---|---|---|---|---|
| FordA | 2 | 100.0% | **0.00%** | 0.9999996 |
| ElectricDevices | 7 | 100.0% | **0.44%** | 0.99982 |

`0.00%` 与 `0.44%` 的差就是这条断言的全部内容。它意味着：在 7 类数据上，**任何用 T 缩放做的「校准后排序」与原始排序不是同一个排序**，两者不可互换。

## 当前进度

| 项 | 状态 |
|---|---|
| 设计（方案 + 预注册 + 6 轮第三方复核） | 完成 |
| 数据/训练/折叠/量化/指标 模块 | 完成，四条自检 30 项全绿（约 10 s） |
| FordA 单 seed 垂直切片 | **完成**（8 分钟全链路） |
| ElectricDevices 单 seed 切片 | **完成**（3 分钟） |
| ONNX INT8 闭环 | **完成**（体积/延迟/可靠性） |
| 10 seeds 主实验 | 待启动（2027-01-08，期末考后） |
| 5 类核心变异审计 | 待启动 |

## 快速开始

```bash
python -m venv .venv && .venv/Scripts/activate     # Windows
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

python scripts/run_all.py --verify                        # 四条自检，约 10 秒
python scripts/run_all.py --stage slice                   # FordA 全链路，约 8 分钟
python scripts/run_slice.py --dataset electricdevices     # 7 类工作点，约 3 分钟
python scripts/run_all.py --stage onnx                    # INT8 数字，约 10 秒
```

产物：`results/slice_forda/`、`results/slice_electricdevices/`（表 + 图 + logits）、`results/onnx/int8_report.json`。

## 两处设计取舍

**两侧阈值不可共用。** `DRank` 是二阶量（换手率 × 换手样本的错误率差），`DCal` 是一阶量。硬用统一 2pp 会把 `b_rank` 机械推向低位宽，看上去「排序更脆弱」，其实是两个统计量的阶不同。做法：两侧各自用**三层噪声地板**归一化，再扫一个共用倍数 `k`：

```
SESOI_side(b) = max( 2×SD_side , 2×SE_b , 0.2pp )      # 逐档取，不能跨档取中位数
z_side(b)     = D_side(b) / SESOI_side(b)
```

三层分别管**训练噪声**（10 seeds 才有）、**抽样噪声**（同一批评估样本上的重采样抖动，seed 再多也不变小）、**相关度地板**（与 N 无关的工程判断）。第三层曾写成 `240/N`，等于把「相关度」与「抽样噪声」塞进一个符号——在 ElectricDevices 的 N=7711 上会把地板压到 0.03pp，让 14 条样本的效应被判失效。已撤销。

**退化是删失，不是失效。** 塌陷档的指标不可解释，但也不能算「坏掉」。并进失效集会造出伪并列：两个指标全程没越线、只有 2-bit 塌了，却得到 `b_cal = b_rank = 2` →「一起坏」。所以退化单列 `b_deg`，边界只在可测位宽上取。

**退化判据是四个信号，不是两个**，且三个都是实测逼出来的：`acc ≤ 1.10×多数类基线` / 单类预测 >90% / 中位 max-prob 低 >10pp / `selective_gain < 0`。少任何一个都会漏：3-bit 在 FordA 上是「过度自信地乱判」（置信度不降反升），2-bit 在 ED 上是「置信度与正确性反相关」。

## 文档

| 文件 | 内容 |
|---|---|
| [`docs/项目简介.md`](docs/项目简介.md) | 一页版，3 分钟 |
| [`docs/项目方案.md`](docs/项目方案.md) | **唯一权威规格**：定义、步骤、验收 |
| [`docs/项目评审-2026-12-08.md`](docs/项目评审-2026-12-08.md) | 六轮第三方复核与逐条处理 |
| [`docs/修订日志.md`](docs/修订日志.md) | 十三次修订，含作废声明 |
| [`docs/learning_log.md`](docs/learning_log.md) | **必须亲手写透的模块 + 已踩过的坑** |
| [`reports/env.md`](reports/env.md) | 实测环境与算力预算 |

## 环境

Python 3.11–3.13（3.13 实测可用），CPU 版 PyTorch 2.15.0 + onnxruntime 1.32，16 线程。
FordA 6.1 s/epoch，ElectricDevices 2.9 s/epoch；10 seeds × 200 ep：前者 3.4 h、后者 3.0 h。详见 `reports/env.md`。
