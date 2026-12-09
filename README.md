# QCal-TSC

**时序分类模型的权重压到几位时，「报出的概率」与「挑自己会做的题」这两种本事会失效？谁先失效？**

固定 FCN-1D（26 万参数），在 FordA（2 类，L=500）与 ElectricDevices（7 类，L=96）上做
per-output-channel 权重量化，测两条互不替代的曲线，并给出敏感层混合精度前沿 + 真实 INT8 部署数字。

![垂直切片](results/slice/slice.png)

> 单 seed 试跑（2026-12-09，seed 0，c=0.80），用于验证链路，**不是主结果**。主实验为 10 seeds，待启动。

## 三个实测数字（真跑出来的，不是估的）

| 量 | 结果 | 口径 |
|---|---|---|
| 模型体积 | **1044 KB → 271 KB（25.9%）** | FP32 ONNX → QOperator INT8；理论下限 25%，多出的 0.9% 是 scale/zero_point |
| CPU 延迟 | **0.46 ms → 0.14 ms（3.3×）** | 同一 onnxruntime CPU EP，batch=1，p50 |
| 可靠性代价 | ECE **1.37% → 1.55%**，`DRank` **0 → +0.19pp** | INT8（W8A8）vs FP32 |

顺带回答了一个模拟做不出来的问题：**纯 weight-only 8-bit 模拟与真 INT8（含激活量化）差多少** —— ECE 差 0.11pp、`DRank` 差 0.19pp。在 8-bit 上，激活量化的额外代价基本可以忽略。

## 两个指标，为什么不能只用一个

| | 测什么 | 单位 | 量级 |
|---|---|---|---|
| `DCal = ECE(b) − ECE(FP32)` | 报出的概率准不准 | 百分点 | 3-bit 实测 +24.8pp |
| `DRank = risk_own(b) − risk_fixed(b)` | 还挑不挑得动题 | 百分点 | 峰值 +0.95pp |

`risk_own` 用 b 自己的排序保留 top-`c`，`risk_fixed` 用 FP32 的排序保留**同一批数量**、交给同一个 b——两版相减，整体难度被一阶消掉，零假设精确为 0。

（不用 `risk@90` 的水平值：FordA 工作点上 119 个错误对 132 个拒识槽位，水平值在那里退化为准确率的仿射函数。）

## 当前进度

| 项 | 状态 |
|---|---|
| 设计（方案 + 预注册 + 5 轮第三方复核） | 完成 |
| 数据/训练/折叠/量化/指标 模块 | 完成，四条自检全绿 |
| 单 seed 垂直切片 | **完成**（8 分钟全链路） |
| ONNX INT8 闭环 | **完成**（体积/延迟/可靠性三数字） |
| 10 seeds 主实验 | 待启动（2027-01-08，期末考后） |
| ElectricDevices 并列主表 | 待启动 |
| 变异测试审计（5 类核心） | 待启动 |

## 快速开始

```bash
python -m venv .venv && .venv/Scripts/activate     # Windows
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

python scripts/run_all.py --verify        # 四条自检，约 10 秒
python scripts/run_all.py --stage slice   # 单 seed 全链路，约 8 分钟
python scripts/run_all.py --stage onnx    # INT8 部署数字，约 10 秒
```

产物落在 `results/slice/`（表 + 图 + logits）与 `results/onnx/`（模型 + `int8_report.json`）。

## 两处设计取舍

**两侧阈值不可共用。** `DRank` 是二阶量（换手率 × 换手样本的错误率差），`DCal` 是一阶量。同一个「2pp」在两侧的严格度差一个数量级——实测 `DCal` 峰值 24.8pp 而 `DRank` 峰值 0.95pp，差 26 倍。硬用统一阈值会把 `b_rank` 机械推向低位宽，看上去「排序更脆弱」，其实是两个统计量的阶不同。做法：两侧各自用噪声地板归一化（`z = D / max(2×SD_side, 0.2pp)`，`SD_side = median_{可测位宽} sd_b`），再扫一个共用倍数 `k`。

**退化是删失，不是失效。** 塌陷档的指标不可解释，但也不能算「坏掉」。并进失效集会造出伪并列：两个指标全程没越线、只有 2-bit 塌了，却得到 `b_cal = b_rank = 2` →「一起坏」。所以退化单列 `b_deg`，边界只在可测位宽上取，`Δb` 只用 `b_fail`。

## 文档

| 文件 | 内容 |
|---|---|
| [`docs/项目简介.md`](docs/项目简介.md) | 一页版，3 分钟 |
| [`docs/项目方案.md`](docs/项目方案.md) | **唯一权威规格**：定义、步骤、验收 |
| [`docs/项目评审-2026-12-08.md`](docs/项目评审-2026-12-08.md) | 六轮第三方复核与逐条处理 |
| [`docs/修订日志.md`](docs/修订日志.md) | 十二次修订，含作废声明 |
| [`docs/learning_log.md`](docs/learning_log.md) | **必须亲手写透的模块 + 已踩过的坑** |
| [`reports/env.md`](reports/env.md) | 实测环境与算力预算 |

## 环境

Python 3.11–3.13（3.13 实测可用），CPU 版 PyTorch 2.15.0 + onnxruntime 1.32，16 线程。
FordA 单 epoch 6.1 s，10 seeds × 200 ep 约 3.4 h。完整实测见 `reports/env.md`。

## 一句话

`DCal` 和 `DRank` 都在说「量化让模型变差了」，但它们说的不是同一件事，量级也差一个数量级以上。
这个项目的全部工作，是把**这两句话各自的失效边界**测出来，而不是把它们混成一个「量化有影响」。
