# QCal-TSC

时序分类模型权重量化后，**置信度的可用边界**在哪（Quantization–Calibration for Time-Series Classification）。

在 FordA（备选 ElectricDevices）上固定 FCN-1D，做 per-channel 权重量化（8/6/5/4/3/2-bit，weight-only PTQ 模拟，不涉及真实部署）。测两件事：模型**报出的概率**还准不准（raw ECE，含去偏版本），以及模型**挑自己会做的题的能力**还在不在——用 `DRank = risk_own − risk_fixed` 度量参考，即「用模型自己的排序挑样本」与「用 FP32 的排序挑同一批样本、交给同一个模型」两者的错误率之差。两侧同为百分点单位、同为「越大越坏」。主问题不是「量化有没有影响」，而是**这两类用途各自从哪一位宽开始失效、谁先失效、在什么阈值下这个判断成立**——这个量必然有定义，不会因为效应太小而作废。最后给出敏感层子空间内的混合精度前沿。

> 排序侧为什么不用 `risk@90` 的水平值：FordA 的工作点上 119 个错误对 132 个拒识槽位（比值 0.90），水平值在那里退化为准确率的仿射函数。两版相减后基准错误率被一阶消掉，零点还是精确的。

- 一页简介（3 分钟版）：[`docs/项目简介.md`](docs/项目简介.md)
- 项目方案（目标、步骤、验收标准）：[`docs/项目方案.md`](docs/项目方案.md)
- 修订日志：[`docs/修订日志.md`](docs/修订日志.md)
- 项目评审（不足与改进依据）：[`docs/项目评审-2026-12-08.md`](docs/项目评审-2026-12-08.md)

**启动时间：2027-01-08（期末考结束后）。** 在此之前仓库只含设计文档，`src/` 与 `scripts/` 为空是预期状态。

## 学习契约完成状态

本项目实现使用 AI 辅助。**代码可以交给 AI，判据和数字审核不能。** 下方清单与方案 [`§9.2`](docs/项目方案.md) 逐条对应，**方案是唯一权威版本**，此处只用来勾进度：

- [ ] 19 个测试向量先用纸笔算过，再与代码对（`docs/手算稿.pdf`）
- [ ] ECE 与 `DRank` 各自己从零写一遍，再与 AI 版对拍（差异 <1e-6）
- [ ] 每位宽关键数字做人工合理性检查（Acc ≈91%？ECE 在 0–20%？8-bit 几乎不动？`DRank(FP32)` 恰为 0？）
- [ ] 每个异常先自己写假设，再问 AI（`results/anomalies.md`）
- [ ] 能脱稿回答四个问题：为什么用边界而不是「是否有影响」；为什么排序侧用两版之差而不是 `risk@90` 水平值；为什么不用 Kendall τ；置换对照退化与量化一样大时还能不能说「量化特有」

派生必做（不在这 5 条里，但交付物验收要求）：变异测试审计（13 类计入分母，检出率 ≥11）、与 `netcal` / `sklearn.calibration` 对拍。

**这几条比代码质量更能决定这个项目对执行者的价值。** 全部由 AI 完成的项目，代码全绿也没有证明力。

## 目录结构

```text
QCal-TSC/
├─ configs/        # 实验配置、预注册
├─ data/
│  ├─ raw/         # 原始数据（不进 Git）
│  ├─ splits/      # 冻结的划分索引
│  └─ processed/   # 归一化参数（不进 Git）
├─ docs/           # 方案、修订日志、简介、评审
├─ notebooks/      # toy 练习、临时脚本
├─ papers/         # 论文和阅读笔记
├─ reports/        # 报告、图表、env.md
├─ results/        # CSV、日志、logits、checkpoints
├─ scripts/        # run_all.py、bench_epoch.py、prepare_data.py
├─ src/            # 正式代码
├─ tests/          # 单元测试
├─ requirements.txt
└─ .gitignore
```

## 环境

Python 3.11 / 3.12（**不要用 3.13**，torch 轮子兼容性不稳），CPU 版 PyTorch，PowerShell 7。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip freeze > requirements.txt   # 必须执行，否则「全新环境跑通」无法验收
```

## 运行

按方案 §2 的阶段顺序推进。第一阶段第一个动作是算力预算脚本，它决定通道数与后面所有时间安排：

```powershell
python scripts/bench_epoch.py     # 输出 秒/epoch 与 3 seeds 预计耗时，决定是否降到 64/128/64
```

入口脚本 `scripts/run_all.py` 完成后在此补充完整运行命令。数据获取见方案第 7 步（优先 `aeon`，手工解压为兜底）。
