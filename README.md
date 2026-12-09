# QCal-TSC

时序分类模型权重量化后，**置信度的可用边界**在哪（Quantization–Calibration for Time-Series Classification）。

在 FordA（备选 ElectricDevices）上固定 FCN-1D，做 per-channel 权重量化（8/6/5/4/3/2-bit，weight-only PTQ 模拟，不涉及真实部署）。测两件事：模型**报出的概率**还准不准（raw ECE，含去偏版本），以及模型**挑自己会做的题的能力**还在不在——用 `DRank = risk_own − risk_fixed` 度量，即「用模型自己的排序挑样本」与「用 FP32 的排序挑同一批样本、交给同一个模型」两者的错误率之差（零假设精确为 0）。主问题不是「量化有没有影响」，而是**这两类用途各自从哪一位宽开始失效、谁先失效、在什么阈值下这个判断成立**。

两处设计要点，也是这个项目唯一有意思的地方：

- **两侧阈值不可共用。** `DRank` 是二阶量（4-bit 量级约 0.5pp），ECE 是一阶量（可动 0–20pp）。硬用统一 pp 阈值会把 `b_rank` 机械地推向低位宽，看上去「排序更脆弱」，其实是两个统计量的阶不同。所以两侧各自用噪声地板归一化（`z = D / max(2×SD_side, 0.2pp)`，`SD_side = median_{可测位宽} sd_b`），再扫一个共用倍数 `k` 求临界值 `k*`，并报出两侧 SESOI 的比值。**退化位宽既不进分子也不进分母**；取中位数而不是均方根，避免被临近悬崖的那一档劫持。
- **退化是删失，不是失效。** 2-bit 塌陷时 ECE 会假性变好（输出趋近 0.5/0.5）。若把退化并进失效集，一旦两个指标全程都没越线就会被判成「2-bit 一起坏」——把「测不出来」写成「一起坏」。所以退化单列 `b_deg`，边界只在可测位宽上取。


- 一页简介（3 分钟版）：[`docs/项目简介.md`](docs/项目简介.md)
- 项目方案（目标、步骤、验收标准）：[`docs/项目方案.md`](docs/项目方案.md)
- 修订日志：[`docs/修订日志.md`](docs/修订日志.md)
- 项目评审（不足与改进依据）：[`docs/项目评审-2026-12-08.md`](docs/项目评审-2026-12-08.md)

**启动时间：2027-01-08（期末考结束后）。** 在此之前仓库只含设计文档，`src/` 与 `scripts/` 为空是预期状态。

## 学习契约完成状态

本项目实现使用 AI 辅助。**代码可以交给 AI，判据和数字审核不能。** 下方清单与方案 [`§9.2`](docs/项目方案.md) 逐条对应，**方案是唯一权威版本**，此处只用来勾进度：

- [ ] 20 个测试向量先用纸笔算过，再与代码对（`docs/手算稿.pdf`）
- [ ] ECE 与 `DRank` 各自己从零写一遍，再与 AI 版对拍（差异 <1e-6）
- [ ] 每位宽关键数字做人工合理性检查（Acc ≈91%？ECE 在 0–20%？8-bit 几乎不动？`DRank(FP32)` 恰为 0？`b_deg` 落在预期位置？）
- [ ] 每个异常先自己写假设，再问 AI（`results/anomalies.md`）
- [ ] 能脱稿回答四个问题：为什么用边界而不是「是否有影响」；为什么排序侧用两版之差而不是 `risk@90` 水平值；为什么两侧阈值必须各自归一化、不能共用一个 pp 数；为什么退化档不能并进失效集

派生必做（不在这 5 条里，但交付物验收要求）：变异测试审计（注入 15 次、分母 14 类、检出率 ≥12）、与 `netcal` / `sklearn.calibration` 对拍。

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

Python 3.11–3.13（**3.13 已实测可用**，torch 2.15.0 有 cp313 轮子），CPU 版 PyTorch，PowerShell 7。实测环境与完整数字见 `reports/env.md`。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip freeze > requirements.txt   # 必须执行，否则「全新环境跑通」无法验收
```

## 运行

按方案 §2 的阶段顺序推进。**阶段 0 已跑过（2026-12-08）**：6.1 s/epoch、10 seeds×200ep 共 3.4 h → 用 128/256/128，不降级。要复测：

```powershell
python scripts/bench_epoch.py     # 两种配置的 秒/epoch、真实 epoch、7 档推理耗时
```

入口脚本 `scripts/run_all.py` 完成后在此补充完整运行命令。数据获取见方案第 7 步（优先 `aeon`，手工解压为兜底）。
