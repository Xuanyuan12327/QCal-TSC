# QCal-TSC

时序分类模型权重量化后的预测校准研究（Quantization–Calibration for Time-Series Classification）。

在 FordA（或 ECG5000）上固定 FCN-1D，做 per-channel 权重量化（8/6/5/4/3-bit，weight-only PTQ 模拟，不涉及真实部署），测两件事：**置信度还准不准**（NLL / ECE）与**模型还知不知道自己会做什么**（AURC / selective accuracy）。核心问题是这两个方向会不会相反——校准指标改善而可选择性退化。

- 项目方案（目标、步骤、验收标准）：[`docs/项目方案.md`](docs/项目方案.md)（v2）
- 修订日志：[`docs/修订日志.md`](docs/修订日志.md)
- 项目评审（不足与改进依据）：[`docs/项目评审-2026-12-08.md`](docs/项目评审-2026-12-08.md)

## 目录结构

```text
QCal-TSC/
├─ configs/        # 实验配置、预注册
├─ data/
│  ├─ raw/         # 原始数据（不进 Git）
│  ├─ splits/      # 冻结的划分索引
│  └─ processed/   # 归一化参数（不进 Git）
├─ docs/           # 项目方案、修订日志
├─ notebooks/      # toy 练习、最小演示
├─ papers/         # 论文和阅读笔记
├─ reports/        # 实验报告、图表、一页摘要
├─ results/        # CSV、日志、logits、checkpoints
├─ scripts/        # run_all.py 等入口
├─ src/            # 正式代码
├─ tests/          # 单元测试
├─ requirements.txt
└─ .gitignore
```

## 环境

Python 3.11 / 3.12，CPU 版 PyTorch，PowerShell 7。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

## 运行

代码尚在搭建中。第一步不是写模型，而是先跑算力预算脚本确认训练能不能在寒假内跑完：

```powershell
python scripts/bench_epoch.py     # 输出 秒/epoch 与 3 seeds 预计耗时，决定是否降到 64/128/64
```

入口脚本 `scripts/run_all.py` 完成后在此补充完整运行命令。数据获取方式见方案第 7 步（优先 `aeon`，手工解压为兜底）。
