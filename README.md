# QCal-TSC

时序分类模型权重量化后的预测校准研究（Quantization–Calibration for Time-Series Classification）。

在 FordA 数据集上固定 FCN-1D，比较 FP32 / 8-bit / 4-bit per-channel 权重量化后 top-label ECE 的变化（95% CI），并用温度缩放检验能否修复。weight-only PTQ 模拟，不涉及真实部署。

- 项目方案（目标、步骤、验收标准）：[`docs/项目方案.md`](docs/项目方案.md)
- 修订日志：[`docs/修订日志.md`](docs/修订日志.md)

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

代码尚在搭建中，入口脚本 `scripts/run_all.py` 完成后在此补充运行命令。数据下载方式见方案第 7 步。
