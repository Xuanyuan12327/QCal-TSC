# QCal-TSC 项目方案

> 时序分类模型权重量化后的预测校准研究。执行人：大一新生，普通电脑 CPU，PowerShell 7。
> 更新：2026-12-08

---

## 1. 做什么

把一个时序分类模型（FCN-1D，数据集 FordA）的权重从 FP32 降到 8-bit、4-bit，看三件事：

1. 准确率掉多少；
2. 模型说的“置信度”还准不准（top-label ECE 变了多少，带 95% 置信区间）；
3. 一个温度缩放能不能把校准修回来。

不预设方向：量化可能让校准变好、变坏或不变，测出来算。

**不做的事**：真实 INT8 部署、压缩率/速度/能耗测量、激活量化、QAT、Transformer、跨数据集泛化。

---

## 2. 交付物（P0，必须完成）

| # | 交付物 | 验收 |
|---|---|---|
| 1 | 可运行的代码文件夹 | 全新虚拟环境下 `python scripts/run_all.py` 能从原始数据跑到图表 |
| 2 | FordA 主实验：FP32 / 8-bit / 4-bit × 3 seeds | 每个 seed、每个位宽的 logits 都保存为文件 |
| 3 | 主结果表 | Accuracy、Macro-F1、NLL、Brier、top-label ECE、confidence gap、T、ECE-after-T、selective accuracy@80/90/95%、AURC |
| 4 | 三张图 | ECE vs 位宽（带 95% CI）；4-bit 可靠性图（温度缩放前后，标每箱样本数）；risk-coverage 曲线 |
| 5 | 一页预注册 | 在看 TEST 之前写好并 git commit |
| 6 | 4 页实验报告 PDF | 每个数字能追溯到 `results/*.csv`；有 Limitations |
| 7 | README | 三条命令跑通 |

有余量再加（P1）：6/5-bit 位宽、per-tensor 对照、FordB 复现。再有余量（P2）：ElectricDevices、classwise ECE、Notebook。

---

## 3. 时间安排

| 阶段 | 时间 | 每周 | 做什么 | 最低完成线 |
|---|---|---|---|---|
| Ⅰ 学期内 | 12 月到期末考前 | 4–6 h | 装环境、toy 1D CNN、读 Guo 2017 温度缩放部分、下载 FordA | toy 准确率 >90%；FordA shape 核对通过 |
| Ⅱ 寒假 | 寒假前 3 周 | 15–20 h | 见下方三张表 | 主终点 CI 出来；报告初稿 |
| Ⅲ 开学后 | 开学前 2 周 | 4–6 h | 干净环境复现、报告定稿、一页摘要 | 交付齐全 |

**寒假 Week 1**：数据审计、画图、划分、归一化、基线、FCN 实现、32 条样本过拟合测试、FP32 正式训练（约 25–40 h）

**寒假 Week 2**：指标库 + 手算向量测试、FP32 验证集评估 + 功效检查、QDQ + BN 折叠 + 测试、pilot、写预注册并 commit（约 25–40 h）

**寒假 Week 3**：温度缩放、risk-coverage、主实验（3 seeds、TEST 评估一次）、自动汇总、报告初稿（约 25–40 h）

春节周不排任务，整体顺延。每周日花 30 分钟回答：本周产出了什么文件？卡在哪？下周第一个动作？范围有没有膨胀？

---

## 4. 数据划分与使用规则

官方 TRAIN（3601 条）按类别分层切成三份，`random_state=42`，索引存到 `data/splits/forda_split.json`，之后所有 seed 共用这一份。

| 划分 | 比例 | 用途 | 不能用于 |
|---|---|---|---|
| train | 70% | 训练模型 | 调参看 TEST、拟合温度 |
| validation | 15% | early stopping、pilot 检查、accuracy gate、选主位宽 | 最终结论 |
| calibration | 15% | 只拟合温度 T | 训练、early stopping、选模型 |
| test | 官方 TEST（1320 条） | 预注册之后只评估一次 | 调参、选位宽、选 T |

**TEST 访问规则**

1. 评估脚本先在 validation 上完整跑通（CSV 列名、图、日志全部对齐），再允许加 `--split test`；
2. 每次读 TEST 在 `results/test_access_log.md` 记一行：时间、跑了什么、原因、是否看到指标；
3. 第一次跑 TEST 出 bug（路径、列名、dtype），允许修完重跑，但要在预注册的“偏差记录”里写明错在哪、修了什么；
4. 看过 TEST 指标后再改任何配置，这轮作废，重新走预注册。

---

## 5. 实施步骤

### 阶段 A：环境与数据（12 月）

**第 1 步 检查已有软件**

```powershell
$PSVersionTable.PSVersion      # 用 7.x，直接开 pwsh
python --version
where python
git --version
code --version
```

已有 Python 3.11/3.12、Git、VS Code 就直接用，不重装。缺 Python 才装 3.11 64 位，勾选 Add Python to PATH。
完成物：`setup_log.md`。通过：三条版本命令都有输出。

**第 2 步 建项目文件夹**

```text
QCal-TSC/
├─ configs/        # 实验配置、预注册
├─ data/
│  ├─ raw/         # 原始数据，不进 Git
│  ├─ splits/      # 冻结的划分索引
│  └─ processed/   # 归一化参数
├─ notebooks/      # toy 练习、最小演示
├─ papers/         # 论文和笔记
├─ reports/        # 报告、图、一页摘要
├─ results/        # CSV、日志、checkpoints、logits
├─ scripts/        # run_all.py
├─ src/           # 正式代码
├─ tests/         # 单元测试
├─ README.md
├─ requirements.txt
└─ .gitignore
```

**第 3 步 虚拟环境**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
where python      # 第一行必须指向 .venv
```

被 ExecutionPolicy 拦住就先执行 `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`。

**第 4 步 依赖**

先试 `python -c "import torch, numpy, pandas, scipy, sklearn, matplotlib, yaml"`，缺什么装什么：

```powershell
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy pandas scipy scikit-learn matplotlib pyyaml pytest tqdm
python -m pip freeze > requirements.txt
```

只装 CPU 版 torch，不碰 CUDA。

**第 5 步 Git**

`.gitignore` 写入：

```text
.venv/
__pycache__/
*.pyc
data/raw/
data/processed/
results/checkpoints/
.ipynb_checkpoints/
```

```powershell
git init
git add .
git commit -m "Initialize QCal-TSC"
```

交付用 zip 打包（排除 `.venv`、`data/raw`、`results/checkpoints`），不强制 GitHub。

**第 6 步 toy 1D CNN（Week 0 学习）**

生成两类正弦波（频率不同，加噪声），各 500 条，长度 128。用 `nn.Conv1d(1,16,5)` + BN + ReLU + `AdaptiveAvgPool1d(1)` + `nn.Linear(16,2)` 训练。
完成物：`notebooks/01_toy_1d_cnn.ipynb`。通过：验证集准确率 >90%。跑不通不要开始 FordA。

**第 7 步 下载并检查 FordA**

UCR 2018 压缩包地址：https://www.cs.ucr.edu/~eamonn/time_series_data_2018/ ，按页面说明取密码，解压到 `data/raw/`，只保留 FordA。

```powershell
python -c "import pandas as pd; d=pd.read_csv('data/raw/FordA_TRAIN.tsv',sep='\t',header=None); print(d.shape); print(d.head(3)); print(d.iloc[:,0].value_counts())"
```

必须满足：`FordA_TRAIN.tsv` 形状 `(3601, 501)`，`FordA_TEST.tsv` 形状 `(1320, 501)`，标签只有 −1 和 1 两种。

**标签映射（必做）**：UCR 标签是 −1/+1，读入后映射成 `{−1: 0, +1: 1}`，否则 `CrossEntropyLoss` 报 `Target is out of bounds`。映射写进 `reports/data_notes.md`。

数据审计：检查缺失值、无穷值、常数列、每类样本数；随机抽 3 条序列算 mean/std，判断 UCR 是否已逐序列 z-normalize（通常已经是）。
完成物：`reports/data_notes.md`。

---

### 阶段 B：FP32 基线（寒假 Week 1）

**第 8 步 画数据图**

每类随机画 3 条序列，存 `reports/figures/forda_samples.png`。知道模型输入是 `[batch, 1, 500]`。

**第 9 步 划分并冻结**

用 `sklearn.model_selection.train_test_split` 做两次分层切分（先 70/30，再把 30 切成 15/15），索引存 JSON。检查三份索引无交集、类别比例接近。
完成物：`data/splits/forda_split.json`。

**第 10 步 归一化**

只用 train 部分，对全部样本、全部时间点算一个全局 mean/std，应用到四个 split，存 `data/processed/forda_normalization.json`。std 接近 0 时加 `1e-8`。报告里写一句“UCR 可能已逐序列归一化，本实验统一用 train 全局 mean/std”。

**第 11 步 两个基线**

1. 多数类基线：输出训练集类别频率（例如 `[0.51, 0.49]`），NLL/Brier/ECE 都有定义；
2. 1-NN 欧氏距离：`sklearn.neighbors.KNeighborsClassifier(n_neighbors=1)`，只报 Accuracy/Macro-F1。

完成物：`results/forda_simple_baselines.csv`。通过：多数类准确率约 50–55%，1-NN 不低于多数类。

**第 12 步 FCN-1D 模型**

```text
输入 [B, 1, 500]
→ Conv1d(1, 128, kernel_size=8, bias=False) + BatchNorm1d(128) + ReLU
→ Conv1d(128, 256, kernel_size=5, bias=False) + BatchNorm1d(256) + ReLU
→ Conv1d(256, 128, kernel_size=3, bias=False) + BatchNorm1d(128) + ReLU
→ AdaptiveAvgPool1d(1) → Flatten → Linear(128, 2)
```

不加 Dropout、注意力、数据增强。引用 Wang et al. 2017。
完成物：`src/model.py`。通过：随机输入 `[4,1,500]` 前向输出 `[4,2]`，无 NaN，打印参数量（约 26 万）。

**第 13 步 32 条样本过拟合**

从 train 取 32 条，关闭 early stopping，训练 100 轮，训练准确率应接近 100%。学不会就查标签映射、损失函数、学习率、输入 shape。

**第 14 步 正式训练 FP32**

```yaml
seed: 0
batch_size: 64
optimizer: adam
learning_rate: 0.001
max_epochs: 200
early_stopping_patience: 20
selection_metric: validation_nll
```

每轮在 validation 上算 NLL，保存最好的 checkpoint。calibration 不参与训练和早停。
完成物：`results/checkpoints/forda_seed0_fp32.pt`、`results/logs/forda_seed0_train.csv`。通过：validation 准确率 ≥85%，checkpoint 重载后 logits 一致。

---

### 阶段 C：指标与量化（寒假 Week 2）

**第 15 步 指标库 `src/metrics.py`**

实现：

- Accuracy、Macro-F1（`sklearn.metrics`）
- NLL：`-mean(log p_y)`，`p` 裁剪到 ≥1e-12
- Brier（对类别求和，再对样本平均）：`mean_i Σ_k (p_ik − y_ik)²`
- top-label ECE：`c_i = max_k p_ik`，`z_i = 1[argmax p_i == y_i]`，
  `ECE = Σ_m (|B_m|/N) · |acc(B_m) − conf(B_m)|`
- confidence gap：`mean(c_i) − accuracy`
- risk-coverage：按 `c_i` 从高到低排序，coverage 取 0.05–1.00，selective accuracy 是前 `ceil(coverage·N)` 条的准确率，AURC 用梯形积分

**ECE 分箱写死为**：`idx = np.argsort(conf, kind="stable")`，`bins = np.array_split(idx, 10)`。不要用 `pd.qcut` 或分位数阈值，置信度重复时会报错或把样本塞进一个箱。另用 15 个等宽箱再算一次 ECE，放附录做敏感性分析。

**手算测试向量（`tests/test_metrics.py`，误差 <1e-6）**

| 向量 | 设置 | 期望 |
|---|---|---|
| 二分类全对 | 100 条 `p=[0.9,0.1]`，标签全 0 | acc=1，ECE=0.1，CG=−0.1，NLL≈0.105 |
| 二分类全错 | 同上，标签全 1 | acc=0，ECE=0.9，CG=0.9 |
| 二分类半对半错 | 50 条 `p=[0.9,0.1]` 标签 0；50 条 `p=[0.6,0.4]` 标签 1 | acc=0.5，ECE=0.35，CG=0.25 |
| 三分类全对 | `p=[0.8,0.1,0.1]`，标签 0 | ECE=0.2，Brier=0.06 |
| 三分类全错 | 同上，标签 1 | ECE=0.8，Brier=1.46 |
| 三分类半对半错 | 50 条标签 0 `p=[0.8,0.1,0.1]`；50 条标签 1 `p=[0.5,0.3,0.2]` | acc=0.5，ECE=0.35，CG=0.15 |

通过：六个向量全过，100 条相同置信度不报错，空箱不 NaN。

**第 16 步 FP32 验证集评估 + 功效检查**

在 validation 上算全部指标，画可靠性图。
功效检查：对 validation logits 做 10000 次 paired bootstrap，得到 ΔECE 的 95% CI 半宽 `w_val`，按 `w_test ≈ w_val × sqrt(540/1320) ≈ 0.64·w_val` 折算。`w_test < 1pp` 则 SESOI 定 2pp；`w_test ≥ 1pp` 则 SESOI 定 3pp，并把 ΔNLL 加为并列指标。
完成物：`results/forda_fp32_validation.csv`、`results/power_check.md`。

**第 17 步 QDQ 量化 `src/quantize.py`**

对每个输出通道 `o`（Conv1d 和 Linear 的权重按第 0 维分通道）：

```text
qmax = 2^(b−1) − 1
amax_o = max(|W[o]|)
scale_o = amax_o / qmax          # amax_o == 0 时 scale_o = 1
Wq[o] = clamp(round(W[o] / scale_o), −qmax, qmax)
Wdq[o] = Wq[o] · scale_o
```

bias、BN 参数、输入、激活保持 FP32。每个位宽都从同一个 FP32 checkpoint `copy.deepcopy` 出来，推理前 `model.eval()`。

**BN 折叠**（先 `eval()`，复制模型，折叠，再量化；折叠后不再训练）：

```text
std = sqrt(running_var + eps)
W_folded = W · (gamma / std)[:, None, None]
b_folded = beta − gamma · mean / std          # conv 没有 bias 时
```

折叠后把 `conv.weight` 换成 `W_folded`，新建 `nn.Parameter(b_folded)` 做 bias，forward 里跳过原 BN。

**测试（`tests/test_quantize.py`）**

1. 输出形状不变
2. 全零权重、全等权重、含极端 outlier 的层都不产生 NaN
3. 同一位宽重复执行结果一致
4. 不同位宽不修改原始 FP32 checkpoint（`data_ptr` 不同）
5. 量化 MSE 单调下降：MSE(8-bit) < MSE(4-bit) < MSE(2-bit)
6. BN 折叠前后，`eval()` 模式下同一批输入的输出 `allclose(atol=1e-5)`
7. NumPy 参考实现（`src/quantize_numpy_reference.py`）与 PyTorch 实现逐元素一致

**第 18 步 PyTorch API 对照（限时 2 小时）**

用 `torch.ao.quantization.fake_quantize.FakeQuantize`（`qscheme=torch.per_channel_symmetric`，`axis=0`）对同一层做 8-bit 伪量化，比较量化后权重的 MSE 是否同量级。配不出来就记“未完成”跳过，第 17 步的 NumPy 参考已经够用。

**第 19 步 pilot（validation）**

用 seed 0 的 FP32 checkpoint 生成 8-bit 和 4-bit 模型，在 validation 上算全部指标，画可靠性图。
完成物：`results/forda_pilot_quantization.csv`。通过：8-bit 与 FP32 准确率差距 ≤1–2pp。

**在这一步定主位宽**：4-bit 在 validation 上比 FP32 掉超过 5pp，就不进主结论，主位宽改为 8-bit；4-bit 掉不超过 5pp，主位宽就是 4-bit。结果写进预注册第 6 节。

---

### 阶段 D：温度缩放与主实验（寒假 Week 3）

**第 20 步 预注册**

把下面的内容填完，存 `configs/preregistration.md`，`git commit`，之后才允许碰 TEST。

```markdown
# 预注册
日期 / 代码 commit / 数据文件 hash（Get-FileHash）

1. 主问题：FordA 上 per-channel 权重量化后 top-label ECE 相对 FP32 是否变化
2. 假设：变差 / 变好 / |ΔECE| < SESOI 实际等价，不预设方向
3. 主终点：ΔECE = ECE(主位宽) − ECE(FP32)，top-label，10 等频箱，FordA TEST
   3 seeds（0/1/2），paired bootstrap 10000 次，95% CI，每个 seed 单列
   并列指标：ΔNLL
4. SESOI：__pp（依据 results/power_check.md）
5. Accuracy gate：validation 上掉 >5pp 不进主结论
6. 主位宽：__bit
7. 数据：官方 TRAIN 70/15/15，seed=42；TEST 只用一次
8. 模型：FCN-1D，batch 64，Adam lr 1e-3，最多 200 轮，patience 20，按 validation NLL 选
9. 量化：per-output-channel symmetric，BN 先折叠，bias FP32，FP32/8/4-bit
10. 指标：Acc、Macro-F1、NLL、Brier、ECE、CG、T、ECE-after-T、selective acc、AURC
11. 探索性（不用于确证）：6/5-bit、3/2-bit、per-tensor、FordB
12. 偏差记录：任何偏离预注册的修改，写日期、原因、影响
```

**第 21 步 温度缩放 `src/calibrate.py`**

`p = softmax(logits / T)`。每个位宽、每个 seed 单独拟合 T：只在 calibration 的 logits 上，用 `scipy.optimize.minimize_scalar` 最小化 NLL，`bounds=(0.01, 100)`。T 落在边界就报告“边界解”。
对 calibration 重采样 1000 次重拟合 T，报告 `T ± 95% CI`。
检查：T 前后 argmax 不变、Accuracy 不变；同时报 T 后的 NLL/Brier/ECE。
完成物：`results/forda_temperature.csv`、`reports/figures/nll_vs_T.png`。

**第 22 步 risk-coverage**

对 FP32/8/4-bit × 3 seeds，按置信度排序，算 coverage=80%/90%/95% 的 selective accuracy 和 AURC，温度缩放前后各算一次。
完成物：`results/forda_risk_coverage.csv`、`reports/figures/risk_coverage.png`。

**第 23 步 主实验**

1. 同一 split、同一配置训练 seed 0/1/2 的 FP32
2. 每个 seed 生成 8-bit、4-bit QDQ 模型
3. 每个位宽在 calibration 上拟合 T
4. 在 validation 上 sanity check
5. 确认预注册已 commit，在 TEST 上评估一次，所有 logits 存 `results/logits/`
6. 主终点：ΔECE（主位宽 − FP32），每个 bootstrap 重采样内对 3 个 seed 取平均，取 2.5%/97.5% 分位数
7. 主表列出每个 seed 的 ΔECE 和符号；三个 seed 符号不一致就写“方向依赖初始化”
8. ΔNLL 用同样方法算 CI，并列报告

完成物：`results/forda_main.csv`、`results/forda_main_summary.csv`、三张主图。

**第 24 步 自动汇总**

`src/aggregate_results.py` 读所有 CSV 生成表和图，禁止手改数字。删掉 `reports/figures/` 后一条命令能重建。

---

### 阶段 E：报告与复现（开学后）

**第 25 步 报告（4 页）**

| 节 | 页 | 内容 |
|---|---|---|
| 摘要 | 0.4 | 问题、方法、主结果含 CI、结论 |
| 引言 | 0.8 | 动机、三个研究问题 |
| 相关工作 | 0.6 | Guo 2017、QTZ4TSC、AAAI 2026 量化与不确定性 |
| 方法 | 1.0 | 数据划分、FCN、QDQ 公式、BN 折叠、温度、指标 |
| 结果 | 1.0 | 主表、三张图、每个 seed 的符号 |
| 局限与结论 | 0.6 | 下面的局限、3 条结论 |

局限必须写：weight-only PTQ 模拟，无真实压缩/加速；无激活量化/QAT；单模型单数据集；3 seeds 未纳入 split variance；ECE 依赖分箱；不声称跨域或部署效果。

导出 PDF 用 WPS/Word 另存，不装 LaTeX。

**第 26 步 干净环境复现**

新建 `.venv_repro`，按 README 安装，从原始 FordA 跑 `python scripts/run_all.py`，确认 CSV 和图都能生成。README 写成三条命令。

**第 27 步 一页摘要与请教**

带三个真实数字（Δaccuracy、ΔECE 及 CI、T）和一张主表，找一个具体技术问题，先问课程老师/TA/学长，有完整结果后再考虑联系外部导师。

---

## 6. 判读规则

- 95% CI 完全落在 ±SESOI 内 → “实际等价”
- CI 不含 0 且超出 SESOI → “检测到差异”，按观察方向描述
- CI 跨 0 但超出 ±SESOI → “未检测到显著差异，不能排除重要差异”，不能写“无影响”
- 三个 seed 的 ΔECE 符号不一致 → “方向依赖初始化”

---

## 7. 时间不够时的删减顺序

1. 视频、Notebook
2. ElectricDevices
3. FordB
4. 消融、3/2-bit
5. 6/5-bit
6. 额外 seed

不能砍：数据划分与 TEST 隔离、accuracy gate、ECE 手算测试、QDQ 测试、主终点 CI、预注册、Limitations、可复现 README。

---

## 8. 必读文献

1. Guo et al. 2017, *On Calibration of Modern Neural Networks*（温度缩放部分）https://proceedings.mlr.press/v70/guo17a/guo17a.pdf
2. Meyer et al. 2026, *On the Post-Training Quantization of Deep CNN for Time Series Classification*（实验设置与主结果）https://ecml-aaltd.github.io/aaltd2026/articles/oral/204-QTZ4TSC_AALTD_ECML_PKDD.pdf
3. Liang et al. 2026, *On the Impact of Weight Quantization on DNN Uncertainty*（写引言时读）https://www.lamda.nju.edu.cn/zhangsq/papers/2026-uncertainty-aaai.pdf
4. Wang et al. 2017, *Time Series Classification from Scratch with Deep Neural Networks*（FCN 原文）https://arxiv.org/abs/1611.06455
