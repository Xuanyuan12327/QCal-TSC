"""算力预算实测：决定通道数，进而决定后面所有时间安排。

启动当天运行（约 2–3 分钟）：
    python scripts/bench_epoch.py
    python scripts/bench_epoch.py 8        # 指定 torch 线程数

输出四件事：
  1. 两种通道配置的 s/epoch（训练，含反向；同一 batch 反复迭代 = 缓存友好上限）
  2. 3 seeds × 80 epochs 的预计总耗时
  3. 纯推理吞吐（量化扫描、置换对照都是纯推理，按 7 个位宽 × 1320 条估）
  4. 真实 epoch 墙钟（39 个不同 batch，实际会遇到的数字）

第 1 与第 4 条差多少就是缓存乐观偏差。2520×1×500 float32 只有 5 MB，
实测两者只差 3%，因为整个训练集本来就在 L3 里。
"""

import sys
import time

try:
    import torch
    import torch.nn as nn
except ImportError:
    print("缺少 torch。先建虚拟环境并安装 CPU 版：\n"
          "  python -m venv .venv\n"
          "  .\\.venv\\Scripts\\Activate.ps1\n"
          "  python -m pip install torch --index-url https://download.pytorch.org/whl/cpu")
    sys.exit(1)

TRAIN_N = 2520          # FordA TRAIN 3601 × 70%
TEST_N = 1320           # 官方 TEST
BATCH = 64
ITERS = 40
N_WIDTHS = 7            # FP32 + 8/6/5/4/3/2


class FCN(nn.Module):
    def __init__(self, ch=(128, 256, 128), n_class=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, ch[0], 8, bias=False), nn.BatchNorm1d(ch[0]), nn.ReLU(),
            nn.Conv1d(ch[0], ch[1], 5, bias=False), nn.BatchNorm1d(ch[1]), nn.ReLU(),
            nn.Conv1d(ch[1], ch[2], 3, bias=False), nn.BatchNorm1d(ch[2]), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(ch[2], n_class),
        )

    def forward(self, x):
        return self.net(x)


def bench_train(ch, length=500):
    model = FCN(ch)
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    lossf = nn.CrossEntropyLoss()
    x = torch.randn(BATCH, 1, length)
    y = torch.randint(0, 2, (BATCH,))

    for _ in range(3):                                   # 预热，避免把首次分配算进去
        opt.zero_grad(); lossf(model(x), y).backward(); opt.step()

    t0 = time.perf_counter()
    for _ in range(ITERS):
        opt.zero_grad(); lossf(model(x), y).backward(); opt.step()
    per_batch = (time.perf_counter() - t0) / ITERS
    return per_batch * (TRAIN_N / BATCH)


def bench_infer(ch, length=500):
    model = FCN(ch).eval()
    x = torch.randn(256, 1, length)                       # 推理用大 batch，贴近真实评估
    with torch.no_grad():
        for _ in range(3):
            model(x)
        t0 = time.perf_counter()
        for _ in range(ITERS):
            model(x)
    per_sample = (time.perf_counter() - t0) / (ITERS * 256)
    return per_sample


def bench_real_epoch(ch, epochs=3, length=500):
    """真实 epoch：39 个不同 batch，含 optimizer.step。返回稳态 s/epoch。"""
    model = FCN(ch)
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    lossf = nn.CrossEntropyLoss()
    x = torch.randn(TRAIN_N, 1, length)
    y = torch.randint(0, 2, (TRAIN_N,))

    times = []
    for _ in range(epochs):
        perm = torch.randperm(TRAIN_N)
        t0 = time.perf_counter()
        model.train()
        for i in range(0, TRAIN_N - BATCH + 1, BATCH):
            idx = perm[i:i + BATCH]
            opt.zero_grad()
            lossf(model(x[idx]), y[idx]).backward()
            opt.step()
        times.append(time.perf_counter() - t0)
    return sum(times[1:]) / (epochs - 1)          # 丢掉首个 epoch（分配 + 升温）


def main():
    threads = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    torch.set_num_threads(threads)
    print(f"torch {torch.__version__} | threads={threads} | batch={BATCH} | len=500\n")

    results = {}
    for ch in [(128, 256, 128), (64, 128, 64)]:
        s_epoch = bench_train(ch)
        s_infer = bench_infer(ch) * (TEST_N * N_WIDTHS)    # 7 档 × 1320 条的纯推理秒数
        results[ch] = s_epoch
        print(f"{ch}  {s_epoch:6.1f} s/epoch   "
              f"3 seeds×80ep ≈ {s_epoch * 240 / 3600:4.1f} h   "
              f"7 档推理 ≈ {s_infer:4.1f} s")

    s = results[(128, 256, 128)]
    s_real = bench_real_epoch((128, 256, 128))
    print(f"\n真实 epoch（39 个不同 batch，128/256/128）: {s_real:.2f} s  "
          f"| 1 seed×80ep ≈ {s_real * 80 / 60:.1f} min  "
          f"| 3 seeds ≈ {s_real * 240 / 3600:.2f} h")
    print(f"缓存乐观偏差: {(s_real / s - 1) * 100:+.0f}%  "
          f"（训练集仅 {TRAIN_N * 500 * 4 / 1e6:.0f} MB，本就全在 L3）")

    if s < 60:
        verdict = "用 128/256/128"
    elif s <= 120:
        verdict = "保持 128/256/128，3 seed 分 3 天跑，不并行"
    else:
        verdict = "立刻降级 64/128/64，并把降级写进 Limitations"

    print(f"\n结论：{verdict}")
    print("把上面几行与 CPU 型号、Python/torch 版本一起记进 reports/env.md。")


if __name__ == "__main__":
    main()
