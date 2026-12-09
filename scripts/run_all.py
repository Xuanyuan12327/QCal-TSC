"""一条命令复现全部结果。

    python scripts/run_all.py --verify          # 只跑四个模块的自检（约 15 s）
    python scripts/run_all.py --stage slice     # 单 seed 垂直切片（训练约 8 min）
    python scripts/run_all.py --stage onnx      # ONNX 导出 + INT8 量化（约 10 s）
    python scripts/run_all.py --stage all       # 上面全跑

设计上只做编排，不重写逻辑：每个 stage 都是已有脚本的子进程。
这样任何一块单独跑和整体跑的结果完全一致，不会出现「run_all 的结果复现不了」。
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable

SELFTESTS = ["src/model.py", "src/quant.py", "src/metrics.py", "src/data.py"]


def run(cmd: list[str], label: str) -> bool:
    print(f"\n{'='*70}\n{label}\n{'='*70}")
    t0 = time.time()
    p = subprocess.run(cmd, cwd=ROOT)
    dt = time.time() - t0
    ok = p.returncode == 0
    print(f"→ {label} {'完成' if ok else '失败'}（{dt:.1f}s）")
    return ok


def verify() -> bool:
    all_ok = True
    for f in SELFTESTS:
        all_ok &= run([PY, f], f"自检 {f}")
    return all_ok


def main() -> None:
    ap = argparse.ArgumentParser(description="QCal-TSC 一键复现")
    ap.add_argument("--stage", choices=["slice", "onnx", "all"], default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true", help="重训，忽略已有 checkpoint")
    ap.add_argument("--verify", action="store_true", help="只跑自检")
    a = ap.parse_args()

    if a.verify or a.stage is None:
        ok = verify()
        if a.stage is None:
            print("\n（只跑了自检。加 --stage slice 或 --stage all 跑实验）")
        raise SystemExit(0 if ok else 1)

    ok = True
    if a.stage in ("slice", "all"):
        cmd = [PY, "scripts/run_slice.py", "--seed", str(a.seed)]
        ok &= run(cmd + (["--force"] if a.force else []), f"垂直切片 seed={a.seed}")
    if a.stage in ("onnx", "all"):
        ok &= run([PY, "scripts/run_onnx_int8.py"], "ONNX INT8 闭环")

    print(f"\n产出目录：results/slice/  results/onnx/")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
