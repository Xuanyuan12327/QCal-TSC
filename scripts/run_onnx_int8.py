"""真实 INT8 部署闭环：ONNX 导出 + onnxruntime 静态量化。

回答一个模拟做不出来的问题
--------------------------
「纯 weight-only 8-bit 模拟」和「真实端侧 INT8（权重 + 激活都量化）」在可靠性上
差多少？前者只动权重、推理仍是 FP32 累加；后者权重和激活都进整型，conv 用
INT8 GEMM，中间结果有饱和与再量化误差。这两者的 ECE / DRank 差多少，
只有真跑一次才知道。

三个真数字
----------
1. 磁盘体积：FP32 vs INT8（这是最实在的收益，不受算子实现影响）
2. CPU 延迟：FP32 vs INT8，p50 / p95（受机器影响大，只作量级参考）
3. 可靠性：INT8 vs 模拟 8-bit weight-only vs FP32 的 ECE / DRank

已知的口径差异（必须写进报告，否则对比是假的）
----------------------------------------------
- ORT 静态量化：权重 per-channel + 激活 per-tensor，**W8A8**
- 本项目模拟：权重 per-channel + 激活 FP32，**W8**
- 两者不是同一个东西。差异里既有「激活量化」的贡献，也有「校准算法不同」的贡献
  （ORT 用 MinMax 或 entropy，本项目用 MinMax）。所以只能回答「整体差多少」，
  不能把差异归因到单一因素。

运行：
    python scripts/run_onnx_int8.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data import load_forda                                     # noqa: E402
from metrics import ece, risk_own_risk_fixed, top_label_conf    # noqa: E402
from model import FCN, fold_bn                                  # noqa: E402
from quant import quantize_per_channel_torch                    # noqa: E402
from train import _logits_of, _softmax                          # noqa: E402

OUT = ROOT / "results" / "onnx"
ONNX_FP32 = OUT / "fcn_fp32.onnx"
ONNX_QDQ = OUT / "fcn_int8_qdq.onnx"        # QDQ 格式：插节点，权重仍存 FP32
ONNX_QOP = OUT / "fcn_int8_qoperator.onnx"  # QOperator 格式：真正存 int8 权重
C = 0.80


def model_size_kb(path: Path) -> float:
    """模型真实磁盘体积，**必须把 external data 算进来**。

    torch 2.15 的 ONNX 导出会把权重写到 `<name>.onnx.data`，主文件只剩图结构。
    只看 `.onnx` 会得到 "12.9 KB" 这种荒谬数字——它连 263,424 个权重都装不下。
    这个坑如果没查，整张体积对比表的每一行都是假的。
    """
    total = path.stat().st_size
    ext = path.with_suffix(path.suffix + ".data")
    if ext.exists():
        total += ext.stat().st_size
    return total / 1024


def export_onnx(model: torch.nn.Module) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, 1, 500)
    torch.onnx.export(
        model, dummy, str(ONNX_FP32),
        input_names=["input"], output_names=["logits"],
        opset_version=17, do_constant_folding=True,
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
    )


def make_calib_reader(xcal: np.ndarray, input_name: str, n: int = 200):
    """静态量化的校准数据流。用本项目隔离出来的 calibration 集（540 条）。"""
    from onnxruntime.quantization import CalibrationDataReader

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.data = xcal[:n].astype(np.float32)
            self.i = 0

        def get_next(self):
            if self.i >= len(self.data):
                return None
            batch = self.data[self.i:self.i + 1]
            self.i += 1
            return {input_name: batch}

        def rewind(self):
            self.i = 0

    return Reader()


def quantize_int8(xcal: np.ndarray, dst: Path, fmt: str) -> None:
    """fmt: 'qdq' 或 'qoperator'。

    **两种格式的磁盘体积差一个数量级，这是必须实测才知道的事**：
    QDQ 不压缩权重，只在图里插 QuantizeLinear/DequantizeLinear 成对节点，
    权重仍旧以 FP32 存着（量化参数在 scale/zero_point 里）。结果是文件比 FP32 更大。
    QOperator 换成语义上真的吃 int8 的算子（QLinearConv），权重才以 int8 存盘。
    """
    from onnxruntime.quantization import QuantFormat, QuantType, quantize_static

    import onnxruntime as ort
    sess = ort.InferenceSession(str(ONNX_FP32), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name

    quantize_static(
        str(ONNX_FP32), str(dst),
        calibration_data_reader=make_calib_reader(xcal, input_name),
        quant_format=QuantFormat.QDQ if fmt == "qdq" else QuantFormat.QOperator,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
    )


def run_ort(path: Path, x: np.ndarray) -> tuple[np.ndarray, dict]:
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 16
    sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name

    out = []
    for i in range(0, len(x), 64):
        out.append(sess.run(None, {name: x[i:i + 64].astype(np.float32)})[0])
    logits = np.concatenate(out, axis=0)

    # 延迟：单条推理，重复预热后取分位数
    single = x[:1].astype(np.float32)
    for _ in range(20):
        sess.run(None, {name: single})
    lat = []
    for _ in range(200):
        t0 = time.perf_counter()
        sess.run(None, {name: single})
        lat.append((time.perf_counter() - t0) * 1000)
    lat = np.array(lat)
    return logits, {"p50_ms": float(np.percentile(lat, 50)),
                    "p95_ms": float(np.percentile(lat, 95)),
                    "mean_ms": float(lat.mean())}


def torch_latency(model: torch.nn.Module, x: np.ndarray, n: int = 200) -> dict:
    t = torch.from_numpy(x[:1])
    with torch.no_grad():
        for _ in range(20):
            model(t)
        lat = []
        for _ in range(n):
            t0 = time.perf_counter()
            model(t)
            lat.append((time.perf_counter() - t0) * 1000)
    lat = np.array(lat)
    return {"p50_ms": float(np.percentile(lat, 50)), "p95_ms": float(np.percentile(lat, 95))}


def reliability(logits: np.ndarray, y: np.ndarray, conf_fix: np.ndarray) -> dict:
    p = _softmax(logits)
    conf, pred = top_label_conf(p)
    correct = (pred == y).astype(np.float64)
    rr = risk_own_risk_fixed(conf, conf_fix, correct, C)
    return {"acc": float(correct.mean()), "ece": ece(conf, correct), **rr}


def main() -> None:
    d = load_forda()
    y = d["yte"]

    ck = ROOT / "results" / "checkpoints" / "forda_s0.pt"
    if not ck.exists():
        raise SystemExit("先跑 scripts/run_slice.py 生成 checkpoint")
    sd = torch.load(ck, weights_only=False)["state_dict"]
    model = FCN(); model.load_state_dict(sd); model.eval()
    folded = fold_bn(model)

    print("=" * 70)
    print("ONNX INT8 闭环")
    print("=" * 70)

    print("\n[1/4] 导出 FP32 ONNX")
    if not ONNX_FP32.exists():
        export_onnx(folded)
    print(f"    {ONNX_FP32.name}  {model_size_kb(ONNX_FP32):.1f} KB（含 external data）")

    print("\n[2/4] 静态量化（calibration 集 200 条，两种格式）")
    for dst, fmt in [(ONNX_QDQ, "qdq"), (ONNX_QOP, "qoperator")]:
        if not dst.exists():
            try:
                quantize_int8(d["xcal"], dst, fmt)
            except Exception as e:                      # QOperator 在旧版 EP 上可能不支持
                print(f"    {fmt}: 量化失败 {type(e).__name__}: {e}")
                continue
        print(f"    {dst.name:<24} {model_size_kb(dst):8.1f} KB  ({fmt})")

    print("\n[3/4] 推理与延迟")
    z_fp32_onnx, lat_fp32_onnx = run_ort(ONNX_FP32, d["xte"])
    lat_fp32_torch = torch_latency(folded, d["xte"])
    z_qdq, lat_qdq = run_ort(ONNX_QDQ, d["xte"]) if ONNX_QDQ.exists() else (None, {})
    z_qop, lat_qop = run_ort(ONNX_QOP, d["xte"]) if ONNX_QOP.exists() else (None, {})
    z_int8, lat_int8 = (z_qop, lat_qop) if z_qop is not None else (z_qdq, lat_qdq)

    # 模拟 8-bit weight-only（本项目主线口径）
    import copy
    qmodel = copy.deepcopy(folded)
    with torch.no_grad():
        for mod in qmodel.modules():
            if isinstance(mod, (torch.nn.Conv1d, torch.nn.Linear)):
                mod.weight.copy_(quantize_per_channel_torch(mod.weight, 8))
    z_sim8 = _logits_of(qmodel, d["xte"])

    # 一致性检查：ONNX FP32 必须与 torch FP32 一致，否则后面的对比都不可信
    z_torch = _logits_of(folded, d["xte"])
    dmax = float(np.abs(z_fp32_onnx - z_torch).max())
    print(f"    ONNX-FP32 与 torch-FP32 max|Δlogit| = {dmax:.2e}")
    if dmax > 1e-3:
        raise SystemExit("ONNX 导出与 torch 不一致，先修导出再谈量化")

    conf_fix = top_label_conf(_softmax(z_torch))[0]
    r_fp32 = reliability(z_torch, y, conf_fix)
    r_sim8 = reliability(z_sim8, y, conf_fix)
    r_int8 = reliability(z_int8, y, conf_fix)

    print("\n[4/4] 三种口径")
    hdr = f"    {'口径':<26} {'acc':>7} {'ECE':>7} {'DRank':>8} {'p50':>8} {'p95':>8}"
    print(hdr)
    def row(name, r, lat):
        return (f"    {name:<26} {r['acc']*100:6.2f}% {r['ece']*100:6.2f}% "
                f"{r['drank']*100:+7.2f} {lat.get('p50_ms', float('nan')):7.2f} "
                f"{lat.get('p95_ms', float('nan')):7.2f}")
    print(row("torch FP32（折叠后）", r_fp32, lat_fp32_torch))
    print(row("ORT FP32（ONNX）", r_fp32, lat_fp32_onnx))
    print(row("模拟 W8（weight-only）", r_sim8, {}))
    if z_qdq is not None:
        print(row("ORT INT8 QDQ", reliability(z_qdq, y, conf_fix), lat_qdq))
    if z_qop is not None:
        print(row("ORT INT8 QOperator", reliability(z_qop, y, conf_fix), lat_qop))

    size_fp32 = model_size_kb(ONNX_FP32) * 1024
    size_qdq = model_size_kb(ONNX_QDQ) * 1024 if ONNX_QDQ.exists() else None
    size_qop = model_size_kb(ONNX_QOP) * 1024 if ONNX_QOP.exists() else None
    print(f"\n    体积: FP32 {size_fp32/1024:.1f} KB")
    if size_qdq:
        print(f"          QDQ {size_qdq/1024:.1f} KB  = {size_qdq/size_fp32*100:.0f}% of FP32")
    if size_qop:
        print(f"          QOperator {size_qop/1024:.1f} KB = {size_qop/size_fp32*100:.1f}% of FP32")
    print(f"    模拟 W8 与真 INT8 的 ECE 差: {(r_int8['ece']-r_sim8['ece'])*100:+.2f} pp")
    print(f"    模拟 W8 与真 INT8 的 DRank 差: {(r_int8['drank']-r_sim8['drank'])*100:+.2f} pp")

    OUT.mkdir(parents=True, exist_ok=True)
    payload = {
        "size_kb": {"fp32": size_fp32 / 1024,
                    "qdq": (size_qdq or 0) / 1024,
                    "qoperator": (size_qop or 0) / 1024,
                    "note": "fp32 含 external data (.onnx.data)"},
        "latency_ms": {"torch_fp32": lat_fp32_torch, "ort_fp32": lat_fp32_onnx,
                       "ort_int8": lat_int8},
        "reliability": {"torch_fp32": r_fp32, "sim_w8": r_sim8,
                        "ort_int8": reliability(z_int8, y, conf_fix)},
        "onnx_vs_torch_max_abs_logit": dmax,
    }
    (OUT / "int8_report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n    -> {OUT/'int8_report.json'}")


if __name__ == "__main__":
    main()
