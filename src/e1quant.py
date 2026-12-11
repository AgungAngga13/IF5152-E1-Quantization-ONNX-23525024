"""
e1quant.py - fungsi bantu kuantisasi untuk Track E1 (Jacob et al., CVPR 2018), IF5152.

Isi:
  1. qconfig_zoo()          : lima konfigurasi PTQ eager PyTorch (satu faktor berubah per langkah)
  2. ptq_eager()            : alur PTQ eager: fuse, prepare, kalibrasi, lalu convert
  3. weight_quant_stats()   : bukti klaim paper Bagian 3 (rentang bobot antar-channel, SQNR)
  4. compare_to_fp32()      : metrik terhadap FP32 + interval kepercayaan bootstrap
  5. export_onnx(), ort_*   : ekspor ONNX, sesi ONNX Runtime, kuantisasi statis QDQ

Semua fungsi berjalan di CPU. Latensi diukur terpisah di notebook 04.
"""
import copy
import os

import numpy as np
import torch
import torch.nn as nn
import torch.ao.quantization as tq


# Konfigurasi PTQ eager
def qconfig_zoo():
    """default_x86 adalah pembanding: aktivasi Histogram 7-bit, bobot per-channel.
    pertensor_w mengubah granularitas bobot menjadi per-tensor.
    noreduce_act mematikan reduce_range sehingga aktivasi memakai 8-bit penuh.
    minmax_act mengganti observer aktivasi Histogram dengan MinMax.
    paper_like menggabungkan ketiganya: bobot per-tensor, observer MinMax, dan aktivasi
    8-bit penuh. Bobot tetap int8 simetris karena kernel PyTorch tidak mendukung uint8
    asimetris.
    """
    hist_rr = tq.HistogramObserver.with_args(reduce_range=True)
    hist_full = tq.HistogramObserver.with_args(reduce_range=False)
    mm_rr = tq.MinMaxObserver.with_args(
        dtype=torch.quint8, qscheme=torch.per_tensor_affine, reduce_range=True)
    mm_full = tq.MinMaxObserver.with_args(
        dtype=torch.quint8, qscheme=torch.per_tensor_affine, reduce_range=False)
    w_pc = tq.PerChannelMinMaxObserver.with_args(
        dtype=torch.qint8, qscheme=torch.per_channel_symmetric)
    w_pt = tq.MinMaxObserver.with_args(
        dtype=torch.qint8, qscheme=torch.per_tensor_symmetric)
    return {
        "default_x86": tq.get_default_qconfig("x86"),
        "pertensor_w": tq.QConfig(activation=hist_rr, weight=w_pt),
        "noreduce_act": tq.QConfig(activation=hist_full, weight=w_pc),
        "minmax_act": tq.QConfig(activation=mm_rr, weight=w_pc),
        "paper_like": tq.QConfig(activation=mm_full, weight=w_pt),
    }


QCONFIG_NOTES = {
    "default_x86": "default PyTorch: aktivasi Histogram 7-bit, bobot per-channel",
    "pertensor_w": "default, tetapi bobot per-tensor",
    "noreduce_act": "default, tetapi aktivasi 8-bit penuh (reduce_range=False)",
    "minmax_act": "default, tetapi observer aktivasi MinMax",
    "paper_like": "mirip paper: bobot per-tensor + aktivasi MinMax 8-bit penuh",
}


# Alur PTQ eager
def fused_fp32_copy(fp32_model):
    """Salinan FP32 dengan Conv+BN(+ReLU) sudah dilebur (BN folding, paper Bagian 3.2).
    Setelah ini bobot konvolusi = bobot yang akan dikuantisasi."""
    # eval() wajib: fusi BN hanya valid di mode eval
    m = copy.deepcopy(fp32_model).cpu().eval()
    m.fuse_model(is_qat=False)
    return m


def ptq_eager(fp32_model, qconfig, calib_batches, engine="x86"):
    """PTQ statis eager. Urutan langkah:
      1. eval()        : BN memakai statistik running, bukan statistik batch
      2. fuse_model    : Conv+BN+ReLU jadi satu modul (granularitas fusi = granularitas kuantisasi)
      3. qconfig       : memilih observer aktivasi & bobot
      4. prepare       : menyisipkan observer di titik kuantisasi
      5. kalibrasi     : melewatkan data, observer mencatat min/max (atau histogram)
      6. convert       : menghitung (S, Z), mengganti modul dengan versi INT8
    calib_batches: iterable (x, y) dari data TRAIN tanpa augmentasi."""
    torch.backends.quantized.engine = engine
    m = copy.deepcopy(fp32_model).cpu().eval()
    m.fuse_model(is_qat=False)
    m.qconfig = qconfig
    tq.prepare(m, inplace=True)
    with torch.no_grad():
        for x, _ in calib_batches:
            m(x)
    tq.convert(m, inplace=True)
    return m


# Statistik kuantisasi bobot (bukti klaim paper Bagian 3)
def _sqnr_db(w, wq):
    num = (w.double() ** 2).sum()
    den = ((w.double() - wq.double()) ** 2).sum().clamp_min(1e-30)
    return (10.0 * torch.log10(num / den)).item()


def _fake_quant_sym(w, absmax, qmax=127):
    scale = (absmax / qmax).clamp_min(1e-12)
    return torch.clamp(torch.round(w / scale), -qmax, qmax) * scale


def weight_quant_stats(fused_model, eps=1e-12):
    """Untuk tiap Conv/Linear (setelah BN folding) hitung:
      - ratio_max_min    : rentang channel terbesar / terkecil. Paper: bisa >100x
      - ratio_max_median : rentang channel terbesar / median (lebih tahan terhadap channel mati)
      - sqnr_pt_db       : SQNR bila bobot dikuantisasi int8 simetris PER-TENSOR
      - sqnr_pc_db       : SQNR bila PER-CHANNEL
    SQNR makin tinggi makin baik. Selisih (pc - pt) besar = per-tensor merugikan layer itu."""
    rows = []
    for name, mod in fused_model.named_modules():
        if not isinstance(mod, (nn.Conv2d, nn.Linear)):
            continue
        w = mod.weight.detach().float()
        w2 = w.reshape(w.shape[0], -1)
        ch_max = w2.abs().amax(dim=1)
        ratio_mm = (ch_max.max() / ch_max.clamp_min(eps).min()).item()
        ratio_med = (ch_max.max() / ch_max.median().clamp_min(eps)).item()
        wq_pt = _fake_quant_sym(w2, w2.abs().max())
        wq_pc = _fake_quant_sym(w2, ch_max.reshape(-1, 1))
        if isinstance(mod, nn.Linear):
            kind = "linear"
        elif mod.groups > 1 and mod.groups == mod.in_channels:
            kind = "depthwise"
        else:
            kind = "conv"
        rows.append({
            "layer": name, "kind": kind, "n_channels": int(w.shape[0]),
            "ratio_max_min": ratio_mm, "ratio_max_median": ratio_med,
            "sqnr_pt_db": _sqnr_db(w2, wq_pt), "sqnr_pc_db": _sqnr_db(w2, wq_pc),
        })
    return rows


# Metrik terhadap FP32
def compare_to_fp32(logits_q, logits_fp, labels, n_boot=1000, seed=0):
    """Metrik yang lebih sensitif daripada top-1 (penting karena ImageNette berisiko
    ceiling effect):
      delta_pp      : top1(q) - top1(fp32), dengan CI95 bootstrap berpasangan
      agreement     : % gambar yang prediksinya sama dengan FP32
      kl_fp32_to_q  : KL(softmax FP32 || softmax q), rata-rata per gambar
    Bootstrap berpasangan: gambar yang sama dipilih untuk kedua model, sehingga
    selisihnya tidak dikotori variasi pemilihan sampel."""
    labels = labels.cpu()
    pred_q = logits_q.argmax(1).cpu()
    pred_fp = logits_fp.argmax(1).cpu()
    cq = (pred_q == labels).numpy().astype(np.float64)
    cf = (pred_fp == labels).numpy().astype(np.float64)
    n = len(cq)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    d = (cq[idx].mean(axis=1) - cf[idx].mean(axis=1)) * 100.0
    lo, hi = np.percentile(d, [2.5, 97.5])
    lp_fp = torch.log_softmax(logits_fp.float(), dim=1)
    lp_q = torch.log_softmax(logits_q.float(), dim=1)
    kl = (lp_fp.exp() * (lp_fp - lp_q)).sum(dim=1).mean().item()
    return {
        "top1": 100.0 * cq.mean(), "top1_fp32": 100.0 * cf.mean(),
        "delta_pp": 100.0 * (cq.mean() - cf.mean()),
        "delta_ci_lo": float(lo), "delta_ci_hi": float(hi),
        "agreement": 100.0 * (pred_q == pred_fp).float().mean().item(),
        "kl_fp32_to_q": kl,
    }


# ONNX dan ONNX Runtime
def export_onnx(model_fp32, path, img_size=224, opset=17):
    """Ekspor FP32 ke ONNX dengan batch dinamis. Mencoba exporter TorchScript dulu
    (dynamo=False), lalu exporter dynamo bila gagal. Mengembalikan info exporter yang dipakai."""
    m = copy.deepcopy(model_fp32).cpu().eval()
    dummy = torch.randn(1, 3, img_size, img_size)
    info = {}
    try:
        torch.onnx.export(
            m, (dummy,), path, input_names=["input"], output_names=["logits"],
            dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
            opset_version=opset, dynamo=False)
        info["exporter"] = "torchscript (dynamo=False)"
    except Exception as e:  # noqa: BLE001
        info["torchscript_error"] = repr(e)[:300]
        from torch.export import Dim
        batch = Dim("batch", min=1, max=1024)
        try:
            torch.onnx.export(
                m, (dummy,), path, input_names=["input"], output_names=["logits"],
                dynamic_shapes={"x": {0: batch}}, dynamo=True, external_data=False)
        except TypeError:
            torch.onnx.export(
                m, (dummy,), path, input_names=["input"], output_names=["logits"],
                dynamic_shapes={"x": {0: batch}}, dynamo=True)
        info["exporter"] = "dynamo"
    return info


def ort_session(path, threads=4):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def ort_logits(sess, batches):
    """Jalankan sesi ORT pada iterable (x, y) dan kembalikan (logits, labels)."""
    name = sess.get_inputs()[0].name
    outs, labs = [], []
    for x, y in batches:
        outs.append(torch.from_numpy(sess.run(None, {name: x.numpy()})[0]))
        labs.append(y)
    return torch.cat(outs), torch.cat(labs)


def make_calib_reader(calib_batches, input_name="input"):
    """CalibrationDataReader untuk ORT: menyuplai batch numpy satu per satu."""
    from onnxruntime.quantization import CalibrationDataReader

    class _Reader(CalibrationDataReader):
        def __init__(self):
            self.batches = [x.numpy() for x, _ in calib_batches]
            self._it = iter(self.batches)

        def get_next(self):
            b = next(self._it, None)
            return None if b is None else {input_name: b}

        def rewind(self):
            self._it = iter(self.batches)

    return _Reader()


def ort_preprocess(in_path, out_path):
    """Pra-proses yang disarankan ORT sebelum kuantisasi statis (shape inference +
    optimasi graph, termasuk peleburan BN ke Conv). Jatuh kembali ke model asli bila gagal."""
    from onnxruntime.quantization.shape_inference import quant_pre_process
    try:
        quant_pre_process(in_path, out_path)
        return out_path
    except Exception as e:  # noqa: BLE001
        print("quant_pre_process gagal, memakai model asli:", repr(e)[:200])
        return in_path


# Konfigurasi ORT: tiap baris mengubah satu atau dua faktor dari "u8s8_perchannel".
ORT_CONFIGS = {
    "u8u8_pertensor_paper": dict(per_channel=False, act_type="u8", weight_type="u8", reduce_range=False),
    "u8s8_pertensor": dict(per_channel=False, act_type="u8", weight_type="s8", reduce_range=False),
    "u8s8_perchannel": dict(per_channel=True, act_type="u8", weight_type="s8", reduce_range=False),
    "u8s8_perchannel_rr": dict(per_channel=True, act_type="u8", weight_type="s8", reduce_range=True),
    "u8u8_perchannel": dict(per_channel=True, act_type="u8", weight_type="u8", reduce_range=False),
}


def ort_quantize_static(fp32_onnx, out_path, calib_batches, per_channel, act_type,
                        weight_type, reduce_range=False, method="MinMax"):
    """PTQ statis ORT, format QDQ. act_type/weight_type: 'u8' (uint8) atau 's8' (int8)."""
    from onnxruntime.quantization import (CalibrationMethod, QuantFormat, QuantType,
                                          quantize_static)
    t = {"u8": QuantType.QUInt8, "s8": QuantType.QInt8}
    cm = {"MinMax": CalibrationMethod.MinMax, "Entropy": CalibrationMethod.Entropy,
          "Percentile": CalibrationMethod.Percentile}[method]
    quantize_static(
        fp32_onnx, out_path, make_calib_reader(calib_batches),
        quant_format=QuantFormat.QDQ, per_channel=per_channel, reduce_range=reduce_range,
        activation_type=t[act_type], weight_type=t[weight_type], calibrate_method=cm)


def file_mb(path):
    return os.path.getsize(path) / 1e6
