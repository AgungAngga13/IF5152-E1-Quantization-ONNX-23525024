# IF5152 Reproducibility Project, Track E1: Quantization & ONNX

Replikasi Jacob et al., *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference* (CVPR 2018): FP32 vs INT8 PTQ vs INT8 QAT pada ResNet-18 dan MobileNetV2 (ImageNette), dievaluasi dan diukur di ONNX Runtime CPU.

A. A. Gede Angga Dwipradipta, NIM 23525024. Laporan: [report.pdf](report.pdf).

## Lingkungan

Kaggle Notebooks, Python 3.13. Versi paket ada di `requirements.txt`.

- Sesi GPU (notebook 00, 01, 03): Tesla T4, PyTorch 2.11.0+cu130.
- Sesi CPU (notebook 02, 04): PyTorch 2.11.0+cpu, tanpa GPU.

Pemasangan paket (GPU):

```
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu130
```

Notebook dibuat untuk Kaggle. Notebook 02 sampai 04 mencari file di `/kaggle/input`, sehingga tidak langsung berjalan di luar Kaggle.

## Fungsi tiap notebook

| Notebook | Tujuan | Hasil utama |
|---|---|---|
| `00_env_audit` | Memeriksa lingkungan Kaggle sebelum eksperimen: versi paket, GPU, CPU, dukungan INT8, dan gap terhadap kode paper | Log lingkungan |
| `01_train_fp32_resnet18` | Melatih baseline FP32 ResNet-18 sebagai acuan | Checkpoint dan logit validasi |
| `01_train_fp32_mobilenet_v2` | Melatih baseline FP32 MobileNetV2 sebagai acuan | Checkpoint dan logit validasi |
| `02_ptq_eager_and_ort` | Post-training quantization (PTQ) lewat PyTorch eager dan ONNX Runtime, serta statistik rentang bobot | Model dan tabel PTQ |
| `03_qat` | Quantization-aware training (QAT), konversi ke INT8, dan ekspor ONNX | Model dan tabel QAT |
| `04_benchmark_final` | Membandingkan FP32, PTQ, dan QAT di satu mesin: akurasi, latensi, sensitivitas layer, kasus gagal, dan paper vs replikasi | Tabel dan gambar di laporan |

Pekerjaan dipisah menjadi enam notebook karena:

- Kebutuhan akselerator berbeda. Training dan QAT memakai GPU, sedangkan PTQ dan benchmark berjalan di CPU.
- Setiap tahap menyimpan output yang dipakai tahap berikutnya, sehingga satu tahap dapat diulang tanpa mengulang semuanya.
- Perbandingan FP32, PTQ, dan QAT diukur ulang dalam satu sesi di notebook 04, karena CPU antar-sesi Kaggle dapat berbeda.
- Notebook 01 dijalankan sekali per model, sehingga ada dua berkas.

## Urutan reproduksi

Internet dan GPU di Kaggle memerlukan akun yang sudah diverifikasi nomor telepon.

1. Impor file `.ipynb` dari `notebooks/` lewat **Create → New Notebook → File → Import Notebook**.
2. Atur Accelerator sesuai tabel dan aktifkan **Internet**.
3. Tambahkan input lewat **Add Input → Your Work**, pilih output notebook yang disebut di kolom Input.
4. Jalankan dengan **Save Version → Save & Run All**. Tunggu sampai selesai sebelum memakai output-nya.

| Urutan | Notebook | Akselerator | Input | Durasi kira-kira | Kaggle |
|---|---|---|---|---|---|
| 0 | `notebooks/00_env_audit.ipynb` | GPU T4 | tidak ada | 1 menit | [notebooks-00-env-audit](https://www.kaggle.com/code/jhunkangga13/notebooks-00-env-audit) |
| 1 | `notebooks/01_train_fp32_resnet18.ipynb` | GPU T4 | tidak ada | 6 menit | [notebook-01-train-fp32](https://www.kaggle.com/code/jhunkangga13/notebook-01-train-fp32) |
| 2 | `notebooks/01_train_fp32_mobilenet_v2.ipynb` | GPU T4 | tidak ada | 7 menit | [notebook-e1-01-mobilenetv2](https://www.kaggle.com/code/jhunkangga13/notebook-e1-01-mobilenetv2) |
| 3 | `notebooks/02_ptq_eager_and_ort.ipynb` | CPU | 01 ResNet-18, 01 MobileNetV2 | 38 menit | [notebook-02-ptq-eager-ort](https://www.kaggle.com/code/jhunkangga13/notebook-02-ptq-eager-ort) |
| 4 | `notebooks/03_qat.ipynb` | GPU T4 | 01 ResNet-18, 01 MobileNetV2 | 35 menit | [notebook-03-qat](https://www.kaggle.com/code/jhunkangga13/notebook-03-qat) |
| 5 | `notebooks/04_benchmark_final.ipynb` | CPU | 01 ResNet-18, 01 MobileNetV2, 02, 03 | 54 menit | [notebook-04-benchmark-final](https://www.kaggle.com/code/jhunkangga13/notebook-04-benchmark-final) |

Link Kaggle bersifat private sampai tenggat pengumpulan lewat. Salinan notebook beserta output-nya ada di folder `notebooks/`.

Dataset `imagenette2-320` diunduh otomatis dari `https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz`. Seed global 42, seed bootstrap dan benchmark 0. Latensi bergantung pada CPU sesi, jadi angkanya dapat berbeda antar-sesi.

Kedua notebook 01 berisi kode yang sama dan hanya berbeda pada `MODEL_NAME`.

**Catatan versi.** Notebook 00, 03, dan 04 mencatat `onnxruntime` 1.32.0. Notebook 00, 02, dan 03 memasang versi terbaru saat dijalankan. Untuk menyamai hasil, ganti baris pemasangannya menjadi `onnxruntime==1.32.0`.

## Struktur

| Folder | Isi |
|---|---|
| `notebooks/` | Notebook yang sudah dijalankan di Kaggle, dengan output tersimpan |
| `src/` | `e1utils.py` (data, model, evaluasi) dan `e1quant.py` (kuantisasi dan metrik), disalin dari output notebook 04. Notebook menulis sendiri modul ini saat dijalankan |
| `results/` | Gambar, tabel, dan log |

## Berkas hasil

| Berkas | Isi |
|---|---|
| `results/fp32/` | Ringkasan, riwayat, dan kurva training FP32 |
| `results/ptq/ptq_results.csv`, `*_weight_stats.csv`, `weight_range_sqnr.png`, `ptq_delta_top1.png` | PTQ eager dan ORT, statistik bobot |
| `results/qat/qat_results.csv`, `qat_history.json`, `qat_curves.png`, `qat_delta_top1.png` | QAT |
| `results/final/accuracy_all.csv`, `accuracy_pairs.csv` | Akurasi semua varian dan perbandingan berpasangan |
| `results/final/latency_all.csv`, `thread_scaling.csv`, `profile_ops.csv` | Latensi, skalabilitas thread, profil operator |
| `results/final/sensitivity_*` | Sensitivitas per layer |
| `results/final/failure_*` | Kasus gagal |
| `results/final/final_table.csv`, `final_tradeoff.png`, `paper_vs_replication.csv` | Tabel akhir dan perbandingan dengan paper |
| `results/logs/` | Versi paket, info CPU, log error |

Dataset, checkpoint (`*.pt`, `*.pth`), dan model ONNX tidak disertakan di repositori.
