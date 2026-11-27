# MiniMind-3 Zero (64M Dense) — Google Colab T4 From-Scratch Training Results

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Child-pi/minimind/blob/master/experiments/minimind3_zero_colab/MiniMind3_Zero_Experiment.ipynb)

This directory records the complete from-scratch training run of **MiniMind-3 Zero (64M Dense)** executed on an economical **NVIDIA Tesla T4** GPU via `google-colab-cli`, with all datasets, checkpoints, telemetry, and evaluation outputs persisted to Google Drive (`MyDrive/MiniMind_Zero_Train/`).

---

## 📊 Training Summary

| Stage | Dataset | Steps | Epochs | Precision / Batch | Final Loss | Status |
| :--- | :--- | :---: | :---: | :--- | :---: | :---: |
| **Stage 1: Pretrain** | `pretrain_t2t_mini.jsonl` (1.2 GB) | `39,695 / 39,695` | 1 | FP16 · `bs=32`, `accum=8`, `seq=340`, `lr=5e-4` | **2.0155** | ✅ 100% |
| **Stage 2: Full SFT** | `sft_t2t_mini.jsonl` (1.6 GB) | `56,608 / 56,608` | 1 | FP16 · `bs=16`, `accum=2`, `seq=768`, `lr=1e-5` | **1.7191** | ✅ 100% |
| **Stage 3: Automated Eval** | 8 Standard Prompts | `8 / 8` | — | FP16 Inference (`~43.3 tok/s` on T4) | — | ✅ 100% |

### Hardware & Cost Efficiency
- **GPU**: NVIDIA Tesla T4 (16 GB VRAM, Standard Shape, ~`1.24 CU/hr`)
- **Total Compute Cost**: ~`19.2 Compute Units` (auto-terminated immediately after final Google Drive sync)
- **Model Architecture**: `MiniMind-3 Dense` (`64M` params, `hidden_size=768`, `num_hidden_layers=8`, `q_heads=8`, `kv_heads=4`, `vocab=6400`, `RoPE + SwiGLU + RMSNorm`)

---

## ☁️ Google Drive Artifacts (`MyDrive/MiniMind_Zero_Train/`)

Large `.pth` weights (>100 MB) and datasets are stored on Google Drive rather than Git:
- `out/pretrain_768.pth` (`137.7 MB`) — Final Pretrain weights
- `out/full_sft_768.pth` (`137.7 MB`) — Final Full SFT weights
- `checkpoints/pretrain_768_resume.pth` (`649.1 MB`) — Pretrain resume checkpoint
- `checkpoints/full_sft_768_resume.pth` (`649.1 MB`) — Full SFT resume checkpoint
- `eval/eval_results.md` — 8-prompt automated evaluation transcript
- `telemetry/telemetry.csv` & `logs/pipeline.log` — Full 30s hardware & loss telemetry

---

## 🧪 Contents in This Folder

- [`MiniMind3_Zero_Experiment.ipynb`](./MiniMind3_Zero_Experiment.ipynb) — Interactive Google Colab experiment notebook (Pretrain vs. Full SFT comparison, temperature/top-p sweep, multi-turn chat, and training loss curve visualization)
- [`training_dashboard_snapshot.md`](./training_dashboard_snapshot.md) — Final live training dashboard snapshot
- [`scripts/`](./scripts/) — End-to-end Colab pipeline (`colab_pipeline.py`), 30s telemetry/Drive sync daemon (`colab_sync_daemon.py`), and zero-token local dashboard daemon (`dashboard_daemon.py`)
