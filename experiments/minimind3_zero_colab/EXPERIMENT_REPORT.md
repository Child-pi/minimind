# 🧪 MiniMind-3 Zero (64M) Colab Experiment Report

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Child-pi/minimind/blob/master/experiments/minimind3_zero_colab/MiniMind3_Zero_Experiment.ipynb)

Evaluated on **NVIDIA Tesla T4 (FP16)** using the from-scratch trained weights (`pretrain_768.pth` & `full_sft_768.pth`, `63.91M` params).

## 📊 Telemetry & Performance Summary

| Metric | Value |
| :--- | :---: |
| **Stage 1: Pretrain Loss** (`pretrain_t2t_mini`, 39,695 steps) | `7.5841 → 1.9697` (Min `1.8414`) |
| **Stage 2: Full SFT Loss** (`sft_t2t_mini`, 56,608 steps) | `2.0155 → 1.7191` (Min `1.3635`) |
| **Average Decode Speed (T4 FP16)** | Pretrain `67.3 tok/s` · Full SFT `68.4 tok/s` (Peak `76.4 tok/s`) |
| **Average GPU Utilization / Peak VRAM** | `96.6%` · `7,341 / 15,360 MiB` |
| **Peak Host RAM Usage** | `29.4%` |

## 📉 Training Loss Curves

![MiniMind-3 Zero Loss Curves](./loss_curves.png)

## ⚔️ Experiment 1: Pretrain vs. Full SFT
- **Pretrain** outputs raw text continuations without formatting (e.g., single-line unindented Python code).
- **Full SFT** reliably adopts chat formatting, Markdown headings, bullet points, and properly indented Python code blocks (` ```python ... ``` `).

## 🌡️ Experiment 2: Temperature Sensitivity (`0.2` vs `0.7` vs `1.0`)
- `T = 0.2` (`74.8 tok/s`): Most deterministic and structured.
- `T = 0.7` (`74.0 tok/s`): Best balance of diversity and coherence (recommended default).
- `T = 1.0` (`58.1 tok/s`): Higher creativity with occasional topic drift.

## 💬 Experiment 3: Multi-Turn Dialogue Coherence
- Successfully maintains identity (`minimind`) in Turn 1, delivers a 3-point structured summary in Turn 2, and contextually recommends `Python` in Turn 3.

Full raw JSON outputs are stored in [`experiment_results.json`](./experiment_results.json) and the 8-prompt automated eval in [`eval_results.md`](./eval_results.md).
