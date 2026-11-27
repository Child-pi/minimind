# 🧠 MiniMind-3 Zero (64M) Live Training Dashboard

> **狀態燈號**：**🔴 訓練完成 (COMPLETED — Colab VM 已自動釋放停止計費)**  
> **完成時間**：`2026-11-28 04:12:24`（總耗費約 `19.2 CU`，目前費率 `0.00 CU/hr`，餘額 `286.49 CU`）

## 🔗 多通道快速存取連結

1. 📄 **訓練報告總覽**：[README.md](./README.md)
2. 🧪 **Google Colab 實驗筆記本**：[MiniMind3_Zero_Experiment.ipynb](./MiniMind3_Zero_Experiment.ipynb)
3. ☁️ **Google Drive 儲存目錄**：[Google Drive (`MyDrive/MiniMind_Zero_Train/`)](https://drive.google.com/drive/my-drive)

---

## 📊 雙階段訓練總結

| 階段 | 進度條 | 步數 | 進度 | 最終 Loss |
| :--- | :--- | :---: | :---: | :---: |
| **Stage 1: Pretrain** (`pretrain_t2t_mini`) | `████████████████████████` | `39695 / 39695` | **100.0%** | `2.0155` |
| **Stage 2: Full SFT** (`sft_t2t_mini`) | `████████████████████████` | `56608 / 56608` | **100.0%** | `1.7191` |
| **Stage 3: Automated Eval** (8 題標準測試) | `████████████████████████` | `8 / 8` | **100.0%** | `~43.3 tok/s` |

---

## ☁️ Google Drive 已保存成果 (`MyDrive/MiniMind_Zero_Train/`)

- **最終模型權重**：
  - `out/pretrain_768.pth` (`137.7 MB`)
  - `out/full_sft_768.pth` (`137.7 MB`)
- **斷點續訓檔**：
  - `checkpoints/pretrain_768_resume.pth` (`649.1 MB`)
  - `checkpoints/full_sft_768_resume.pth` (`649.1 MB`)
- **自動對話評測報告**：`eval/eval_results.md`
- **完整訓練日誌與遙測**：`logs/pipeline.log`、`telemetry/telemetry.csv`
