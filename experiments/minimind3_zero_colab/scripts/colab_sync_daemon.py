#!/usr/bin/env python3
"""
Colab-side Telemetry & Google Drive Sync Daemon for MiniMind-3 Zero.
Runs every 30s alongside colab_pipeline.py:
  - Verifies training PID (anti-ghost-PID via /proc/{pid}/cmdline)
  - Collects GPU VRAM / util / temp, RAM %, Disk free
  - Parses pipeline.log for stage, epoch, step, iters, loss, lr, eta_min, loss_history
  - Writes /content/minimind_work/status.json
  - Syncs status.json, telemetry.csv, pipeline.log, and updated checkpoints to Google Drive
"""
import csv
import json
import os
import re
import shutil
import subprocess
import time

WORK_DIR = "/content/minimind_work"
REPO_DIR = os.path.join(WORK_DIR, "minimind")
PID_FILE = os.path.join(WORK_DIR, "pipeline.pid")
LOG_FILE = os.path.join(WORK_DIR, "pipeline.log")
STAGE_FILE = os.path.join(WORK_DIR, "stage_state.json")
STATUS_FILE = os.path.join(WORK_DIR, "status.json")
TELEMETRY_LOCAL = os.path.join(WORK_DIR, "telemetry.csv")

DRIVE_BASE = "/content/drive/MyDrive"
DRIVE_ROOT = os.path.join(DRIVE_BASE, "MiniMind_Zero_Train")

LOG_RE = re.compile(
    r"Epoch:\[(\d+)/(\d+)\]\((\d+)/(\d+)\),\s*loss:\s*([0-9.]+),\s*logits_loss:\s*([0-9.]+),\s*aux_loss:\s*([0-9.]+),\s*lr:\s*([0-9.eE+-]+),\s*epoch_time:\s*([0-9.]+)min"
)

synced_mtimes = {}


def is_pipeline_running() -> bool:
    try:
        if not os.path.exists(PID_FILE):
            return False
        pid = int(open(PID_FILE).read().strip())
        cmd_path = f"/proc/{pid}/cmdline"
        if not os.path.exists(cmd_path):
            return False
        cmdline = open(cmd_path, "rb").read().decode("utf-8", errors="ignore")
        if "colab_pipeline.py" not in cmdline:
            return False
        for line in open(f"/proc/{pid}/status"):
            if line.startswith("State:"):
                return "Z" not in line and "X" not in line
        return True
    except Exception:
        return False


def get_gpu_stats():
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        parts = [p.strip() for p in out.split(",")]
        return {
            "gpu_name": parts[0],
            "gpu_util_pct": int(parts[1]),
            "vram_used_mb": int(parts[2]),
            "vram_total_mb": int(parts[3]),
            "gpu_temp_c": int(parts[4]),
        }
    except Exception:
        return {
            "gpu_name": "Unknown",
            "gpu_util_pct": 0,
            "vram_used_mb": 0,
            "vram_total_mb": 0,
            "gpu_temp_c": 0,
        }


def get_host_stats():
    ram_pct = 0.0
    try:
        meminfo = {}
        for line in open("/proc/meminfo"):
            k, v = line.split(":", 1)
            meminfo[k.strip()] = int(v.strip().split()[0])
        total = meminfo.get("MemTotal", 1)
        avail = meminfo.get("MemAvailable", 0)
        ram_pct = round((1.0 - avail / total) * 100.0, 1)
    except Exception:
        pass
    disk_free_gb = round(shutil.disk_usage("/content").free / (1024**3), 1)
    return {"ram_pct": ram_pct, "disk_free_gb": disk_free_gb}


def parse_log():
    info = {
        "epoch": 0,
        "epochs": 1,
        "step": 0,
        "iters": 0,
        "loss": None,
        "logits_loss": None,
        "lr": None,
        "eta_min": None,
        "pretrain_step": 0,
        "pretrain_iters": 0,
        "pretrain_loss": None,
        "sft_step": 0,
        "sft_iters": 0,
        "sft_loss": None,
        "loss_history": [],
        "recent_lines": [],
    }
    if not os.path.exists(LOG_FILE):
        return info
    try:
        with open(LOG_FILE, "r", encoding="utf-8", errors="ignore") as f:
            lines = f.readlines()
        info["recent_lines"] = [l.rstrip() for l in lines[-12:]]

        current_section = "PRETRAIN"
        history = []
        for line in lines:
            if "Stage 2/2: Full SFT" in line or "train_full_sft.py" in line:
                current_section = "FULL_SFT"
            elif "Stage 1/2: Pretraining" in line or "train_pretrain.py" in line:
                current_section = "PRETRAIN"
            m = LOG_RE.search(line)
            if m:
                ep, eps, st, iters = int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))
                loss, lloss, lr, eta = float(m.group(5)), float(m.group(6)), float(m.group(8)), float(m.group(9))
                info.update({
                    "epoch": ep,
                    "epochs": eps,
                    "step": st,
                    "iters": iters,
                    "loss": loss,
                    "logits_loss": lloss,
                    "lr": lr,
                    "eta_min": eta,
                })
                if current_section == "PRETRAIN":
                    info["pretrain_step"] = st
                    info["pretrain_iters"] = iters
                    info["pretrain_loss"] = loss
                else:
                    info["sft_step"] = st
                    info["sft_iters"] = iters
                    info["sft_loss"] = loss
                history.append({"stage": current_section, "step": st, "loss": round(loss, 4)})
        # Downsample history to at most 80 points
        if len(history) > 80:
            stride = max(1, len(history) // 80)
            history = history[::stride] + [history[-1]]
        info["loss_history"] = history
    except Exception:
        pass
    return info


def sync_to_drive():
    if not os.path.exists(DRIVE_BASE):
        return []
    synced = []
    # Always sync lightweight status, telemetry, log
    pairs = [
        (STATUS_FILE, os.path.join(DRIVE_ROOT, "telemetry", "status.json")),
        (TELEMETRY_LOCAL, os.path.join(DRIVE_ROOT, "telemetry", "telemetry.csv")),
        (LOG_FILE, os.path.join(DRIVE_ROOT, "logs", "pipeline.log")),
    ]
    for src, dst in pairs:
        if os.path.exists(src):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            try:
                tmp = dst + ".tmp"
                shutil.copy2(src, tmp)
                os.replace(tmp, dst)
            except Exception:
                pass

    # Sync updated .pth weights & resume checkpoints
    for folder in ["out", "checkpoints"]:
        local_dir = os.path.join(REPO_DIR, folder)
        drive_dir = os.path.join(DRIVE_ROOT, folder)
        if not os.path.exists(local_dir):
            continue
        os.makedirs(drive_dir, exist_ok=True)
        for fname in os.listdir(local_dir):
            if not fname.endswith(".pth"):
                continue
            src = os.path.join(local_dir, fname)
            mtime = os.path.getmtime(src)
            if synced_mtimes.get(src) != mtime:
                dst = os.path.join(drive_dir, fname)
                try:
                    tmp = dst + ".tmp"
                    shutil.copy2(src, tmp)
                    os.replace(tmp, dst)
                    synced_mtimes[src] = mtime
                    synced.append(f"{folder}/{fname}")
                except Exception:
                    pass
    return synced


def list_drive_weights():
    out = []
    if not os.path.exists(DRIVE_BASE):
        return out
    for folder in ["out", "checkpoints"]:
        d = os.path.join(DRIVE_ROOT, folder)
        if os.path.exists(d):
            for f in sorted(os.listdir(d)):
                if f.endswith(".pth"):
                    sz = os.path.getsize(os.path.join(d, f)) / 1e6
                    out.append(f"{folder}/{f} ({sz:.1f} MB)")
    return out


def main():
    os.makedirs(WORK_DIR, exist_ok=True)
    csv_header = ["timestamp", "alive", "stage", "step", "iters", "loss", "lr", "gpu_util_pct", "vram_used_mb", "ram_pct", "disk_free_gb"]
    if not os.path.exists(TELEMETRY_LOCAL):
        with open(TELEMETRY_LOCAL, "w", newline="") as f:
            csv.writer(f).writerow(csv_header)

    while True:
        alive = is_pipeline_running()
        stage_data = {"stage": "STARTING", "detail": ""}
        if os.path.exists(STAGE_FILE):
            try:
                stage_data = json.load(open(STAGE_FILE, encoding="utf-8"))
            except Exception:
                pass

        gpu = get_gpu_stats()
        host = get_host_stats()
        log_info = parse_log()

        status = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "ts_epoch": time.time(),
            "alive": alive,
            "stage": stage_data.get("stage", "UNKNOWN"),
            "detail": stage_data.get("detail", ""),
            "drive_mounted": os.path.exists(DRIVE_BASE),
            "drive_root": DRIVE_ROOT,
            "gpu": gpu,
            "host": host,
            "train": log_info,
            "drive_weights": list_drive_weights(),
        }

        tmp = STATUS_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(status, f, ensure_ascii=False, indent=2)
        os.replace(tmp, STATUS_FILE)

        with open(TELEMETRY_LOCAL, "a", newline="") as f:
            csv.writer(f).writerow([
                status["timestamp"],
                alive,
                status["stage"],
                log_info["step"],
                log_info["iters"],
                log_info["loss"],
                log_info["lr"],
                gpu["gpu_util_pct"],
                gpu["vram_used_mb"],
                host["ram_pct"],
                host["disk_free_gb"],
            ])

        sync_to_drive()

        if not alive and status["stage"] in ("COMPLETED", "FAILED"):
            # One final sync then exit cleanly
            time.sleep(5)
            sync_to_drive()
            break

        time.sleep(30)


if __name__ == "__main__":
    main()
