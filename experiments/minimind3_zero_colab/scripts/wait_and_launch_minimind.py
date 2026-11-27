#!/usr/bin/env python3
"""
Auto-Waiter & Zero-Token Launcher for MiniMind-3 Zero on Google Colab T4.
1. Waits until a T4 slot is available (polling every 60s without disturbing existing sessions).
2. Allocates an isolated T4 session `minimind-train` via `colab new -s minimind-train --gpu T4`.
3. Mounts Google Drive (`colab drivemount -s minimind-train`).
4. Uploads & launches `colab_pipeline.py` + `colab_sync_daemon.py` via `nohup`.
5. Runs `dashboard_daemon.py` until pipeline finishes, then stops `minimind-train` to save CU!
"""
import argparse
import json
import os
import subprocess
import sys
import time

COLAB_BIN = os.environ.get("COLAB_BIN", os.path.expanduser("~/.local/bin/colab"))
WS_DIR = os.environ.get("MINIMIND_WORKSPACE_DIR", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
SCRIPTS_DIR = os.path.join(WS_DIR, "scripts")
HTML_PATH = os.path.join(WS_DIR, "dashboard.html")
MD_PATH = os.environ.get("MINIMIND_DASHBOARD_MD", os.path.join(WS_DIR, "training_live_dashboard.md"))
SESSION = "minimind-train"


def log(msg: str):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def run_colab(args, input_text=None, timeout=60):
    return subprocess.run(
        [COLAB_BIN] + args,
        input=input_text,
        text=True,
        capture_output=True,
        timeout=timeout,
    )


def get_active_sessions():
    try:
        res = run_colab(["sessions"], timeout=20)
        lines = [
            l.strip()
            for l in (res.stdout or "").splitlines()
            if l.strip().startswith("[") and not l.strip().startswith("[colab]")
        ]
        return lines
    except Exception:
        return []


def render_waiting_dashboard(sessions_list, attempt: int):
    now_str = time.strftime("%Y-%m-%d %H:%M:%S")
    sess_md = "\n".join([f"- `{s}`" for s in sessions_list]) if sessions_list else "- *(checking...)*"
    sess_html = "".join([f"<li><code>{s}</code></li>" for s in sessions_list]) or "<li><em>checking...</em></li>"
    drive_url = "https://drive.google.com/drive/my-drive"
    colab_url = "https://colab.research.google.com/"

    md = f"""# 🧠 MiniMind-3 Zero (64M) Live Training Dashboard

> **狀態燈號**：**🟡 等待獨立 T4 GPU 配額釋放中 (WAITING FOR T4 SLOT — 第 {attempt} 次檢查)**  
> **最後更新**：`{now_str}`（0-Token 自動等待與啟動守護每 `60s` 檢查一次）

## 🔗 多通道快速存取連結

1. 📄 **Antigravity 即時看板**：[training_live_dashboard.md](file://{MD_PATH})
2. 🌐 **自動刷新網頁看板 (每 10s)**：[dashboard.html](file://{HTML_PATH})
3. ☁️ **Google Drive 儲存目錄**：[Google Drive (`MyDrive/MiniMind_Zero_Train/`)]({drive_url})
4. ⚡ **Google Colab 總覽**：[Google Colab]({colab_url})

---

## ⏳ 排程狀態

目前偵測到帳號有其他執行中的 Colab GPU Session，依您的設定**不干擾現有任務**，待其結束釋放 T4 配額後將立即自動執行以下完整流程：

1. 建立獨立最經濟 GPU Session：`colab new -s minimind-train --gpu T4`（~1.24 CU/hr）
2. 掛載 Google Drive 至 `/content/drive`，資料與權重儲存於 `MyDrive/MiniMind_Zero_Train/`
3. 下載 `pretrain_t2t_mini.jsonl` (1.2GB) 與 `sft_t2t_mini.jsonl` (1.6GB)
4. **Stage 1: Pretrain**（MiniMind-3 64M Dense, 1 epoch, FP16, `num_workers=2`, 斷點續訓與即時備份）
5. **Stage 2: Full SFT**（1 epoch, FP16, `num_workers=2`, 斷點續訓與即時備份）
6. **Stage 3: 自動對話評測**（8 道標準題目輸出至 `eval/eval_results.md`）
7. 完成並同步 Google Drive 後，**自動執行 `colab stop -s minimind-train` 停止計費**

### 目前佔用中的 Colab Sessions

{sess_md}
"""
    os.makedirs(os.path.dirname(MD_PATH), exist_ok=True)
    with open(MD_PATH, "w", encoding="utf-8") as f:
        f.write(md)

    html = f"""<!DOCTYPE html>
<html lang="zh-TW">
<head>
<meta charset="utf-8">
<meta http-equiv="refresh" content="10">
<title>MiniMind-3 Zero Live Dashboard (Waiting for T4)</title>
<style>
  body {{ background:#0f172a; color:#e2e8f0; font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif; margin:0; padding:24px; }}
  .container {{ max-width:860px; margin:0 auto; }}
  .badge {{ display:inline-block; background:#eab30822; border:1px solid #eab308; color:#eab308; padding:6px 14px; border-radius:999px; font-weight:600; font-size:14px; }}
  .card {{ background:#1e293b; border:1px solid #334155; border-radius:12px; padding:18px; margin-top:16px; }}
  a {{ color:#38bdf8; text-decoration:none; }}
  code {{ background:#020617; padding:2px 6px; border-radius:4px; }}
</style>
</head>
<body>
<div class="container">
  <h1 style="margin:0 0 8px;">🧠 MiniMind-3 Zero (64M) Live Dashboard</h1>
  <div class="badge">🟡 等待獨立 T4 GPU 配額釋放中 (Check #{attempt})</div>
  <div style="color:#94a3b8;font-size:13px;margin-top:8px;">Last Updated: {now_str} · Auto-refresh 10s · Zero-Token Background Waiter</div>
  <div class="card">
    <h3 style="margin-top:0;">目前執行中的 Colab Sessions</h3>
    <ul>{sess_html}</ul>
    <p style="color:#94a3b8;font-size:13px;">待現有 GPU Session 結束後，系統將自動建立獨立的 <code>minimind-train</code> (T4) 並啟動 Pretrain → Full SFT → Eval 全流程，完成後自動關機省點數。</p>
  </div>
  <div class="card">
    <h3 style="margin-top:0;">☁️ 儲存路徑</h3>
    <p>Google Drive: <a href="{drive_url}" target="_blank">MyDrive/MiniMind_Zero_Train/</a></p>
  </div>
</div>
</body>
</html>
"""
    with open(HTML_PATH, "w", encoding="utf-8") as f:
        f.write(html)


def wait_for_t4_session(poll_interval: int):
    attempt = 0
    while True:
        attempt += 1
        sessions = get_active_sessions()
        # Check if minimind-train already exists
        if any(s.startswith(f"[{SESSION}]") for s in sessions):
            log(f"✅ Session '{SESSION}' already exists!")
            return True

        # Only attempt allocation when no other session is occupying the slot, OR try directly every cycle
        if len(sessions) == 0:
            log(f"🚀 No active sessions detected! Allocating '{SESSION}' (T4)...")
            res = run_colab(["new", "-s", SESSION, "--gpu", "T4"], timeout=90)
            if res.returncode == 0:
                log(f"🎉 Allocated '{SESSION}' (T4) successfully!\n{res.stdout.strip()}")
                return True
            else:
                log(f"⚠️ Allocation attempt failed: {(res.stderr or res.stdout).strip()}")
        else:
            log(f"⏳ Check #{attempt}: Existing session active ({sessions[0]}). Waiting {poll_interval}s...")

        render_waiting_dashboard(sessions, attempt)
        time.sleep(poll_interval)


def bootstrap_and_launch():
    # 1. Mount Google Drive
    log("☁️ Mounting Google Drive on Colab VM...")
    res = run_colab(["drivemount", "-s", SESSION], timeout=120)
    log(f"drivemount rc={res.returncode}: {(res.stdout or res.stderr).strip()}")

    # 2. Prepare remote work dir
    run_colab(["exec", "-s", SESSION], input_text="import os; os.makedirs('/content/minimind_work', exist_ok=True); print('WORKDIR_OK')", timeout=30)

    # 3. Upload pipeline & sync daemon
    for fname in ["colab_pipeline.py", "colab_sync_daemon.py"]:
        local_f = os.path.join(SCRIPTS_DIR, fname)
        remote_f = f"/content/minimind_work/{fname}"
        log(f"⬆️ Uploading {fname} -> {remote_f}")
        ures = run_colab(["upload", "-s", SESSION, local_f, remote_f], timeout=60)
        if ures.returncode != 0:
            raise RuntimeError(f"Upload failed for {fname}: {ures.stderr or ures.stdout}")

    # 4. Launch both background processes via nohup
    launch_code = r'''
import os, subprocess, time
os.makedirs("/content/minimind_work", exist_ok=True)
cmd_pipe = (
    "PYTHONUNBUFFERED=1 nohup python3 /content/minimind_work/colab_pipeline.py "
    ">> /content/minimind_work/pipeline.log 2>&1 & echo $! > /content/minimind_work/pipeline.pid"
)
cmd_sync = (
    "PYTHONUNBUFFERED=1 nohup python3 /content/minimind_work/colab_sync_daemon.py "
    ">> /content/minimind_work/sync_daemon.log 2>&1 & echo $! > /content/minimind_work/sync_daemon.pid"
)
subprocess.run(["bash", "-lc", cmd_pipe], check=True)
time.sleep(2)
subprocess.run(["bash", "-lc", cmd_sync], check=True)
time.sleep(2)
print("LAUNCHED_PIDS:", open("/content/minimind_work/pipeline.pid").read().strip(), open("/content/minimind_work/sync_daemon.pid").read().strip())
'''
    lres = run_colab(["exec", "-s", SESSION, "--timeout", "45"], input_text=launch_code, timeout=60)
    log(f"🚀 Remote launch output:\n{lres.stdout.strip()}\n{lres.stderr.strip()}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wait-interval", type=int, default=60)
    parser.add_argument("--dash-interval", type=int, default=60)
    parser.add_argument("--auto-stop", action="store_true", default=True)
    args = parser.parse_args()

    wait_for_t4_session(args.wait_interval)
    bootstrap_and_launch()

    # Hand off to dashboard_daemon.py until pipeline completes
    dash_script = os.path.join(SCRIPTS_DIR, "dashboard_daemon.py")
    log("📊 Starting live dashboard polling loop...")
    subprocess.run(
        [sys.executable, dash_script, "--session", SESSION, "--interval", str(args.dash_interval)],
        check=False,
    )

    if args.auto_stop:
        log(f"🛑 Pipeline finished. Releasing Colab session '{SESSION}' to save compute units...")
        sres = run_colab(["stop", "-s", SESSION], timeout=60)
        log(f"stop rc={sres.returncode}: {(sres.stdout or sres.stderr).strip()}")


if __name__ == "__main__":
    main()
