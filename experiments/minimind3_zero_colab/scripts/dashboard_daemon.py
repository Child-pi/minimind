#!/usr/bin/env python3
"""
Zero-Token Local Live Dashboard Daemon for MiniMind-3 Zero Training on Google Colab.
Polls the Colab session every 60s via `colab exec` (0 LLM tokens!), evaluates the
Traffic-Light FSM (Green / Yellow / Red), and updates:
  1. Antigravity Markdown Artifact: training_live_dashboard.md
  2. Auto-refresh Standalone HTML: dashboard.html
"""
import argparse
import json
import os
import subprocess
import time

COLAB_BIN = os.environ.get("COLAB_BIN", os.path.expanduser("~/.local/bin/colab"))
WS_DIR = os.environ.get("MINIMIND_WORKSPACE_DIR", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
STATE_FILE = os.path.join(WS_DIR, "dashboard_state.json")
HTML_PATH = os.path.join(WS_DIR, "dashboard.html")
MD_PATH = os.environ.get("MINIMIND_DASHBOARD_MD", os.path.join(WS_DIR, "training_live_dashboard.md"))


def load_state():
    if os.path.exists(STATE_FILE):
        try:
            return json.load(open(STATE_FILE, encoding="utf-8"))
        except Exception:
            pass
    return {
        "last_progress_key": "",
        "last_progress_time": time.time(),
        "stalled_seconds": 0,
        "colab_url": "",
    }


def save_state(st):
    tmp = STATE_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(st, f, ensure_ascii=False, indent=2)
    os.replace(tmp, STATE_FILE)


def get_colab_url(session: str) -> str:
    try:
        out = subprocess.check_output([COLAB_BIN, "url", "-s", session], text=True, timeout=15).strip()
        for line in out.splitlines():
            if line.strip().startswith("http"):
                return line.strip()
    except Exception:
        pass
    return "https://colab.research.google.com/"


def poll_colab_status(session: str):
    code = (
        "import json, os; "
        "p = '/content/minimind_work/status.json'; "
        "print('STATUS_JSON:' + (open(p).read() if os.path.exists(p) else '{}'))"
    )
    try:
        proc = subprocess.run(
            [COLAB_BIN, "exec", "-s", session, "--timeout", "25"],
            input=code,
            text=True,
            capture_output=True,
            timeout=40,
        )
        raw = proc.stdout or ""
        idx = raw.find("STATUS_JSON:")
        if idx != -1:
            sub = raw[idx + len("STATUS_JSON:"):].strip()
            obj, _ = json.JSONDecoder().raw_decode(sub)
            return obj, None
        return None, f"No STATUS_JSON in output (rc={proc.returncode}): {(proc.stderr or raw)[-200:]}"
    except Exception as e:
        return None, str(e)


def make_bar(pct: float, width: int = 24) -> str:
    pct = max(0.0, min(100.0, pct))
    filled = int(round(pct / 100.0 * width))
    return "█" * filled + "░" * (width - filled)


def build_svg_loss_chart(history):
    if not history or len(history) < 2:
        return '<div class="empty-chart">Waiting for training loss data points...</div>'
    losses = [h["loss"] for h in history if h.get("loss") is not None]
    if len(losses) < 2:
        return '<div class="empty-chart">Waiting for training loss data points...</div>'
    w, h = 680, 180
    pad_l, pad_r, pad_t, pad_b = 48, 16, 16, 26
    min_l, max_l = min(losses), max(losses)
    if max_l - min_l < 1e-4:
        max_l = min_l + 1.0
    pts = []
    for i, val in enumerate(losses):
        x = pad_l + (w - pad_l - pad_r) * (i / max(len(losses) - 1, 1))
        y = pad_t + (h - pad_t - pad_b) * (1.0 - (val - min_l) / (max_l - min_l))
        pts.append(f"{x:.1f},{y:.1f}")
    polyline = " ".join(pts)
    return f"""
    <svg viewBox="0 0 {w} {h}" class="loss-svg">
      <line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{h-pad_b}" stroke="#334155" stroke-width="1"/>
      <line x1="{pad_l}" y1="{h-pad_b}" x2="{w-pad_r}" y2="{h-pad_b}" stroke="#334155" stroke-width="1"/>
      <text x="6" y="{pad_t+10}" fill="#94a3b8" font-size="11">{max_l:.2f}</text>
      <text x="6" y="{h-pad_b}" fill="#94a3b8" font-size="11">{min_l:.2f}</text>
      <polyline fill="none" stroke="#38bdf8" stroke-width="2.5" points="{polyline}"/>
      <text x="{w-pad_r-90}" y="{pad_t+12}" fill="#38bdf8" font-size="11">Latest: {losses[-1]:.4f}</text>
    </svg>
    """


def render_outputs(status, state, session: str, poll_err: str, interval: int):
    now_str = time.strftime("%Y-%m-%d %H:%M:%S")
    now_ts = time.time()

    if status and status.get("stage"):
        alive = bool(status.get("alive", False))
        stage = status.get("stage", "UNKNOWN")
        detail = status.get("detail", "")
        gpu = status.get("gpu", {})
        host = status.get("host", {})
        tr = status.get("train", {})
        weights = status.get("drive_weights", [])

        pt_step, pt_iters = tr.get("pretrain_step", 0), tr.get("pretrain_iters", 0)
        sft_step, sft_iters = tr.get("sft_step", 0), tr.get("sft_iters", 0)
        pt_pct = (pt_step / pt_iters * 100.0) if pt_iters > 0 else (100.0 if stage in ("FULL_SFT", "EVAL", "COMPLETED") else 0.0)
        sft_pct = (sft_step / sft_iters * 100.0) if sft_iters > 0 else (100.0 if stage in ("EVAL", "COMPLETED") else 0.0)

        progress_key = f"{stage}:{pt_step}:{sft_step}:{len(tr.get('recent_lines', []))}"
        if stage == "COMPLETED":
            light, light_cls = "🔴 訓練完成 (COMPLETED)", "red"
        elif stage == "FAILED" or (not alive and stage not in ("STARTING", "")):
            light, light_cls = f"🔴 已停止 / 異常 ({stage})", "red"
        elif progress_key != state.get("last_progress_key"):
            light, light_cls = "🟢 訓練中 (RUNNING - 數據持續更新)", "green"
            state["last_progress_key"] = progress_key
            state["last_progress_time"] = now_ts
            state["stalled_seconds"] = 0
        else:
            stalled = int(now_ts - state.get("last_progress_time", now_ts))
            state["stalled_seconds"] = stalled
            if stalled >= 120:
                light, light_cls = f"🟡 數據未更新 (STALLED - 停滯 {stalled} 秒)", "yellow"
            else:
                light, light_cls = "🟢 訓練中 (RUNNING - 正常步進)", "green"
    else:
        alive = False
        stage = "DISCONNECTED"
        detail = poll_err or "Waiting for Colab status.json..."
        gpu = {"gpu_name": "Tesla T4", "gpu_util_pct": 0, "vram_used_mb": 0, "vram_total_mb": 15360, "gpu_temp_c": 0}
        host = {"ram_pct": 0.0, "disk_free_gb": 0.0}
        tr = {"step": 0, "iters": 0, "loss": None, "lr": None, "eta_min": None, "loss_history": [], "recent_lines": []}
        weights = []
        pt_step = pt_iters = sft_step = sft_iters = 0
        pt_pct = sft_pct = 0.0
        light, light_cls = "🟡 等待後端連線 / 初始化中", "yellow"

    save_state(state)
    colab_url = state.get("colab_url") or "https://colab.research.google.com/"
    drive_url = "https://drive.google.com/drive/my-drive"
    loss_str = f"{tr.get('loss'):.4f}" if tr.get("loss") is not None else "—"
    lr_str = f"{tr.get('lr'):.2e}" if tr.get("lr") is not None else "—"
    eta_str = f"{tr.get('eta_min'):.1f} min" if tr.get("eta_min") is not None else "—"
    recent_log = "\n".join(tr.get("recent_lines", [])[-8:]) or "(no logs yet)"
    weights_md = "\n".join([f"- `{w}`" for w in weights]) if weights else "- *(waiting for first checkpoint)*"

    # 1. Markdown Artifact
    md = f"""# 🧠 MiniMind-3 Zero (64M) Live Training Dashboard

> **狀態燈號**：**{light}**  
> **最後更新**：`{now_str}`（0-Token 背景守護每 `{interval}s` 自動輪詢）

## 🔗 多通道快速存取連結

1. 📄 **Antigravity 即時看板**：[training_live_dashboard.md](file://{MD_PATH})
2. 🌐 **自動刷新網頁看板 (每 10s)**：[dashboard.html](file://{HTML_PATH})
3. ☁️ **Google Drive 儲存目錄**：[Google Drive (`MyDrive/MiniMind_Zero_Train/`)]({drive_url})
4. ⚡ **Google Colab 執行階段**：[Colab Session (`{session}`)]({colab_url})

---

## 📊 雙階段訓練進度

| 階段 | 進度條 | 步數 | 進度 | 最新 Loss |
| :--- | :--- | :---: | :---: | :---: |
| **Stage 1: Pretrain** (`pretrain_t2t_mini`) | `{make_bar(pt_pct)}` | `{pt_step} / {pt_iters}` | **{pt_pct:.1f}%** | `{tr.get('pretrain_loss') if tr.get('pretrain_loss') is not None else '—'}` |
| **Stage 2: Full SFT** (`sft_t2t_mini`) | `{make_bar(sft_pct)}` | `{sft_step} / {sft_iters}` | **{sft_pct:.1f}%** | `{tr.get('sft_loss') if tr.get('sft_loss') is not None else '—'}` |

---

## ⚙️ 即時指標與硬體遙測

| 指標 | 數值 |
| :--- | :--- |
| **目前階段** | `{stage}` — {detail} |
| **模型架構** | MiniMind-3 Dense (`64M`, `hidden_size=768`, `layers=8`, `FP16`) |
| **當前 Loss / LR** | `{loss_str}` / `{lr_str}` |
| **本階段預估剩餘時間 (ETA)** | `{eta_str}` |
| **GPU** | `{gpu.get('gpu_name')}` — Util `{gpu.get('gpu_util_pct')}%` · VRAM `{gpu.get('vram_used_mb')} / {gpu.get('vram_total_mb')} MiB` · `{gpu.get('gpu_temp_c')}°C` |
| **主機 RAM / 磁碟剩餘** | RAM `{host.get('ram_pct')}%` · Disk `{host.get('disk_free_gb')} GB` |
| **Google Drive 掛載** | `{"✅ Mounted" if status and status.get("drive_mounted") else "⚠️ Not Mounted"}` (`MyDrive/MiniMind_Zero_Train/`) |

## ☁️ Google Drive 已同步權重

{weights_md}

## 📜 最新訓練日誌

```text
{recent_log}
```
"""
    os.makedirs(os.path.dirname(MD_PATH), exist_ok=True)
    with open(MD_PATH, "w", encoding="utf-8") as f:
        f.write(md)

    # 2. Standalone Auto-Refresh HTML
    badge_color = {"green": "#22c55e", "yellow": "#eab308", "red": "#ef4444"}.get(light_cls, "#94a3b8")
    svg_chart = build_svg_loss_chart(tr.get("loss_history", []))
    weights_html = "".join([f"<li><code>{w}</code></li>" for w in weights]) or "<li><em>Waiting for first checkpoint...</em></li>"
    html = f"""<!DOCTYPE html>
<html lang="zh-TW">
<head>
<meta charset="utf-8">
<meta http-equiv="refresh" content="10">
<title>MiniMind-3 Zero Live Dashboard</title>
<style>
  body {{ background:#0f172a; color:#e2e8f0; font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif; margin:0; padding:24px; }}
  .container {{ max-width:960px; margin:0 auto; }}
  .header {{ display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px; margin-bottom:20px; }}
  .badge {{ background:{badge_color}22; border:1px solid {badge_color}; color:{badge_color}; padding:6px 14px; border-radius:999px; font-weight:600; font-size:14px; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(210px,1fr)); gap:14px; margin-bottom:18px; }}
  .card {{ background:#1e293b; border:1px solid #334155; border-radius:12px; padding:16px; margin-bottom:16px; }}
  .metric-label {{ color:#94a3b8; font-size:12px; text-transform:uppercase; letter-spacing:0.05em; }}
  .metric-val {{ font-size:22px; font-weight:700; margin-top:6px; color:#f8fafc; }}
  .bar-wrap {{ background:#0f172a; border-radius:8px; height:14px; overflow:hidden; margin:8px 0 4px; }}
  .bar-fill {{ height:100%; background:linear-gradient(90deg,#38bdf8,#818cf8); transition:width 0.4s; }}
  .stage-row {{ margin-bottom:14px; }}
  .stage-top {{ display:flex; justify-content:space-between; font-size:14px; }}
  pre {{ background:#020617; color:#cbd5e1; padding:14px; border-radius:8px; overflow-x:auto; font-size:12px; line-height:1.5; }}
  a {{ color:#38bdf8; text-decoration:none; }}
  a:hover {{ text-decoration:underline; }}
  .loss-svg {{ width:100%; height:180px; }}
  .empty-chart {{ color:#64748b; text-align:center; padding:48px 0; }}
  .links {{ display:flex; gap:16px; flex-wrap:wrap; font-size:13px; margin-bottom:18px; }}
</style>
</head>
<body>
<div class="container">
  <div class="header">
    <div>
      <h1 style="margin:0;font-size:24px;">🧠 MiniMind-3 Zero (64M) Live Dashboard</h1>
      <div style="color:#94a3b8;font-size:13px;margin-top:4px;">Last Updated: {now_str} · Auto-refresh 10s · Poll {interval}s (0 LLM Tokens)</div>
    </div>
    <div class="badge">{light}</div>
  </div>
  <div class="links">
    <a href="{colab_url}" target="_blank">⚡ Open Colab ({session})</a>
    <a href="{drive_url}" target="_blank">☁️ Open Google Drive (MiniMind_Zero_Train)</a>
  </div>
  <div class="grid">
    <div class="card"><div class="metric-label">Current Stage</div><div class="metric-val">{stage}</div><div style="color:#94a3b8;font-size:12px;margin-top:4px;">{detail}</div></div>
    <div class="card"><div class="metric-label">Latest Loss / LR</div><div class="metric-val">{loss_str}</div><div style="color:#94a3b8;font-size:12px;margin-top:4px;">LR: {lr_str} · ETA: {eta_str}</div></div>
    <div class="card"><div class="metric-label">GPU ({gpu.get('gpu_name')})</div><div class="metric-val">{gpu.get('gpu_util_pct')}% · {gpu.get('gpu_temp_c')}°C</div><div style="color:#94a3b8;font-size:12px;margin-top:4px;">VRAM: {gpu.get('vram_used_mb')} / {gpu.get('vram_total_mb')} MiB</div></div>
    <div class="card"><div class="metric-label">Host RAM &amp; Disk</div><div class="metric-val">{host.get('ram_pct')}% RAM</div><div style="color:#94a3b8;font-size:12px;margin-top:4px;">Disk Free: {host.get('disk_free_gb')} GB</div></div>
  </div>
  <div class="card">
    <h3 style="margin-top:0;">📊 Pipeline Progress</h3>
    <div class="stage-row">
      <div class="stage-top"><span><strong>Stage 1: Pretrain</strong> (pretrain_t2t_mini.jsonl)</span><span>{pt_step} / {pt_iters} ({pt_pct:.1f}%)</span></div>
      <div class="bar-wrap"><div class="bar-fill" style="width:{pt_pct:.1f}%"></div></div>
    </div>
    <div class="stage-row" style="margin-bottom:0;">
      <div class="stage-top"><span><strong>Stage 2: Full SFT</strong> (sft_t2t_mini.jsonl)</span><span>{sft_step} / {sft_iters} ({sft_pct:.1f}%)</span></div>
      <div class="bar-wrap"><div class="bar-fill" style="width:{sft_pct:.1f}%"></div></div>
    </div>
  </div>
  <div class="card">
    <h3 style="margin-top:0;">📉 Training Loss Curve</h3>
    {svg_chart}
  </div>
  <div class="card">
    <h3 style="margin-top:0;">☁️ Google Drive Synced Checkpoints</h3>
    <ul style="margin:0;padding-left:20px;">{weights_html}</ul>
  </div>
  <div class="card">
    <h3 style="margin-top:0;">📜 Recent Training Logs</h3>
    <pre>{recent_log}</pre>
  </div>
</div>
</body>
</html>
"""
    os.makedirs(os.path.dirname(HTML_PATH), exist_ok=True)
    with open(HTML_PATH, "w", encoding="utf-8") as f:
        f.write(html)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--session", default="minimind-train")
    parser.add_argument("--interval", type=int, default=60)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()

    state = load_state()
    if not state.get("colab_url"):
        state["colab_url"] = get_colab_url(args.session)
        save_state(state)

    while True:
        status, err = poll_colab_status(args.session)
        render_outputs(status, state, args.session, err, args.interval)
        print(f"[{time.strftime('%H:%M:%S')}] Updated dashboard (stage={status.get('stage') if status else 'ERR'})", flush=True)
        if args.once:
            break
        if status and status.get("stage") in ("COMPLETED", "FAILED") and not status.get("alive"):
            print("Pipeline ended; exiting dashboard daemon.", flush=True)
            break
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
