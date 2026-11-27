#!/usr/bin/env python3
"""
MiniMind-3 Zero (64M Dense) End-to-End Training Pipeline for Google Colab T4.
Stages:
  1. Setup repo & dependencies
  2. Download/sync pretrain_t2t_mini.jsonl & sft_t2t_mini.jsonl (cached on Google Drive)
  3. Stage 1: Pretrain (1 epoch, FP16 Tensor Cores, num_workers=2, resume-capable)
  4. Stage 2: Full SFT (1 epoch, FP16 Tensor Cores, num_workers=2, resume-capable)
  5. Stage 3: Automated Evaluation on 8 standard prompts
  6. Final sync to Google Drive
"""
import json
import os
import shutil
import subprocess
import sys
import time
import traceback

WORK_DIR = "/content/minimind_work"
REPO_DIR = os.path.join(WORK_DIR, "minimind")
DRIVE_BASE = "/content/drive/MyDrive"
DRIVE_ROOT = os.path.join(DRIVE_BASE, "MiniMind_Zero_Train")
STAGE_FILE = os.path.join(WORK_DIR, "stage_state.json")

os.makedirs(WORK_DIR, exist_ok=True)


def log(msg: str):
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def write_stage(stage: str, detail: str = "", extra: dict = None):
    data = {
        "stage": stage,
        "detail": detail,
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "timestamp": time.time(),
    }
    if extra:
        data.update(extra)
    tmp = STAGE_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, STAGE_FILE)


def drive_ready() -> bool:
    return os.path.exists(DRIVE_BASE)


def ensure_drive_dirs():
    if not drive_ready():
        log("⚠️ Google Drive not mounted at /content/drive/MyDrive; running with local storage only.")
        return False
    for sub in ["", "dataset", "out", "checkpoints", "logs", "telemetry", "eval"]:
        os.makedirs(os.path.join(DRIVE_ROOT, sub), exist_ok=True)
    return True


def sync_file_to_drive(src: str, rel_dst: str):
    if not drive_ready() or not os.path.exists(src):
        return
    dst = os.path.join(DRIVE_ROOT, rel_dst)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".tmp"
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)
    log(f"☁️ Synced to Drive: {rel_dst} ({os.path.getsize(dst)/1e6:.1f} MB)")


def run_cmd(cmd: list, cwd: str = None, env: dict = None):
    log(f"🚀 Running: {' '.join(cmd)}")
    merged_env = os.environ.copy()
    merged_env["PYTHONUNBUFFERED"] = "1"
    merged_env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    merged_env["OMP_NUM_THREADS"] = "2"
    merged_env["TOKENIZERS_PARALLELISM"] = "false"
    if env:
        merged_env.update(env)
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=merged_env,
        stdout=sys.stdout,
        stderr=sys.stderr,
    )
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Command failed with exit code {rc}: {' '.join(cmd)}")


def setup_repo_and_deps():
    write_stage("SETUP", "Cloning Child-pi/minimind and installing dependencies")
    if not os.path.exists(os.path.join(REPO_DIR, ".git")):
        run_cmd(["git", "clone", "--depth", "1", "https://github.com/Child-pi/minimind.git", REPO_DIR])
    else:
        log("✅ Repo already cloned.")

    # Install only training/eval/download dependencies (Colab already has torch + CUDA)
    pkgs = [
        "datasets>=3.0.0",
        "transformers>=4.48.0",
        "huggingface_hub>=0.25.0",
        "jsonlines",
        "ujson",
        "einops",
        "psutil",
    ]
    run_cmd([sys.executable, "-m", "pip", "install", "-q", *pkgs])
    os.makedirs(os.path.join(REPO_DIR, "out"), exist_ok=True)
    os.makedirs(os.path.join(REPO_DIR, "checkpoints"), exist_ok=True)
    os.makedirs(os.path.join(REPO_DIR, "dataset"), exist_ok=True)


def prepare_datasets():
    write_stage("DOWNLOAD_DATA", "Downloading pretrain_t2t_mini.jsonl and sft_t2t_mini.jsonl")
    from huggingface_hub import hf_hub_download

    ds_dir = os.path.join(REPO_DIR, "dataset")
    files = ["pretrain_t2t_mini.jsonl", "sft_t2t_mini.jsonl"]
    for fname in files:
        local_path = os.path.join(ds_dir, fname)
        drive_path = os.path.join(DRIVE_ROOT, "dataset", fname)

        if os.path.exists(local_path) and os.path.getsize(local_path) > 100_000_000:
            log(f"✅ Local dataset ready: {fname} ({os.path.getsize(local_path)/1e9:.2f} GB)")
        elif drive_ready() and os.path.exists(drive_path) and os.path.getsize(drive_path) > 100_000_000:
            log(f"📥 Restoring {fname} from Google Drive to fast local SSD...")
            shutil.copy2(drive_path, local_path)
            log(f"✅ Restored {fname} ({os.path.getsize(local_path)/1e9:.2f} GB)")
        else:
            log(f"⬇️ Downloading {fname} from HuggingFace jingyaogong/minimind_dataset...")
            downloaded = hf_hub_download(
                repo_id="jingyaogong/minimind_dataset",
                filename=fname,
                repo_type="dataset",
                local_dir=ds_dir,
            )
            log(f"✅ Downloaded {fname}: {downloaded} ({os.path.getsize(local_path)/1e9:.2f} GB)")
            # Persist to Google Drive if mounted
            if drive_ready() and not (os.path.exists(drive_path) and os.path.getsize(drive_path) == os.path.getsize(local_path)):
                log(f"☁️ Backing up {fname} to Google Drive...")
                shutil.copy2(local_path, drive_path)
                log(f"✅ Backed up {fname} to Google Drive")


def restore_checkpoints_from_drive():
    if not drive_ready():
        return
    for folder in ["out", "checkpoints"]:
        src_dir = os.path.join(DRIVE_ROOT, folder)
        dst_dir = os.path.join(REPO_DIR, folder)
        if not os.path.exists(src_dir):
            continue
        for fname in os.listdir(src_dir):
            if not fname.endswith(".pth"):
                continue
            src = os.path.join(src_dir, fname)
            dst = os.path.join(dst_dir, fname)
            if not os.path.exists(dst) or os.path.getmtime(src) > os.path.getmtime(dst):
                log(f"🔄 Restoring {folder}/{fname} from Google Drive...")
                shutil.copy2(src, dst)


def run_pretrain():
    marker_drive = os.path.join(DRIVE_ROOT, "out", "pretrain_done.json")
    marker_local = os.path.join(WORK_DIR, "pretrain_done.json")
    pretrain_pth = os.path.join(REPO_DIR, "out", "pretrain_768.pth")
    if (os.path.exists(marker_local) or (drive_ready() and os.path.exists(marker_drive))) and os.path.exists(pretrain_pth):
        log("⚡ Stage 1 (Pretrain) already completed! Skipping to Stage 2 (Full SFT).")
        return

    write_stage("PRETRAIN", "Stage 1/2: Pretraining MiniMind-3 (64M Dense, hidden=768, layers=8, 1 epoch, FP16)")
    trainer_dir = os.path.join(REPO_DIR, "trainer")
    cmd = [
        sys.executable, "train_pretrain.py",
        "--epochs", "1",
        "--batch_size", "32",
        "--accumulation_steps", "8",
        "--learning_rate", "5e-4",
        "--dtype", "float16",
        "--num_workers", "2",
        "--hidden_size", "768",
        "--num_hidden_layers", "8",
        "--max_seq_len", "340",
        "--log_interval", "50",
        "--save_interval", "500",
        "--from_resume", "1",
        "--data_path", "../dataset/pretrain_t2t_mini.jsonl",
    ]
    run_cmd(cmd, cwd=trainer_dir)

    # Sync final pretrain weights & marker
    sync_file_to_drive(pretrain_pth, "out/pretrain_768.pth")
    resume_pth = os.path.join(REPO_DIR, "checkpoints", "pretrain_768_resume.pth")
    if os.path.exists(resume_pth):
        sync_file_to_drive(resume_pth, "checkpoints/pretrain_768_resume.pth")
    with open(marker_local, "w") as f:
        json.dump({"done": True, "completed_at": time.strftime("%Y-%m-%d %H:%M:%S")}, f)
    sync_file_to_drive(marker_local, "out/pretrain_done.json")
    log("🎉 Stage 1 (Pretrain) completed and backed up to Google Drive!")


def run_sft():
    marker_drive = os.path.join(DRIVE_ROOT, "out", "sft_done.json")
    marker_local = os.path.join(WORK_DIR, "sft_done.json")
    sft_pth = os.path.join(REPO_DIR, "out", "full_sft_768.pth")
    if (os.path.exists(marker_local) or (drive_ready() and os.path.exists(marker_drive))) and os.path.exists(sft_pth):
        log("⚡ Stage 2 (Full SFT) already completed! Skipping to Stage 3 (Eval).")
        return

    write_stage("FULL_SFT", "Stage 2/2: Full SFT MiniMind-3 (64M Dense, hidden=768, layers=8, 1 epoch, FP16)")
    trainer_dir = os.path.join(REPO_DIR, "trainer")
    cmd = [
        sys.executable, "train_full_sft.py",
        "--epochs", "1",
        "--batch_size", "16",
        "--accumulation_steps", "2",
        "--learning_rate", "1e-5",
        "--dtype", "float16",
        "--num_workers", "2",
        "--hidden_size", "768",
        "--num_hidden_layers", "8",
        "--max_seq_len", "768",
        "--log_interval", "50",
        "--save_interval", "500",
        "--from_weight", "pretrain",
        "--from_resume", "1",
        "--data_path", "../dataset/sft_t2t_mini.jsonl",
    ]
    run_cmd(cmd, cwd=trainer_dir)

    sync_file_to_drive(sft_pth, "out/full_sft_768.pth")
    resume_pth = os.path.join(REPO_DIR, "checkpoints", "full_sft_768_resume.pth")
    if os.path.exists(resume_pth):
        sync_file_to_drive(resume_pth, "checkpoints/full_sft_768_resume.pth")
    with open(marker_local, "w") as f:
        json.dump({"done": True, "completed_at": time.strftime("%Y-%m-%d %H:%M:%S")}, f)
    sync_file_to_drive(marker_local, "out/sft_done.json")
    log("🎉 Stage 2 (Full SFT) completed and backed up to Google Drive!")


def run_eval():
    write_stage("EVAL", "Running automated inference evaluation on full_sft_768.pth")
    eval_script = os.path.join(WORK_DIR, "auto_eval.py")
    code = r'''
import os, sys, time, torch
sys.path.insert(0, "/content/minimind_work/minimind")
from transformers import AutoTokenizer
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = AutoTokenizer.from_pretrained("/content/minimind_work/minimind/model")
cfg = MiniMindConfig(hidden_size=768, num_hidden_layers=8, use_moe=False)
model = MiniMindForCausalLM(cfg)
ckp = "/content/minimind_work/minimind/out/full_sft_768.pth"
model.load_state_dict(torch.load(ckp, map_location=device), strict=True)
model = model.half().eval().to(device)

prompts = [
    "你有什么特长？",
    "为什么天空是蓝色的",
    "请用Python写一个计算斐波那契数列的函数",
    '解释一下"光合作用"的基本过程',
    "如果明天下雨，我应该如何出门",
    "比较一下猫和狗作为宠物的优缺点",
    "解释什么是机器学习",
    "推荐一些中国的美食",
]

lines = ["# MiniMind-3 Zero (64M) Automated Evaluation Results\n",
         f"- Evaluated at: {time.strftime('%Y-%m-%d %H:%M:%S')}\n",
         f"- Checkpoint: `{ckp}`\n\n"]

for p in prompts:
    conv = [{"role": "user", "content": p}]
    text = tokenizer.apply_chat_template(conv, tokenize=False, add_generation_prompt=True, open_thinking=False)
    inputs = tokenizer(text, return_tensors="pt", truncation=True).to(device)
    st = time.time()
    with torch.no_grad():
        out = model.generate(
            inputs=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_new_tokens=256,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            top_p=0.95,
            temperature=0.85,
            repetition_penalty=1.05,
        )
    gen_ids = out[0][len(inputs["input_ids"][0]):]
    resp = tokenizer.decode(gen_ids, skip_special_tokens=True)
    speed = len(gen_ids) / max(time.time() - st, 1e-3)
    print(f"Q: {p}\nA: {resp}\n[Speed: {speed:.1f} tok/s]\n" + "-"*40, flush=True)
    lines.append(f"### Q: {p}\n\n{resp}\n\n*Speed: {speed:.1f} tokens/s*\n\n---\n\n")

out_path = "/content/minimind_work/eval_results.md"
with open(out_path, "w", encoding="utf-8") as f:
    f.writelines(lines)
print(f"Saved eval results to {out_path}", flush=True)
'''
    with open(eval_script, "w", encoding="utf-8") as f:
        f.write(code)
    run_cmd([sys.executable, eval_script], cwd=REPO_DIR)
    sync_file_to_drive(os.path.join(WORK_DIR, "eval_results.md"), "eval/eval_results.md")


def main():
    try:
        log("🌟 Starting MiniMind-3 Zero Training Pipeline")
        ensure_drive_dirs()
        setup_repo_and_deps()
        prepare_datasets()
        restore_checkpoints_from_drive()
        run_pretrain()
        run_sft()
        run_eval()
        os.sync()
        write_stage("COMPLETED", "All stages (Pretrain + Full SFT + Eval) finished and synced to Google Drive!")
        log("🏁 Pipeline COMPLETED successfully!")
    except Exception as e:
        tb = traceback.format_exc()
        log(f"❌ Pipeline FAILED: {e}\n{tb}")
        write_stage("FAILED", f"{type(e).__name__}: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
