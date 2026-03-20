"""
Modal GPU training runner for Parameter Golf competition.

Usage:
  modal run modal_app.py::bootstrap_data          # one-time: download dataset to Volume
  modal run modal_app.py::run_experiment           # single H100, cheap iteration
  modal run modal_app.py::sweep                    # parallel H100 experiments
  modal run modal_app.py::run_final_submission     # 8xH100, official submission run
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
import uuid

import modal

# ---------------------------------------------------------------------------
# Container image
# Uses the official NVIDIA PyTorch image — includes PyTorch 2.4, CUDA 12.4,
# cuDNN 9, and FlashAttention-2 via torch.nn.functional.scaled_dot_product_attention.
# No separate flash-attn pip install needed; the training script uses torch's
# built-in SDPA which routes through FlashAttention on H100s automatically.
# ---------------------------------------------------------------------------
image = (
    modal.Image.from_registry(
        "nvcr.io/nvidia/pytorch:24.05-py3",
        add_python="3.11",
    )
    .pip_install([
        "numpy",
        "sentencepiece",
        "huggingface-hub",
        "datasets",
        "tqdm",
        "typing-extensions==4.15.0",
        "setuptools",
    ])
    .add_local_file(
        local_path="train_gpt.py",
        remote_path="/workspace/train_gpt.py",
    )
)

app = modal.App("parameter-golf", image=image)

# ---------------------------------------------------------------------------
# Persistent volume — FineWeb dataset and tokenizer, downloaded once
# Layout after bootstrap_data():
#   /data/datasets/fineweb10B_sp1024/fineweb_train_000000.bin ... _000079.bin
#   /data/datasets/fineweb10B_sp1024/fineweb_val_000000.bin   ... _000004.bin
#   /data/tokenizers/fineweb_1024_bpe.model
# ---------------------------------------------------------------------------
fineweb_vol = modal.Volume.from_name("fineweb-cache", create_if_missing=True)
DATA_MOUNT = "/data"
DATASET_PATH = f"{DATA_MOUNT}/datasets/fineweb10B_sp1024"
TOKENIZER_PATH = f"{DATA_MOUNT}/tokenizers/fineweb_1024_bpe.model"


# ---------------------------------------------------------------------------
# Hyperparameter → environment variable mapping
# Mirrors the Hyperparameters class in train_gpt.py (lines 39-94)
# ---------------------------------------------------------------------------
HPARAM_ENV_MAP: dict[str, str] = {
    "iterations":                  "ITERATIONS",
    "warmdown_iters":              "WARMDOWN_ITERS",
    "warmup_steps":                "WARMUP_STEPS",
    "train_batch_tokens":          "TRAIN_BATCH_TOKENS",
    "train_seq_len":               "TRAIN_SEQ_LEN",
    "max_wallclock_seconds":       "MAX_WALLCLOCK_SECONDS",
    "val_loss_every":              "VAL_LOSS_EVERY",
    "val_batch_size":              "VAL_BATCH_SIZE",
    "seed":                        "SEED",
    "vocab_size":                  "VOCAB_SIZE",
    "num_layers":                  "NUM_LAYERS",
    "model_dim":                   "MODEL_DIM",
    "num_heads":                   "NUM_HEADS",
    "num_kv_heads":                "NUM_KV_HEADS",
    "mlp_mult":                    "MLP_MULT",
    "tie_embeddings":              "TIE_EMBEDDINGS",
    "tied_embed_init_std":         "TIED_EMBED_INIT_STD",
    "logit_softcap":               "LOGIT_SOFTCAP",
    "rope_base":                   "ROPE_BASE",
    "qk_gain_init":                "QK_GAIN_INIT",
    "tied_embed_lr":               "TIED_EMBED_LR",
    "matrix_lr":                   "MATRIX_LR",
    "scalar_lr":                   "SCALAR_LR",
    "beta1":                       "BETA1",
    "beta2":                       "BETA2",
    "adam_eps":                    "ADAM_EPS",
    "muon_momentum":               "MUON_MOMENTUM",
    "muon_backend_steps":          "MUON_BACKEND_STEPS",
    "muon_momentum_warmup_start":  "MUON_MOMENTUM_WARMUP_START",
    "muon_momentum_warmup_steps":  "MUON_MOMENTUM_WARMUP_STEPS",
    "grad_clip_norm":              "GRAD_CLIP_NORM",
    "grad_accum_steps":            "GRAD_ACCUM_STEPS",
}


def _build_env(hparams: dict, run_id: str) -> dict[str, str]:
    env = os.environ.copy()
    env["DATA_PATH"] = DATASET_PATH
    env["TOKENIZER_PATH"] = TOKENIZER_PATH
    env["VOCAB_SIZE"] = str(hparams.get("vocab_size", 1024))
    env["RUN_ID"] = run_id
    for key, envvar in HPARAM_ENV_MAP.items():
        if key in hparams:
            val = hparams[key]
            env[envvar] = str(int(val)) if isinstance(val, bool) else str(val)
    return env


def _parse_results(stdout: str) -> dict:
    def last(pattern: str) -> float | None:
        m = re.findall(pattern, stdout)
        return float(m[-1]) if m else None

    val_bpb = last(r"val_bpb:([\d.]+)")
    roundtrip_bpb = last(r"final_int8_zlib_roundtrip val_loss:[\d.]+ val_bpb:([\d.]+)")
    roundtrip_bpb_exact = last(r"final_int8_zlib_roundtrip_exact val_loss:[\d.]+ val_bpb:([\d.]+)")
    model_bytes_m = re.search(r"serialized_model_int8_zlib:(\d+) bytes", stdout)
    model_bytes = int(model_bytes_m.group(1)) if model_bytes_m else None
    fits_16mb = (model_bytes is not None and model_bytes < 16_000_000)
    return {
        "val_bpb": val_bpb,
        "roundtrip_bpb": roundtrip_bpb,
        "roundtrip_bpb_exact": roundtrip_bpb_exact,
        "model_bytes": model_bytes,
        "fits_16mb": fits_16mb,
    }


# ---------------------------------------------------------------------------
# One-time dataset bootstrap (CPU-only, ~25-40 min for 80 shards)
# ---------------------------------------------------------------------------
@app.function(
    gpu=None,
    volumes={DATA_MOUNT: fineweb_vol},
    timeout=5400,
    image=image,
    mounts=[modal.Mount.from_local_dir(
        local_path=".",
        remote_path="/workspace",
        condition=lambda p: p.endswith("cached_challenge_fineweb.py") or "data/" in p,
    )],
)
def bootstrap_data(variant: str = "sp1024", train_shards: int = 80):
    """Download FineWeb to the persistent Modal Volume. Run once."""
    import shutil

    os.makedirs(f"{DATA_MOUNT}/datasets", exist_ok=True)
    os.makedirs(f"{DATA_MOUNT}/tokenizers", exist_ok=True)

    env = os.environ.copy()
    env["DATASETS_DIR"] = f"{DATA_MOUNT}/datasets"
    env["TOKENIZERS_DIR"] = f"{DATA_MOUNT}/tokenizers"

    downloader = "/workspace/data/cached_challenge_fineweb.py"
    if not os.path.exists(downloader):
        raise RuntimeError(
            f"Downloader script not found at {downloader}. "
            "Mount the parameter-golf data/ directory into the container."
        )

    result = subprocess.run(
        [sys.executable, downloader, "--variant", variant, "--train-shards", str(train_shards)],
        env=env,
        check=True,
        text=True,
    )
    fineweb_vol.commit()
    print("Dataset committed to Modal Volume.")


# ---------------------------------------------------------------------------
# Single H100 experiment — cheap iteration (~$0.70/run)
# Single GPU uses grad_accum_steps=8 to match the 8xH100 batch token count.
# BPB will be slightly higher than 8xH100 (fewer steps in 10 min) but valid
# for relative comparisons between configs.
# ---------------------------------------------------------------------------
@app.function(
    gpu="H100",
    volumes={DATA_MOUNT: fineweb_vol},
    timeout=1200,
    cpu=16,
    memory=65536,
    image=image,
    max_containers=8,
)
def run_experiment(hparams: dict | None = None) -> dict:
    """
    Run a single training experiment on one H100.

    hparams: dict of overrides, e.g. {"num_layers": 10, "matrix_lr": 0.05}
    All keys map directly to HPARAM_ENV_MAP above.
    Returns metrics dict including val_bpb and artifact size.
    """
    hparams = hparams or {}
    # Single GPU: accumulate 8 microbatches to match multi-GPU batch tokens
    if "grad_accum_steps" not in hparams:
        hparams["grad_accum_steps"] = 8

    run_id = str(uuid.uuid4())[:8]
    env = _build_env(hparams, run_id)

    t0 = time.time()
    result = subprocess.run(
        [sys.executable, "/workspace/train_gpt.py"],
        env=env,
        capture_output=True,
        text=True,
        timeout=1100,
        cwd="/workspace",
    )
    elapsed = time.time() - t0
    stdout = result.stdout + result.stderr
    metrics = _parse_results(stdout)

    return {
        "run_id": run_id,
        "hparams": hparams,
        **metrics,
        "training_seconds": round(elapsed),
        "returncode": result.returncode,
        "success": result.returncode == 0,
        "log_tail": stdout[-5000:],
    }


# ---------------------------------------------------------------------------
# Parallel sweep — launch multiple experiments simultaneously
# ---------------------------------------------------------------------------

# Edit this list to define your experiment queue
SWEEP_CONFIGS = [
    # --- Reproduce SOTA baseline ---
    {
        "desc": "SOTA reproduce: 10L + Muon WD 0.02 + warmdown 3600",
        "num_layers": 10,
        "warmdown_iters": 3600,
        "muon_momentum": 0.95,
    },
    # --- Add seq4096 training to SOTA recipe ---
    {
        "desc": "SOTA + seq4096 training",
        "num_layers": 10,
        "train_seq_len": 4096,
        "warmdown_iters": 3600,
    },
    # --- Push depth further with int6 compression budget ---
    {
        "desc": "11 layers + Muon WD 0.02",
        "num_layers": 11,
        "warmdown_iters": 3600,
        "muon_momentum": 0.95,
    },
    # --- Lower matrix LR (found optimal in leaderboard entries) ---
    {
        "desc": "10L + lower LR 0.02 (sweep winner from leaderboard)",
        "num_layers": 10,
        "matrix_lr": 0.02,
        "scalar_lr": 0.02,
        "muon_momentum": 0.97,
        "warmdown_iters": 3600,
    },
    # --- Higher Muon momentum like Spokane Way's seq4096 entry ---
    {
        "desc": "10L + seq4096 + momentum 0.99 + warmdown 3000",
        "num_layers": 10,
        "train_seq_len": 4096,
        "muon_momentum": 0.99,
        "warmdown_iters": 3000,
        "muon_momentum_warmup_steps": 1500,
        "matrix_lr": 0.02,
        "scalar_lr": 0.02,
    },
    # --- Aggressive warmdown (20k) for better quantization ---
    {
        "desc": "10L + aggressive warmdown 20000",
        "num_layers": 10,
        "warmdown_iters": 20000,
    },
    # --- Narrow but very deep model ---
    {
        "desc": "12L at model_dim=448 (narrower, fits in 16MB)",
        "num_layers": 12,
        "model_dim": 448,
        "num_heads": 8,
        "num_kv_heads": 4,
        "warmdown_iters": 3600,
    },
    # --- MLP expansion (like int6 MLP3x winner at 1.1574) ---
    {
        "desc": "10L + mlp_mult=3 (expanded MLP, requires int6 to fit)",
        "num_layers": 10,
        "mlp_mult": 3,
        "warmdown_iters": 3600,
    },
]


@app.function(
    gpu=None,
    timeout=2400,
    image=image,
)
def sweep(configs: list[dict] | None = None) -> list[dict]:
    """Launch all sweep configs in parallel and return sorted results."""
    configs = configs or SWEEP_CONFIGS
    hparams_list = [c for c in configs]

    results = []
    for hparams, result in zip(hparams_list, run_experiment.map(hparams_list)):
        results.append({"config": hparams, **result})

    # Sort by roundtrip_bpb (competition metric) then val_bpb
    results.sort(key=lambda r: r.get("roundtrip_bpb_exact") or r.get("val_bpb") or 99.0)

    print("\n=== SWEEP RESULTS (sorted by roundtrip val_bpb) ===")
    for r in results:
        bpb = r.get("roundtrip_bpb_exact") or r.get("val_bpb")
        size = r.get("model_bytes")
        ok = r.get("success")
        fits = r.get("fits_16mb")
        desc = r["config"].get("desc", r.get("run_id"))
        print(f"  {bpb:.4f} | {size:,}B {'OK' if fits else 'TOO_BIG'} | {'✓' if ok else '✗'} | {desc}")

    return results


# ---------------------------------------------------------------------------
# Final 8xH100 submission run — only after validating on single H100
# ---------------------------------------------------------------------------
@app.function(
    gpu=modal.gpu.H100(count=8),
    volumes={DATA_MOUNT: fineweb_vol},
    timeout=1800,
    cpu=64,
    memory=262144,
    image=image,
)
def run_final_submission(hparams: dict | None = None, seeds: list[int] | None = None) -> list[dict]:
    """
    Run final submission on 8xH100 with multiple seeds for statistical significance.
    Competition requires 3 seeds at p<0.01 to beat SOTA by ≥0.005 nats.
    """
    hparams = hparams or {}
    seeds = seeds or [1337, 42, 7]
    results = []

    for seed in seeds:
        run_id = f"submit_{seed}_{str(uuid.uuid4())[:6]}"
        run_hparams = {**hparams, "seed": seed}
        env = _build_env(run_hparams, run_id)

        t0 = time.time()
        result = subprocess.run(
            ["torchrun", "--standalone", "--nproc_per_node=8", "/workspace/train_gpt.py"],
            env=env,
            capture_output=True,
            text=True,
            timeout=1700,
            cwd="/workspace",
        )
        elapsed = time.time() - t0
        stdout = result.stdout + result.stderr
        metrics = _parse_results(stdout)

        r = {
            "run_id": run_id,
            "seed": seed,
            "hparams": run_hparams,
            **metrics,
            "training_seconds": round(elapsed),
            "returncode": result.returncode,
            "success": result.returncode == 0,
            "log_tail": stdout[-5000:],
        }
        results.append(r)
        print(f"Seed {seed}: val_bpb={metrics.get('roundtrip_bpb_exact')} | size={metrics.get('model_bytes')}B | ok={result.returncode == 0}")

    bpbs = [r["roundtrip_bpb_exact"] for r in results if r.get("roundtrip_bpb_exact")]
    if bpbs:
        mean_bpb = sum(bpbs) / len(bpbs)
        print(f"\nMean val_bpb: {mean_bpb:.4f} over {len(bpbs)} seeds")
        print(f"Must beat SOTA (1.1748) by 0.005 → target ≤ 1.1698")

    return results


# ---------------------------------------------------------------------------
# Local entrypoint
# ---------------------------------------------------------------------------
@app.local_entrypoint()
def main():
    print("Parameter Golf Modal App")
    print("Commands:")
    print("  modal run modal_app.py::bootstrap_data      # one-time data download")
    print("  modal run modal_app.py::run_experiment      # single H100 (~$0.70)")
    print("  modal run modal_app.py::sweep               # parallel H100 sweep")
    print("  modal run modal_app.py::run_final_submission # 8xH100 submission")
