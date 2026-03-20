"""
Modal GPU training runner for Parameter Golf competition.

Usage:
  modal run modal_app.py::bootstrap_data          # one-time: download dataset to Volume (~25 min)
  modal run modal_app.py::run_experiment           # single H100 cheap test (~$0.70)
  modal run modal_app.py::sweep                    # run all SWEEP_CONFIGS in parallel
  modal run modal_app.py::run_final_submission     # 8xH100, 3 seeds, official run (~$17)
"""
import os
import re
import subprocess
import sys
import time
import uuid

import modal

# ---------------------------------------------------------------------------
# Paths inside the Modal container
# ---------------------------------------------------------------------------
DATA_MOUNT = "/data"
DATASET_PATH = f"{DATA_MOUNT}/datasets/fineweb10B_sp1024"
TOKENIZER_PATH = f"{DATA_MOUNT}/tokenizers/fineweb_1024_bpe.model"
TRAIN_SCRIPT = "/workspace/train_gpt.py"
DOWNLOADER_SCRIPT = "/workspace/cached_challenge_fineweb.py"

# ---------------------------------------------------------------------------
# Container image
# Using debian_slim + pip-installed PyTorch to avoid the protobuf conflict
# that the NVIDIA NGC image causes with Modal's runtime (modal_proto uses
# protobuf API removed in protobuf 4.x, which NGC ships by default).
# PyTorch 2.4 + CUDA 12.4 installed via the official torch index.
# SDPA with FlashAttention-2 works on H100 via torch's built-in kernel.
# ---------------------------------------------------------------------------
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.4.0",
        "numpy",
        "sentencepiece",
        "huggingface-hub",
        "datasets",
        "tqdm",
        "typing-extensions==4.15.0",
        "setuptools",
        extra_index_url="https://download.pytorch.org/whl/cu124",
    )
    .add_local_file(
        local_path="train_gpt.py",
        remote_path=TRAIN_SCRIPT,
    )
    .add_local_file(
        local_path="../../reference/parameter-golf/data/cached_challenge_fineweb.py",
        remote_path=DOWNLOADER_SCRIPT,
    )
)

app = modal.App("parameter-golf", image=image)

# ---------------------------------------------------------------------------
# Persistent Volume — downloaded once, reused across all experiments
# Layout after bootstrap_data():
#   /data/datasets/fineweb10B_sp1024/fineweb_train_000000.bin ... _000079.bin
#   /data/datasets/fineweb10B_sp1024/fineweb_val_*.bin
#   /data/tokenizers/fineweb_1024_bpe.model
# ---------------------------------------------------------------------------
fineweb_vol = modal.Volume.from_name("fineweb-cache", create_if_missing=True)


# ---------------------------------------------------------------------------
# Hyperparameter → env var mapping (mirrors Hyperparameters class in train_gpt.py)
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
    """Build env dict for train_gpt.py from a hyperparameter dict."""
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
    """Parse val_bpb and artifact size from train_gpt.py output."""
    def last(pattern: str) -> float | None:
        m = re.findall(pattern, stdout)
        return float(m[-1]) if m else None

    roundtrip_bpb_exact = last(
        r"final_int8_zlib_roundtrip_exact val_loss:[\d.]+ val_bpb:([\d.]+)"
    )
    roundtrip_bpb = last(
        r"final_int8_zlib_roundtrip val_loss:[\d.]+ val_bpb:([\d.]+)"
    )
    val_bpb = last(r"val_bpb:([\d.]+)")

    model_bytes_m = re.search(r"serialized_model_int8_zlib:(\d+) bytes", stdout)
    model_bytes = int(model_bytes_m.group(1)) if model_bytes_m else None

    return {
        "val_bpb": val_bpb,
        "roundtrip_bpb": roundtrip_bpb,
        "roundtrip_bpb_exact": roundtrip_bpb_exact,
        "competition_score": roundtrip_bpb_exact or roundtrip_bpb or val_bpb,
        "model_bytes": model_bytes,
        "fits_16mb": (model_bytes is not None and model_bytes < 16_000_000),
    }


# ---------------------------------------------------------------------------
# STEP 1 — One-time dataset download into the persistent Volume
# Run: modal run modal_app.py::bootstrap_data
# Takes ~25-40 min. After this, all experiments share the same cached data.
# ---------------------------------------------------------------------------
@app.function(
    gpu=None,
    volumes={DATA_MOUNT: fineweb_vol},
    timeout=5400,
    image=image,
)
def bootstrap_data(variant: str = "sp1024", train_shards: int = 80):
    """Download FineWeb into the Modal Volume. Run once, reused forever."""
    import shutil

    os.makedirs(f"{DATA_MOUNT}/datasets", exist_ok=True)
    os.makedirs(f"{DATA_MOUNT}/tokenizers", exist_ok=True)

    # Patch the downloader script to write into the Volume instead of
    # its own directory (the script uses ROOT-relative paths by default).
    env = os.environ.copy()
    env["DATASETS_DIR"] = f"{DATA_MOUNT}/datasets"
    env["TOKENIZERS_DIR"] = f"{DATA_MOUNT}/tokenizers"

    # Monkey-patch: override ROOT in the downloader so it writes to /data
    downloader_src = open(DOWNLOADER_SCRIPT).read()
    patched = downloader_src.replace(
        "ROOT = Path(__file__).resolve().parent",
        f"ROOT = Path('{DATA_MOUNT}')",
    ).replace(
        "DATASETS_DIR = ROOT / \"datasets\"",
        f"DATASETS_DIR = Path('{DATA_MOUNT}/datasets')",
    ).replace(
        "TOKENIZERS_DIR = ROOT / \"tokenizers\"",
        f"TOKENIZERS_DIR = Path('{DATA_MOUNT}/tokenizers')",
    )
    patched_path = "/tmp/cached_challenge_fineweb_patched.py"
    with open(patched_path, "w") as f:
        f.write(patched)

    result = subprocess.run(
        [sys.executable, patched_path,
         "--variant", variant,
         "--train-shards", str(train_shards)],
        env=env,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"Data download failed (exit {result.returncode})")

    fineweb_vol.commit()
    print("✓ Dataset committed to Modal Volume.")


# ---------------------------------------------------------------------------
# STEP 2 — Single H100 experiment (~$0.70/run, 10-15 min total)
# Use for: testing ideas, hyperparameter search, quick validation
# Single GPU uses grad_accum_steps=8 to match the 8×H100 total batch.
# BPB will be ~5-10% higher than the 8×H100 run (fewer steps in 10 min)
# but relative comparisons between configs are valid.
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
def run_experiment(hparams: str = "{}") -> dict:
    """
    Run one training experiment on a single H100.

    hparams: JSON string of overrides, e.g.:
        '{"num_layers": 10, "matrix_lr": 0.05, "train_seq_len": 2048}'
    All keys map to HPARAM_ENV_MAP above.
    Returns metrics including competition_score (lower=better).
    """
    import json
    hparams = json.loads(hparams) if isinstance(hparams, str) else (hparams or {})
    # Single GPU: accumulate 8 microbatches = same total batch as 8×H100
    hparams.setdefault("grad_accum_steps", 8)

    run_id = str(uuid.uuid4())[:8]
    env = _build_env(hparams, run_id)

    t0 = time.time()
    result = subprocess.run(
        [sys.executable, TRAIN_SCRIPT],
        env=env,
        capture_output=True,
        text=True,
        timeout=1100,
        cwd="/workspace",
    )
    elapsed = time.time() - t0
    stdout = result.stdout + result.stderr
    metrics = _parse_results(stdout)

    output = {
        "run_id": run_id,
        "hparams": hparams,
        **metrics,
        "training_seconds": round(elapsed),
        "returncode": result.returncode,
        "success": result.returncode == 0,
        "log_tail": stdout[-5000:],
    }

    score = metrics.get("competition_score")
    size = metrics.get("model_bytes")
    score_str = f"{score:.4f}" if score is not None else "FAILED"
    size_str = f"{size:,}B" if size is not None else "N/A"
    fits_str = "✓ fits 16MB" if metrics.get("fits_16mb") else "✗ TOO BIG"
    ok_str = "OK" if result.returncode == 0 else f"FAILED(rc={result.returncode})"
    print(f"run={run_id} | score={score_str} | size={size_str} | {fits_str} | {ok_str}")
    if result.returncode != 0:
        # Print last 2k of log so we can see the actual training error
        print("=== TRAINING LOG (last 2000 chars) ===")
        print(stdout[-2000:])
    return output


# ---------------------------------------------------------------------------
# STEP 3 — Parallel sweep: run all SWEEP_CONFIGS at the same time
# Edit SWEEP_CONFIGS below to define your experiment ideas.
# Run: modal run modal_app.py::sweep
# ---------------------------------------------------------------------------

SWEEP_CONFIGS: list[dict] = [
    # Reproduce SOTA baseline
    {
        "desc": "SOTA baseline: 10L + Muon WD + warmdown 3600",
        "num_layers": 10,
        "warmdown_iters": 3600,
    },
    # Add 4k sequence length to SOTA
    {
        "desc": "SOTA + seq4096 training",
        "num_layers": 10,
        "train_seq_len": 4096,
        "warmdown_iters": 3600,
    },
    # Push depth to 11 (needs mixed int6/int8 to fit 16MB)
    {
        "desc": "11 layers + WD 0.02",
        "num_layers": 11,
        "warmdown_iters": 3600,
    },
    # Lower LR (optimal found on leaderboard)
    {
        "desc": "10L + LR=0.02 + momentum=0.97",
        "num_layers": 10,
        "matrix_lr": 0.02,
        "scalar_lr": 0.02,
        "muon_momentum": 0.97,
        "warmdown_iters": 3600,
    },
    # Spokane Way's seq4096 recipe (high momentum + lower LR)
    {
        "desc": "10L + seq4096 + momentum=0.99 + warmdown=3000",
        "num_layers": 10,
        "train_seq_len": 4096,
        "muon_momentum": 0.99,
        "warmdown_iters": 3000,
        "muon_momentum_warmup_steps": 1500,
        "matrix_lr": 0.02,
        "scalar_lr": 0.02,
    },
    # Aggressive warmdown for better int8 quantization
    {
        "desc": "10L + aggressive warmdown=20000",
        "num_layers": 10,
        "warmdown_iters": 20000,
    },
    # Narrow + deeper model within 16MB budget
    {
        "desc": "12L at dim=448 (narrower, fits 16MB)",
        "num_layers": 12,
        "model_dim": 448,
        "num_heads": 8,
        "num_kv_heads": 4,
        "warmdown_iters": 3600,
    },
    # Bigger MLP (like the int6-MLP3x entry that reached 1.1574)
    {
        "desc": "10L + mlp_mult=3 (expanded MLP)",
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
def sweep(configs: str = "") -> list:
    """Launch all sweep configs in parallel and return sorted results."""
    import json
    cfg_list = json.loads(configs) if configs else SWEEP_CONFIGS
    print(f"Launching {len(cfg_list)} experiments in parallel...")

    # Pass each config as a JSON string (run_experiment now takes str)
    hparam_strs = [json.dumps(c) for c in cfg_list]
    all_results = []
    for cfg, result in zip(cfg_list, run_experiment.map(hparam_strs)):
        all_results.append({"config": cfg, **result})

    # Sort by competition score (lower is better)
    all_results.sort(
        key=lambda r: r.get("roundtrip_bpb_exact") or r.get("competition_score") or 99.0
    )

    print("\n" + "=" * 70)
    print("SWEEP RESULTS (sorted by val_bpb, lower = better)")
    print("=" * 70)
    for r in all_results:
        score = r.get("roundtrip_bpb_exact") or r.get("competition_score")
        size = r.get("model_bytes", 0)
        fits = r.get("fits_16mb", False)
        ok = r.get("success", False)
        desc = r["config"].get("desc", r.get("run_id", "?"))
        print(
            f"  {score:.4f} | {size:>10,}B {'✓' if fits else '✗'} "
            f"| {'OK' if ok else 'FAIL'} | {desc}"
        )
    print("=" * 70)
    print(f"SOTA to beat: 1.1748")

    return all_results


# ---------------------------------------------------------------------------
# STEP 4 — Final 8×H100 submission (3 seeds, required for leaderboard)
# Only run this after validating on single H100.
# Competition requires: beat SOTA by ≥0.005 nats, p<0.01 with 3 seeds.
# Run: modal run modal_app.py::run_final_submission
# ---------------------------------------------------------------------------
@app.function(
    gpu="H100:8",
    volumes={DATA_MOUNT: fineweb_vol},
    timeout=1800,
    cpu=64,
    memory=262144,
    image=image,
)
def run_final_submission(hparams: str = "{}", seeds: str = "") -> list:
    """
    Run final submission on 8×H100 with 3 seeds.
    hparams: JSON string, e.g. '{"num_layers":10,"warmdown_iters":3600}'
    seeds: comma-separated string, e.g. "1337,42,7" (default: "1337,42,7")
    Competition requires 3 seeds to show p<0.01 statistical significance.
    Target: beat 1.1748 by at least 0.005 → score ≤ 1.1698
    """
    import json
    hparams = json.loads(hparams) if isinstance(hparams, str) else (hparams or {})
    seeds = [int(s) for s in seeds.split(",")] if seeds else [1337, 42, 7]
    results = []

    print(f"Running 8×H100 final submission with {len(seeds)} seeds...")

    for seed in seeds:
        run_id = f"submit_{seed}_{str(uuid.uuid4())[:6]}"
        run_hparams = {**hparams, "seed": seed}
        env = _build_env(run_hparams, run_id)

        t0 = time.time()
        result = subprocess.run(
            ["torchrun", "--standalone", "--nproc_per_node=8", TRAIN_SCRIPT],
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

        score = metrics.get("competition_score")
        print(f"  Seed {seed}: score={score:.4f} | size={metrics.get('model_bytes'):,}B | {'OK' if result.returncode == 0 else 'FAILED'}")

    valid_scores = [r["competition_score"] for r in results if r.get("competition_score")]
    if valid_scores:
        mean_bpb = sum(valid_scores) / len(valid_scores)
        beats_sota = mean_bpb < (1.1748 - 0.005)
        print(f"\nMean val_bpb: {mean_bpb:.4f} over {len(valid_scores)} seeds")
        print(f"SOTA target: ≤ 1.1698")
        print(f"{'✓ BEATS SOTA — ready to submit!' if beats_sota else '✗ Does not beat SOTA yet'}")

    return results


# ---------------------------------------------------------------------------
# Local entrypoint
# ---------------------------------------------------------------------------
@app.local_entrypoint()
def main():
    print("Parameter Golf — Modal App")
    print("")
    print("Commands (in order):")
    print("  1. modal run modal_app.py::bootstrap_data      # download dataset once (~25 min)")
    print("  2. modal run modal_app.py::run_experiment      # test single idea on H100 (~$0.70)")
    print("  3. modal run modal_app.py::sweep               # run 8 ideas in parallel (~$6)")
    print("  4. modal run modal_app.py::run_final_submission # submit: 8×H100 × 3 seeds (~$17)")
