"""
Modal GPU training runner for Parameter Golf competition.

Usage:
  modal run modal_app.py::bootstrap_data          # one-time: download dataset to Volume (~25 min)
  modal run modal_app.py::run_experiment           # single H100 cheap test (~$0.70)
  modal run modal_app.py::sweep                    # run all SWEEP_CONFIGS in parallel
  modal run modal_app.py::run_final_submission     # 8xH100, 3 seeds, official run (~$17)
"""
import json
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
        "torch==2.5.1",
        "numpy",
        "sentencepiece",
        "huggingface-hub",
        "datasets",
        "tqdm",
        "typing-extensions==4.15.0",
        "setuptools",
        "kernels",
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
    "eval_seq_len":                "EVAL_SEQ_LEN",
    "eval_stride":                 "EVAL_STRIDE",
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
    "xsa_layers":                  "XSA_LAYERS",
    "ve_layers":                   "VE_LAYERS",
}


def _build_env(hparams: dict, run_id: str) -> dict[str, str]:
    """Build env dict for train_gpt.py from a hyperparameter dict."""
    env = os.environ.copy()
    env["DATA_PATH"] = DATASET_PATH
    env["TOKENIZER_PATH"] = TOKENIZER_PATH
    env["VOCAB_SIZE"] = str(hparams.get("vocab_size", 1024))
    env["RUN_ID"] = run_id
    # NCCL: extend heartbeat timeout so torch.compile doesn't look like a hang
    env["TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC"] = "1800"
    env["NCCL_ASYNC_ERROR_HANDLING"] = "1"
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

    model_bytes_m = re.search(r"Serialized model int8.zlib: (\d+) bytes", stdout)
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
HF_SECRET = modal.Secret.from_name("huggingface-token")


@app.function(
    gpu=None,
    volumes={DATA_MOUNT: fineweb_vol},
    timeout=5400,
    image=image,
    secrets=[HF_SECRET],
)
def bootstrap_data(variant: str = "sp1024", train_shards: int = 80):
    """Download FineWeb into the Modal Volume. Run once, reused forever."""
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
    secrets=[HF_SECRET],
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
    print(f"[STAGE 1/4] run={run_id} | Parsed hparams: {hparams}")

    env = _build_env(hparams, run_id)
    print(f"[STAGE 2/4] run={run_id} | Env built. DATA_PATH={env.get('DATA_PATH')} TOKENIZER_PATH={env.get('TOKENIZER_PATH')}")

    # Verify data exists before launching training
    import glob as _glob
    data_files = _glob.glob(f"{DATASET_PATH}/*.bin")
    tok_exists = os.path.exists(TOKENIZER_PATH)
    print(f"[STAGE 3/4] run={run_id} | Data check: {len(data_files)} .bin shards found | tokenizer={'OK' if tok_exists else 'MISSING'}")
    if not data_files or not tok_exists:
        raise RuntimeError(f"Data not ready! shards={len(data_files)} tokenizer={'OK' if tok_exists else 'MISSING'}. Run bootstrap_data first.")

    print(f"[STAGE 4/4] run={run_id} | Launching train_gpt.py ...")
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
    print(f"[RESULT] run={run_id} | score={score_str} | size={size_str} | {fits_str} | {ok_str} | {round(elapsed)}s")
    if result.returncode != 0:
        print(f"=== TRAINING LOG (last 3000 chars) for run={run_id} ===")
        print(stdout[-3000:])
    return output


# ---------------------------------------------------------------------------
# STEP 2b — Single 8×H100 experiment (~$5/run, exact competition speed)
# Use this instead of run_experiment when you want real competition-grade speed.
# 8 GPUs train in parallel = ~8× more steps in 10 min vs 1 GPU + grad_accum.
# Run: modal run modal_app.py::run_experiment_8gpu
# ---------------------------------------------------------------------------
@app.function(
    gpu="H100:8",
    volumes={DATA_MOUNT: fineweb_vol},
    timeout=1800,
    cpu=64,
    memory=262144,
    image=image,
    secrets=[HF_SECRET],
)
def run_experiment_8gpu(hparams: str = "{}") -> dict:
    """
    Run one training experiment on 8×H100 — exact competition conditions.
    hparams: JSON string, e.g. '{"num_layers": 10, "warmdown_iters": 3600}'
    This gives the real competition score (same GPU count, same wall-clock).
    """
    import json
    hparams = json.loads(hparams) if isinstance(hparams, str) else (hparams or {})
    hparams.setdefault("eval_stride", 64)   # SOTA sliding window eval

    run_id = str(uuid.uuid4())[:8]
    print(f"[STAGE 1/4] run={run_id} | 8×H100 | hparams: {hparams}")

    env = _build_env(hparams, run_id)
    print(f"[STAGE 2/4] run={run_id} | Env built. DATA_PATH={env.get('DATA_PATH')}")

    import glob as _glob
    data_files = _glob.glob(f"{DATASET_PATH}/*.bin")
    tok_exists = os.path.exists(TOKENIZER_PATH)
    print(f"[STAGE 3/4] run={run_id} | Data: {len(data_files)} shards | tokenizer={'OK' if tok_exists else 'MISSING'}")
    if not data_files or not tok_exists:
        raise RuntimeError(f"Data not ready! shards={len(data_files)} tokenizer={'OK' if tok_exists else 'MISSING'}")

    print(f"[STAGE 4/4] run={run_id} | Launching torchrun 8×H100 ...")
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
    print(f"[RESULT] run={run_id} | score={score_str} | size={size_str} | {fits_str} | {ok_str} | {round(elapsed)}s")
    if result.returncode != 0:
        print(f"=== TRAINING LOG (last 3000 chars) for run={run_id} ===")
        print(stdout[-3000:])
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
    # S18 VE: value embeddings, last 2 layers (augments v with gated token lookup)
    {
        "desc": "S18-VE2: 11L + seq4096 + ve_layers=2",
        "num_layers": 11,
        "train_seq_len": 4096,
        "eval_stride": 64,
        "warmdown_iters": 3600,
        "ve_layers": 2,
    },
    # S18 VE alternating (matches autoresearch-mlx pattern)
    {
        "desc": "S18-VE-alt: 11L + seq4096 + ve_layers=-1 (alternating)",
        "num_layers": 11,
        "train_seq_len": 4096,
        "eval_stride": 64,
        "warmdown_iters": 3600,
        "ve_layers": -1,
    },
]


@app.function(
    gpu=None,
    timeout=2400,
    image=image,
    secrets=[HF_SECRET],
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
    print("SOTA to beat: 1.1748")

    return all_results


# ---------------------------------------------------------------------------
# STEP 4 — Final 8×H100 submission (3 seeds, required for leaderboard)
# Only run this after validating on single H100.
# Competition requires: beat SOTA by ≥0.005 nats, p<0.01 with 3 seeds.
# Run: modal run modal_app.py::run_final_submission
# ---------------------------------------------------------------------------
@app.local_entrypoint()
def run_final_submission(hparams: str = "{}", seeds: str = ""):
    """
    Run final submission: 3 seeds in PARALLEL on separate 8×H100 containers.
    Each seed is an independent run_experiment_8gpu call → all 3 finish in ~22 min.
    Sequential would take ~66 min and timeout. Parallel = same cost, 3× faster.

    Usage:
      modal run modal_app.py::run_final_submission
      modal run modal_app.py::run_final_submission --hparams '{"num_layers":10,"train_seq_len":4096}' --seeds "1337,42,7"

    Competition requires 3 seeds to show p<0.01 statistical significance.
    """
    base_hparams = json.loads(hparams) if hparams else {}
    seed_list = [int(s) for s in seeds.split(",")] if seeds else [1337, 42, 7]

    # Build one hparams dict per seed
    per_seed_hparams = [
        json.dumps({**base_hparams, "seed": seed})
        for seed in seed_list
    ]

    print(f"\n{'='*60}")
    print(f"  FINAL SUBMISSION — {len(seed_list)} seeds in parallel on 8×H100")
    print(f"  Base hparams: {base_hparams or '(defaults)'}")
    print(f"  Seeds: {seed_list}")
    print(f"  Estimated cost: ~${len(seed_list) * 5} | wall time: ~22 min")
    print(f"{'='*60}\n")

    # Run all seeds in parallel via .map()
    results = list(run_experiment_8gpu.map(per_seed_hparams))

    # Summary
    print(f"\n{'='*60}")
    print(f"  SUBMISSION RESULTS")
    print(f"{'='*60}")
    scores = []
    for seed, r in zip(seed_list, results):
        score = r.get("competition_score")
        size = r.get("model_bytes", 0)
        ok = r.get("success", False)
        print(f"  seed={seed}: score={f'{score:.4f}' if score else 'FAILED'} | size={size:,}B | {'✓' if ok else '✗ FAILED'}")
        if score:
            scores.append(score)

    if scores:
        mean = sum(scores) / len(scores)
        std = (sum((s - mean) ** 2 for s in scores) / len(scores)) ** 0.5
        beats_sota = mean < (1.1748 - 0.005)
        print(f"\n  Mean val_bpb : {mean:.4f}")
        print(f"  Std          : {std:.4f}")
        print(f"  SOTA target  : ≤ 1.1698 (beat by 0.005)")
        print(f"  {'✓ BEATS SOTA — ready to PR!' if beats_sota else f'✗ Does not beat SOTA (gap: {mean - 1.1748:+.4f})'}")
        print(f"\n  For leaderboard PR: scores={scores}")
    print(f"{'='*60}")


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
