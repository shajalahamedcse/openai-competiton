"""
Modal GPU training runner for Parameter Golf competition.

Usage:
  # Single A100 experiment (cheap, fast iteration):
  modal run modal_app.py::run_experiment --run-id test1

  # Full 8xH100 submission run:
  modal run modal_app.py::run_submission --run-id submit1

  # Run multiple experiments in parallel:
  modal run modal_app.py::run_parallel_experiments
"""

import json
import os
import subprocess
from pathlib import Path

import modal

# ---------------------------------------------------------------------------
# Modal image with all dependencies
# ---------------------------------------------------------------------------
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.4.0",
        "numpy",
        "tqdm",
        "huggingface-hub",
        "datasets",
        "tiktoken",
        "sentencepiece",
        "typing-extensions==4.15.0",
        "setuptools",
    )
    .run_commands(
        # kernels package for Muon / custom CUDA kernels used in train_gpt.py
        "pip install kernels || true",
    )
)

app = modal.App("parameter-golf", image=image)

# ---------------------------------------------------------------------------
# Persistent volume for FineWeb dataset (avoid re-downloading every run)
# ---------------------------------------------------------------------------
dataset_volume = modal.Volume.from_name("parameter-golf-data", create_if_missing=True)
VOLUME_PATH = "/data"
DATASET_PATH = f"{VOLUME_PATH}/datasets/fineweb10B_sp1024"
TOKENIZER_PATH = f"{VOLUME_PATH}/tokenizers/fineweb_1024_bpe.model"


# ---------------------------------------------------------------------------
# One-time dataset download (run once, then cached in the volume)
# ---------------------------------------------------------------------------
@app.function(
    gpu=None,
    volumes={VOLUME_PATH: dataset_volume},
    timeout=3600,
    image=image,
)
def download_dataset(train_shards: int = 10):
    """Download FineWeb dataset into the persistent volume. Run once."""
    import sys
    sys.path.insert(0, "/src")
    os.makedirs(f"{VOLUME_PATH}/datasets", exist_ok=True)
    os.makedirs(f"{VOLUME_PATH}/tokenizers", exist_ok=True)

    # Run the data download script
    result = subprocess.run(
        [
            "python3", "/src/data/cached_challenge_fineweb.py",
            "--variant", "sp1024",
            "--train-shards", str(train_shards),
            "--out-dir", f"{VOLUME_PATH}/datasets",
            "--tokenizer-dir", f"{VOLUME_PATH}/tokenizers",
        ],
        capture_output=True,
        text=True,
    )
    print(result.stdout)
    if result.returncode != 0:
        print("STDERR:", result.stderr)
        raise RuntimeError("Dataset download failed")
    dataset_volume.commit()
    print("Dataset committed to volume.")


# ---------------------------------------------------------------------------
# Single-GPU experiment (A100 40GB — cheap for iteration)
# ---------------------------------------------------------------------------
@app.function(
    gpu="A100",
    volumes={VOLUME_PATH: dataset_volume},
    timeout=1800,  # 30 min max
    image=image,
    mounts=[modal.Mount.from_local_file(
        local_path="train_gpt.py",
        remote_path="/src/train_gpt.py",
    )],
)
def run_experiment(
    run_id: str = "exp001",
    env_overrides: dict | None = None,
    num_gpus: int = 1,
) -> dict:
    """
    Run a single training experiment on one A100.
    env_overrides: dict of env vars to override hyperparameters, e.g.
        {"NUM_LAYERS": "10", "MATRIX_LR": "0.05"}
    Returns: {"val_bpb": float, "artifact_bytes": int, "log": str}
    """
    env = {
        "DATA_PATH": DATASET_PATH,
        "TOKENIZER_PATH": TOKENIZER_PATH,
        "VOCAB_SIZE": "1024",
        "RUN_ID": run_id,
        "MAX_WALLCLOCK_SECONDS": "600",  # 10 min cap
    }
    if env_overrides:
        env.update(env_overrides)

    full_env = {**os.environ, **env}

    cmd = [
        "torchrun",
        "--standalone",
        f"--nproc_per_node={num_gpus}",
        "/src/train_gpt.py",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, env=full_env, cwd="/src")
    log = result.stdout + result.stderr

    # Parse val_bpb from the final output lines
    val_bpb = None
    artifact_bytes = None
    for line in log.splitlines():
        if "final_int8_zlib_roundtrip_exact" in line and "val_bpb:" in line:
            for part in line.split():
                if part.startswith("val_bpb:"):
                    val_bpb = float(part.split(":")[1])
        if "serialized_model_int8_zlib:" in line:
            parts = line.split()
            for i, p in enumerate(parts):
                if p == "serialized_model_int8_zlib:":
                    artifact_bytes = int(parts[i + 1].rstrip("bytes").strip())

    return {
        "run_id": run_id,
        "val_bpb": val_bpb,
        "artifact_bytes": artifact_bytes,
        "env_overrides": env_overrides or {},
        "success": result.returncode == 0,
        "log": log[-8000:],  # last 8k chars
    }


# ---------------------------------------------------------------------------
# Full 8xH100 submission run
# ---------------------------------------------------------------------------
@app.function(
    gpu=modal.gpu.H100(count=8),
    volumes={VOLUME_PATH: dataset_volume},
    timeout=1800,
    image=image,
    mounts=[modal.Mount.from_local_file(
        local_path="train_gpt.py",
        remote_path="/src/train_gpt.py",
    )],
)
def run_submission(
    run_id: str = "submission_001",
    env_overrides: dict | None = None,
) -> dict:
    """
    Run final submission on 8xH100. Same interface as run_experiment.
    Only use this after validating on single GPU.
    """
    env = {
        "DATA_PATH": DATASET_PATH,
        "TOKENIZER_PATH": TOKENIZER_PATH,
        "VOCAB_SIZE": "1024",
        "RUN_ID": run_id,
        "MAX_WALLCLOCK_SECONDS": "600",
    }
    if env_overrides:
        env.update(env_overrides)
    full_env = {**os.environ, **env}

    cmd = ["torchrun", "--standalone", "--nproc_per_node=8", "/src/train_gpt.py"]
    result = subprocess.run(cmd, capture_output=True, text=True, env=full_env, cwd="/src")
    log = result.stdout + result.stderr

    val_bpb = None
    artifact_bytes = None
    for line in log.splitlines():
        if "final_int8_zlib_roundtrip_exact" in line and "val_bpb:" in line:
            for part in line.split():
                if part.startswith("val_bpb:"):
                    val_bpb = float(part.split(":")[1])
        if "serialized_model_int8_zlib:" in line:
            parts = line.split()
            for i, p in enumerate(parts):
                if "serialized_model_int8_zlib:" in p:
                    try:
                        artifact_bytes = int(parts[i + 1])
                    except Exception:
                        pass

    return {
        "run_id": run_id,
        "val_bpb": val_bpb,
        "artifact_bytes": artifact_bytes,
        "env_overrides": env_overrides or {},
        "success": result.returncode == 0,
        "log": log[-8000:],
    }


# ---------------------------------------------------------------------------
# Parallel experiment runner — launch multiple ideas simultaneously
# ---------------------------------------------------------------------------
EXPERIMENT_CONFIGS = [
    {
        "run_id": "exp_10layers_wd02",
        "desc": "10 layers + Muon WD 0.02 (reproduce SOTA)",
        "env": {"NUM_LAYERS": "10", "MUON_WD": "0.02"},
    },
    {
        "run_id": "exp_11layers_wd02",
        "desc": "11 layers + Muon WD 0.02 (push depth)",
        "env": {"NUM_LAYERS": "11", "MUON_WD": "0.02"},
    },
    {
        "run_id": "exp_4k_seq_10layers",
        "desc": "4k seq + 10 layers",
        "env": {"NUM_LAYERS": "10", "TRAIN_SEQ_LEN": "4096", "MUON_WD": "0.02"},
    },
    {
        "run_id": "exp_lower_mlp_mult",
        "desc": "MLP mult=1 to free params for more layers",
        "env": {"NUM_LAYERS": "12", "MLP_MULT": "1", "MUON_WD": "0.02"},
    },
]


@app.function(
    gpu=None,
    timeout=2400,
    image=image,
)
def run_parallel_experiments():
    """Launch all EXPERIMENT_CONFIGS in parallel and collect results."""
    results = []
    for cfg in run_experiment.starmap(
        [(c["run_id"], c["env"]) for c in EXPERIMENT_CONFIGS]
    ):
        results.append(cfg)

    print("\n=== EXPERIMENT RESULTS ===")
    results_with_desc = []
    for cfg, res in zip(EXPERIMENT_CONFIGS, results):
        print(f"{cfg['desc']}: val_bpb={res.get('val_bpb')} artifact={res.get('artifact_bytes')} ok={res.get('success')}")
        results_with_desc.append({**cfg, "result": res})

    # Save results summary
    with open("/tmp/experiment_results.json", "w") as f:
        json.dump(results_with_desc, f, indent=2)

    return results_with_desc


# ---------------------------------------------------------------------------
# Local entrypoint for quick testing
# ---------------------------------------------------------------------------
@app.local_entrypoint()
def main():
    print("Parameter Golf Modal App")
    print("Run: modal run modal_app.py::run_experiment")
    print("Run: modal run modal_app.py::run_parallel_experiments")
    print("Run: modal run modal_app.py::download_dataset")
