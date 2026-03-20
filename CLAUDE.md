# Parameter Golf Competition — CLAUDE.md

## Project Overview

We are competing in **OpenAI's Parameter Golf challenge** (March 18 – April 30, 2026).

**Goal:** Train the best language model that fits in a **16MB artifact** (code + int8+zlib compressed weights), trains in **≤10 min on 8xH100s**, and achieves the lowest **val_bpb** (bits per byte) on the FineWeb validation set.

**Current SOTA to beat:** `1.1748` val_bpb (as of 2026-03-19)

## Repository Layout

```
competition/
├── CLAUDE.md                    ← this file
├── Makefile                     ← all commands go through make
├── src/
│   ├── mlx/                     ← Apple Silicon experiment loop (fast, 5 min/exp)
│   │   ├── train.py             ← EDIT THIS — model, optimizer, hyperparams
│   │   ├── prepare.py           ← FIXED — data, tokenizer, evaluate_bpb
│   │   ├── results.tsv          ← experiment log
│   │   └── program.md           ← autonomous agent protocol
│   └── modal/                   ← Modal GPU cloud (H100/A100)
│       ├── modal_app.py         ← Modal app — parallel GPU experiment runner
│       ├── train_gpt.py         ← competition submission script (multi-GPU)
│       └── requirements.txt
└── reference/                   ← READ-ONLY reference material
    ├── parameter-golf/          ← OpenAI's official repo
    │   └── records/             ← all past submissions
    └── autoresearch-mlx/        ← original autoresearch-mlx source
```

## Research Loop

We use **autoresearch-mlx** for rapid local iteration (5-min experiments on Apple Silicon),
then port winning ideas to `train_gpt.py` for H100 submission.

### Autoresearch Loop (Apple Silicon)

- Only edit `autoresearch-mlx/train.py`
- Run: `cd reference/autoresearch-mlx && uv run train.py > run.log 2>&1`
- Check: `grep "^val_bpb:\|^peak_vram_mb:" run.log`
- Log results to `autoresearch-mlx/results.tsv`
- Keep if val_bpb improves, revert with `git reset --hard` if not

### Submission Flow

1. Local prototyping on autoresearch-mlx (~5 min/experiment)
2. Port winner to `train_gpt_mlx.py` for Mac validation (~10 min)
3. Scale to `train_gpt.py` for H100 (Runpod, 8xH100, ≤10 min)
4. Submit as PR to the official parameter-golf repo

## Current SOTA Analysis (2026-03-19)

| Score | Key Technique |
|-------|--------------|
| 1.1748 | Sliding window eval (stride=64) + FP16 embed + 10 layers + Muon WD + Overtone init |
| 1.1925 | Sliding window eval (stride=64) |
| 1.1928 | LoRA TTT (test-time training) |
| 1.2014 | 4k sequence length |
| 1.2197 | FP16 tied embedding |
| 1.2244 | Naive baseline (9L, 512d, 1024 vocab, tied embed, 4 KV heads) |

## Ideas Pipeline (prioritized)

### High-priority (likely wins)
1. **Better sliding window eval** — longer overlap, multi-scale windows
2. **Deeper + narrower architecture** — more layers within 16MB constraint via better quantization
3. **QAT (quantization-aware training)** — simulate int8 errors during training for better roundtrip val_bpb
4. **Value embeddings** (from autoresearch-mlx) — alternating VE layers already proven in local runs

### Medium-priority
5. **Depth recurrence** — same layer weights applied N times
6. **Better tokenizer** — if a custom vocabulary reduces bpb further (risky, careful validation needed)
7. **Muon + weight decay tuning** — more combinations
8. **Mixed precision export** — int6 for MLP, int8 for attn (already tried: 1.2147)

### Experimental
9. **LoRA TTT refinement** — test-time training with faster adaptation
10. **Spectral/Fourier position embeddings** — replace RoPE
11. **Long context at eval only** — extend seq len only during evaluation

## Submission Requirements

- Beat SOTA by ≥0.005 nats
- Provide 3 seeds showing p<0.01 statistical significance
- Artifact: code + compressed model ≤ 16,000,000 bytes
- Runs in ≤10 min on 8xH100 SXM

## Build & Test

```makefile
# All testing via Makefile (always use make commands)
make local-run    # 5-min autoresearch experiment
make check-bpb    # grep val_bpb from latest run.log
make baseline     # re-establish baseline on current hardware
```

## Key Rules

- NEVER modify `prepare.py` in autoresearch-mlx
- NEVER use `git add -A` — only stage specific paths
- Always redirect training output: `uv run train.py > run.log 2>&1`
- Always compare val_bpb against your own hardware baseline, not leaderboard numbers
- Compressed model size = code bytes + int8+zlib model bytes ≤ 16,000,000 bytes
