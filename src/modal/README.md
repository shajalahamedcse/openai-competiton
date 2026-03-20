# src/modal — Modal GPU Training

Cloud GPU experiments via Modal. Used for:
- Validating Mac findings on real H100s
- Running final competition submissions

## Files

| File | Purpose |
|------|---------|
| `train_gpt.py` | Multi-GPU PyTorch training script (the competition submission file) |
| `modal_app.py` | Modal app — wraps train_gpt.py for cloud GPU execution |
| `requirements.txt` | Python dependencies |

## Workflow

```bash
# From competition root:
make modal-setup     # one-time: download dataset to Modal Volume
make modal-exp       # run single A100 experiment (cheap)
make modal-parallel  # run multiple experiments in parallel
make modal-submit    # run final 8xH100 submission
```

## GPU Tiers

| Tier | GPU | Cost | Use for |
|------|-----|------|---------|
| Cheap | A100 40GB | ~$3/hr | Hyperparameter search |
| Mid | H100 x1 | ~$8/hr | Architecture validation |
| Final | H100 x8 SXM | ~$40/hr | Leaderboard submission |

## Experiment Configs

Edit `EXPERIMENT_CONFIGS` in `modal_app.py` to define parallel experiments.
Each config is a dict of env var overrides to `train_gpt.py`.

## Submission Criteria

- val_bpb must beat SOTA by ≥0.005 nats
- 3 seeds, p<0.01 statistical significance
- artifact (code + model) ≤ 16,000,000 bytes
- trains in ≤10 min on 8xH100 SXM
