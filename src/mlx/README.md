# src/mlx — Apple Silicon Experiment Loop

Fast local iteration using the autoresearch-mlx framework (5 min/experiment on M-series Mac).

## Files

| File | Purpose |
|------|---------|
| `train.py` | **Edit this** — model, optimizer, hyperparameters |
| `prepare.py` | **Fixed** — data loading, tokenizer, `evaluate_bpb` harness |
| `results.tsv` | Experiment log (keep/discard/crash history) |
| `program.md` | Autonomous agent protocol |

## Workflow

```bash
# From competition root:
make mlx-baseline    # establish hardware baseline
make mlx-run         # run 5-min experiment
make mlx-check       # read val_bpb from latest run.log
```

## Rules

- Only edit `train.py`
- Compare val_bpb only against YOUR hardware baseline (not leaderboard)
- Log every run to `results.tsv`
- `git reset --hard` if val_bpb worsens

## Current Best (public baselines)

| val_bpb | Change |
|---------|--------|
| 2.667 | baseline |
| 1.808 | depth=4 (fits more steps in 5-min budget) |
