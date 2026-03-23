.PHONY: all mlx-setup mlx-baseline mlx-run mlx-check \
        modal-setup modal-exp modal-exp-8gpu modal-parallel modal-submit \
        autoresearch autoresearch-all \
        auto-run auto-all auto-status \
        shobdo-run shobdo-all shobdo-status shobdo-sync shobdo-gpu shobdo-push \
        status

# ── Paths ────────────────────────────────────────────────────────────────────
MLX_DIR      := src/mlx
MODAL_DIR    := src/modal
MODAL_AUTO   := src/modal_auto
SHOBDO_DIR   := src/shobdo

# ════════════════════════════════════════════════════════════════════════════
# MLX — Apple Silicon (fast local iteration, ~5 min/experiment)
# ════════════════════════════════════════════════════════════════════════════

## One-time: download FineWeb data + tokenizer to ~/.cache/autoresearch/
mlx-setup:
	cd $(MLX_DIR) && uv sync && uv run prepare.py

## Establish hardware baseline (run unmodified train.py)
mlx-baseline:
	@echo "==> Establishing MLX baseline..."
	cd $(MLX_DIR) && uv run train.py > baseline.log 2>&1
	@$(MAKE) mlx-check LOG=baseline.log

## Run a 5-minute experiment
mlx-run:
	cd $(MLX_DIR) && uv run train.py > run.log 2>&1
	@$(MAKE) mlx-check

## Read val_bpb from latest run
LOG ?= run.log
mlx-check:
	@echo "==> Results from $(MLX_DIR)/$(LOG):"
	@cd $(MLX_DIR) && grep "^val_bpb:\|^peak_vram_mb:\|^num_params_M:\|^depth:\|^num_steps:" $(LOG) 2>/dev/null || echo "  (no output yet)"

# ════════════════════════════════════════════════════════════════════════════
# Modal — GPU Cloud (H100 / A100)
# ════════════════════════════════════════════════════════════════════════════

## One-time: download FineWeb dataset to Modal Volume (~25 min, run once)
modal-setup:
	cd $(MODAL_DIR) && modal run modal_app.py::bootstrap_data

## Single H100 experiment (~$0.70/run, good for quick idea testing)
modal-exp:
	cd $(MODAL_DIR) && modal run modal_app.py::run_experiment

## Single 8xH100 experiment (~$5/run, exact competition speed, real scores)
modal-exp-8gpu:
	cd $(MODAL_DIR) && modal run modal_app.py::run_experiment_8gpu

## Run all SWEEP_CONFIGS in parallel on H100s (edit SWEEP_CONFIGS in modal_app.py)
modal-sweep:
	cd $(MODAL_DIR) && modal run modal_app.py::sweep

## S1: stride=32 vs stride=64 on 8xH100 (~$5 each)
s1-baseline:
	cd src/strategies/S1-stride-reduction && modal run modal_s1.py::run_baseline

s1-run:
	cd src/strategies/S1-stride-reduction && modal run modal_s1.py::run_s1

s1-sweep:
	cd src/strategies/S1-stride-reduction && modal run modal_s1.py::run_sweep

## Run ONE experiment from the IDEAS queue, then stop. Writes versioned .md result.
autoresearch:
	cd $(MODAL_DIR) && AUTO=1 ONE_SHOT=1 python -u autoresearch.py

## Run ALL pending experiments in sequence (no stop between them)
autoresearch-all:
	cd $(MODAL_DIR) && AUTO=1 ONE_SHOT=0 python -u autoresearch.py

## Final submission: S3-seq4096 config, 3 seeds in parallel on 8xH100 (~$17 total, ~22 min)
modal-submit:
	@echo "WARNING: 3x 8xH100 parallel run, ~\$$17. Ctrl-C to abort."
	@sleep 3
	cd $(MODAL_DIR) && modal run modal_app.py::run_final_submission \
		--hparams '{"num_layers":10,"train_seq_len":4096,"eval_stride":64,"warmdown_iters":3600}'

# ════════════════════════════════════════════════════════════════════════════
# Status
# ════════════════════════════════════════════════════════════════════════════

## Show latest results from both sources
status:
	@echo "=== MLX (Mac) ==="
	@$(MAKE) mlx-check 2>/dev/null || echo "  no run yet"
	@echo ""
	@echo "=== MLX results.tsv ==="
	@cat $(MLX_DIR)/results.tsv 2>/dev/null || echo "  empty"
	@echo ""
	@echo "=== Modal (last experiment) ==="
	@ls -t $(MODAL_DIR)/logs/*.txt 2>/dev/null | head -1 | xargs grep "final_int8_zlib_roundtrip_exact" 2>/dev/null || echo "  no modal runs yet"

# ════════════════════════════════════════════════════════════════════════════
# Modal Auto — Autonomous 8xH100 research loop (no intervention needed)
# ════════════════════════════════════════════════════════════════════════════

## Run ONE next pending experiment on Modal 8xH100 (~$5, ~12 min)
auto-run:
	cd $(MODAL_AUTO) && AUTO=1 ONE_SHOT=1 python -u autoresearch.py

## Run ALL pending experiments in sequence, fully autonomous
auto-all:
	cd $(MODAL_AUTO) && AUTO=1 ONE_SHOT=0 nohup python -u autoresearch.py \
		> ../../experiments/modal_auto/run.log 2>&1 &
	@echo "Autoresearch running in background. Tail: tail -f experiments/modal_auto/run.log"

## Show results from Modal auto experiments
auto-status:
	@echo "=== Modal Auto Results ==="
	@cat experiments/modal_auto/results.tsv 2>/dev/null || echo "  no runs yet"
	@echo ""
	@echo "=== Experiment files ==="
	@ls -t experiments/modal_auto/*.md 2>/dev/null | head -10 || echo "  none yet"

## ════════════════════════════════════════════════════════════════════════════
# Shobdo — Remote RTX 4090 server (fast local GPU, $0 cost)
# ════════════════════════════════════════════════════════════════════════════

## Run next pending experiment on shobdo RTX 4090, sync results
shobdo-run:
	bash $(SHOBDO_DIR)/run.sh run

## Run ALL pending experiments on shobdo in sequence
shobdo-all:
	bash $(SHOBDO_DIR)/run.sh all

## Show experiment results from shobdo server
shobdo-status:
	bash $(SHOBDO_DIR)/run.sh status

## Pull all experiment result files from shobdo → experiments/shobdo/
shobdo-sync:
	bash $(SHOBDO_DIR)/run.sh sync

## Check GPU utilization on shobdo
shobdo-gpu:
	bash $(SHOBDO_DIR)/run.sh gpu

## Push updated train_gpt.py to shobdo
shobdo-push:
	bash $(SHOBDO_DIR)/run.sh push

## Tail a specific experiment log (EXP=S7-11layers)
shobdo-log:
	bash $(SHOBDO_DIR)/run.sh log $(EXP)

## After experiment completes: write result to knowledge vault
## Usage: make vault-write EXP=S7-11layers BPB=1.185 BYTES=15200000 DECISION=keep
vault-write:
	python3 $(SHOBDO_DIR)/write_vault.py $(EXP) $(BPB) $(BYTES) $(DECISION)

## List all make targets
help:
	@grep -E '^##' Makefile | sed 's/## //'
