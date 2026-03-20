.PHONY: all mlx-setup mlx-baseline mlx-run mlx-check \
        modal-setup modal-exp modal-parallel modal-submit \
        status

# ── Paths ────────────────────────────────────────────────────────────────────
MLX_DIR   := src/mlx
MODAL_DIR := src/modal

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

## One-time: upload FineWeb dataset to Modal Volume
modal-setup:
	cd $(MODAL_DIR) && modal run modal_app.py::download_dataset

## Single A100 experiment (cheap, ~$3/hr)
modal-exp:
	cd $(MODAL_DIR) && modal run modal_app.py::run_experiment

## Run all EXPERIMENT_CONFIGS in parallel on A100s
modal-parallel:
	cd $(MODAL_DIR) && modal run modal_app.py::run_parallel_experiments

## Final 8xH100 submission run
modal-submit:
	@echo "WARNING: This costs ~\$$40/hr on 8xH100. Ctrl-C to abort."
	@sleep 3
	cd $(MODAL_DIR) && modal run modal_app.py::run_submission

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

## List all make targets
help:
	@grep -E '^##' Makefile | sed 's/## //'
