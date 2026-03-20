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

## One-time: download FineWeb dataset to Modal Volume (~25 min, run once)
modal-setup:
	cd $(MODAL_DIR) && modal run modal_app.py::bootstrap_data

## Single H100 experiment (~$0.70/run, good for testing ideas)
modal-exp:
	cd $(MODAL_DIR) && modal run modal_app.py::run_experiment

## Run all SWEEP_CONFIGS in parallel on H100s (edit SWEEP_CONFIGS in modal_app.py)
modal-sweep:
	cd $(MODAL_DIR) && modal run modal_app.py::sweep

## Final 8xH100 submission run (3 seeds, ~$17 total)
modal-submit:
	@echo "WARNING: 8xH100 run, ~\$$17 for 3 seeds. Ctrl-C to abort."
	@sleep 3
	cd $(MODAL_DIR) && modal run modal_app.py::run_final_submission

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
