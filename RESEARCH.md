# Parameter Golf — Research & Strategy Guide

> A plain-language guide to how we're approaching this competition,
> what each experiment does, and why it matters.

---

## What is the competition?

OpenAI's **Parameter Golf** challenge (March 18 – April 30, 2026) asks:

> Train the best language model that fits in **16 MB** and trains in **≤ 10 minutes** on 8 H100 GPUs.

A language model learns to predict the next word in a sentence. The better it predicts, the lower its score. The score is called **val_bpb** (bits per byte) — **lower is better**.

| Score | Meaning |
|-------|---------|
| 2.67 | Very bad — barely better than random |
| 1.22 | Baseline — where we started |
| 1.17 | Current best on the leaderboard |
| < 1.17 | Where we want to go |

The 16 MB limit means we can't just make the model bigger. We have to be clever about *architecture*, *training tricks*, and *compression*.

---

## Our workflow — the 3-stage pipeline

We use **two research environments** running in parallel:

```
Mac (Apple Silicon)                    Modal Cloud (H100 GPU)
────────────────────                   ───────────────────────
• 5-min experiments, free              • 10-min experiments, ~$0.70 each
• MLX framework (Apple GPU)            • Real PyTorch + CUDA on H100
• Good for: quick architecture ideas   • Good for: exact competition scores
• Metric: relative improvement         • Metric: exact val_bpb that matches leaderboard
• src/mlx/train.py                     • src/modal/train_gpt.py + modal_app.py
        │                                        │
        └──────────┬──────────────────────────────┘
                   │ both feed into
                   ▼
        ┌──────────────────────┐
        │  Modal 8×H100        │
        │  Final submission    │
        │  3 seeds, ~$17 total │
        │  → leaderboard PR    │
        └──────────────────────┘
```

**Why run both?**
- Mac is *free and instant* — great for filtering out clearly bad ideas in 5 minutes
- Modal H100 gives *exact competition-grade scores* — the same hardware class as the final 8×H100 run
- Running them in parallel means we never have idle time: while Modal runs a 10-min GPU experiment, the Mac can run 2 quick tests

**Why Modal instead of just Mac?**
- Mac uses MLX (Apple's GPU framework) — the competition uses PyTorch + CUDA
- An idea that works on Mac may not transfer perfectly to H100
- Modal gives us real H100 results for ~$0.70, so we can validate before spending $17 on the final run
- We can run **8 Modal experiments at the same time** (parallel sweep) — that's 80 minutes of GPU work done in 10 minutes wall-clock time

---

## What is `val_bpb` exactly?

`val_bpb` = **validation bits per byte**.

Imagine you gave the model a long document it has never seen. For each character in the document, the model tries to predict what comes next. The better the model guesses, the fewer "bits" it needs to describe its surprise.

- `val_bpb = 1.0` would mean perfect prediction (impossible in practice)
- `val_bpb = 2.67` means the model is barely learning anything
- `val_bpb = 1.17` means the model is quite good

The score is measured **after compressing the model to int8 + zlib** (to fit in 16 MB). This is the "roundtrip" score — the model you actually submit is slightly worse than the raw trained model because compression loses some precision.

---

## What has already been tried on the leaderboard

### Submissions from best to worst

| Score | Technique | Simple explanation |
|-------|-----------|-------------------|
| **1.1748** | SOTA: sliding window + FP16 embed + 10 layers + Muon WD + spectral init | Combined 5 separate improvements |
| 1.1925 | Sliding window evaluation | At test time, give every word more context |
| 1.1929 | LoRA test-time training | Adapt the model slightly per document at test time |
| 1.2014 | 4k sequence length | Train on 4× longer text chunks |
| 1.2058 | 2k sequence length | Train on 2× longer text chunks |
| 1.2147 | Mixed int6/int8 compression | Compress middle layers more aggressively |
| 1.2154 | Aggressive warmdown + FP16 embed | Slow the LR very gradually for better compression |
| 1.2197 | FP16 tied embeddings | Keep the word table in higher precision |
| 1.2230 | Lower learning rate | Use LR 0.02 instead of 0.04 |
| 1.2244 | **Baseline** | The starting point everyone builds from |

### Things that were tried and *failed*

These ideas were tested but made the score worse:

| Failed idea | Why it failed |
|-------------|---------------|
| SwiGLU activation | Slower per step → fewer total steps in 10 min → net negative |
| Depth recurrence (reuse layers) | Needs too many steps to converge within the time limit |
| LZMA compression | Compresses worse than zlib for int8 weights |
| Higher embedding LR (0.08) | Made training unstable |
| QAT (quantization-aware training) | Too slow per step to pay off in 10 min |

---

## The experiments we are running

### How each experiment works

Each experiment = change **one thing** in `train.py`, run for 5 minutes, measure the score. If the score goes down → keep the change. If it goes up or stays the same → revert.

---

### Experiment A — Establish baseline
**What:** Run the current code with no changes.
**Why:** We need to know what our starting score is *on our hardware*. Mac is different from H100, so we can't use the leaderboard numbers.
**Expected result:** Something around 1.8–2.5 val_bpb (Mac is slower, fewer steps in 5 min).

---

### Experiment B — More layers (10 instead of default 4)
**What:** Increase `DEPTH` from 4 to 10.
**Why:** The SOTA submission uses 10 layers and scores 1.17. More layers = more "thinking" per token = better predictions. The model still fits in 16 MB because we use mixed-precision compression.
**Risk:** Slower per step → fewer total steps in the time budget.

---

### Experiment C — Longer sequence length (4096 instead of 2048)
**What:** Train on 4096-token chunks instead of 2048.
**Why:** When predicting word #500 in a sentence, it helps to have seen words 1–499. Longer context = better predictions. The leaderboard entry with seq_len=4096 improved by 0.023 bpb.
**Risk:** Uses more memory, fewer steps per second.

---

### Experiment D — Sliding window evaluation
**What:** At evaluation time only, score each token using a 1024-token context window that *slides* 64 tokens at a time (instead of scoring non-overlapping chunks).
**Why:** With the baseline approach, the first word in each chunk has zero context. With sliding window, every word gets at least 960 words of context. This alone improved the score by 0.032 bpb — the biggest single jump on the leaderboard.
**Cost:** Evaluation takes longer (70 seconds instead of 16 seconds) but training is unchanged.

```
Baseline evaluation:
  [tokens 1-1024] → score tokens 1-1024
  [tokens 1025-2048] → score tokens 1025-2048
  (token 1025 has zero context from the previous chunk)

Sliding window evaluation (stride=64):
  [tokens 1-1024] → score only token 1024
  [tokens 65-1088] → score only token 1088
  (token 1088 has 1023 tokens of context)
```

---

### Experiment E — FP16 tied embeddings
**What:** Keep the word embedding table in 16-bit precision instead of compressing it to 8-bit.
**Why:** The embedding table is used *twice* — once when the model reads the input, and once when it predicts the output word. Compressing it to int8 introduces errors that compound through both uses. Keeping it in FP16 costs ~500 KB but eliminates a 0.007 bpb penalty.

---

### Experiment F — Aggressive warmdown (20,000 steps)
**What:** Linearly decay the learning rate to zero over the entire training run instead of just the last 10%.
**Why:** When the LR is low at the end, the weights change very slowly and smoothly. Smooth weights have fewer extreme values ("outliers"), which compress to int8 much better. This improved the quantization gap from 0.014 to 0.005 bpb.

---

### Experiment G — Lower learning rate (0.02 instead of 0.04)
**What:** Reduce `MATRIX_LR` from 0.04 to 0.02.
**Why:** A leaderboard sweep found 0.02 is better than 0.04 for the Muon optimizer. Smaller steps = more stable training, less overfitting.

---

### Experiment H — Mixed int6/int8 compression
**What:** Compress middle layers (layers 3–6 out of 10) to 6-bit instead of 8-bit.
**Why:** Middle layers are less sensitive to precision loss than input/output layers. int6 = 64 values instead of 256. This saves ~1.6 MB, which we can spend on an extra layer or larger MLP. One submission using this approach achieved 1.1574 bpb.

---

## The SOTA recipe (current best: 1.1748)

The winning submission combined these 5 things:

```
1. Sliding window eval (stride=64)     → -0.032 bpb  (evaluate smarter)
2. FP16 tied embedding export          → -0.007 bpb  (compress smarter)
3. 10 transformer layers               → -0.010 bpb  (more capacity)
4. Muon weight decay (0.02)            → -0.003 bpb  (regularize better)
5. Overtone spectral init              → -0.003 bpb  (initialize better)
                                       ──────────────
Total vs baseline:                       -0.050 bpb
```

---

## How we plan to beat 1.1748

**Highest confidence path (target: ~1.14–1.16 bpb):**

```
Step 1: Start from the SOTA recipe (all 5 techniques above)
Step 2: Add seq_len=4096 training      → expected -0.015 to -0.025 bpb
Step 3: Apply mixed int6/int8 layers   → expected -0.010 to -0.020 bpb
Step 4: Tune sliding window stride     → expected -0.005 to -0.010 bpb
```

**Why we think these will compound:**
- Sliding window eval is *orthogonal* to training — it doesn't matter what you changed during training
- Longer context helps more when the model is deeper (more layers can use that context)
- Mixed precision frees up space for a wider or deeper model

---

## Repository structure

```
competition/
├── CLAUDE.md          → competition rules, quick reference
├── RESEARCH.md        → this file — full explanation
├── Makefile           → all commands live here
│
├── src/
│   ├── mlx/           → Mac experiments (edit train.py here)
│   │   ├── train.py   → THE file we iterate on — model + optimizer
│   │   ├── prepare.py → FIXED — evaluation harness (never edit)
│   │   └── results.tsv → log of every experiment (keep/discard)
│   │
│   └── modal/         → Cloud GPU experiments
│       ├── train_gpt.py  → competition submission script (multi-GPU)
│       └── modal_app.py  → runs experiments on H100/A100 via Modal
│
└── reference/         → read-only source material
    ├── parameter-golf/ → OpenAI's official repo + all past submissions
    └── autoresearch-mlx/ → the autonomous experiment loop framework
```

---

## Commands cheat sheet

```bash
# Mac experiments (Apple Silicon, free, 5 min each)
make mlx-setup       # one-time: download data (already done)
make mlx-run         # run a 5-minute experiment
make mlx-check       # read the val_bpb result from last run
make mlx-baseline    # re-run to establish your hardware baseline

# Modal GPU experiments (H100 cloud, paid)
make modal-setup     # one-time: upload dataset to Modal Volume (~25 min)
make modal-exp       # single H100 experiment (~$0.70, ~12 min)
make modal-sweep     # run 8 ideas in parallel (~$6 total, ~12 min wall-clock)
make modal-submit    # final 8×H100 submission (3 seeds, ~$17)

# Status
make status          # see results from both Mac and Modal
```

## Modal parallel research — how it works

When you run `make modal-sweep`, Modal launches all 8 experiments **at the same time** on separate H100 machines:

```
You run:  modal run modal_app.py::sweep
          │
          ├─▶ H100 #1: SOTA baseline (10L)         ─┐
          ├─▶ H100 #2: SOTA + seq4096               │
          ├─▶ H100 #3: 11 layers                    │  all running
          ├─▶ H100 #4: lower LR (0.02)              │  simultaneously
          ├─▶ H100 #5: seq4096 + momentum=0.99      │  (~12 min total)
          ├─▶ H100 #6: aggressive warmdown=20000     │
          ├─▶ H100 #7: narrow+deep (12L, dim=448)   │
          └─▶ H100 #8: expanded MLP (mlp_mult=3)   ─┘
          │
          └─▶ Results printed, sorted by score
```

Each experiment runs the real competition training script (`train_gpt.py`) for 10 minutes on a real H100. This gives us **exact leaderboard-comparable scores** — not approximations.

**Cost breakdown:**
- 8 × H100 × 12 min = ~$5-6 total
- If one config gets a good score, we then run it on 8×H100 × 3 seeds = ~$17 for the final submission
- Total budget for a full research cycle: ~$25

---

## Experiment log

Every Mac experiment is logged in `src/mlx/results.tsv`:

| Column | Meaning |
|--------|---------|
| `commit` | Git commit hash (7 chars) — lets us revert |
| `val_bpb` | The score — lower is better |
| `memory_gb` | Peak GPU memory used |
| `status` | `keep` / `discard` / `crash` |
| `description` | What we tried |

If val_bpb gets worse → `git reset --hard <previous_commit>` to undo.
If val_bpb gets better → commit the change, move on to next idea.

---

## Glossary

| Term | Plain meaning |
|------|---------------|
| **val_bpb** | Score — bits needed per character. Lower = better model |
| **val_loss** | Similar score, different units (nats instead of bits) |
| **DEPTH / num_layers** | How many transformer blocks the model has |
| **model_dim** | How wide each layer is (more = more parameters) |
| **seq_len** | How many tokens (roughly words) the model sees at once |
| **Muon optimizer** | A smarter version of gradient descent for matrix weights |
| **int8 / int6 / FP16** | How precisely weights are stored: 8-bit, 6-bit, 16-bit |
| **warmdown** | Gradually reducing the learning rate near the end of training |
| **SOTA** | State of the Art — the current best score |
| **bpb** | Bits per byte — the competition metric |
| **sliding window** | Evaluation trick: overlap test windows so every token has more context |
| **TTT / LoRA** | Test-time training: fine-tune the model slightly during evaluation |
