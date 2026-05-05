# config.py — single source of truth for all shared constants

DATA_DIR        = "./data/"
OUTPUT_DIR      = "./output/"
# OUTPUT_DIR      = "./" # for now, as all the outputs are being recorded in the same folder

# Split boundaries (consistent across all steps)
TRAIN_END       = 1885
VAL_END         = 1913
HORIZON         = 28


# DeepAR hyperparameters -- changing these to push the machine and train the model faster

BATCH_SIZE          = 512    # was 64 — 8x larger batches, fewer steps, better MPS utilization
MAX_ENCODER_LENGTH  = 60     # was 90 — still captures weekly + monthly patterns
HIDDEN_SIZE         = 32     # keep small for now
RNN_LAYERS          = 2
DROPOUT             = 0.1
LEARNING_RATE       = 1e-3   # slightly higher — larger batches need larger LR to compensate
MAX_EPOCHS          = 30
# MAX_EPOCHS          = 3

# ── New: hard cap on batches per epoch ────────────────────────────────────
# 600 batches × 512 samples = 307,200 samples seen per epoch
# This is 10% of the full dataset but with random sampling = good coverage
LIMIT_TRAIN_BATCHES = 600    # smoke test will be ~3-4 min for 3 epochs
LIMIT_VAL_BATCHES   = 100    # cap validation too — it was also bloated

# Quantiles to save — needed for CRPS later
QUANTILES           = [0.1, 0.25, 0.5, 0.75, 0.9]

