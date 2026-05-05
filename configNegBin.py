# configNegBin.py — NegBinomial optimized run

DATA_DIR   = "./data/"
OUTPUT_DIR = "./output/"

# Split boundaries
TRAIN_END  = 1885
VAL_END    = 1913
HORIZON    = 28

# DeepAR hyperparameters
BATCH_SIZE          = 1024   # up from 512 — better GPU throughput
MAX_ENCODER_LENGTH  = 60     # unchanged — good balance
HIDDEN_SIZE         = 32     # stay here — dataset not large enough to justify 64
RNN_LAYERS          = 2      # unchanged
DROPOUT             = 0.1    # unchanged
LEARNING_RATE       = 3e-4   # down from 1e-3 — smoother NegBinomial convergence
MAX_EPOCHS          = 30     # early stopping will cut this short
# MAX_EPOCHS          = 3     # for smoke test

# Halved from 600 because batch_size doubled
# Same 307K samples seen per epoch as before
LIMIT_TRAIN_BATCHES = 300
LIMIT_VAL_BATCHES   = 50

# Quantiles for CRPS benchmarking
QUANTILES = [0.1, 0.25, 0.5, 0.75, 0.9]