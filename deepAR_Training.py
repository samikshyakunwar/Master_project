## Importing libraries and parquet file

import polars as pl
import pandas as pd
import numpy as np
import torch
import warnings
import time


# warnings.filterwarnings("ignore")
warnings.filterwarnings("ignore", category=UserWarning)

from pytorch_forecasting import DeepAR, TimeSeriesDataSet
from pytorch_forecasting.data import NaNLabelEncoder
from lightning.pytorch import Trainer
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
# from torch.utils.data import DataLoader

# from pytorch_forecasting.metrics import NormalDistributionLoss
from pytorch_forecasting.metrics import NegativeBinomialDistributionLoss
from pytorch_forecasting.data import GroupNormalizer  # for separate scaling of each time series independently, without changing any of the values





# from config import * # this one had parameters for deepAR training using normal loss
from configNegBin import * #I have changed parameters for the negative binomial loss included deepAR training so, use this one instead

# import os
# os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1" #uncomment this during inference to resolve the gamma thing

# -- Confirm MPS is available -----------
print(f"MPS available : {torch.backends.mps.is_available()}")
print(f"MPS built     : {torch.backends.mps.is_built()}")

ACCELERATOR = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"Using         : {ACCELERATOR}")

# -- Load -----------
df = pl.read_parquet(OUTPUT_DIR + "master_features.parquet")
print(f"Loaded: {df.shape}")



# Now pre-processing for DeepAR

# Drop SNAP columns that have no causal relationship to CA sales 
df = df.drop(["snap_TX", "snap_WI"])

# Forward-fill sell_price nulls within each item+store group -----------
# DeepAR (visa PyTorch Forecasting) cannot accept null known reals — this is the safest fill strategy
df = df.with_columns(
    pl.col("sell_price")
      .forward_fill()
      .over(["item_id", "store_id"])
)

# Fallback: if the very first rows of a series have no price, back-fill those
df = df.with_columns(
    pl.col("sell_price")
      .backward_fill()
      .over(["item_id", "store_id"])
)

# Confirm no nulls remain in sell_price
assert df["sell_price"].null_count() == 0, "sell_price still has nulls after fill"




# -- Build unique_id (item + store) -----------
df = df.with_columns(
    (pl.col("item_id") + "_" + pl.col("store_id")).alias("unique_id")
)

# -- Cast snap_CA to string for categorical embedding -----------
# TimeSeriesDataSet expects categoricals as strings, not integers
df = df.with_columns(
    pl.col("snap_CA").cast(pl.Utf8).alias("snap_CA")
)

# -- Align weekday column name to "wday" -----------
if "weekday" in df.columns and "wday" not in df.columns:
    df = df.rename({"weekday": "wday"})

# -- Convert to pandas — PyTorch Forecasting requires it -----------
pdf = df.select([
    "unique_id", "time_idx", "sales",
    "item_id", "store_id",
    "sell_price",
    "event_name_1", "snap_CA", "wday",
]).to_pandas()

# Ensure categoricals are strings
for col in ["item_id", "store_id", "event_name_1", "snap_CA", "wday", "unique_id"]:
    pdf[col] = pdf[col].astype(str)

print(f"Pandas shape  : {pdf.shape}")
print(f"Null counts   :\n{pdf.isnull().sum()[pdf.isnull().sum() > 0]}")
print(f"dtypes        :\n{pdf.dtypes}")


















## Next step -- building TimeSeriesDataset

# - Training data only -----------

train_pdf = pdf[pdf["time_idx"] <= TRAIN_END] # pdf is pandas dataframe and not polars

# Let me check if there are any series with exactly zero mean value... meaning there was never a single unit sold
# if there exists such an item it could break the timeseries dataset that we will build below using groupnormalizer

# In your pandas dataframe, after splitting
zero_series = (
    train_pdf.groupby("unique_id")["sales"]
    .mean()
    .pipe(lambda s: s[s == 0])
)

# print(f"\n\n\n\n\nSeries with zero mean sales: {len(zero_series)}")
# print(zero_series.index.tolist())

if len(zero_series)>0:
    # drop them before building the dataset
    pdf = pdf[~pdf["unique_id"].isin(zero_series.index)]


# import sys
# sys.exit()


## ---------------------------------------------  ---------------------------------------------  ---------------------------------------------

training_dataset = TimeSeriesDataSet(
    data                   = train_pdf,
    time_idx               = "time_idx",
    target                 = "sales",
    group_ids              = ["unique_id"],      # one series per item+store

    # How much history the model sees per training sample
    min_encoder_length     = MAX_ENCODER_LENGTH // 2,   # 45 days minimum, these values are defined in config file, 30 now
    max_encoder_length     = MAX_ENCODER_LENGTH,         # 90 days maximum, 60 now

    # How far ahead it predicts per sample
    min_prediction_length  = 1,
    max_prediction_length  = HORIZON,                    # 28 days

    # Static categoricals — do not change over time
    static_categoricals    = ["item_id", "store_id"],

    # Known reals — you know these values in the future at forecast time
    time_varying_known_reals        = ["time_idx", "sell_price"],

    # Known categoricals — calendar info you have for future dates
    time_varying_known_categoricals = ["event_name_1", "snap_CA", "wday"],

    # Unknown reals — only observable in the past, not the future
    time_varying_unknown_reals      = ["sales"],

    # NaNLabelEncoder handles unseen categories gracefully
    categorical_encoders   = {
        "item_id"      : NaNLabelEncoder(add_nan=True),
        "store_id"     : NaNLabelEncoder(add_nan=True),
        "event_name_1" : NaNLabelEncoder(add_nan=True),
        "snap_CA"      : NaNLabelEncoder(add_nan=True),
        "wday"         : NaNLabelEncoder(add_nan=True),
    },

    # target_normalizer      = None,   # DeepAR learns its own output distribution, ok for normal loss, needs something else for neg binomial loss


    # -- GroupNormalizer — correct pairing for NegBinomial ----------------------
    target_normalizer = GroupNormalizer(
        groups         = ["unique_id"],   # normalize per item+store series
        transformation = None,            # divide by mean only — no log, no center
        center         = False, 
    ),
    # -----------------------------------------------------------------------------


    allow_missing_timesteps= True,   # handles any gaps gracefully
)

print(training_dataset.target_normalizer)
print("\nCentering:", training_dataset.target_normalizer.center)


# -- Validation dataset — shares the same vocabulary as training -----------
val_dataset = TimeSeriesDataSet.from_dataset(
    training_dataset,
    pdf[pdf["time_idx"] <= VAL_END],
    min_prediction_idx = TRAIN_END + 1,   # val predictions start after train end
    stop_randomization = True,
)

print(f"Training samples : {len(training_dataset):,}")
print(f"Validation samples: {len(val_dataset):,}")



## Moving onto the dataloaders now

# A DataLoader is what delivers batches of training samples to the model efficiently.

# -- num_workers=0 on macOS -----------
# Non-zero num_workers causes silent deadlocks on macOS due to
# how Python's multiprocessing forks interact with the MPS driver.
# This is a known PyTorch issue — which is why we do not change this to > 0 on Mac.


# adding the shuffle parameter to ensure the runtime for the model is low as we have increases the batch size to push the memory limit

train_loader = training_dataset.to_dataloader(
    train       = True,
    batch_size  = BATCH_SIZE,       # 512
    num_workers = 0,                # critical on macOS — do not change, num_workers controls parallel data loading, which apparently breaks with MPS so keeping at zero
    pin_memory  = False,            # pin_memory is irrelevant and can cause issues on MPS, Used for GPU optimization (CUDA) and not with MPS
    shuffle     = True,             # ensures different windows each epoch
)

val_loader = val_dataset.to_dataloader(
    train       = False,
    batch_size  = BATCH_SIZE * 2,   # can use larger batch for validation — no gradients
    num_workers = 0,
    pin_memory  = False,
    shuffle     = False,
)

print(f"Train batches : {len(train_loader):,}")
print(f"Val batches   : {len(val_loader):,}")



## Now, defining DeepAR models

deepar = DeepAR.from_dataset(
    training_dataset,

    # Architecture — start small, validate first
    hidden_size    = HIDDEN_SIZE,     # 32 — upgrade to 64 after smoke test passes
    rnn_layers     = RNN_LAYERS,      # 2 layers is sufficient for this dataset size
    dropout        = DROPOUT,         # Randomly “turns off” neurons during training to prevent overfitting

    # Output distribution — NormalDistributionLoss gives you mu and sigma per timestep
    # Output distribution — NegativeBinomialDistributionLoss gives you mu and r per timestep
    # This is what powers your probabilistic forecasts and CRPS later
    # loss           = NormalDistributionLoss(),
    loss           = NegativeBinomialDistributionLoss(),

    learning_rate  = LEARNING_RATE,

    # Logging — log every 10 batches to avoid terminal flood
    log_interval   = 10,
    log_val_interval= 1,
)

print(f"Model parameters: {sum(p.numel() for p in deepar.parameters()):,}")
# Expected: ~50K-200K parameters — very small, appropriate for this dataset



# Callbacks and Trainers

# -- Callbacks -----------
early_stop = EarlyStopping(
    monitor  = "val_loss",
    patience = 5,          # stop if val_loss doesn't improve for 5 epochs, also to prevent overfitting
    mode     = "min",
    verbose  = True,
)

checkpoint = ModelCheckpoint(
    monitor        = "val_loss",
    dirpath        = OUTPUT_DIR,
    filename       = "deepar_best_negBinom",
    save_top_k     = 1,            # only keep the single best checkpoint
    mode           = "min",
    verbose        = True,
)

logger = CSVLogger(
    save_dir = OUTPUT_DIR,
    name     = "deepar_logs",      # loss curves saved to CSV — useful for plotting later
)


# -- Trainer -----------



trainer = Trainer(
    accelerator       = ACCELERATOR,
    devices           = 1,
    max_epochs        = MAX_EPOCHS,
    callbacks         = [early_stop, checkpoint],
    logger            = logger,
    gradient_clip_val = 0.1,

    # -- The two lines that fix everything -----------
    limit_train_batches = LIMIT_TRAIN_BATCHES,   # 600 batches per epoch
    limit_val_batches   = LIMIT_VAL_BATCHES,     # 100 val batches per epoch

    # -- Push MPS to its limits -----------
    precision         = "16-mixed",   # half precision — halves memory, doubles throughput on MPS
    enable_progress_bar = True,
)

#Why precision="16-mixed" is Safe Here?
# Mixed precision uses float16 for forward passes and float32 for gradient accumulation. On MPS this typically doubles throughput with no meaningful loss in forecast quality for a model this size. 
# The risk of numerical instability is real for very deep networks but at hidden_size=32 with rnn_layers=2 it is not a concern.

# The only genuine quality tradeoff is limit_train_batches. If after the full run your CRPS and RMSE are significantly worse than the ETS baseline, the first thing to try is 
# raising it to 1200 and rerunning — which would double training time to ~40 minutes but see 20% of the dataset per epoch.


# -- Smoke test guard -----------
# Run 3 epochs first. If it completes in < 15 minutes, proceed to full run.
# To run smoke test: set MAX_EPOCHS = 3 in config.py, run, then set back to 30.
print(f"Training with accelerator : {ACCELERATOR}")
print(f"Max epochs                : {MAX_EPOCHS}")
print(f"Early stop patience       : 5 epochs")


## Now comes the training phase

# Confirm MPS is being used, not silently falling back to CPU
print(f"Accelerator being used: {trainer.strategy.root_device}")
# Should print: device(type='mps', index=0)
# If it prints 'cpu' — MPS fell back silently and that explains the slow speed


#uncomment this portion for training. commenting here as the training was completed but the prediction code below crashed so, to avoid retraining.
# start = time.time()

# trainer.fit(
#     deepar,
#     train_dataloaders = train_loader,
#     val_dataloaders   = val_loader,
# )

# elapsed = time.time() - start
# print(f"\n  Training complete in {elapsed/60:.1f} minutes")
# print(f"  Best val_loss : {checkpoint.best_model_score:.4f}")
# print(f"  Stopped at epoch : {trainer.current_epoch}")











print("\n\n\n\n\n\n\n Here, the program might crash due to an issue with employing negative binomial loss. That should not have any effects on the training phase so I am letting it run as it is. Check the training actually completed.\n")


## Generate and save probabilistic Forecasts

# -- Load best checkpoint -----------
best_model = DeepAR.load_from_checkpoint(
    OUTPUT_DIR + "deepar_best_negBinom.ckpt", #because pytorch created new ckpt file as there was pre-existing one due to smoke test so, updating the predictions
    map_location="cpu",
)
best_model.eval()

# -- Build test dataloader -----------
test_dataset = TimeSeriesDataSet.from_dataset(
    training_dataset,
    pdf,
    min_prediction_idx = VAL_END + 1,
    stop_randomization = True,
)

test_loader = test_dataset.to_dataloader(
    train       = False,
    batch_size  = BATCH_SIZE * 2,
    num_workers = 0,
    pin_memory  = False,
    shuffle     = False,
)




# -- Generate forecasts -----------
result = best_model.predict(
    test_loader,
    mode         = "raw",
    return_index = True,
    return_x     = False,
)

# -- Extract components from Prediction object -----------
raw_tensor = result.output.prediction    # (n_windows, horizon, n_samples)
index_df   = result.index.reset_index(drop=True)

# -- Move to CPU — mandatory before numpy conversion on MPS -----------
raw_cpu = raw_tensor.cpu().float()

print(f"Raw tensor shape : {raw_cpu.shape}")

# -- Compute quantiles across Monte Carlo samples -----------
quantile_tensor = torch.stack([
    torch.nanquantile(raw_cpu, q=q, dim=-1)
    for q in QUANTILES        # pulled directly from config.py
], dim=-1)
# Shape: (n_windows, horizon, n_quantiles)

print(f"Quantile tensor shape : {quantile_tensor.shape}")

# -- Flatten to DataFrame -----------
n_windows, horizon, n_quantiles = quantile_tensor.shape
horizon_offsets = np.tile(np.arange(horizon), n_windows)

index_repeated = index_df.loc[
    index_df.index.repeat(horizon)
].reset_index(drop=True)

quant_np = quantile_tensor.numpy().reshape(n_windows * horizon, n_quantiles)

forecast_df = pd.DataFrame({
    "unique_id" : index_repeated["unique_id"].values,
    "time_idx"  : index_repeated["time_idx"].values + horizon_offsets,
})

for i, q in enumerate(QUANTILES):
    forecast_df[f"q{int(q*100):02d}"] = quant_np[:, i]

# -- Drop NaN padding rows -----------
forecast_df = forecast_df.dropna(subset=["q50"]).reset_index(drop=True)

# -- Deduplicate overlapping windows by averaging -----------
q_cols = [f"q{int(q*100):02d}" for q in QUANTILES]

forecast_df = (
    forecast_df
    .groupby(["unique_id", "time_idx"], as_index=False)[q_cols]
    .mean()
)

# -- Fix 1: Clamp negative quantiles — sales cannot be negative -----------
for col in q_cols:
    forecast_df[col] = forecast_df[col].clip(lower=0)

# -- Fix 2: Filter to actual test window only -----------
forecast_df = forecast_df[
    (forecast_df["time_idx"] >= VAL_END + 1) &
    (forecast_df["time_idx"] <= 1941)
].reset_index(drop=True)

print(f"Forecast rows : {len(forecast_df):,}")
# Expected: ~1,180 series × 28 days = ~33,040 rows

# Then merge actuals
actuals = pdf[pdf["time_idx"] > VAL_END][["unique_id", "time_idx", "sales"]]
forecast_df = forecast_df.merge(
    actuals,
    on  = ["unique_id", "time_idx"],
    how = "left",
)


# -- Sanity check -----------
print(f"\n-- Forecast sanity check -----------")
print(f"Rows          : {len(forecast_df):,}")
print(f"Columns       : {list(forecast_df.columns)}")
print(f"Null in q50   : {forecast_df['q50'].isna().sum()}")
print(f"Null in sales : {forecast_df['sales'].isna().sum()}")
print(f"time_idx range: {forecast_df['time_idx'].min()} → {forecast_df['time_idx'].max()}")
print(f"\n{forecast_df.head(5)}")

# -- Save -----------
forecast_df.to_csv(OUTPUT_DIR + "deepar_forecasts_negBinLoss.csv", index=False)

print(f"\n  Saved → deepar_forecasts.csv")

# Final columns:
# unique_id | time_idx | q10 | q25 | q50 | q75 | q90 | sales