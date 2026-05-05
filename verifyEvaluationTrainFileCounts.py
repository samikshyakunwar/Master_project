import polars as pl

df = pl.read_parquet("./master_features.parquet")

# ── Check 1: Filter integrity ──────────────────────────────────────────────
print("States  :", df["state_id"].unique().to_list())   # → ["CA"] only
print("Depts   :", df["dept_id"].unique().to_list())    # → ["HOBBIES_1"] only
print("Stores  :", df["store_id"].unique().to_list())   # → 4 CA stores only

# ── Check 2: Unique series count ───────────────────────────────────────────
n_items  = df["item_id"].n_unique()
n_stores = df["store_id"].n_unique()
n_series = df.select(
    pl.concat_str(["item_id", "store_id"], separator="_")
    .n_unique()
    .alias("n_series")
)

print(f"Unique items  : {n_items}")
print(f"Unique stores : {n_stores}")
print(f"Unique series : {n_series}")

# ── Check 3: Total row count sanity ───────────────────────────────────────
# Expected: n_series × ~1,913 days (after lag null drops)
expected_rows = n_items * n_stores * 1913
actual_rows   = len(df)

print(f"Expected rows (approx) : {expected_rows:,}")
print(f"Actual rows            : {actual_rows:,}")
print(f"Ratio                  : {actual_rows/expected_rows:.3f}")
# Ratio should be close to 1.0 — if it is 2x or 3x, rows are duplicated

# ── Check 4: Days per series ───────────────────────────────────────────────
days_per_series = (
    df.group_by(["item_id", "store_id"])
      .agg(pl.len().alias("day_count"))
)

print(f"Min days per series : {days_per_series['day_count'].min()}")
print(f"Max days per series : {days_per_series['day_count'].max()}")
# Both should be equal — if not, some series have missing days