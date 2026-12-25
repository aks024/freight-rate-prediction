from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "train_test.csv"
OUTPUT_DIR = ROOT / "outputs" / "eda"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH)

# Keep only records with a valid supervised-learning target.
df = df.dropna(subset=["posted_rate"]).copy()
df["date"] = pd.to_datetime(df["date"], errors="coerce")

print("=" * 65)
print("FREIGHT RATE PREDICTION — EDA")
print("=" * 65)

print("\n1. DATA OVERVIEW")
print("Usable rows:", len(df))
print("Columns:", len(df.columns))

print("\n2. MISSING VALUES")
print(df.isna().sum().to_string())

print("\n3. NUMERICAL SUMMARY")
numeric_cols = [
    "distance", "weight", "market_index",
    "quote_signal", "posted_rate"
]
print(df[numeric_cols].describe().round(2).to_string())

print("\n4. CATEGORICAL DISTRIBUTIONS")
for col in ["pickup", "delivery", "equipment"]:
    print(f"\n{col}: {df[col].nunique()} unique values")
    print(df[col].value_counts().head(15).to_string())

print("\n5. EQUIPMENT — TARGET SUMMARY")
print(
    df.groupby("equipment")["posted_rate"]
    .agg(["count", "mean", "median", "std"])
    .round(2)
    .to_string()
)

print("\n6. TARGET CORRELATIONS")
print(
    df[numeric_cols].corr()["posted_rate"]
    .sort_values(ascending=False)
    .round(3)
    .to_string()
)

print("\n7. DAILY DATA COUNTS")
print(
    df.groupby(df["date"].dt.date)
    .size()
    .to_string()
)

# Plot 1: Target distribution.
plt.figure(figsize=(9, 5))
plt.hist(df["posted_rate"], bins=50, edgecolor="black")
plt.xlabel("Posted rate")
plt.ylabel("Number of loads")
plt.title("Distribution of Posted Freight Rates")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "target_distribution.png", dpi=160)
plt.close()

# Plot 2: Rate against distance.
plt.figure(figsize=(9, 5))
plt.scatter(df["distance"], df["posted_rate"], alpha=0.35)
plt.xlabel("Distance")
plt.ylabel("Posted rate")
plt.title("Posted Rate vs Distance")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "rate_vs_distance.png", dpi=160)
plt.close()

# Plot 3: Daily record counts.
daily_counts = df.groupby(df["date"].dt.date).size()
plt.figure(figsize=(11, 5))
plt.plot(daily_counts.index.astype(str), daily_counts.values, marker="o")
plt.xticks(rotation=60, ha="right")
plt.xlabel("Date")
plt.ylabel("Number of loads")
plt.title("Training Records per Day")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "daily_record_counts.png", dpi=160)
plt.close()

print("\n8. OUTPUT FILES")
for path in sorted(OUTPUT_DIR.glob("*.png")):
    print(path.relative_to(ROOT))

print("\nEDA completed.")
