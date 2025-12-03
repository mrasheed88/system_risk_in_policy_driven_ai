import os
import pandas as pd
from sklearn.model_selection import train_test_split

# ==========================================================
# Prepare stratified train, val, and test splits
# DAT490 Capstone - DistilRoBERTa Baseline
# ==========================================================
# Academic Rationale:
# To ensure representation, we extract a 1 percent sample
# using stratification by harm_binary.
# This parallels the Golden Dataset philosophy, where
# representation of harmful and non-harmful cases matters
# for fairness and governance risk.
# ==========================================================

BASE_DIR = os.path.expanduser("~/capstone_pipeline_clean")
FULL_DATA_PATH = os.path.join(BASE_DIR, "civil_with_identities.parquet")

if not os.path.exists(FULL_DATA_PATH):
    raise FileNotFoundError("civil_with_identities.parquet not found")

df = pd.read_parquet(FULL_DATA_PATH)

harm_cols = [
    "toxicity", "severe_toxicity", "obscene",
    "identity_attack", "insult", "sexual_explicit", "threat"
]

if "harm_binary" not in df.columns:
    df["harm_binary"] = (df[harm_cols].max(axis=1) > 0).astype(int)

# ==========================================================
# Stratified 1 percent sampling
# ==========================================================

sample_df, _ = train_test_split(
    df,
    test_size=0.99,
    stratify=df["harm_binary"],
    random_state=42,
    shuffle=True
)

# ==========================================================
# Stratified train, val, test split
# ==========================================================

train_df, temp_df = train_test_split(
    sample_df,
    test_size=0.20,
    stratify=sample_df["harm_binary"],
    random_state=42,
    shuffle=True
)

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    stratify=temp_df["harm_binary"],
    random_state=42,
    shuffle=True
)

train_df.to_parquet(os.path.join(BASE_DIR, "train.parquet"))
val_df.to_parquet(os.path.join(BASE_DIR, "val.parquet"))
test_df.to_parquet(os.path.join(BASE_DIR, "test.parquet"))

print("Stratified splits created successfully.")
print("Train:", train_df.shape)
print("Val:", val_df.shape)
print("Test:", test_df.shape)
