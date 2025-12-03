import os
import json
import numpy as np
import pandas as pd
from datasets import Dataset
from transformers import RobertaTokenizerFast, RobertaForSequenceClassification
from transformers import TrainingArguments, Trainer
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

# ==========================================================
# DistilRoBERTa Baseline Training Script
# DAT490 Capstone - Fully documented
#
# Assumptions:
# - Stratified 1 percent sample was created in prepare_splits.py
#   and saved as train.parquet, val.parquet, test.parquet
# - Target label is harm_binary (0 non harmful, 1 harmful)
# ==========================================================

BASE_DIR = os.path.expanduser("~/capstone_pipeline_clean")

TRAIN_PATH = os.path.join(BASE_DIR, "train.parquet")
VAL_PATH = os.path.join(BASE_DIR, "val.parquet")
TEST_PATH = os.path.join(BASE_DIR, "test.parquet")

for p in [TRAIN_PATH, VAL_PATH, TEST_PATH]:
    if not os.path.exists(p):
        raise FileNotFoundError(f"Required split missing: {p}")

# ==========================================================
# Load stratified splits
# ==========================================================

df_train = pd.read_parquet(TRAIN_PATH)
df_val = pd.read_parquet(VAL_PATH)
df_test = pd.read_parquet(TEST_PATH)

train_ds = Dataset.from_pandas(df_train)
val_ds = Dataset.from_pandas(df_val)
test_ds = Dataset.from_pandas(df_test)

# ==========================================================
# Tokenizer for DistilRoBERTa
# ==========================================================

tokenizer = RobertaTokenizerFast.from_pretrained("distilroberta-base")

def tokenize(batch):
    return tokenizer(
        batch["text"],
        truncation=True,
        padding="max_length",
        max_length=128
    )

train_ds = train_ds.map(tokenize, batched=True)
val_ds = val_ds.map(tokenize, batched=True)
test_ds = test_ds.map(tokenize, batched=True)

# Rename target column for Trainer
train_ds = train_ds.rename_column("harm_binary", "labels")
val_ds = val_ds.rename_column("harm_binary", "labels")
test_ds = test_ds.rename_column("harm_binary", "labels")

# Restrict columns to tensors only
cols = ["input_ids", "attention_mask", "labels"]
train_ds.set_format(type="torch", columns=cols)
val_ds.set_format(type="torch", columns=cols)
test_ds.set_format(type="torch", columns=cols)

# ==========================================================
# DistilRoBERTa model
# ==========================================================

model = RobertaForSequenceClassification.from_pretrained(
    "distilroberta-base",
    num_labels=2
)

# ==========================================================
# Metrics
# ==========================================================

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    # Hard predictions for accuracy and F1
    preds = np.argmax(logits, axis=1)

    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds)

    # Softmax probabilities for AUC
    exp_logits = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    pos_probs = probs[:, 1]

    try:
        auc = roc_auc_score(labels, pos_probs)
    except ValueError:
        auc = 0.0

    return {"accuracy": acc, "f1": f1, "auc": auc}

# ==========================================================
# Training arguments
# Uses eval_strategy (new API) instead of evaluation_strategy
# ==========================================================

OUTPUT_DIR = os.path.join(BASE_DIR, "baseline_distilroberta_output")

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=1,
    eval_strategy="epoch",
    save_strategy="epoch",
    logging_strategy="steps",
    logging_steps=50,
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    report_to="none"
)

# ==========================================================
# Trainer
# ==========================================================

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    tokenizer=tokenizer,
    compute_metrics=compute_metrics
)

# ==========================================================
# Train and evaluate
# ==========================================================

trainer.train()

results = trainer.evaluate(test_ds)

os.makedirs(os.path.join(BASE_DIR, "logs"), exist_ok=True)
metrics_path = os.path.join(BASE_DIR, "logs", "distilroberta_metrics.json")
with open(metrics_path, "w") as f:
    json.dump(results, f, indent=4)

print("Training complete. Test metrics:")
print(json.dumps(results, indent=4))
