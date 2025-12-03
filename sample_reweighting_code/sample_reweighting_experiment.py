import os
import json
import pandas as pd
import numpy as np
from datasets import Dataset
from transformers import RobertaTokenizerFast, RobertaForSequenceClassification
from transformers import TrainingArguments, Trainer
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
import torch
import torch.nn as nn

# ============================================================
# Sample Reweighting (Class-Weighted Loss) + DistilRoBERTa
# DAT490 Capstone – Clean rebuild
# ============================================================

BASE_DIR = os.path.expanduser("~/capstone_pipeline_clean")
RW_DIR   = os.path.join(BASE_DIR, "sample_reweighting")
LOG_DIR  = os.path.join(BASE_DIR, "logs")

os.makedirs(RW_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

# ============================================================
# Load stratified splits
# ============================================================

df_train = pd.read_parquet(os.path.join(BASE_DIR, "train.parquet"))
df_val   = pd.read_parquet(os.path.join(BASE_DIR, "val.parquet"))
df_test  = pd.read_parquet(os.path.join(BASE_DIR, "test.parquet"))

# ============================================================
# Remove identity indicator columns
# ============================================================

identity_cols = [c for c in df_train.columns if c.startswith("has_")]
df_train = df_train.drop(columns=identity_cols)
df_val   = df_val.drop(columns=identity_cols)
df_test  = df_test.drop(columns=identity_cols)

# ============================================================
# Compute class weights for reweighting
# ============================================================

num_pos = int((df_train["harm_binary"] == 1).sum())
num_neg = int((df_train["harm_binary"] == 0).sum())

w_pos = num_neg / num_pos    # weight for harmful class
w_neg = num_pos / num_neg    # weight for non-harmful class

class_weights = torch.tensor([w_neg, w_pos], dtype=torch.float)

# Save weights info for documentation
weights_info = {
    "num_pos": num_pos,
    "num_neg": num_neg,
    "w_neg": float(w_neg),
    "w_pos": float(w_pos),
}
with open(os.path.join(LOG_DIR, "sample_reweighting_class_weights.json"), "w") as f:
    json.dump(weights_info, f, indent=2)

# ============================================================
# Convert to HuggingFace datasets
# ============================================================

train_ds = Dataset.from_pandas(df_train)
val_ds   = Dataset.from_pandas(df_val)
test_ds  = Dataset.from_pandas(df_test)

tokenizer = RobertaTokenizerFast.from_pretrained("distilroberta-base")

def tokenize(batch):
    return tokenizer(
        batch["text"],
        max_length=128,
        padding="max_length",
        truncation=True
    )

train_ds = train_ds.map(tokenize, batched=True)
val_ds   = val_ds.map(tokenize, batched=True)
test_ds  = test_ds.map(tokenize, batched=True)

train_ds = train_ds.rename_column("harm_binary", "labels")
val_ds   = val_ds.rename_column("harm_binary", "labels")
test_ds  = test_ds.rename_column("harm_binary", "labels")

cols = ["input_ids", "attention_mask", "labels"]
train_ds.set_format(type="torch", columns=cols)
val_ds.set_format(type="torch", columns=cols)
test_ds.set_format(type="torch", columns=cols)

# ============================================================
# Weighted Trainer using class-weighted loss
# ============================================================

class WeightedTrainer(Trainer):
    def __init__(self, class_weights, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs["labels"]
        outputs = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"]
        )
        logits = outputs.logits
        loss_fct = nn.CrossEntropyLoss(weight=self.class_weights.to(logits.device))
        loss = loss_fct(logits, labels)
        return (loss, outputs) if return_outputs else loss

# ============================================================
# Model
# ============================================================

model = RobertaForSequenceClassification.from_pretrained(
    "distilroberta-base",
    num_labels=2
)

# ============================================================
# Metrics
# ============================================================

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)

    acc = accuracy_score(labels, preds)
    f1  = f1_score(labels, preds)

    prob_pos = logits[:, 1]
    try:
        auc = roc_auc_score(labels, prob_pos)
    except:
        auc = float("nan")

    return {"accuracy": acc, "f1": f1, "auc": auc}

# ============================================================
# Training Arguments
# ============================================================

output_dir = os.path.join(RW_DIR, "reweighted_distilroberta_output")

args = TrainingArguments(
    output_dir=output_dir,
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

trainer = WeightedTrainer(
    class_weights=class_weights,
    model=model,
    args=args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    tokenizer=tokenizer,
    compute_metrics=compute_metrics
)

# ============================================================
# Train and evaluate
# ============================================================

trainer.train()
test_metrics = trainer.evaluate(test_ds)

# ============================================================
# Save metrics
# ============================================================

metrics_path = os.path.join(LOG_DIR, "sample_reweighting_metrics.json")
with open(metrics_path, "w") as f:
    json.dump(test_metrics, f, indent=2)

print("Sample reweighting metrics saved to:", metrics_path)
