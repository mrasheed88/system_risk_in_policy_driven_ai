import os
import json
import pandas as pd
import numpy as np
from datasets import Dataset
from transformers import RobertaTokenizerFast, RobertaForSequenceClassification
import torch

BASE_DIR = os.path.expanduser("~/capstone_pipeline_clean")
INF_DIR  = os.path.join(BASE_DIR, "golden_inference")
LOG_DIR  = os.path.join(BASE_DIR, "logs")

os.makedirs(INF_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

golden_path = os.path.join(BASE_DIR, "golden_dataset.parquet")
df = pd.read_parquet(golden_path)

label_cols = [c for c in df.columns if c.startswith("final_")]
df_eval = df[["text"] + label_cols].copy()

dataset = Dataset.from_pandas(df_eval)

tokenizer = RobertaTokenizerFast.from_pretrained("distilroberta-base")

def tokenize(batch):
    return tokenizer(
        batch["text"],
        max_length=128,
        truncation=True,
        padding="max_length"
    )

dataset_tok = dataset.map(tokenize, batched=True)
dataset_tok.set_format(type="torch",
                       columns=["input_ids", "attention_mask"])

def run_model(model_path, output_name):
    print(f"\nRunning inference for model: {model_path}\n")

    model = RobertaForSequenceClassification.from_pretrained(model_path)
    model.to("cuda")
    model.eval()

    all_probs = []

    with torch.no_grad():
        for i in range(len(dataset_tok)):
            item = dataset_tok[i]

            input_ids = item["input_ids"].unsqueeze(0).to("cuda")
            attention_mask = item["attention_mask"].unsqueeze(0).to("cuda")

            logits = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            ).logits

            probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
            all_probs.append(float(probs[1]))

    df_out = df_eval.copy()
    df_out["model_prob"] = all_probs
    df_out["model_pred"] = (df_out["model_prob"] >= 0.5).astype(int)

    out_path = os.path.join(INF_DIR, output_name)
    df_out.to_csv(out_path, index=False)

    print("Saved:", out_path)

baseline_path   = "/home/mrashee2/capstone_pipeline_clean/baseline_distilroberta_output/checkpoint-1000"
masking_path    = "/home/mrashee2/capstone_pipeline_clean/identity_masking/masked_distilroberta_output/checkpoint-1000"
reweight_path   = "/home/mrashee2/capstone_pipeline_clean/sample_reweighting/reweighted_distilroberta_output/checkpoint-1000"

run_model(baseline_path,  "baseline_on_golden.csv")
run_model(masking_path,   "masking_on_golden.csv")
run_model(reweight_path,  "reweighting_on_golden.csv")

print("\nAll inference completed.")
