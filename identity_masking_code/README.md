# Identity Masking Mitigation (DistilRoBERTa)

This folder contains the identity masking mitigation code for the DAT 490 Capstone project "System Risk in Online Moderation". It implements a masked DistilRoBERTa model that removes explicit identity indicators from both features and text to reduce Propagation Risk.

## Purpose

Identity masking breaks the statistical shortcut where identity terms (e.g., Black, Muslim, gay) appear more often in toxic comments. This prevents the model from relying on identity as a proxy signal for toxicity.

Masking is applied only to transformer models, not logistic regression.

## Files

1. identity_masking_distilroberta.py  
   Full training script: masking, tokenization, model training, and evaluation.

2. requirements.txt  
   Contains the library versions used during development.

## Data and Assumptions

This code assumes the following directory structure:

Base directory:
~/capstone_pipeline_clean

Files expected in this directory:
train.parquet  
val.parquet  
test.parquet  
identity_lexicon.json  

These were created earlier during baseline preparation and dataset downloading.

## What the script does

1. Loads the stratified 1 percent train, val, and test splits.
2. Removes all identity indicator columns (columns starting with “has_”).
3. Loads the identity_lexicon.json using utf-8-sig to avoid BOM errors.
4. Builds a regex pattern that matches any identity term and replaces it with IDENTITY_TOKEN.
5. Masks all text in train, val, and test.
6. Saves masked splits to:
   ~/capstone_pipeline_clean/identity_masking/
7. Converts masked text to HuggingFace Datasets.
8. Tokenizes using distilroberta-base with max length 128.
9. Loads RobertaForSequenceClassification with num_labels = 2.
10. Defines compute_metrics for accuracy, F1, and AUC.
11. Trains for one epoch using:
    eval_strategy = epoch
    save_strategy = epoch
    logging_steps = 50
12. Evaluates on the test split.
13. Saves metrics to:
    ~/capstone_pipeline_clean/logs/identity_masking_metrics.json

## How to run

From inside the identity_masking_code folder or anywhere on the VM:

python3 identity_masking_distilroberta.py

## Dependencies (original environment)

python >= 3.10  
torch 2.5.1  
transformers 4.57.3  
datasets 3.0.1  
evaluate 0.4.2  
pandas 2.2.2  
numpy 1.26.4  
scikit-learn 1.4.2  

These are listed in requirements.txt.

## Reproducibility Notes

• The script writes all outputs (masked data, model, metrics) to the capstone_pipeline_clean folder.  
• No datasets or models are included in this folder to keep the repository small and academic.  
• Results from this script are used in the Methodology and Fairness sections of the thesis.
