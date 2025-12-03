# Sample Reweighting mitigation for DistilRoBERTa

This folder contains the code and documentation for the Sample Reweighting mitigation used in the DAT 490 Capstone project “System Risk in Online Moderation”. This mitigation trains a DistilRoBERTa model with a class-weighted loss function to reduce Outcome Risk caused by label imbalance in the Civil Comments dataset.

The goal is to give the minority harmful class a higher weight during training, which prevents the model from collapsing toward the majority non-harmful class.

This method is academically valid and widely used, especially when class imbalance remains even after stratified sampling.

## Project context

This mitigation is part of the modeling and mitigation pipeline:

1. Logistic Regression baseline  
2. DistilRoBERTa baseline  
3. Identity Masking mitigation  
4. Sample Reweighting mitigation (this folder)

The reweighting method uses the exact same data splits used for the baseline and masking model.

## Files in this folder

1. sample_reweighting_experiment.py  
   Full script that performs:  
   • class weight computation  
   • data preparation  
   • tokenization  
   • class-weighted DistilRoBERTa training  
   • model evaluation  
   • saving JSON metrics  

2. requirements.txt  
   Library versions used in the original environment.

No dataset or model files are included to keep the repository small.

## Data and directory assumptions

The script assumes the following directory structure:

Base directory:
~/capstone_pipeline_clean

Expected files inside this directory:
train.parquet  
val.parquet  
test.parquet  

These are the 1 percent stratified splits of the Civil Comments dataset with the target column harm_binary. They must already exist before running the mitigation.

## What the script does

1. Loads train, validation, and test splits.  
2. Removes all identity indicator columns starting with “has_”.  
3. Computes class weights using the train split:  
   w_pos = num_non_harmful / num_harmful  
   w_neg = num_harmful / num_non_harmful  
4. Saves a JSON file with the computed weights.  
5. Converts the data into HuggingFace datasets.  
6. Tokenizes using the distilroberta-base tokenizer with max length 128.  
7. Defines a custom Trainer subclass that applies CrossEntropyLoss(weight=class_weights).  
8. Trains the model for one epoch with:  
   • batch size 16  
   • eval_strategy = epoch  
   • save_strategy = epoch  
9. Evaluates the model on the test split.  
10. Saves a metrics JSON to:  
    ~/capstone_pipeline_clean/logs/sample_reweighting_metrics.json

## How to run

From any directory on the VM:

python3 sample_reweighting_experiment.py

Make sure the script is placed in the sample_reweighting_code folder or adjust the paths if running from a different working directory.

## Dependencies

The original environment used:

python >= 3.10  
torch 2.5.1  
transformers 4.57.3  
datasets 3.0.1  
evaluate 0.4.2  
pandas 2.2.2  
numpy 1.26.4  
scikit-learn 1.4.2  

These versions are listed in requirements.txt and ensure reproducibility.

## Reproducibility and academic notes

• Using class-weighted loss is a recognized fairness-aligned mitigation technique in content moderation research.  
• This implementation does not modify the data distribution; it adjusts only the loss function.  
• Outputs (metrics and weights) are saved for use in the Fairness and Results chapters of the thesis.  
• The method is reproducible on any GPU VM by placing the correct dataset in the expected path.

This folder, combined with identity_masking_code and distilroberta_code, completes the full modeling and mitigation pipeline for the DAT 490 project.
