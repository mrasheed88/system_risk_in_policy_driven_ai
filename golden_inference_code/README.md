# Golden Dataset inference

This folder contains the code and documentation for running all trained DistilRoBERTa models on the Golden Dataset in the DAT 490 Capstone project “System Risk in Online Moderation”.

The goal is to generate prediction files for three models

1. Baseline DistilRoBERTa
2. Identity masking mitigation
3. Sample reweighting mitigation

These prediction files are later used in the Results and Governance Risk chapters to analyze

• Human model disagreement
• Governance drift
• Ambiguity stratified performance
• Subgroup fairness metrics

## Data and directory assumptions

The script assumes the following structure in the VM

Base directory
~/capstone_pipeline_clean

Files required

golden_dataset.parquet  
created earlier from golden_dataset.xlsx  

Trained model checkpoints

Baseline
~/capstone_pipeline_clean/baseline_distilroberta_output/checkpoint-1000  

Identity masking
~/capstone_pipeline_clean/identity_masking/masked_distilroberta_output/checkpoint-1000  

Sample reweighting
~/capstone_pipeline_clean/sample_reweighting/reweighted_distilroberta_output/checkpoint-1000  

## What the script does

1. Loads golden_dataset.parquet
2. Keeps the text column and all final underscore columns as ground truth labels
3. Converts the dataset to a HuggingFace Dataset
4. Tokenizes the text with distilroberta base
5. For each of the three model checkpoints
   a. Loads the model on the GPU
   b. Runs inference over all Golden Dataset rows
   c. Computes the probability of the harmful class
   d. Applies a threshold of 0.5 to create a binary model prediction
   e. Saves a CSV with text, final labels, final ambiguity, model probability, and model prediction

Outputs are saved to

~/capstone_pipeline_clean/golden_inference/

File names

baseline_on_golden.csv  
masking_on_golden.csv  
reweighting_on_golden.csv  

## How to run

From any directory on the VM run

python3 run_inference.py

Make sure run_inference.py is placed in this folder or update the paths if you move it.

## Dependencies

The script uses the same environment as the modeling scripts

python >= 3.10  
torch 2.5.1  
transformers 4.57.3  
datasets 3.0.1  
pandas 2.2.2  
numpy 1.26.4  

openpyxl is only needed earlier when converting the original Excel Golden Dataset to parquet.

## Reproducibility notes

• The Golden Dataset is never used for training, only evaluation.  
• Final underscore columns provide the corrected human labels.  
• The three CSV outputs are the only files needed for downstream fairness and governance analysis.  
• This folder, together with the other three code folders, fully documents the modeling pipeline.
