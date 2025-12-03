# DistilRoBERTa Baseline Code (DAT 490 Capstone)

This folder contains the clean code used to build and evaluate the DistilRoBERTa baseline model for my DAT 490 Capstone project: **System Risk in Online Moderation**.  
The goal is to provide small, readable, reproducible code without including large datasets or model checkpoints.

## Files Included

1. distilroberta_baseline.py  
   Trains a DistilRoBERTa model on a 1 percent **stratified sample** of the Civil Comments dataset.  
   Evaluates the model using Accuracy, F1 Score, and AUC, and prints the results for the Results chapter.

2. prepare_splits.py  
   Creates the 1 percent sample and produces training, validation, and test splits.  
   The sample is created using **stratified sampling based on harm_binary** (harmful vs non harmful labels).

3. requirements.txt  
   Lists the key Python package versions used in the Google Cloud VM environment.

4. README.md  
   This documentation file.

## Why I Used Stratified Sampling

The Civil Comments dataset is highly imbalanced: most comments are non harmful, while harmful comments are a smaller portion.  
If I randomly took a 1 percent sample, the number of harmful comments could become too small, making the sample unrepresentative.

Stratified sampling fixes this by preserving the original ratio of harmful and non harmful comments inside the 1 percent sample.

In simple terms, stratified sampling:

* Keeps enough harmful examples for the model to learn from.  
* Makes evaluation more reliable and fair.  
* Produces a sample that reflects the full dataset more realistically.  
* Improves the rigor of the methodology and mirrors the philosophy of the **Golden Dataset**, where representation and balance matter for fairness and governance risk.

## How to Run This Code (on a GPU VM)

1. Place the file `civil_with_identities.parquet` in the main folder that contains these scripts.  
2. Create the stratified splits by running:

        python3 prepare_splits.py

3. Train the baseline model by running:

        python3 distilroberta_baseline.py

## Notes

This folder intentionally does not include the dataset or model checkpoints.  
They are too large for GitHub and are not required for grading.  
For academic purposes, the important part is the **code** and the **methodology**, which are fully captured in these files and in the written thesis.
