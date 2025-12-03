\# Logistic Regression Baseline



This folder contains the full baseline model used in the project.



\## File

\- `baseline\_logreg.ipynb` — loads the Civil Comments dataset, creates the harm\_binary target, performs an 80/20 split, applies TF-IDF, trains Logistic Regression, and generates:

&nbsp; - AUC score

&nbsp; - Subgroup AUC

&nbsp; - FPED / FNED fairness metrics



\## Purpose

This baseline serves as the lightweight comparison model before evaluating transformer models (DistilRoBERTa, masking, reweighting).



\## Requirements

\- pandas

\- numpy

\- scikit-learn

\- matplotlib (optional)



