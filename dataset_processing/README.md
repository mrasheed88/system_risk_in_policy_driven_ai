# Dataset Preprocessing

This folder contains the resources used to prepare the Civil Comments dataset before modeling.

## Files
- `identity_lexicon.json` — used to generate 14 identity indicator columns.

## What this step does
The identity lexicon is applied to the raw Civil Comments text to create binary columns such as:
- has_black
- has_white
- has_asian
- has_muslim
- has_latin
- has_female
- has_male
- has_disability
(and others)

These identity features are used later for:
- fairness evaluation (Outcome Risk)
- PMI analysis (Propagation Risk)
- subgroup AUC calculations

## Requirements
- python
- pandas
- json
