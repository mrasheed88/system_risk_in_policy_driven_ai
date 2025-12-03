\# System Risk in Policy Driven AI Systems (DAT 490 Capstone)



This repository contains the full codebase for the capstone project analyzing

system level risks in content moderation models using the Civil Comments dataset

and a custom Golden Dataset.



The project evaluates four types of system risk:

1\. Origin Risk: label noise, ambiguity, structural biases  

2\. Propagation Risk: shortcut learning, PMI identity correlations  

3\. Outcome Risk: subgroup disparities and error imbalance  

4\. Governance Risk: performance collapse under corrected evaluation  



All core components of the project are organized into separate folders for clarity.



\## Repository structure



system\_risk\_capstone/  

&nbsp;   baseline\_logreg/              Logistic regression baseline  

&nbsp;   dataset\_processing/           Identity lexicon for identity feature creation  

&nbsp;   distilroberta\_code/           DistilRoBERTa training pipeline  

&nbsp;   EDA/                          Extended exploratory data analysis  

&nbsp;   golden\_dataset/               Golden Dataset extraction and label cleaning  

&nbsp;   golden\_inference\_code/        Transformer inference on the Golden Dataset  

&nbsp;   identity\_masking\_code/        Masking mitigation training  

&nbsp;   sample\_reweighting\_code/      Reweighted loss mitigation training  

&nbsp;   dat490\_figures.zip            All figures used in the paper  



&nbsp;   README.md                     This file  

&nbsp;   requirements.txt              Installed packages to be added  

&nbsp;   .gitignore                    Ignores datasets and large files to be added  

&nbsp;   LICENSE                       MIT License to be added  



\## Datasets not included



The following datasets are not uploaded due to size and licensing:



civil\_with\_identities.parquet  

civil\_comments\_tfds.csv  

golden\_dataset\_preclean.xlsx  

golden\_dataset\_clean.xlsx  



However, the repository contains all code required to regenerate:



identity indicators  

Golden Dataset preprocessing  

model predictions  

all figures from the final paper  



\## Requirements summary



A full requirements.txt will be included, but the core libraries are:



pandas  

numpy  

scikit learn  

transformers  

torch  

matplotlib  

seaborn  



\## Citation



If you use this work, please cite the final report:



“System Risk in Policy Driven AI Systems,” Arizona State University, Fall 2025.



