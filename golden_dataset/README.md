\# Golden Dataset Construction



This folder contains all notebooks used to create, expand, and clean the Golden Dataset.



\## Files

\- `golden\_dataset\_extraction.ipynb`

\- `golden\_dataset\_label\_expansion\_and\_cleaning.ipynb`

\- `identity\_lexicon.json`



\## What this step does

1\. Extracts the sample from Civil Comments.

2\. Applies risk-tier and stratum rules.

3\. Loads human annotations.

4\. Expands labels into binary columns.

5\. Normalizes ambiguity codes.

6\. Produces the final clean Golden Dataset.



\## Output (not included in GitHub)

\- `golden\_dataset\_clean.xlsx`

\- `golden\_dataset\_preclean.xlsx`



These files must remain private due to dataset licensing restrictions.



\## Requirements

\- pandas

\- numpy



