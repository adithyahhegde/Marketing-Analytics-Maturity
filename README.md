# Marketing Analytics Maturity

Research on strategic marketing decision-making in Indian organizations. UK survey reanalysis provides external empirical evidence; Indian documentary evidence is interpreted separately.

## Data
Cao, Duan and El Banna (2019), Industrial Marketing Management: https://doi.org/10.1016/j.indmarman.2018.08.002. Dataset: https://doi.org/10.17632/j5x9628rjw.1 (221 UK managers). Obtain original ZIP from Mendeley; raw data is not redistributed here.

## Reproduce
`pip install -r requirements.txt`

`python scripts/analyze.py path/to/original.zip`

`python scripts/extended.py path/to/original.zip`

Scripts write CSV outputs beside themselves. Original variable mapping needs further questionnaire-level verification.

## Limitations
Cross-sectional associations are not causal or directly representative of India. Maturity proxy and clusters are exploratory. Marketing analytics usage is formative; internal consistency is not a validity requirement. Research remains in progress.
