# av-crash-data-leakage

Leakage-free splits for machine-learning work on the NHTSA Standing General Order (SGO) crash reports.

The public SGO incident-report CSVs list every version of every report, and each company that reports the same crash files its own report.
Treating rows as independent crashes and splitting them at random places near-copies of test crashes in the training data.

`src/clean_split.py` builds one row per crash and fold numbers that keep all rows of a crash in the same fold.

## Usage

```bash
pip install -r requirements.txt
python src/clean_split.py SGO-2021-01_Incident_Reports_ADS.csv --out incidents.csv --rows-out row_folds.csv --folds 5 --seed 101
```

The CSVs are published by NHTSA (current file: https://static.nhtsa.gov/odi/ffdd/sgo-2021-01/SGO-2021-01_Incident_Reports_ADS.csv; 2021-2025 archive under https://static.nhtsa.gov/odi/ffdd/sgo-2021-01/Archive-2021-2025/) and are not included here.

## Status

Work in progress: the split tool is here; the measurement code will follow.
