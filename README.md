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

## Layout

- `src/clean_split.py`: the leakage-free split tool.
- `code/`: the measurement pipeline (`sgo_lib.py` shared helpers, `p0_files.py` file inventory and checksums, `p2_gate.py` data gate, `p3_freeze.py` configuration freeze, `p4_rq1.py` and `rq1_engine.py` report-version changes), with `config.json`, `DATA.md` and unit tests.
- Put the NHTSA CSVs in `data/raw/sgo/`; outputs go to `results/`.

## Status

Work in progress: the version-change audit stages are here; the co-reporter and model-evaluation stages will follow.
