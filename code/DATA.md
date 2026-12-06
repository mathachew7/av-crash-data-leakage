# Data sources

All inputs are public.
NHTSA files are works of the US government (public domain in the US); the NHTSA terms-of-use page itself was not opened (nhtsa.gov returned HTTP 403 earlier in this project), so that wording is UNVERIFIED.
The released artifact should ship code and derived tables and point to NHTSA for the raw files.

## NHTSA Standing General Order 2021-01 incident reports (one snapshot)

The six CSV files were downloaded on 2026-12-05 and copied into `data/raw/sgo/` (file modification time 2026-12-05 18:15:58 -0600, that is 2026-12-06 00:15:58 UTC).
The exact download time of the original HTTP request was not recorded; the copy time above is the best available timestamp.
NHTSA republishes these files monthly and overwrites them, so only this snapshot is analysed.

| File | URL | SHA-256 |
|---|---|---|
| data/raw/sgo/current/SGO-2021-01_Incident_Reports_ADS.csv | https://static.nhtsa.gov/odi/ffdd/sgo-2021-01/SGO-2021-01_Incident_Reports_ADS.csv | 326809a7d3753dfd573c3a1ae4084eb3b18587970d083d589fa6fb0b5e9181f7 |
| data/raw/sgo/current/SGO-2021-01_Incident_Reports_ADAS.csv | https://static.nhtsa.gov/odi/ffdd/sgo-2021-01/SGO-2021-01_Incident_Reports_ADAS.csv | 427fa7a0a4f62d8b8f6859589e0eb8172b8cac69086566f70b83a9d40cc817bb |
| data/raw/sgo/current/SGO-2021-01_Incident_Reports_OTHER.csv | https://static.nhtsa.gov/odi/ffdd/sgo-2021-01/SGO-2021-01_Incident_Reports_OTHER.csv | d8331c51540c77d92c5b8d3df0f9e3b814531a9efefb26753f67d5dc0f7b697a |
| data/raw/sgo/archive/SGO-2021-01_Incident_Reports_ADS.csv | https://static.nhtsa.gov/odi/ffdd/sgo-2021-01/Archive-2021-2025/SGO-2021-01_Incident_Reports_ADS.csv | cb2b38a21e2ce5c2337dfa0cffe8d6fce5e422cf93fe4c78942eec5cf72f41ba |
| data/raw/sgo/archive/SGO-2021-01_Incident_Reports_ADAS.csv | https://static.nhtsa.gov/odi/ffdd/sgo-2021-01/Archive-2021-2025/SGO-2021-01_Incident_Reports_ADAS.csv | 99579d4c9add8f2fd0adfcff9199210fee8aaf9cbaf64347fd7adbb4446b6f5e |
| data/raw/sgo/archive/SGO-2021-01_Incident_Reports_OTHER.csv | https://static.nhtsa.gov/odi/ffdd/sgo-2021-01/Archive-2021-2025/SGO-2021-01_Incident_Reports_OTHER.csv | 2464171f22671aa52047ed2e32a3442801ac85d4409f692acea3bf8c6c250899 |

The archive ADAS file is byte-identical to the copy inside the Kumar Zenodo zip (same SHA-256), which that README says was downloaded on October 19, 2026; so the archive ADAS file did not change between those two dates.
Row and column counts per file: `results/p0_files.csv`.
Latest submission month in the current files: October 2026 (computed in P0); the archive files end with June 2025 submissions.

## NHTSA data dictionaries (fetched 2026-12-06 00:16:45 UTC, HTTP 200)

| File | URL | SHA-256 | Notes |
|---|---|---|---|
| data/raw/dict_current/SGO-2021-01_Data_Element_Definitions.pdf | https://static.nhtsa.gov/odi/ffdd/sgo-2021-01/SGO-2021-01_Data_Element_Definitions.pdf | 8c01355d4851f4f1e5e3d729a8112991a4aa2a0e0b20416f08313174b2facfa3 | 33 pages, cover date November 16, 2026; Report Type values 5-Day, Monthly, Update (page 6); severity field 73 with ten values |
| data/raw/dict_archive/SGO-2021-01_Data_Element_Definitions.pdf | https://static.nhtsa.gov/odi/ffdd/sgo-2021-01/Archive-2021-2025/SGO-2021-01_Data_Element_Definitions.pdf | df7569df7b7259a9bd59e3335d6929c15e46619cf80aaee2a33a253e727dedbc | 36 pages, PDF created July 24, 2025; Report Type values 1-Day, 5-Day, Monthly, No New or Updated Incident Reports, 10-Day Update, Update (page 4); severity field 83 with values Fatality, Serious, Moderate, Minor, No Injuries Reported, Unknown (page 20) |

The four-level severity mapping in `code/config.json` was written after reading both value lists in these PDFs (text extracted with pdftotext).
Caveat bullets (incomplete or unverified data, multiple reports per crash, not normalised, redaction markers) appear on page 1 of the archive dictionary text and page 4 of the current one; the writer must copy any quotation from the PDF directly.

## Kumar Zenodo record (condition C1)

| File | URL | SHA-256 |
|---|---|---|
| data/raw/kumar_zenodo/record.json | https://zenodo.org/api/records/23486817 | 32f90bb4a6810591795b752f4054c0c22d0d27ad0c8898da42cc032ad66d0877 |
| data/raw/kumar_zenodo/Paper5_code_data_Kumar.zip | https://zenodo.org/api/records/23486817/files/Paper5_code_data_Kumar.zip/content | 58fe532748da1217cf13a02502b877fa138bfabf46243fdf8190c311ac2d9186 (MD5 7e37c7a6c025db97451ccac54e434105 matches the record) |

Fetched 2026-12-06 00:17 UTC; record v1.0, published 2026-10-20, DOI 10.5281/zenodo.23486817, code MIT, tables CC BY 4.0.
The zip was not extracted; only README.md was read and the scripts were searched as text (nothing was executed).
Findings are in `results/c1_kumar_check.md`.
