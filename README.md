# Language and hearing barriers for older adults in King County

CSE 163 final project by Owen Sagen. The project looks for King County census
tracts where two barriers co-locate for adults 65+: limited English (ACS table
B16004) and hearing difficulty (ACS table B18102). It checks how stable that
ranking is once each estimate's margin of error is taken into account, and it
tests whether adding a Medicare-only measure (ACS table B27010) changes which
tracts are the highest priority. The full write-up is in the report PDF.

Research Questions 1 and 4 were completed. Questions 2 and 3 (distances to
Sound Generations sites and audiologists, and PUMS person-level overlap) were
not completed, and the report explains why.

## What you need

- Python 3.9 or newer (developed and tested with Python 3.9.6 on macOS)
- An internet connection the first time the code runs, to download the data
- A free Census API key: request one at
  https://api.census.gov/data/key_signup.html (the key arrives by email)

Install the libraries:

```
pip3 install -r requirements.txt
```

The libraries are pandas, numpy, geopandas, matplotlib, requests, flake8 and
pytest.

## Files

| File | What it does |
| --- | --- |
| `acs_data.py` | Data module. Pulls ACS tables B16004, B18102 and B27010 for King County tracts from the Census Data API, finds the variable codes from the API's labels, cleans the Census missing-value flags, computes shares and margins of error, and joins the result to the 2020 TIGER/Line tract boundaries. |
| `eda.py` | Runnable. Prints the dataset size, missing values and summary statistics, and saves four exploratory figures to `figures/`. |
| `analysis.py` | Runnable. Runs the 1,000-draw stability check for Question 1 and the Medicare comparison for Question 4, prints the results, and saves three figures to `figures/` and the full tract table to `results/tract_results.csv`. |
| `test_acs_data.py` | 14 tests for `acs_data.py` using small hand-built data. No network needed. |
| `test_analysis.py` | 10 tests for `analysis.py` using small hand-built data. No network needed. |
| `requirements.txt` | The libraries to install. |

## How to run

Run every command from the folder that holds these files.

1. Set your Census key in the terminal (the key is read from the environment
   and is never stored in the code).

   macOS or Linux:
   ```
   export CENSUS_API_KEY=your_key_here
   ```
   Windows PowerShell:
   ```
   $env:CENSUS_API_KEY="your_key_here"
   ```

2. Run the tests. Each should end with "All N tests passed."
   ```
   python3 test_acs_data.py
   python3 test_analysis.py
   ```

3. Run the exploratory analysis. The first run downloads the Census tables and
   the tract boundaries into a `data/` folder (about a minute) and caches them.
   ```
   python3 eda.py
   ```
   Output: 495 tracts by 25 columns, missing-value counts, summary statistics,
   and the figures `hist_shares.png`, `maps_shares.png`,
   `moe_vs_estimate.png` and `scatter_barriers.png` in `figures/`.

4. Run the main analysis.
   ```
   python3 analysis.py
   ```
   Output: the 28 tracts in the top quartile on both measures with their
   stability scores, the Question 4 comparison, the figures
   `map_stability.png`, `hist_stability.png` and `map_second_barrier.png` in
   `figures/`, and `results/tract_results.csv`.

## Notes

- `analysis.py` and `eda.py` both use the cached files in `data/`. If `data/`
  does not exist, either one downloads it first, so the order of steps 3 and 4
  does not matter. To pull fresh data, delete the `data/` folder.
- The `data/` folder is not part of the repository. It is rebuilt on the first
  run.
- The stability check uses a fixed random seed (163), so `analysis.py` gives
  the same numbers every time. The numbers in the report come from the run on
  2026-12-11 with ACS 2020-2024 5-year estimates.
- The code passes `flake8`. Check with `python3 -m flake8 *.py`.
- Start with `acs_data.py` and `analysis.py` if you are reviewing the code.
