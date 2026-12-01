# AutoMatch

Supervised classification of used-car price segments and transparent recommendations from real historical UK vehicle listings. The project uses Scikit-learn and a command-line interface. A local, read-only dashboard is included for exploration; no public website is deployed.

## Dataset and provenance

Source: [100,000 UK Used Car Dataset](https://www.kaggle.com/datasets/adityadesai13/used-car-dataset-ford-and-mercedes), published by **Aditya (`adityadesai13`)**, version 3, updated July 4, 2020 and downloaded November 29, 2026.
The publisher declares **CC0: Public Domain** ([CC0 reference](https://creativecommons.org/publicdomain/zero/1.0/)). This attribution also covers the derived data; it does not automatically license the project source code.
Publisher metadata and provenance are retained in `data/kaggle_metadata.json`, `data/kaggle_details.json` and `data/provenance.json`.

The nine manufacturer files contain 99,187 rows, nine brands and 195 brand-model combinations. Additional Focus and C-Class variants are inspected separately to avoid double counting.
The cleaned catalogue contains **97,711 listings** after removing 1,475 excess exact duplicates and one impossible manufacturing year (2060). The remaining 268 zero-displacement values are treated as missing without discarding electric vehicles.
The scientific inventory, missing-value assessment and CSV checksums are in `data/audit_summary.json`.

Prices are interpreted as GBP, mileage as miles, displacement as litres and MPG as UK imperial MPG. The publisher does not provide a complete unit dictionary; no currency or distance conversion is performed.
These are historical asking prices, not completed transactions or currently available offers.

## Features and classification target

Classifier inputs are `brand`, `model`, `year`, `mileage`, `fuelType`, `transmission`, `engineSize`, `mpg` and `tax`.
`price`, price-derived values and listing provenance are excluded from the feature matrix.
Training-price quantiles 0.33 and 0.67 define the original class labels:

- **`Économique` (Economy):** price at or below GBP 11,000;
- **`Intermédiaire` (Mid-range):** above GBP 11,000 and at or below GBP 18,000;
- **`Premium`:** above GBP 18,000.

The target describes the advertised price segment, not vehicle quality or suitability for a particular driver. Original class labels and dataset column names are intentionally unchanged.

## Random Forest and neural network

A reproducible group split (seed 42) gives **77,705 training rows** and **20,006 test rows**, with no shared groups.
Groups share brand, model, year, transmission, fuel type and displacement. Without reliable listing identifiers, this remains an approximation of related vehicles.

- **DummyClassifier:** majority-class baseline.
- **RandomForestClassifier:** imputation and one-hot encoding; 80 trees, maximum depth 24 and minimum leaf size 1, selected from three configurations using three grouped folds.
- **MLPClassifier:** imputation, numerical StandardScaler and sparse float32 one-hot features; hidden layers (128, 64), ReLU, Adam, alpha 0.0001, batches of 256, initial learning rate 0.001, seed 42 and 23 final training epochs.

Both searches use the same grouped training folds. Preprocessing and class boundaries are fitted within each training fold.
The MLP uses group-aware validation for architecture and epoch selection; the held-out test is not used for tuning.

| Model | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|
| DummyClassifier | 0.336149 | 0.112050 | 0.333333 | 0.167720 |
| Random Forest | 0.853094 | 0.849887 | 0.851529 | 0.850489 |
| MLP | 0.857443 | 0.853288 | 0.857018 | 0.852586 |

Displayed values are rounded. The JSON results retain full precision, per-class reports, confusion matrices, parameters and measured timings.
The small MLP advantage does not establish general or statistically significant superiority.

## Installation and original data acquisition

Verified environment: **Windows and Python 3.14**. Exact dependency versions are in `requirements.txt`.
Run these PowerShell commands from the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The cleaned CSV and trained models are included. Original Kaggle files are not published and are required for full EDA and verification:

```powershell
New-Item -ItemType Directory -Path data/raw -Force
Invoke-WebRequest -Uri 'https://www.kaggle.com/api/v1/datasets/download/adityadesai13/used-car-dataset-ford-and-mercedes' -OutFile 'data/raw/kaggle_dataset.zip'
Expand-Archive -LiteralPath data/raw/kaggle_dataset.zip -DestinationPath data/raw
Get-FileHash -LiteralPath data/raw/kaggle_dataset.zip -Algorithm SHA256
```

Expected archive SHA-256: `1f1b849d2bf44d084cbc1306477cfec878d7b713dc38db93dcffbea86f9371f5`.
All 13 CSVs must be directly inside `data/raw/`. If authentication is required, sign in on Kaggle and download through its website; never publish credentials.
Do not silently substitute a different dataset version for the archived experiment.

## Recommendation engine

```powershell
.\.venv\Scripts\python.exe src/recommend_cli.py --budget 8000 --fuel Petrol --transmission Manual --min-year 2014 --max-mileage 65000 --priority "Budget économique"
.\.venv\Scripts\python.exe src/recommend_cli.py --demo --model both
```

Provided budget, fuel, transmission, minimum year and maximum mileage are strict constraints.
Fuel values are Petrol, Diesel, Hybrid, Electric and Other; transmission values are Manual, Automatic, Semi-Auto and Other.
The existing CLI priority labels remain unchanged: `Économie de carburant`, `Faible kilométrage`, `Véhicule récent`, `Budget économique` and `Équilibré`.

The match score is `100 × sum(weight × normalized component)`, using catalogue-wide min-max normalization, reversed for price and mileage.
The main priority receives weight 0.7 and each remaining component 0.1; balanced ranking assigns 0.25 to each.
Missing or non-comparable values receive a disclosed neutral contribution of 0.5. MPG is scored only for Petrol/Diesel between 5 and 200, a conservative heuristic rather than a validated engineering rule.

Up to five actual listings are returned with source references, score components and French user-facing explanations.
Diversity selects the highest-ranked representative per specification group, then one listing per brand-model. Alternatives remain available through `--no-diversity --top 20` or `RecommendationEngine.alternatives()`.
No constraint is relaxed for an empty result. Optional predicted segments (`--model random_forest`, `mlp` or `both`) never change ranking or budget eligibility.

## Local dashboard (optional)

A read-only dashboard presents the published metrics and reproduces the deterministic recommendation ranking in the browser. It is not deployed, adds no scientific result and requires no additional dependency:

```powershell
.\.venv\Scripts\python.exe dashboard/server.py --port 8000
```

Open `http://127.0.0.1:8000/`. The server uses the Python standard library only and exposes the dashboard assets, the cleaned catalogue and the published result artefacts. Model files are not loaded and nothing is written. The live recommender recomputes the documented score, diversity rules and French explanations from `data/processed/mission003_20261129T195903294550Z_cleaned.csv`; predicted price segments are shown only for the three precomputed Mission 005 profiles.

## Reproducibility

The dated directories are stable scientific provenance identifiers, not development reports:

- `reports/results/mission003_20261129T195903294550Z/`: cleaning, split, cross-validation, baseline/forest metrics and recorded predictions;
- `reports/results/mission004_20261129T202527903537Z/` and `reports/results/mlp_metrics.json`: MLP configuration, loss histories, validation and predictions on the same test;
- `reports/results/mission005_20261129T205320449536Z/recommendation_demo.json`: three real preference profiles, scores and explanations.

Numerical results, model binaries and prediction files are preserved. Public checksum metadata reflects the published documents and files, without depending on private records.
The only source adaptations for publication remove private-document requirements from run-preservation bookkeeping; training and ranking logic are unchanged.
The notebook's explanatory Markdown is in English. Original dataset names, class labels, source identifiers, French UI text and scientific figures remain unchanged.
`.gitattributes` prevents automatic line-ending conversion that would invalidate checksums. Full execution has been verified under Windows; changing platform or dependencies may invalidate an environment fingerprint.

The project intentionally contains **no `.gitignore`**. Run tests and the notebook in a separate validation copy so generated data, logs and caches cannot enter the publication directory:

```powershell
python tools/publication.py export --destination ../AutoMatch-AI-validation
```

Download the original data and create an environment inside that validation copy, then run:

```powershell
.\.venv\Scripts\python.exe src/run_tests.py
.\.venv\Scripts\python.exe src/execute_eda.py
```

The tests verify groups, training-only thresholds, encoding, serialization, recorded metrics, filtering, ranking, diversity and inference.
Small temporary fits in unit tests do not replace the published models. With identical data and environment, the notebook reuses verified results instead of retraining or reevaluating the test.

## Safe future updates without an ignore file

1. Edit only approved publication files, keeping Markdown documentation in English. Keep raw data, environments, credentials and working notes outside the publication tree.
2. Build a new validation copy with `python tools/publication.py export --destination <new-empty-directory>`. Test there, never inside the publication tree.
3. Review the exact paths in `publication_allowlist.json`. Adding a file requires explicitly approving that path; directory wildcards are not supported.
4. Run `python tools/publication.py audit`. It rejects extra files, private filenames, missing files, symlinks, any `.gitignore` and invalid scientific artifact checksums.
5. In an initialized publication repository, run `python tools/publication.py stage`. This stages only the explicit allowlist and checks the resulting index.
6. Review `git diff --cached`, commit with an appropriate message and push normally. Never force-push or use unrestricted `git add .`.

Do not generate new metrics or rewrite checksums to conceal modified scientific inputs. A real experiment change requires a new, documented result and validation.

## Academic limitations

The dataset covers selected brands in the historical UK market. Asking prices, incomplete unit documentation, approximate vehicle groups and arbitrary price quantiles limit interpretation.
The exploratory analysis preceded the split, and test outcomes were already known before the sequential MLP comparison. One seed and split, different tuning budgets and non-simultaneous timings are not an exhaustive benchmark.
No optimizer warning does not prove neural-network convergence. Recommendation weights lack user-relevance validation; comfort, safety, reliability and family suitability are not learned.
No listing is represented as a current offer, and no website is deployed.
