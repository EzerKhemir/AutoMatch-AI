# Dataset Validation

## Project and problem

**AutoMatch AI: supervised classification of used-car price segments and transparent vehicle recommendation.**
The classification task predicts `price_category`; recommendation applies independent constraints and weighted content scores to real listings.

## Source, license and provenance

Dataset: [100,000 UK Used Car Dataset](https://www.kaggle.com/datasets/adityadesai13/used-car-dataset-ford-and-mercedes), published by Aditya (`adityadesai13`), version 3.
Publisher update: July 4, 2020. Download date: November 29, 2026, through the official public API without authentication.
The preserved publisher response declares **CC0: Public Domain**. [CC0](https://creativecommons.org/publicdomain/zero/1.0/) permits copying, adaptation and redistribution to the extent of the waived rights.
This records the publisher's declaration rather than an independent rights investigation of the original scraping.
The source is attributed even where attribution is not a CC0 condition.

`data/provenance.json` records the archive checksum and download method. `data/kaggle_details.json` and `data/kaggle_metadata.json` preserve publisher metadata.
`data/audit_summary.json` contains file-level SHA-256 values and the complete scientific audit.

## Data type and observations

These are tabular historical UK used-car advertisements, not completed transactions or live offers.
The 13 CSVs contain 118,150 rows including overlapping variants; that sum is not a count of distinct vehicles.
The nine manufacturer files yield **99,187 rows**, **nine brands** and **195 brand-model combinations**.
The files `focus.csv`, `cclass.csv`, `unclean focus.csv` and `unclean cclass.csv` are audited separately and excluded from the manufacturer merge because their independence is not established.
No complete listing identifier supports an exact count of unique physical vehicles.

Each included source has nine original columns. Adding `brand` gives ten vehicle attributes; `source_file` and `source_row` bring the merged schema to twelve columns.

| Variable | Observed type | Role |
|---|---|---|
| `model` | string | Candidate classifier input |
| `year` | int64 | Candidate classifier input |
| `price` | int64 | Target construction and recommendation budget only |
| `transmission` | string | Candidate classifier input and hard recommendation constraint |
| `mileage` | int64 | Candidate classifier input and preference criterion |
| `fuelType` | string | Candidate classifier input and hard recommendation constraint |
| `tax` | int64 | Candidate classifier input |
| `mpg` | float64 | Candidate classifier input; conservatively screened for recommendation scoring |
| `engineSize` | float64 | Candidate classifier input |
| `brand` | string | Candidate classifier input, inferred from source filename |
| `source_file` | string | Provenance, excluded from classifier inputs |
| `source_row` | int64 | Provenance, excluded from classifier inputs |

Pandas string representations can differ across versions. Available models are listed by brand in the notebook and audit JSON.
The publisher explicitly describes MPG and road tax. GBP for price/tax, miles for mileage, litres for displacement and imperial MPG follow the UK context; a complete unit dictionary is not provided.
Hyundai's original `tax(£)` heading supports the currency interpretation for that column. No currency, mileage or fuel-consumption conversion is applied.

## Verified cleaning and target construction

The raw manufacturer merge has no missing cells, but contains **1,475 excess exact duplicates**, one year **2060**, and **273 zero-displacement entries**.
The original files remain unchanged. In-memory merging trims model whitespace, renames Hyundai's `tax(£)` to `tax`, and adds brand and provenance.
`hyundi` is interpreted as Hyundai and `merc` as Mercedes.

Removing exact duplicates and the impossible year leaves **97,711 listings**. The remaining **268 zero-displacement values** become missing; electric listings are retained.
Other statistical extremes are not automatically removed. Numerical medians and categorical missing-value handling are fitted only on training data, independently inside each validation fold.
The cleaned CSV is versioned separately from the original files.

The fixed group split contains **77,705 training** and **20,006 test** rows. Groups share brand, model, year, transmission, fuel type and displacement, with no train/test overlap.
Training-price quantiles **0.33 and 0.67**, using linear interpolation, give **GBP 11,000** and **GBP 18,000**.
These exact quantile levels supersede the early candidate thirds without using test prices to choose boundaries.
Original labels remain `Économique` (Economy), `Intermédiaire` (Mid-range) and `Premium`.
The lower segment includes the low boundary; the middle segment includes the high boundary. Equal prices and distribution shift prevent guaranteed class balance.

`price`, its derived values and provenance are excluded from the classifier inputs. Price remains an observed hard constraint in recommendation; it is not passed to either classifier.
Cross-validation refits thresholds and preprocessing using each training fold. The final test is not used for hyperparameter selection.

## Models and justification

**RandomForestClassifier**, compared with **DummyClassifier**, models nonlinear relationships and interactions after categorical encoding.
The selected forest has 80 trees, depth 24 and minimum leaf size 1; three configurations were compared using three grouped folds.
The extension uses **MLPClassifier** with numerical scaling, sparse one-hot encoding, hidden layers (128, 64), ReLU and Adam.
The network architecture and 23 final epochs are selected through grouped training-only validation.

Macro F1, macro precision/recall, accuracy, per-class reports and confusion matrices are recorded from actual predictions.
Test macro F1 is **0.850489358946826** for the forest and **0.852586358627695** for the MLP; the baseline scores **0.16772037459628644**.
The small difference does not establish general or statistically significant superiority.
Regression would more directly estimate continuous price, but would not alone fulfil the chosen classification task. Fuel or transmission classification would answer different questions; the price-segment target is retained.

## Scientific limitations

A price segment is a conventional discretization that loses continuous information; it does not measure safety, quality or the best car for an individual.
Historical UK data cannot establish current French prices. Asking prices differ from transactions, brands are selectively represented, and dates for individual listings are unavailable.
Vehicle age in the EDA is approximated relative to 2020, not the current year. Homologated MPG is not guaranteed real-world consumption.
Missing or zero displacement can represent unknown coding or electric powertrains. Statistical outliers alone are not proof of error.
Approximate groups reduce leakage but cannot guarantee that near-duplicates with inconsistent specifications remain together.
There are no reliable labels for mechanical condition, maintenance, comfort, safety or family suitability.
The full-data EDA preceded the split; later model selection must not optimize against known test outcomes. A fresh external test would strengthen future generalization claims.
Recommendation weights and conservative MPG rules are heuristic, not learned from user satisfaction. All recommendations remain traceable historical listings.
