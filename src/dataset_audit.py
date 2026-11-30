"""Read-only audit of the original Kaggle CSVs; no model fitting."""
from pathlib import Path
import hashlib
import json
import pandas as pd

BRANDS = {'audi': 'Audi', 'bmw': 'BMW', 'ford': 'Ford', 'hyundi': 'Hyundai',
          'merc': 'Mercedes', 'skoda': 'Skoda', 'toyota': 'Toyota',
          'vauxhall': 'Vauxhall', 'vw': 'Volkswagen'}
FEATURES = ['brand', 'model', 'year', 'mileage', 'fuelType', 'transmission',
            'engineSize', 'mpg', 'tax']
REFERENCE_YEAR = 2020  # Publication year, not an observed listing date.

def load_data(root):
    root = Path(root)
    frames, inventory = [], []
    for path in sorted((root / 'data/raw').glob('*.csv')):
        raw = pd.read_csv(path)
        inventory.append({'file': path.name, 'rows': len(raw), 'columns': list(raw.columns),
                          'dtypes': raw.dtypes.astype(str).to_dict(),
                          'missing': raw.isna().sum().to_dict(),
                          'exact_duplicates': int(raw.duplicated().sum()),
                          'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                          'included': path.stem in BRANDS})
        if path.stem in BRANDS:
            frame = raw.rename(columns={'tax(£)': 'tax'}).copy()
            frame['model'] = frame['model'].str.strip()
            frame['brand'] = BRANDS[path.stem]
            frame['source_file'] = path.name
            frame['source_row'] = range(2, len(frame) + 2)
            frames.append(frame)
    if len(frames) != len(BRANDS):
        raise ValueError('Expected all nine manufacturer CSVs')
    data = pd.concat(frames, ignore_index=True)
    assert len(data) == sum(i['rows'] for i in inventory if i['included'])
    assert set(FEATURES + ['price']).issubset(data.columns)
    return data, inventory

def audit(data, inventory):
    numeric = ['price', 'year', 'mileage', 'engineSize', 'mpg', 'tax']
    rules = {'price_nonpositive': data.price <= 0,
             'year_outside_1886_2020': ~data.year.between(1886, REFERENCE_YEAR),
             'mileage_negative': data.mileage < 0,
             'engineSize_nonpositive': data.engineSize <= 0,
             'mpg_nonpositive': data.mpg <= 0, 'tax_negative': data.tax < 0}
    exact_key = ['brand', 'model', 'year', 'price', 'transmission', 'mileage',
                 'fuelType', 'tax', 'mpg', 'engineSize']
    potential_key = ['brand', 'model', 'year', 'transmission', 'fuelType', 'engineSize']
    near = data.assign(mileage_bucket=(data.mileage // 1000))
    near_key = potential_key + ['mileage_bucket']
    return {'inventory': inventory, 'rows_all_csv': sum(i['rows'] for i in inventory),
            'rows': len(data), 'columns': list(data.columns),
            'dtypes': data.dtypes.astype(str).to_dict(),
            'missing': data.isna().sum().to_dict(),
            'exact_duplicate_excess': int(data.duplicated(exact_key).sum()),
            'potential_duplicate_excess': int(data.duplicated(potential_key).sum()),
            'potential_duplicate_rows': int(data.duplicated(potential_key, keep=False).sum()),
            'near_duplicate_excess_1000_miles': int(near.duplicated(near_key).sum()),
            'invalid_flags': {k: int(v.sum()) for k, v in rules.items()},
            'descriptive': data[numeric].describe().to_dict(),
            'brands': data.brand.value_counts().to_dict(),
            'models': sorted(data.model.dropna().unique().tolist()),
            'brand_model_count': len(data[['brand', 'model']].drop_duplicates()),
            'fuel_types': data.fuelType.value_counts(dropna=False).to_dict(),
            'transmissions': data.transmission.value_counts(dropna=False).to_dict(),
            'age_2020': (REFERENCE_YEAR - data.year).describe().to_dict(),
            'correlations': data[['price', 'mileage', 'year']].corr().to_dict(),
            'brand_median_prices': data.groupby('brand').price.median().to_dict()}

def save_audit(root, result):
    path = Path(root) / 'data/audit_summary.json'
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
