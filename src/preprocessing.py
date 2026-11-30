"""Deterministic cleaning, group split and train-fitted target/preprocessing."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

FEATURES = ['brand', 'model', 'year', 'mileage', 'fuelType', 'transmission', 'engineSize', 'mpg', 'tax']
NUMERIC = ['year', 'mileage', 'engineSize', 'mpg', 'tax']
CATEGORICAL = ['brand', 'model', 'fuelType', 'transmission']
EXACT_KEY = ['brand', 'model', 'year', 'price', 'transmission', 'mileage', 'fuelType', 'tax', 'mpg', 'engineSize']
GROUP_KEY = ['brand', 'model', 'year', 'transmission', 'fuelType', 'engineSize']
LABELS = ['Économique', 'Intermédiaire', 'Premium']
SEED = 42


def clean_data(raw):
    """Never mutate input; keep outliers and electric rows, with a row-level log."""
    data = raw.copy()
    log = {'input_rows': len(data), 'operations': [], 'removed_rows': []}
    for name, mask in [
        ('exact_duplicates_keep_first', data.duplicated(EXACT_KEY)),
    ]:
        log['operations'].append({'rule': name, 'rows': int(mask.sum())})
        log['removed_rows'].extend(data.loc[mask, ['source_file', 'source_row']].assign(reason=name).to_dict('records'))
        data = data.loc[~mask].copy()
    invalid = (~data.year.between(1886, 2020)) | (data.price <= 0) | (data.mileage < 0)
    log['operations'].append({'rule': 'exclude_year_outside_1886_2020_or_nonpositive_price_or_negative_mileage', 'rows': int(invalid.sum())})
    log['removed_rows'].extend(data.loc[invalid, ['source_file', 'source_row']].assign(reason='invalid_year_price_or_mileage').to_dict('records'))
    data = data.loc[~invalid].copy()
    zero = data.engineSize.eq(0)
    log['zero_engine_by_fuel_after_dedup'] = data.loc[zero, 'fuelType'].value_counts().to_dict()
    log['zero_engine_examples'] = data.loc[zero & data.fuelType.eq('Electric'), EXACT_KEY + ['source_file', 'source_row']].to_dict('records')
    log['operations'].append({'rule': 'zero_engine_to_missing_keep_vehicle_including_electric', 'rows': int(zero.sum())})
    # No reliable source dictionary distinguishes structural electric zeros from unknowns.
    data['engineSize'] = data.engineSize.astype(float).mask(zero)
    for col in NUMERIC:
        mask = data[col].lt(0)
        if col == 'mpg':
            mask |= data[col].eq(0)
        log['operations'].append({'rule': f'{col}_negative_or_zero_mpg_to_missing', 'rows': int(mask.sum())})
        if mask.any():
            data[col] = data[col].astype(float).mask(mask)
    for col in CATEGORICAL:
        data[col] = data[col].astype(object).where(data[col].notna(), np.nan)
        data[col] = data[col].replace(r'^\s*$', np.nan, regex=True)
    log['suspicious_kept'] = {
        'engine_above_8_litres': int(data.engineSize.gt(8).sum()),
        'mpg_below_5_or_above_200': int((data.mpg.lt(5) | data.mpg.gt(200)).sum()),
        'mileage_above_300000': int(data.mileage.gt(300000).sum()),
    }
    log['numeric_ranges'] = data[NUMERIC + ['price']].agg(['min', 'max']).to_dict()
    log['missing_after_cleaning'] = data[FEATURES].isna().sum().to_dict()
    log['output_rows'] = len(data)
    return data.reset_index(drop=True), log


def feature_matrix(data):
    """An explicit allowlist excludes price, target and provenance regardless of extras."""
    return data.loc[:, FEATURES].copy()


def groups_for(data):
    # JSON tokens avoid delimiter collisions; unknown displacement shares a group.
    import json
    return pd.Series([
        json.dumps([None if pd.isna(x) else x for x in row], ensure_ascii=False)
        for row in data[GROUP_KEY].itertuples(index=False, name=None)
    ], index=data.index, name='group')


def split_data(data, seed=SEED):
    groups = groups_for(data)
    train, test = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=seed).split(data, groups=groups))
    assert not set(groups.iloc[train]).intersection(groups.iloc[test])
    return train, test, groups


def fit_thresholds(training_prices):
    prices = np.asarray(training_prices, dtype=float)
    if not np.isfinite(prices).all() or np.any(prices <= 0):
        raise ValueError('Prices must be finite and positive')
    thresholds = np.quantile(prices, [.33, .67], method='linear')
    if thresholds[0] >= thresholds[1]:
        raise ValueError('Degenerate price quantiles')
    return thresholds


def make_target(prices, thresholds):
    # Lower segment includes equality at each boundary.
    return np.asarray(LABELS)[np.searchsorted(np.asarray(thresholds), np.asarray(prices), side='left')]


def make_preprocessor():
    return ColumnTransformer([
        ('numeric', SimpleImputer(strategy='median', add_indicator=True, keep_empty_features=True), NUMERIC),
        ('categorical', Pipeline([
            ('imputer', SimpleImputer(strategy='constant', fill_value='__MANQUANT__', keep_empty_features=True)),
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=True)),
        ]), CATEGORICAL),
    ], remainder='drop', sparse_threshold=1.0)
