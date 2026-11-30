"""Unit checks use real CSV samples; deliberate mutations exercise error cases only."""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from preprocessing import (FEATURES, EXACT_KEY, GROUP_KEY, LABELS, clean_data, feature_matrix,
                           split_data, fit_thresholds, make_target, make_preprocessor)
from train import make_pipeline


def test_cleaning_counts_and_raw_unchanged(raw):
    original = raw.copy(deep=True)
    cleaned, log = clean_data(raw)
    pd.testing.assert_frame_equal(raw, original)
    assert len(cleaned) == 97711
    assert log['operations'][0]['rows'] == 1475
    assert log['operations'][1]['rows'] == 1
    assert log['operations'][2]['rows'] == 268
    assert not cleaned.duplicated(EXACT_KEY).any()
    assert cleaned.year.between(1886, 2020).all()


def test_electric_rows_retained_and_unknown_displacement(raw):
    cleaned, log = clean_data(raw)
    assert log['zero_engine_by_fuel_after_dedup']['Electric'] == 2
    ids = {(x['source_file'], x['source_row']) for x in log['zero_engine_examples']}
    electric = cleaned.loc[[tuple(x) in ids for x in cleaned[['source_file', 'source_row']].to_numpy()]]
    assert len(electric) == 2
    assert electric.engineSize.isna().all()


def test_price_and_identifiers_cannot_enter_features(cleaned):
    data = cleaned.head(20).assign(price_category='Premium', price_squared=lambda x: x.price**2, row_id='id')
    X = feature_matrix(data)
    assert list(X.columns) == FEATURES
    assert not {'price', 'price_category', 'price_squared', 'source_file', 'source_row', 'row_id'} & set(X)
    prep = make_preprocessor().fit(X)
    assert not any('price' in s or 'source_' in s for s in prep.get_feature_names_out())


def test_split_is_disjoint_and_reproducible(cleaned):
    train, test, groups = split_data(cleaned)
    repeat_train, repeat_test, _ = split_data(cleaned)
    assert set(train).isdisjoint(test)
    assert len(train) + len(test) == len(cleaned)
    assert set(groups.iloc[train]).isdisjoint(groups.iloc[test])
    np.testing.assert_array_equal(train, repeat_train)
    np.testing.assert_array_equal(test, repeat_test)


def test_group_identity_does_not_depend_on_target(cleaned):
    from preprocessing import groups_for
    pair = pd.concat([cleaned.head(1)] * 2, ignore_index=True)
    pair.loc[1, ['price', 'mileage', 'tax', 'mpg']] = [999999, 1, 0, 1]
    assert groups_for(pair).nunique() == 1
    assert 'price' not in GROUP_KEY


def test_thresholds_use_training_only_and_boundaries(cleaned):
    train, test, _ = split_data(cleaned)
    prices = cleaned.price.copy()
    thresholds = fit_thresholds(prices.iloc[train])
    prices.iloc[test] = 99999999
    np.testing.assert_array_equal(thresholds, fit_thresholds(prices.iloc[train]))
    np.testing.assert_allclose(thresholds, np.quantile(cleaned.price.iloc[train], [.33, .67], method='linear'))
    assert make_target([thresholds[0], thresholds[0]+.01, thresholds[1], thresholds[1]+.01], thresholds).tolist() == [LABELS[0], LABELS[1], LABELS[1], LABELS[2]]


def test_imputer_fits_training_only(cleaned):
    X = feature_matrix(cleaned.head(100))
    X.loc[X.index[:5], 'engineSize'] = np.nan
    prep = make_preprocessor().fit(X)
    expected = np.nanmedian(X[['year', 'mileage', 'engineSize', 'mpg', 'tax']].to_numpy(), axis=0)
    np.testing.assert_allclose(prep.named_transformers_['numeric'].statistics_, expected)
    original = prep.named_transformers_['numeric'].statistics_.copy()
    unseen = X.tail(3).copy()
    unseen['mileage'] = 99999999
    prep.transform(unseen)
    np.testing.assert_array_equal(original, prep.named_transformers_['numeric'].statistics_)


def test_unknown_and_missing_categories_encode_without_refit(cleaned):
    X = feature_matrix(cleaned.head(100))
    X.loc[X.index[0], 'brand'] = np.nan
    prep = make_preprocessor().fit(X)
    unseen = X.tail(2).copy()
    unseen['brand'] = ['__UNSEEN_TEST_ONLY__', np.nan]
    unseen['engineSize'] = np.nan
    encoded = prep.transform(unseen)
    encoder = prep.named_transformers_['categorical'].named_steps['onehot']
    assert encoded.shape[0] == 2
    assert np.isfinite(encoded.data if hasattr(encoded, 'data') else encoded).all()
    assert '__UNSEEN_TEST_ONLY__' not in encoder.categories_[0]
    assert '__MANQUANT__' in encoder.categories_[0]


def test_prediction_serialization_and_small_fit_reproducibility(cleaned, tmp_path):
    # Real training-only rows; no extra held-out test evaluation.
    indices, _, _ = split_data(cleaned)
    sample = cleaned.iloc[indices].sample(180, random_state=42)
    X = feature_matrix(sample)
    y = make_target(sample.price, fit_thresholds(sample.price))
    a = make_pipeline({'max_depth': 5})
    b = make_pipeline({'max_depth': 5})
    a.set_params(classifier__n_estimators=8, classifier__n_jobs=1)
    b.set_params(classifier__n_estimators=8, classifier__n_jobs=1)
    a.fit(X, y)
    b.fit(X, y)
    pred = a.predict(X.head(10))
    assert pred.shape == (10,) and set(pred).issubset(LABELS)
    proba = a.predict_proba(X.head(10))
    np.testing.assert_allclose(proba.sum(axis=1), 1)
    np.testing.assert_array_equal(pred, b.predict(X.head(10)))
    path = tmp_path / 'unit_model.joblib'
    joblib.dump(a, path)
    np.testing.assert_array_equal(pred, joblib.load(path).predict(X.head(10)))


def test_saved_real_experiment_separation_thresholds_and_cv(cleaned, latest_result):
    root = Path(__file__).resolve().parents[1]
    r = latest_result
    run = root / Path(r['result_path']).parent
    split = json.loads((run / 'split.json').read_text(encoding='utf-8'))
    train, test, groups = split_data(cleaned)
    assert split['training_indices'] == train.tolist()
    assert split['test_indices'] == test.tolist()
    np.testing.assert_allclose(r['split']['thresholds_gbp'], fit_thresholds(cleaned.price.iloc[train]))
    assert r['test_predict_calls'] == {'baseline': 1, 'random_forest': 1}
    from sklearn.model_selection import GroupKFold
    training = cleaned.iloc[train].reset_index(drop=True)
    training_groups = groups.iloc[train].reset_index(drop=True)
    folds = list(GroupKFold(3).split(training, groups=training_groups))
    for candidate in r['cross_validation']['candidates']:
        for record, (fit, valid) in zip(candidate['folds'], folds):
            assert not set(training_groups.iloc[fit]).intersection(training_groups.iloc[valid])
            np.testing.assert_allclose(record['thresholds_gbp'], fit_thresholds(training.price.iloc[fit]))


def test_saved_predictions_metrics_and_artifact_hashes(latest_result):
    from evaluate import metrics
    import hashlib
    root = Path(__file__).resolve().parents[1]
    r = latest_result
    run = root / Path(r['result_path']).parent
    predictions = pd.read_csv(run / 'test_predictions.csv')
    for key, column in [('baseline', 'baseline_predicted'), ('random_forest', 'predicted')]:
        assert metrics(predictions.actual, predictions[column]) == r[key]
    manifest = json.loads((run / 'artifact_manifest.json').read_text(encoding='utf-8'))
    for path, expected in manifest.items():
        assert hashlib.sha256((root / path).read_bytes()).hexdigest() == expected
    artifact = joblib.load(root / 'models/random_forest.joblib')
    assert artifact['run_id'] == r['run_id']
    assert artifact['features'] == FEATURES
    assert list(artifact['pipeline'].feature_names_in_) == FEATURES
