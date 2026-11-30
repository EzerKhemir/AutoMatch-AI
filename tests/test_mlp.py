"""MLP checks use actual training observations; never rescore held-out test."""
from pathlib import Path
import hashlib
import json
import joblib
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupKFold
from mlp_experiment import (load_reference, make_mlp_preprocessor, train_epochs, read_json, sha)
from preprocessing import FEATURES, NUMERIC, LABELS, feature_matrix, make_target, fit_thresholds
from evaluate import metrics

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def reference():
    return load_reference(ROOT)


@pytest.fixture(scope='module')
def mlp_result():
    path = ROOT / 'reports/results/mlp_metrics.json'
    if not path.exists():
        pytest.skip('MLP experiment not yet available')
    return read_json(path)


def test_reference_split_and_targets_exact(reference):
    data, train, test, groups, thresholds, rf, path = reference
    split = read_json(path.parent / 'split.json')
    assert train.tolist() == split['training_indices']
    assert test.tolist() == split['test_indices']
    assert len(train) == 77705 and len(test) == 20006
    assert not set(groups.iloc[train]).intersection(groups.iloc[test])
    assert thresholds.tolist() == split['thresholds_gbp'] == [11000.0, 18000.0]


def test_mlp_scaling_sparse_encoding_and_no_target(reference):
    data, train, *_ = reference
    X = feature_matrix(data.iloc[train[:500]])
    X.iloc[0, X.columns.get_loc('brand')] = np.nan
    pre = make_mlp_preprocessor()
    transformed = pre.fit_transform(X)
    assert sparse.isspmatrix_csr(transformed)
    assert transformed.dtype == np.float32 and np.isfinite(transformed.data).all()
    columns = pre.named_steps['columns']
    assert list(pre.feature_names_in_) == FEATURES
    assert not any('price' in name or 'source_' in name for name in pre.get_feature_names_out())
    numeric = columns.named_transformers_['numeric']
    fitted = numeric.named_steps['imputer'].transform(X[NUMERIC])
    np.testing.assert_allclose(numeric.named_steps['scaler'].mean_, fitted.mean(axis=0))
    expected_medians = np.nanmedian(X[NUMERIC].to_numpy(), axis=0)
    np.testing.assert_allclose(numeric.named_steps['imputer'].statistics_, expected_medians)
    means = numeric.named_steps['scaler'].mean_.copy()
    scales = numeric.named_steps['scaler'].scale_.copy()
    unknown = X.head(2).copy()
    unknown['brand'] = ['__INCONNU_TEST__', np.nan]
    unknown['mileage'] = 99999999
    encoded = pre.transform(unknown)
    assert encoded.shape[1] == transformed.shape[1]
    np.testing.assert_array_equal(means, numeric.named_steps['scaler'].mean_)
    np.testing.assert_array_equal(scales, numeric.named_steps['scaler'].scale_)
    categories = columns.named_transformers_['categorical'].named_steps['onehot'].categories_[0]
    assert '__INCONNU_TEST__' not in categories and '__MANQUANT__' in categories


def test_group_validation_patience_and_checkpoint(reference, monkeypatch):
    import mlp_experiment as module
    data, train, _, _, thresholds, *_ = reference
    sample = data.iloc[train[:500]]
    X = make_mlp_preprocessor().fit_transform(feature_matrix(sample))
    y = make_target(sample.price, thresholds)
    monkeypatch.setattr(module, 'PATIENCE', 2)
    monkeypatch.setattr(module, 'MIN_EPOCHS', 2)
    monkeypatch.setattr(module, 'f1_score', lambda *args, **kwargs: 0.5)
    model, log = train_epochs(X, y, (32,), validation=(X, y), epochs=8)
    assert log['epochs_executed'] == 3
    assert log['selected_epoch'] == 1
    assert log['stopping_reason'] == 'validation_patience_reached'
    assert not log['convergence_proven']


def test_small_mlp_reproducibility_and_reload(reference, tmp_path):
    data, train, _, _, thresholds, *_ = reference
    sample = data.iloc[train].sample(500, random_state=42)
    X = feature_matrix(sample)
    pre = make_mlp_preprocessor()
    encoded = pre.fit_transform(X)
    y = make_target(sample.price, thresholds)
    a, _ = train_epochs(encoded, y, (32,), epochs=2)
    b, _ = train_epochs(encoded, y, (32,), epochs=2)
    np.testing.assert_array_equal(a.predict(encoded), b.predict(encoded))
    pipeline = Pipeline([('preprocessing', pre), ('classifier', a)])
    path = tmp_path / 'unit_mlp.joblib'
    joblib.dump(pipeline, path)
    loaded = joblib.load(path)
    np.testing.assert_array_equal(pipeline.predict(X.head(20)), loaded.predict(X.head(20)))
    np.testing.assert_allclose(pipeline.predict_proba(X.head(20)), loaded.predict_proba(X.head(20)), rtol=0, atol=0)
    assert set(loaded.classes_) == set(LABELS)


def test_mlp_saved_observations_and_metrics(reference, mlp_result):
    data, train, test, _, thresholds, rf, path = reference
    r = mlp_result
    folder = ROOT / Path(r['result_path']).parent
    alignment = read_json(folder / 'observation_alignment.json')
    assert alignment['split_file_sha256'] == sha(path.parent / 'split.json')
    assert alignment['train_indices_sha256'] == hashlib.sha256(np.asarray(train, dtype='<i8').tobytes()).hexdigest()
    assert alignment['test_indices_sha256'] == hashlib.sha256(np.asarray(test, dtype='<i8').tobytes()).hexdigest()
    assert r['thresholds_gbp'] == thresholds.tolist()
    mlp_predictions = pd.read_csv(folder / 'test_predictions.csv')
    rf_predictions = pd.read_csv(path.parent / 'test_predictions.csv')
    pd.testing.assert_frame_equal(mlp_predictions[['source_file', 'source_row', 'actual']],
                                  rf_predictions[['source_file', 'source_row', 'actual']])
    assert metrics(mlp_predictions.actual, mlp_predictions.predicted) == r['metrics']
    assert r['comparison']['RandomForestClassifier'] == rf['random_forest']
    assert r['comparison']['DummyClassifier'] == rf['baseline']
    assert r['class_order'] == LABELS and r['test_predict_calls'] == 1


def test_mlp_cv_folds_thresholds_and_epoch_selection(reference, mlp_result):
    data, train, _, groups, _, rf, _ = reference
    training = data.iloc[train].reset_index(drop=True)
    folds = list(GroupKFold(3).split(training, groups=groups.iloc[train].reset_index(drop=True)))
    cv = mlp_result['cross_validation']
    for candidate in cv['candidates']:
        for record, (fit, valid) in zip(candidate['folds'], folds):
            assert record['thresholds_gbp'] == fit_thresholds(training.price.iloc[fit]).tolist()
            assert record['group_overlap'] == 0
            assert record['validation_indices_sha256'] == hashlib.sha256(np.asarray(valid, dtype='<i8').tobytes()).hexdigest()
            assert record['training_indices_sha256'] == hashlib.sha256(np.asarray(fit, dtype='<i8').tobytes()).hexdigest()
    selected = cv['candidates'][cv['best_candidate_index']]
    assert cv['selected_architecture'] == selected['architecture']
    assert selected['mean_macro_f1'] == max(c['mean_macro_f1'] for c in cv['candidates'])
    assert cv['final_epochs'] == int(np.ceil(np.median([f['training']['selected_epoch'] for f in selected['folds']])))
    assert mlp_result['training']['epochs_executed'] == cv['final_epochs']


def test_final_mlp_pipeline_and_preservation(reference, mlp_result):
    data, train, *_ = reference
    r = mlp_result
    folder = ROOT / Path(r['result_path']).parent
    for path, expected in read_json(folder / 'artifact_manifest.json').items():
        assert sha(ROOT / path) == expected
    for path, expected in r['preserved_mission003_hashes'].items():
        assert sha(ROOT / path) == expected
    pipeline = joblib.load(ROOT / 'models/mlp.joblib')
    reloaded = joblib.load(folder / 'mlp.joblib')
    assert isinstance(pipeline, Pipeline)
    assert pipeline.automatch_metadata_['thresholds_gbp'] == r['thresholds_gbp']
    assert pipeline.automatch_metadata_['run_id'] == r['run_id']
    assert list(pipeline.feature_names_in_) == FEATURES
    X = feature_matrix(data.iloc[train[:30]])
    prediction = pipeline.predict(X)
    assert set(prediction).issubset(LABELS)
    np.testing.assert_array_equal(prediction, pipeline.predict(X))
    np.testing.assert_array_equal(prediction, reloaded.predict(X))
    probabilities = pipeline.predict_proba(X)
    assert probabilities.shape == (30, 3)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-6)
    np.testing.assert_allclose(probabilities, reloaded.predict_proba(X), rtol=0, atol=0)
