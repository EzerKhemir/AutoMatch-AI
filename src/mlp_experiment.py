"""Sparse MLP comparison on the frozen Mission 003 observations and folds."""
from datetime import datetime, timezone
from pathlib import Path
import copy
import hashlib
import importlib.metadata
import json
import platform
import time
import warnings
import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits
from dataset_audit import load_data
from preprocessing import (FEATURES, NUMERIC, CATEGORICAL, LABELS, SEED, clean_data,
    feature_matrix, split_data, fit_thresholds, make_target)
from evaluate import metrics

ARCHITECTURES = [(32,), (64, 32), (128, 64)]
MAX_EPOCHS = 80
MIN_EPOCHS = 10
PATIENCE = 8
MIN_DELTA = 0.0001
FIXED_PARAMS = dict(activation='relu', solver='adam', alpha=0.0001,
    batch_size=256, learning_rate_init=0.001, shuffle=True, random_state=SEED,
    early_stopping=False, max_iter=MAX_EPOCHS)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def as_csr_float32(array):
    return sparse.csr_matrix(array, dtype=np.float32)


def make_mlp_preprocessor():
    columns = ColumnTransformer([
        ('numeric', Pipeline([
            ('imputer', SimpleImputer(strategy='median', add_indicator=True, keep_empty_features=True)),
            ('scaler', StandardScaler()),
        ]), NUMERIC),
        ('categorical', Pipeline([
            ('imputer', SimpleImputer(strategy='constant', fill_value='__MANQUANT__', keep_empty_features=True)),
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=True, dtype=np.float32)),
        ]), CATEGORICAL),
    ], remainder='drop', sparse_threshold=1.0)
    return Pipeline([('columns', columns), ('float32_csr', FunctionTransformer(
        as_csr_float32, accept_sparse=True, feature_names_out='one-to-one'))])


def make_mlp(architecture):
    return MLPClassifier(hidden_layer_sizes=tuple(architecture), **FIXED_PARAMS)


def load_reference(root):
    """Fail closed if data, observations, target, source code or RF results changed."""
    root = Path(root)
    paths = sorted((root / 'reports/results').glob('mission003_*/results.json'))
    if not paths:
        raise ValueError('Mission 003 results missing; cannot perform a fair comparison')
    path = paths[-1]
    result = read_json(path)
    for relative, expected in read_json(path.parent / 'artifact_manifest.json').items():
        if sha(root / relative) != expected:
            raise ValueError(f'Mission 003 artifact changed: {relative}')
    for relative, expected in result['input_hashes'].items():
        if sha(root / relative) != expected:
            raise ValueError(f'Mission 003 input changed: {relative}')
    if sha(root / 'models/random_forest.joblib') != sha(path.parent / 'random_forest.joblib'):
        raise ValueError('Public Random Forest no longer matches reference')
    data, _ = clean_data(load_data(root)[0])
    saved_cleaned = pd.read_csv(root / result['cleaned_path'])
    pd.testing.assert_frame_equal(data, saved_cleaned, check_dtype=False, check_exact=False, rtol=1e-12)
    split = read_json(path.parent / 'split.json')
    training_indices, test_indices, groups = split_data(data)
    if training_indices.tolist() != split['training_indices'] or test_indices.tolist() != split['test_indices']:
        raise ValueError('Exact split cannot be reproduced')
    thresholds = fit_thresholds(data.price.iloc[training_indices])
    if thresholds.tolist() != split['thresholds_gbp']:
        raise ValueError('Target thresholds differ from Mission 003')
    predictions = pd.read_csv(path.parent / 'test_predictions.csv')
    pd.testing.assert_frame_equal(data.iloc[test_indices][['source_file', 'source_row']].reset_index(drop=True),
                                  predictions[['source_file', 'source_row']], check_dtype=False)
    np.testing.assert_array_equal(make_target(data.price.iloc[test_indices], thresholds), predictions.actual)
    if metrics(predictions.actual, predictions.predicted) != result['random_forest']:
        raise ValueError('Saved RF metrics do not match saved predictions')
    if metrics(predictions.actual, predictions.baseline_predicted) != result['baseline']:
        raise ValueError('Saved baseline metrics do not match saved predictions')
    return data, training_indices, test_indices, groups, thresholds, result, path


def train_epochs(X, y, architecture, *, validation=None, epochs=MAX_EPOCHS, progress=None):
    """One partial_fit call = one epoch; early stopping never uses the held-out test."""
    model = make_mlp(architecture)
    best, best_epoch, best_score, stale = None, 0, -np.inf, 0
    history, warning_records = [], []
    reason = 'fixed_final_epoch_budget' if validation is None else 'epoch_cap_reached'
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            model.partial_fit(X, y, classes=np.asarray(LABELS) if epoch == 1 else None)
        warning_records.extend({'epoch': epoch, 'category': w.category.__name__, 'message': str(w.message)} for w in caught)
        record = {'epoch': epoch, 'loss': float(model.loss_)}
        if validation is not None:
            X_valid, y_valid = validation
            prediction = model.predict(X_valid)
            score = float(f1_score(y_valid, prediction, labels=LABELS, average='macro', zero_division=0))
            record['validation_macro_f1'] = score
            if score > best_score + MIN_DELTA:
                best, best_epoch, best_score = copy.deepcopy(model), epoch, score
                stale = 0
            else:
                stale += 1
        history.append(record)
        if progress:
            progress({'epoch': epoch, 'max_epochs': epochs, **record,
                      'best_epoch': best_epoch, 'best_macro_f1': None if validation is None else best_score})
        if validation is not None and epoch >= MIN_EPOCHS and stale >= PATIENCE:
            reason = 'validation_patience_reached'
            break
    selected = best if validation is not None else model
    summary = {'epochs_executed': len(history), 'selected_epoch': best_epoch if validation is not None else len(history),
               'selected_model_n_iter': int(selected.n_iter_),
               'selected_training_loss': float(selected.loss_), 'history': history,
               'warnings': warning_records, 'convergence_warnings': [w for w in warning_records if w['category'] == 'ConvergenceWarning'],
               'stopping_reason': reason, 'seconds': time.perf_counter() - started,
               'convergence_proven': False}
    return selected, summary


def experiment_identity(root, reference_path):
    root = Path(root)
    inputs = [root / 'src/mlp_experiment.py', root / 'src/mlp_figures.py', reference_path,
              reference_path.parent / 'split.json', root / 'models/random_forest.joblib']
    versions = {name: importlib.metadata.version(name) for name in ['scikit-learn', 'numpy', 'pandas', 'scipy', 'joblib', 'threadpoolctl']}
    hashes = {p.relative_to(root).as_posix(): sha(p) for p in inputs}
    identity = hashlib.sha256(json.dumps({'hashes': hashes, 'versions': versions,
        'python': platform.python_version()}, sort_keys=True).encode()).hexdigest()
    return identity, hashes, versions


def run_mlp_experiment(root):
    from mlp_figures import save_mlp_figures
    root = Path(root).resolve()
    data, train_indices, test_indices, groups, thresholds, reference, reference_path = load_reference(root)
    identity, inputs, versions = experiment_identity(root, reference_path)
    results_root = root / 'reports/results'
    for path in sorted(results_root.glob('mission004_*/results.json'), reverse=True):
        old = read_json(path)
        if old['experiment_fingerprint'] == identity:
            for relative, expected in read_json(path.parent / 'artifact_manifest.json').items():
                if sha(root / relative) != expected:
                    raise ValueError(f'MLP artifact changed: {relative}')
            if sha(root / 'models/mlp.joblib') != sha(path.parent / 'mlp.joblib'):
                raise ValueError('Published MLP does not match cached experiment')
            print('MLP vérifié réutilisé, sans entraînement ni prédiction du test :', old['run_id'])
            return old
    run_id = 'mission004_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    directory = results_root / run_id
    directory.mkdir()
    # Freeze every previous verified Mission 003 artifact/report and public RF hash.
    preserved = {p.relative_to(root).as_posix(): sha(p) for p in reference_path.parent.rglob('*') if p.is_file()}
    for name in ['models/random_forest.joblib', 'DATASET_VALIDATION.md', 'data/audit_summary.json', 'data/provenance.json', reference['cleaned_path']]:
        preserved[name] = sha(root / name)
    write_json(directory / 'preserved_mission003.json', preserved)
    training = data.iloc[train_indices].reset_index(drop=True)
    X_training = feature_matrix(training)
    train_groups = groups.iloc[train_indices].reset_index(drop=True)
    y_training = make_target(training.price, thresholds)
    folds = list(GroupKFold(n_splits=3).split(training, groups=train_groups))
    trials = [{'architecture': list(arch), 'folds': []} for arch in ARCHITECTURES]
    cv_started = time.perf_counter()
    with threadpool_limits(limits=2):
        for fold, (fit_indices, validation_indices) in enumerate(folds):
            assert not set(train_groups.iloc[fit_indices]).intersection(train_groups.iloc[validation_indices])
            fold_thresholds = fit_thresholds(training.price.iloc[fit_indices])
            prior_fold = reference['cross_validation']['candidates'][0]['folds'][fold]
            assert fold_thresholds.tolist() == prior_fold['thresholds_gbp']
            assert len(fit_indices) == prior_fold['fit_rows'] and len(validation_indices) == prior_fold['validation_rows']
            preprocessing = make_mlp_preprocessor()
            preprocessing_started = time.perf_counter()
            X_fit = preprocessing.fit_transform(X_training.iloc[fit_indices])
            X_validation = preprocessing.transform(X_training.iloc[validation_indices])
            preprocessing_seconds = time.perf_counter() - preprocessing_started
            y_fit = make_target(training.price.iloc[fit_indices], fold_thresholds)
            y_validation = make_target(training.price.iloc[validation_indices], fold_thresholds)
            assert sparse.issparse(X_fit) and X_fit.dtype == np.float32
            for candidate, architecture in enumerate(ARCHITECTURES):
                def progress(record):
                    write_json(directory / 'progress.json', {'stage': 'training_only_cv', 'fold': fold + 1,
                        'architecture': list(architecture), 'reason': 'Transient progress, not a verified result', **record})
                model, log = train_epochs(X_fit, y_fit, architecture,
                                         validation=(X_validation, y_validation), progress=progress)
                predictions = model.predict(X_validation)
                scores = metrics(y_validation, predictions)
                record = {'fold': fold + 1, 'fit_rows': len(fit_indices), 'validation_rows': len(validation_indices),
                    'group_overlap': 0, 'thresholds_gbp': fold_thresholds.tolist(),
                    'training_indices_sha256': hashlib.sha256(np.asarray(fit_indices, dtype='<i8').tobytes()).hexdigest(),
                    'validation_indices_sha256': hashlib.sha256(np.asarray(validation_indices, dtype='<i8').tobytes()).hexdigest(),
                    'preprocessing_seconds': preprocessing_seconds, 'training': log,
                    **{k: scores[k] for k in ['accuracy', 'macro_precision', 'macro_recall', 'macro_f1']}}
                trials[candidate]['folds'].append(record)
                write_json(directory / 'cv_progress.json', trials)
                print(f'MLP {architecture}, pli {fold+1}/3 : F1 macro={scores["macro_f1"]:.4f}, époque={log["selected_epoch"]}', flush=True)
        for trial in trials:
            trial['mean_macro_f1'] = float(np.mean([fold['macro_f1'] for fold in trial['folds']]))
            trial['std_macro_f1'] = float(np.std([fold['macro_f1'] for fold in trial['folds']]))
        best_index = max(range(len(trials)), key=lambda i: trials[i]['mean_macro_f1'])
        selected = trials[best_index]
        final_epochs = int(np.ceil(np.median([f['training']['selected_epoch'] for f in selected['folds']])))
        cv = {'method': 'Same 3 GroupKFold partitions and per-fold .33/.67 thresholds as Mission 003',
              'selection_metric': 'mean_macro_f1', 'early_stopping': {'patience': PATIENCE, 'min_delta': MIN_DELTA,
                  'min_epochs': MIN_EPOCHS, 'max_epochs': MAX_EPOCHS, 'monitor': 'grouped_validation_macro_f1'},
              'candidates': trials, 'best_candidate_index': best_index,
              'selected_architecture': selected['architecture'], 'final_epochs': final_epochs,
              'final_epochs_rule': 'ceil(median(best epoch across selected architecture training-only CV folds))',
              'search_seconds': time.perf_counter() - cv_started}
        write_json(directory / 'cross_validation.json', cv)
        prep = make_mlp_preprocessor()
        start = time.perf_counter()
        encoded_training = prep.fit_transform(X_training)
        preprocessing_fit_seconds = time.perf_counter() - start
        def progress_final(record):
            write_json(directory / 'progress.json', {'stage': 'final_training', **record})
        model, final_log = train_epochs(encoded_training, y_training, selected['architecture'],
                                       epochs=final_epochs, progress=progress_final)
        pipeline = Pipeline([('preprocessing', prep), ('classifier', model)])
        # Model choice and final epoch budget are frozen before constructing test labels or predicting.
        test_data = data.iloc[test_indices].reset_index(drop=True)
        y_test = make_target(test_data.price, thresholds)
        X_test = feature_matrix(test_data)
        start = time.perf_counter()
        test_predictions = pipeline.predict(X_test)
        inference_seconds = time.perf_counter() - start
        measured = metrics(y_test, test_predictions)
    pipeline.automatch_metadata_ = {'run_id': run_id, 'reference_run_id': reference['run_id'],
        'features': FEATURES, 'thresholds_gbp': thresholds.tolist(), 'class_order': LABELS, 'versions': versions}
    model_path = directory / 'mlp.joblib'
    joblib.dump(pipeline, model_path, compress=3)
    reloaded = joblib.load(model_path)
    probe = X_training.head(20)
    original_pred, reload_pred = pipeline.predict(probe), reloaded.predict(probe)
    np.testing.assert_array_equal(original_pred, reload_pred)
    np.testing.assert_allclose(pipeline.predict_proba(probe), reloaded.predict_proba(probe), rtol=0, atol=0)
    pd.DataFrame({'source_file': test_data.source_file, 'source_row': test_data.source_row,
                  'actual': y_test, 'predicted': test_predictions}).to_csv(directory / 'test_predictions.csv', index=False)
    write_json(directory / 'observation_alignment.json', {'reference_run_id': reference['run_id'],
        'split_file_sha256': sha(reference_path.parent / 'split.json'),
        'cleaned_file_sha256': sha(root / reference['cleaned_path']),
        'train_indices_sha256': hashlib.sha256(np.asarray(train_indices, dtype='<i8').tobytes()).hexdigest(),
        'test_indices_sha256': hashlib.sha256(np.asarray(test_indices, dtype='<i8').tobytes()).hexdigest(),
        'train_rows': len(train_indices), 'test_rows': len(test_indices), 'thresholds_gbp': thresholds.tolist(),
        'group_overlap': 0, 'identical_ordered_test_observations': True})
    columns = prep.named_steps['columns']
    numeric = columns.named_transformers_['numeric']
    storage = encoded_training.data.nbytes + encoded_training.indices.nbytes + encoded_training.indptr.nbytes
    result = {'run_id': run_id, 'experiment_fingerprint': identity, 'input_hashes': inputs,
        'versions': versions, 'python': platform.python_version(), 'reference_run_id': reference['run_id'],
        'reference_results': reference_path.relative_to(root).as_posix(),
        'features': FEATURES, 'class_order': LABELS, 'thresholds_gbp': thresholds.tolist(),
        'training_rows': len(training), 'test_rows': len(test_data), 'cross_validation': cv,
        'architecture': selected['architecture'], 'mlp_parameters': model.get_params(),
        'n_features_in': int(model.n_features_in_), 'n_outputs': int(model.n_outputs_),
        'output_activation': model.out_activation_, 'classes_in_estimator_order': model.classes_.tolist(),
        'preprocessing': {'numeric': 'training median + missing indicators, then StandardScaler',
            'categorical': 'constant __MANQUANT__, OneHotEncoder(handle_unknown=ignore)',
            'format': 'CSR float32; never densify full dataset', 'encoded_shape': list(encoded_training.shape),
            'encoded_nnz': int(encoded_training.nnz), 'encoded_storage_bytes': int(storage),
            'hypothetical_dense_float32_bytes': int(np.prod(encoded_training.shape) * 4),
            'numeric_medians': numeric.named_steps['imputer'].statistics_.tolist(),
            'scaler_mean': numeric.named_steps['scaler'].mean_.tolist(),
            'scaler_scale': numeric.named_steps['scaler'].scale_.tolist()},
        'training': final_log, 'metrics': measured,
        'comparison': {'DummyClassifier': reference['baseline'], 'RandomForestClassifier': reference['random_forest'], 'MLPClassifier': measured},
        'timings_seconds': {'preprocessing_fit_transform': preprocessing_fit_seconds,
            'final_estimator_training': final_log['seconds'], 'final_fit_total': final_log['seconds'] + preprocessing_fit_seconds,
            'test_inference_batch': inference_seconds, 'cv_search': cv['search_seconds']},
        'historical_reference_timings_seconds': reference['timings_seconds'],
        'test_predict_calls': 1, 'serialization_training_probe_equal': True,
        'preserved_mission003_hashes': preserved, 'result_path': (directory / 'results.json').relative_to(root).as_posix(),
        'convergence_note': 'Manual group-aware validation stopping; partial_fit emits no automatic max_iter convergence warning. Absence of warning is not proof of convergence.',
        'test_reuse_limitation': 'Test outcomes already known from Mission 003; a fresh external test is needed for stronger future claims.'}
    result['figure_paths'] = save_mlp_figures(result, root / 'reports/figures' / run_id, root)
    for relative, expected in preserved.items():
        assert sha(root / relative) == expected, f'Prior result changed: {relative}'
    write_json(directory / 'results.json', result)
    # Publish once; subsequent different experiments require explicit archival, never silent replacement.
    for public, content in [(root / 'models/mlp.joblib', model_path.read_bytes()),
                            (results_root / 'mlp_metrics.json', (directory / 'results.json').read_bytes())]:
        if public.exists():
            raise FileExistsError(f'Refusing to replace previously verified MLP artifact: {public}')
        public.write_bytes(content)
    source_dir = directory / 'source_snapshot'
    source_dir.mkdir()
    for name in ['src/mlp_experiment.py', 'src/mlp_figures.py', 'requirements.txt']:
        (source_dir / Path(name).name).write_bytes((root / name).read_bytes())
    files = [p for p in directory.rglob('*') if p.is_file() and p.name not in ['progress.json', 'cv_progress.json']]
    files += [root / path for path in result['figure_paths']]
    files += [root / 'models/mlp.joblib', results_root / 'mlp_metrics.json']
    write_json(directory / 'artifact_manifest.json', {p.relative_to(root).as_posix(): sha(p) for p in files})
    print('Mission 004 terminée :', run_id, flush=True)
    return result


if __name__ == '__main__':
    result = run_mlp_experiment(Path(__file__).resolve().parents[1])
    print(json.dumps({'run_id': result['run_id'], 'architecture': result['architecture'],
                     'metrics': result['metrics'], 'timings_seconds': result['timings_seconds']}, indent=2, ensure_ascii=False))
