"""Leakage-aware, CPU-limited experiment with immutable run artifacts."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import importlib.metadata
import json
import platform
import shutil
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits
from dataset_audit import load_data, audit
from preprocessing import (FEATURES, GROUP_KEY, LABELS, SEED, clean_data, feature_matrix,
                           split_data, fit_thresholds, make_target, make_preprocessor)
from evaluate import metrics, feature_importances, save_figures

CANDIDATES = [dict(max_depth=16, min_samples_leaf=1),
              dict(max_depth=24, min_samples_leaf=1),
              dict(max_depth=24, min_samples_leaf=3)]
FIXED_RF = dict(n_estimators=80, max_features='sqrt', n_jobs=2, random_state=SEED)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def fingerprint(root):
    root = Path(root)
    paths = list((root / 'data/raw').glob('*.csv')) + [root / 'src' / name for name in
        ['dataset_audit.py', 'preprocessing.py', 'train.py', 'evaluate.py']]
    hashes = {str(p.relative_to(root)).replace('\\', '/'): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}
    versions = {name: importlib.metadata.version(name) for name in ['scikit-learn', 'pandas', 'numpy', 'scipy', 'joblib']}
    identity = json.dumps({'hashes': hashes, 'versions': versions, 'python': platform.python_version()}, sort_keys=True)
    return hashlib.sha256(identity.encode()).hexdigest(), hashes, versions


def make_pipeline(params=None, dummy=False):
    model = DummyClassifier(strategy='most_frequent', random_state=SEED) if dummy else RandomForestClassifier(**FIXED_RF, **(params or {}))
    return Pipeline([('preprocessing', make_preprocessor()), ('classifier', model)])


def select_model(train_data, groups):
    X = feature_matrix(train_data)
    splitter = GroupKFold(n_splits=3)
    folds = list(splitter.split(X, groups=groups))
    trials = []
    started = time.perf_counter()
    for candidate, params in enumerate(CANDIDATES):
        scores = []
        for fold, (fit_rows, valid_rows) in enumerate(folds):
            thresholds = fit_thresholds(train_data.price.iloc[fit_rows])
            fit_y = make_target(train_data.price.iloc[fit_rows], thresholds)
            valid_y = make_target(train_data.price.iloc[valid_rows], thresholds)
            assert not set(groups.iloc[fit_rows]).intersection(groups.iloc[valid_rows])
            pipeline = make_pipeline(params)
            start = time.perf_counter()
            pipeline.fit(X.iloc[fit_rows], fit_y)
            fit_seconds = time.perf_counter() - start
            predicted = pipeline.predict(X.iloc[valid_rows])
            score = metrics(valid_y, predicted)
            scores.append({'fold': fold + 1, 'fit_rows': len(fit_rows), 'validation_rows': len(valid_rows),
                           'thresholds_gbp': thresholds.tolist(), 'group_overlap': 0,
                           'fit_seconds': fit_seconds,
                           **{k: score[k] for k in ['accuracy', 'macro_precision', 'macro_recall', 'macro_f1']}})
            print(f'CV candidat {candidate+1}/3, pli {fold+1}/3 : F1 macro={score["macro_f1"]:.4f}', flush=True)
        trials.append({'parameters': params, 'folds': scores,
                       'mean_macro_f1': float(np.mean([x['macro_f1'] for x in scores])),
                       'std_macro_f1': float(np.std([x['macro_f1'] for x in scores]))})
    best = max(range(len(trials)), key=lambda i: trials[i]['mean_macro_f1'])
    return {'method': 'GroupKFold, 3 folds; quantiles .33/.67 refitted within each training fold',
            'selection_metric': 'mean_macro_f1', 'fixed_rf_parameters': FIXED_RF,
            'candidates': trials, 'best_candidate_index': best, 'best_parameters': trials[best]['parameters'],
            'search_seconds': time.perf_counter() - started}


def run_experiment(root):
    root = Path(root).resolve()
    results_dir = root / 'reports/results'
    results_dir.mkdir(parents=True, exist_ok=True)
    identity, hashes, versions = fingerprint(root)
    # Re-executing the notebook reuses verified artifacts: never silently rescore the test.
    for path in sorted(results_dir.glob('mission003_*/results.json'), reverse=True):
        previous = json.loads(path.read_text(encoding='utf-8'))
        if previous.get('experiment_fingerprint') == identity:
            run_dir = path.parent
            manifest = json.loads((run_dir / 'artifact_manifest.json').read_text(encoding='utf-8'))
            for relative, expected in manifest.items():
                assert hashlib.sha256((root / relative).read_bytes()).hexdigest() == expected
            print('Résultats vérifiés réutilisés ; aucun nouvel entraînement ni passage sur le test :', previous['run_id'])
            return previous
    raw, inventory = load_data(root)
    prior = json.loads((root / 'data/audit_summary.json').read_text(encoding='utf-8'))
    if audit(raw, inventory) != prior:
        raise ValueError('Mission 002 audit mismatch; stop before cleaning/training')
    data, cleaning = clean_data(raw)
    train_idx, test_idx, groups = split_data(data)
    training = data.iloc[train_idx].reset_index(drop=True)
    testing = data.iloc[test_idx].reset_index(drop=True)
    train_groups = groups.iloc[train_idx].reset_index(drop=True)
    thresholds = fit_thresholds(training.price)
    train_y = make_target(training.price, thresholds)
    X_train, X_test = feature_matrix(training), feature_matrix(testing)
    assert set(X_train.columns) == set(FEATURES) and 'price' not in X_train
    run_id = 'mission003_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    directory = results_dir / run_id
    directory.mkdir()
    (root / 'data/processed').mkdir(exist_ok=True)
    cleaned_path = root / 'data/processed' / f'{run_id}_cleaned.csv'
    data.to_csv(cleaned_path, index=False)
    write_json(directory / 'cleaning.json', cleaning)
    split = {'method': 'GroupShuffleSplit(test_size=0.2, random_state=42), proportion of groups',
             'group_key': GROUP_KEY, 'train_rows': len(training), 'test_rows': len(testing),
             'groups_total': int(groups.nunique()), 'groups_train': int(train_groups.nunique()),
             'groups_test': int(groups.iloc[test_idx].nunique()), 'group_overlap': 0,
             'training_indices': train_idx.tolist(), 'test_indices': test_idx.tolist(),
             'threshold_quantiles': [.33, .67], 'quantile_method': 'linear',
             'thresholds_gbp': thresholds.tolist(), 'threshold_fit_rows': len(training),
             'boundary_rule': 'price <= low: Economique; low < price <= high: Intermediaire; price > high: Premium'}
    write_json(directory / 'split.json', split)
    with threadpool_limits(limits=2):
        cv = select_model(training, train_groups)
        write_json(directory / 'cross_validation.json', cv)
        baseline = make_pipeline(dummy=True)
        start = time.perf_counter()
        baseline.fit(X_train, train_y)
        baseline_fit_seconds = time.perf_counter() - start
        forest = make_pipeline(cv['best_parameters'])
        start = time.perf_counter()
        forest.fit(X_train, train_y)
        forest_fit_seconds = time.perf_counter() - start
        # Model selection is complete. Exactly one test predict call per model.
        test_y = make_target(testing.price, thresholds)
        start = time.perf_counter()
        base_predictions = baseline.predict(X_test)
        base_predict_seconds = time.perf_counter() - start
        start = time.perf_counter()
        forest_predictions = forest.predict(X_test)
        forest_predict_seconds = time.perf_counter() - start
    distribution = {'train': {label: int(np.sum(train_y == label)) for label in LABELS},
                    'test': {label: int(np.sum(test_y == label)) for label in LABELS}}
    expanded, importance = feature_importances(forest)
    all_predictions = testing.copy()
    all_predictions['actual'] = test_y
    all_predictions['predicted'] = forest_predictions
    all_predictions['baseline_predicted'] = base_predictions
    all_predictions.to_csv(directory / 'test_predictions.csv', index=False)
    # Examples are first by original row order, not cherry-picked to flatter the model.
    wrong = all_predictions.loc[test_y != forest_predictions].head(12)
    wrong = wrong.where(pd.notna(wrong), None).astype(object)
    wrong = wrong.replace({np.nan: None})
    bundle = {'pipeline': forest, 'thresholds_gbp': thresholds, 'labels': LABELS,
              'features': FEATURES, 'run_id': run_id, 'versions': versions,
              'training_reference': str(directory.relative_to(root))}
    model_path = directory / 'random_forest.joblib'
    joblib.dump(bundle, model_path, compress=3)
    reloaded = joblib.load(model_path)
    # Reload checked on training rows only, without a second held-out test inference.
    reload_equal = np.array_equal(forest.predict(X_train.head(20)), reloaded['pipeline'].predict(X_train.head(20)))
    assert reload_equal
    (root / 'models').mkdir(exist_ok=True)
    public_model = root / 'models/random_forest.joblib'
    if public_model.exists():
        old_hash = hashlib.sha256(public_model.read_bytes()).hexdigest()
        backup = directory / f'previous_model_{old_hash[:12]}.joblib'
        shutil.copy2(public_model, backup)
    shutil.copy2(model_path, public_model)
    result = {'run_id': run_id, 'experiment_fingerprint': identity, 'input_hashes': hashes,
              'versions': versions, 'python': platform.python_version(), 'random_seed': SEED,
              'reason': 'Initial Mission 003 experiment, or new code/data/environment fingerprint; previous runs retained',
              'source': json.loads((root / 'data/provenance.json').read_text(encoding='utf-8')),
              'cleaning': cleaning, 'cleaned_path': str(cleaned_path.relative_to(root)),
              'split': {k: value for k, value in split.items() if k not in ['training_indices', 'test_indices']},
              'features': FEATURES, 'preprocessing': {'numeric': 'training median, missing indicators, keep_empty_features',
                   'categorical': 'constant __MANQUANT__, OneHotEncoder(handle_unknown=ignore)',
                   'remainder': 'drop', 'fitted_only_on_training': True,
                   'numeric_medians': forest.named_steps['preprocessing'].named_transformers_['numeric'].statistics_.tolist()},
              'class_distribution': distribution, 'cross_validation': cv,
              'selected_model_parameters': forest.named_steps['classifier'].get_params(),
              'baseline': metrics(test_y, base_predictions), 'random_forest': metrics(test_y, forest_predictions),
              'timings_seconds': {'baseline_fit': baseline_fit_seconds, 'baseline_inference_test_batch': base_predict_seconds,
                  'rf_final_fit': forest_fit_seconds, 'rf_inference_test_batch': forest_predict_seconds, 'cv_search': cv['search_seconds']},
              'test_predict_calls': {'baseline': 1, 'random_forest': 1},
              'serialization_reload_training_predictions_equal': reload_equal,
              'feature_importance_expanded': expanded, 'feature_importance_aggregated': importance,
              'misclassified_examples': wrong.to_dict('records'),
              'misclassification_count': int(np.sum(test_y != forest_predictions))}
    figures_dir = root / 'reports/figures' / run_id
    figure_paths = save_figures(result, figures_dir)
    result['figure_paths'] = [str(Path(p).relative_to(root)) for p in figure_paths]
    result['result_path'] = str((directory / 'results.json').relative_to(root))
    write_json(directory / 'results.json', result)
    files = [p for p in directory.iterdir() if p.is_file()] + [cleaned_path] + list(figures_dir.glob('*.png'))
    write_json(directory / 'artifact_manifest.json', {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    print('Expérience terminée :', run_id, flush=True)
    return result


if __name__ == '__main__':
    result = run_experiment(Path(__file__).resolve().parents[1])
    print(json.dumps({k: result[k] for k in ['run_id', 'split', 'baseline', 'random_forest', 'timings_seconds']}, ensure_ascii=False, indent=2))
