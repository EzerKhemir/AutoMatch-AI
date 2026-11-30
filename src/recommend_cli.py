"""Executable French CLI and evidence capture for real catalogue recommendations."""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
import json
import sys
from recommend import (Preferences, RecommendationEngine, PRIORITIES, load_catalogue,
                       predict_price_categories, sha)

ROOT = Path(__file__).resolve().parents[1]
DEMO_PROFILES = [
    ('Petit budget essence', Preferences(8000, 'Petrol', 'Manual', 2014, 65000, 'Budget économique')),
    ('Diesel à MPG élevé', Preferences(18000, 'Diesel', 'Manual', 2016, 50000, 'Économie de carburant')),
    ('Essence automatique équilibrée', Preferences(25000, 'Petrol', 'Automatic', 2018, 25000, 'Équilibré')),
]


def recommend_profile(engine, preferences, model_names=(), top_n=5, diversify=True):
    result = engine.recommend(preferences, top_n=top_n, diversify=diversify)
    for name in model_names:
        prediction = predict_price_categories(result['recommendations'], ROOT, name)
        for record, category in zip(result['recommendations'], prediction['predictions']):
            record.setdefault('predicted_price_categories', {})[name] = category
    return result


def print_result(name, result):
    print('\n' + name)
    print(result['message_fr'])
    print(f"{result['eligible_listings']} annonces éligibles ; {result['eligible_groups']} groupes ; {result['collapsed_listings']} alternatives regroupées.")
    for index, record in enumerate(result['recommendations'], 1):
        print(f"{index}. {record['brand']} {record['model']} ({record['year']}) — {record['price']:g} GBP, {record['mileage']:g} miles présumés, score {record['match_score']:.4f}/100")
        print('   ' + record['explanation_fr'])
        if 'predicted_price_categories' in record:
            print('   Segments prédits indépendants du classement : ' + json.dumps(record['predicted_price_categories'], ensure_ascii=False))


def save_demo(engine, model_names):
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    run_id = 'mission005_' + stamp
    directory = ROOT / 'reports/results' / run_id
    directory.mkdir()
    # Inputs and all earlier verified result files are read-only throughout this mission.
    preserved_paths = [p for p in (ROOT / 'data').rglob('*') if p.is_file()]
    preserved_paths += list((ROOT / 'models').glob('*.joblib'))
    for pattern in ['mission002_*', 'mission003_*', 'mission004_*']:
        for folder in (ROOT / 'reports/results').glob(pattern):
            preserved_paths += [p for p in folder.rglob('*') if p.is_file()]
    preserved_paths += [ROOT / 'DATASET_VALIDATION.md']
    preserved = {p.relative_to(ROOT).as_posix(): sha(p) for p in preserved_paths}
    profiles = []
    for name, preferences in DEMO_PROFILES:
        result = recommend_profile(engine, preferences, model_names)
        # Eligibility and actual row provenance are checked before retaining demonstrations.
        for record in result['recommendations']:
            source = engine.data.loc[engine.data.source_file.eq(record['source_file']) & engine.data.source_row.eq(record['source_row'])]
            assert len(source) == 1
            for field in ['price', 'year', 'mileage', 'brand', 'model', 'fuelType', 'transmission']:
                assert source.iloc[0][field] == record[field]
            assert record['price'] <= preferences.max_budget_gbp
            assert record['fuelType'] == preferences.fuel_type and record['transmission'] == preferences.transmission
            assert record['year'] >= preferences.min_year and record['mileage'] <= preferences.max_mileage
        assert len(result['recommendations']) == 5
        profiles.append({'name': name, 'result': result})
        print_result(name, result)
    stats = {'catalogue_rows': len(engine.data), 'normalization_bounds': engine.bounds,
             'mpg_eligible_for_score': int(engine.values.mpg.notna().sum()),
             'mpg_unavailable_for_score_by_fuel': engine.data.loc[engine.values.mpg.isna(), 'fuelType'].value_counts().to_dict(),
             'mpg_raw_missing': int(engine.data.mpg.isna().sum()),
             'diversity_groups_catalogue': len(engine.data.drop_duplicates(['brand', 'model', 'year', 'fuelType', 'transmission']))}
    evidence = {'run_id': run_id, 'profiles': profiles, 'catalogue_quality': stats,
                'algorithm_version': '1.1',
                'reason': 'Add one listing per brand-model after first demo showed four Fiesta years among five Diesel results; earlier demo retained unchanged',
                'optional_inference_models': list(model_names), 'preserved_hashes': preserved,
                'source_hashes': {name: sha(ROOT / name) for name in ['src/recommend.py', 'src/recommend_cli.py']},
                'no_training_performed': True, 'historical_listings_only': True}
    for relative, expected in preserved.items():
        assert sha(ROOT / relative) == expected
    (directory / 'recommendation_demo.json').write_text(json.dumps(evidence, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    snapshot = directory / 'source_snapshot'
    snapshot.mkdir()
    for name in ['src/recommend.py', 'src/recommend_cli.py']:
        (snapshot / Path(name).name).write_bytes((ROOT / name).read_bytes())
    print('\nPreuve enregistrée :', (directory / 'recommendation_demo.json').relative_to(ROOT))
    return evidence


def main():
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(description='Recommandation de véhicules historiques britanniques — aucune offre en direct.')
    parser.add_argument('--demo', action='store_true', help='Exécuter et enregistrer trois profils réels.')
    parser.add_argument('--budget', type=float, help='Budget maximal en GBP.')
    parser.add_argument('--fuel', help='Petrol, Diesel, Hybrid, Electric ou Other.')
    parser.add_argument('--transmission', help='Manual, Automatic, Semi-Auto ou Other.')
    parser.add_argument('--min-year', type=int)
    parser.add_argument('--max-mileage', type=float, help='Kilométrage maximal en miles présumés.')
    parser.add_argument('--priority', choices=list(PRIORITIES), default='Équilibré')
    parser.add_argument('--top', type=int, default=5)
    parser.add_argument('--no-diversity', action='store_true', help='Afficher les annonces classées sans regroupement des variantes.')
    parser.add_argument('--model', choices=['random_forest', 'mlp', 'both'], help='Ajouter les segments prédits, sans modifier les scores.')
    args = parser.parse_args()
    try:
        data, provenance = load_catalogue(ROOT)
        engine = RecommendationEngine(data, provenance)
        names = ['random_forest', 'mlp'] if args.model == 'both' else [args.model] if args.model else []
        if args.demo:
            save_demo(engine, names)
        else:
            preferences = Preferences(args.budget, args.fuel, args.transmission, args.min_year, args.max_mileage, args.priority)
            result = recommend_profile(engine, preferences, names, args.top, not args.no_diversity)
            print_result('Recommandations', result)
    except (ValueError, TypeError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
