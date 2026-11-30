"""Real catalogue tests; explicit mutations exercise edge cases, never demo data."""
from pathlib import Path
from dataclasses import replace
import copy
import json
import joblib
import numpy as np
import pandas as pd
import pytest
from recommend import (Preferences, RecommendationEngine, PRIORITIES, DIVERSITY_KEY,
                       load_catalogue, predict_price_categories, sha)
from preprocessing import FEATURES, LABELS, feature_matrix

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def catalogue():
    return load_catalogue(ROOT)[0]


@pytest.fixture(scope='module')
def engine(catalogue):
    return RecommendationEngine(catalogue)


@pytest.mark.parametrize('kwargs,column,operator,value', [
    ({'max_budget_gbp': 9000}, 'price', 'le', 9000),
    ({'fuel_type': 'Diesel'}, 'fuelType', 'eq', 'Diesel'),
    ({'transmission': 'Automatic'}, 'transmission', 'eq', 'Automatic'),
    ({'min_year': 2018}, 'year', 'ge', 2018),
    ({'max_mileage': 15000}, 'mileage', 'le', 15000),
])
def test_individual_hard_filters(engine, catalogue, kwargs, column, operator, value):
    result = engine.recommend(Preferences(**kwargs), top_n=15)
    mask = getattr(catalogue[column], operator)(value)
    assert result['eligible_listings'] == int(mask.sum())
    assert result['recommendations']
    selected = pd.DataFrame(result['recommendations'])
    assert getattr(selected[column], operator)(value).all()


def test_combined_filters_and_inclusive_boundaries(engine, catalogue):
    row = catalogue.iloc[0]
    preferences = Preferences(float(row.price), row.fuelType, row.transmission, int(row.year), float(row.mileage))
    result = engine.recommend(preferences, top_n=30, diversify=False)
    expected = catalogue.loc[(catalogue.price <= row.price) & catalogue.fuelType.eq(row.fuelType)
        & catalogue.transmission.eq(row.transmission) & (catalogue.year >= row.year) & (catalogue.mileage <= row.mileage)]
    assert result['eligible_listings'] == len(expected)
    ids = set(zip(expected.source_file, expected.source_row))
    assert all((r['source_file'], r['source_row']) in ids for r in result['recommendations'])


@pytest.mark.parametrize('priority,field,direction', [
    ('Budget économique', 'price', -1), ('Faible kilométrage', 'mileage', -1),
    ('Véhicule récent', 'year', 1), ('Économie de carburant', 'mpg', 1),
])
def test_ranking_directions_on_controlled_real_row(catalogue, priority, field, direction):
    # Two copies of one real row, varied only for a unit-test counterfactual.
    original = catalogue.loc[catalogue.fuelType.eq('Petrol') & catalogue.mpg.between(20, 100)].head(1)
    pair = pd.concat([original, original], ignore_index=True)
    pair.loc[1, 'source_row'] = 999999
    pair.loc[1, field] += direction * (1 if field == 'year' else 10)
    if field == 'year' and pair.loc[1, field] > 2020:
        pair.loc[:, field] -= 1
    result = RecommendationEngine(pair).recommend(Preferences(priority=priority), top_n=2, diversify=False)
    assert result['recommendations'][0]['source_row'] == 999999
    assert result['recommendations'][0]['match_score'] > result['recommendations'][1]['match_score']


def test_formula_and_permutation_determinism(engine, catalogue):
    p = Preferences(12000, 'Petrol', 'Manual', 2015, 50000, 'Équilibré')
    a = engine.recommend(p)
    b = RecommendationEngine(catalogue.sample(frac=1, random_state=11)).recommend(p)
    assert a['recommendations'] == b['recommendations']
    assert a == engine.recommend(p)
    assert [r['match_score'] for r in a['recommendations']] == sorted([r['match_score'] for r in a['recommendations']], reverse=True)
    for r in a['recommendations']:
        actual = sum(c['weight'] * c['normalized_score'] for c in r['score_components'].values()) * 100
        assert r['match_score'] == pytest.approx(actual)
        assert 0 <= r['match_score'] <= 100
    assert sum(a['weights'].values()) == pytest.approx(1)


def test_stable_tie_break_uses_source_row(catalogue):
    pair = pd.concat([catalogue.head(1)] * 2, ignore_index=True)
    pair.loc[0, 'source_row'], pair.loc[1, 'source_row'] = 101, 100
    result = RecommendationEngine(pair).recommend(Preferences(), diversify=False, top_n=2)
    assert [r['source_row'] for r in result['recommendations']] == [100, 101]


@pytest.mark.parametrize('mpg,fuel', [(np.nan, 'Petrol'), (0, 'Diesel'), (470.8, 'Hybrid'), (67.3, 'Electric'), (60, 'Other')])
def test_missing_or_unreliable_mpg_is_neutral_not_zero(catalogue, mpg, fuel):
    fixture = catalogue.head(3).copy()
    fixture.loc[0, ['mpg', 'fuelType']] = [mpg, fuel]
    result = RecommendationEngine(fixture).recommend(Preferences(priority='Économie de carburant'), top_n=3, diversify=False)
    record = next(r for r in result['recommendations'] if r['source_row'] == fixture.iloc[0].source_row)
    component = record['score_components']['mpg']
    assert component['normalized_score'] == .5 and not component['available_for_scoring']
    assert record['warnings'] and 'neutre' in record['explanation_fr']
    if np.isnan(mpg):
        assert record['mpg'] is None
    else:
        assert record['mpg'] == mpg


def test_missing_hard_constraint_attribute_is_not_imputed(catalogue):
    data = catalogue.head(3).copy()
    data['mileage'] = np.nan
    engine = RecommendationEngine(data)
    assert engine.recommend(Preferences(max_mileage=50000))['recommendations'] == []
    result = engine.recommend(Preferences(), top_n=3, diversify=False)
    assert all(r['mileage'] is None and r['score_components']['mileage']['normalized_score'] == .5 for r in result['recommendations'])


@pytest.mark.parametrize('p', [Preferences(max_budget_gbp=0), Preferences(min_year=2026), Preferences(max_mileage=0)])
def test_empty_results_never_relax_constraints(engine, p):
    result = engine.recommend(p)
    assert result['recommendations'] == [] and result['eligible_listings'] == 0
    assert 'Aucun véhicule' in result['message_fr'] and 'relâché' in result['message_fr']


def test_empty_catalogue(catalogue):
    result = RecommendationEngine(catalogue.head(0)).recommend(Preferences())
    assert result['recommendations'] == []


def test_diversity_and_alternatives_are_explicit(engine):
    p = Preferences(18000, 'Diesel', 'Manual', 2016, 50000, 'Économie de carburant')
    result = engine.recommend(p)
    records = result['recommendations']
    assert len({(r['brand'], r['model']) for r in records}) == len(records) == 5
    assert len({tuple(r[k] for k in DIVERSITY_KEY) for r in records}) == 5
    assert result['collapsed_listings'] > 0 and result['diversity_model_cap'] == 1
    first = records[0]
    alternatives = engine.alternatives(p, first)
    assert alternatives[0] == first['listing_id'] and len(alternatives) == first['similar_listing_count']
    assert 'sans regroupement' in first['explanation_fr']
    ungrouped = engine.recommend(p, top_n=20, diversify=False)
    assert ungrouped['collapsed_listings'] == 0
    assert ungrouped['recommendations'][0]['listing_id'] == first['listing_id']


def test_duplicate_and_insufficient_distinct_models(catalogue):
    pair = pd.concat([catalogue.head(1)] * 2, ignore_index=True)
    pair.loc[1, 'source_row'] = 999999
    engine = RecommendationEngine(pair)
    result = engine.recommend(Preferences())
    assert len(result['recommendations']) == 1
    assert result['recommendations'][0]['similar_listing_count'] == 2
    assert result['collapsed_listings'] == 1
    assert len(engine.recommend(Preferences(), diversify=False)['recommendations']) == 2


def test_explanations_and_results_come_from_actual_rows(engine, catalogue):
    result = engine.recommend(Preferences(8000, 'Petrol', 'Manual', 2014, 65000, 'Budget économique'))
    for record in result['recommendations']:
        raw = catalogue.loc[catalogue.source_file.eq(record['source_file']) & catalogue.source_row.eq(record['source_row'])].iloc[0]
        assert raw.price == record['price'] and raw.model == record['model'] and raw.mileage == record['mileage']
        text = record['explanation_fr']
        for expected in ['budget maximal', 'carburant', 'transmission', 'minimum 2014', 'plafond 65000', 'Budget économique', 'historique', record['listing_id']]:
            assert expected in text
        assert not any(word in text.lower() for word in ['sécurité', 'fiabilité', 'familial', 'confort'])
        assert 'predicted_price_categories' not in record


@pytest.mark.parametrize('name', ['random_forest', 'mlp'])
def test_inference_uses_training_schema_and_does_not_modify_scores(engine, name):
    result = engine.recommend(Preferences(8000, 'Petrol', 'Manual', 2014, 65000))
    original = copy.deepcopy(result)
    predicted = predict_price_categories(result['recommendations'], ROOT, name)
    assert result == original and len(predicted['predictions']) == 5
    assert set(predicted['predictions']).issubset(LABELS)
    assert predicted['thresholds_gbp'] == [11000.0, 18000.0]
    artifact = joblib.load(ROOT / f'models/{name}.joblib')
    pipeline = artifact['pipeline'] if name == 'random_forest' else artifact
    assert list(pipeline.feature_names_in_) == FEATURES
    X = feature_matrix(pd.DataFrame(result['recommendations']))
    assert predicted['predictions'] == pipeline.predict(X).tolist()


@pytest.mark.parametrize('kwargs', [{'max_budget_gbp': -1}, {'max_budget_gbp': float('inf')}, {'max_budget_gbp': True},
    {'max_mileage': -2}, {'fuel_type': 'hydrogène'}, {'transmission': 'invalid'}, {'priority': 'Sécurité'}, {'min_year': 2018.5}])
def test_invalid_preferences_fail_explicitly(kwargs):
    with pytest.raises(ValueError):
        Preferences(**kwargs)


def test_latest_demo_is_reproducible_and_preserves_prior_results(engine):
    paths = sorted((ROOT / 'reports/results').glob('mission005_*/recommendation_demo.json'))
    demo = json.loads(paths[-1].read_text(encoding='utf-8'))
    for profile in demo['profiles']:
        stored = profile['result']
        fresh = engine.recommend(Preferences(**stored['preferences']))
        assert stored['eligible_listings'] == fresh['eligible_listings']
        assert [r['listing_id'] for r in stored['recommendations']] == [r['listing_id'] for r in fresh['recommendations']]
        assert [r['match_score'] for r in stored['recommendations']] == [r['match_score'] for r in fresh['recommendations']]
    for path, expected in demo['preserved_hashes'].items():
        assert sha(ROOT / path) == expected
    for path, expected in demo['source_hashes'].items():
        assert sha(ROOT / path) == expected
