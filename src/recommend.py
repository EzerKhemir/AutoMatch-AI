"""Deterministic recommendations of actual historical listings, independent of ML."""
from dataclasses import dataclass, asdict
from pathlib import Path
import hashlib
import json
import math
import numbers
import numpy as np
import pandas as pd
from preprocessing import FEATURES, LABELS, feature_matrix

PRIORITIES = {'Économie de carburant': 'mpg', 'Faible kilométrage': 'mileage',
              'Véhicule récent': 'year', 'Budget économique': 'price', 'Équilibré': None}
DIVERSITY_KEY = ['brand', 'model', 'year', 'fuelType', 'transmission']
SCORE_FIELDS = ['price', 'mileage', 'year', 'mpg']
FUEL_NAMES = {'Petrol': 'Essence (Petrol)', 'Diesel': 'Diesel', 'Hybrid': 'Hybride (Hybrid)',
              'Electric': 'Électrique (Electric)', 'Other': 'Autre (Other)'}
TRANSMISSION_NAMES = {'Manual': 'manuelle (Manual)', 'Automatic': 'automatique (Automatic)',
                      'Semi-Auto': 'semi-automatique (Semi-Auto)', 'Other': 'autre (Other)'}


@dataclass(frozen=True)
class Preferences:
    max_budget_gbp: float | None = None
    fuel_type: str | None = None
    transmission: str | None = None
    min_year: int | None = None
    max_mileage: float | None = None
    priority: str = 'Équilibré'

    def __post_init__(self):
        for name in ['max_budget_gbp', 'max_mileage']:
            value = getattr(self, name)
            if value is not None and (isinstance(value, bool) or not isinstance(value, numbers.Real)
                    or not math.isfinite(value) or value < 0):
                raise ValueError(f'{name} doit être un nombre fini positif ou nul.')
        if self.min_year is not None and (isinstance(self.min_year, bool) or not isinstance(self.min_year, numbers.Integral)
                                          or not 1886 <= self.min_year <= 9999):
            raise ValueError('L’année minimale doit être un entier entre 1886 et 9999.')
        if self.priority not in PRIORITIES:
            raise ValueError('Priorité inconnue : ' + ', '.join(PRIORITIES))
        for name, choices in [('fuel_type', FUEL_NAMES), ('transmission', TRANSMISSION_NAMES)]:
            value = getattr(self, name)
            if value is not None:
                if not isinstance(value, str):
                    raise ValueError(f'{name} doit être un libellé connu.')
                canonical = next((k for k in choices if k.casefold() == value.strip().casefold()), None)
                if canonical is None:
                    raise ValueError(f'{name} inconnu : ' + ', '.join(choices))
                object.__setattr__(self, name, canonical)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_catalogue(root):
    """Use the exact cleaned file recorded in Mission 003; no refit or new cleaning."""
    root = Path(root)
    paths = sorted((root / 'reports/results').glob('mission003_*/results.json'))
    if not paths:
        raise ValueError('Dataset nettoyé de Mission 003 introuvable.')
    reference = json.loads(paths[-1].read_text(encoding='utf-8'))
    path = root / reference['cleaned_path']
    manifest = json.loads((paths[-1].parent / 'artifact_manifest.json').read_text(encoding='utf-8'))
    relative = str(path.relative_to(root))
    expected = next((v for k, v in manifest.items() if Path(k) == Path(relative)), None)
    if expected is None or sha(path) != expected:
        raise ValueError('L’empreinte du dataset nettoyé ne correspond pas à la référence.')
    data = pd.read_csv(path)
    if len(data) != reference['cleaning']['output_rows']:
        raise ValueError('Effectif du catalogue incompatible avec la référence.')
    return data, {'path': path.relative_to(root).as_posix(), 'sha256': expected,
                  'rows': len(data), 'reference_run_id': reference['run_id'],
                  'provenance': json.loads((root / 'data/provenance.json').read_text(encoding='utf-8'))}


def weights_for(priority):
    focus = PRIORITIES[priority]
    return {field: (.25 if focus is None else .7 if field == focus else .1) for field in SCORE_FIELDS}


class RecommendationEngine:
    def __init__(self, catalogue, provenance=None):
        required = FEATURES + ['price', 'source_file', 'source_row']
        missing = set(required) - set(catalogue.columns)
        if missing:
            raise ValueError('Colonnes requises absentes : ' + ', '.join(sorted(missing)))
        self.data = catalogue[required].copy(deep=True).reset_index(drop=True)
        self.provenance = provenance or {'rows': len(self.data), 'origin': 'catalogue fourni explicitement'}
        for col in ['price', 'mileage', 'year', 'mpg', 'engineSize', 'tax']:
            self.data[col] = pd.to_numeric(self.data[col], errors='coerce')
        self.values = pd.DataFrame(index=self.data.index)
        self.values['price'] = self.data.price.where(np.isfinite(self.data.price) & self.data.price.gt(0))
        self.values['mileage'] = self.data.mileage.where(np.isfinite(self.data.mileage) & self.data.mileage.ge(0))
        self.values['year'] = self.data.year.where(self.data.year.between(1886, 2020) & (self.data.year % 1).eq(0))
        reliable_mpg = self.data.fuelType.isin(['Petrol', 'Diesel']) & self.data.mpg.between(5, 200)
        self.values['mpg'] = self.data.mpg.where(reliable_mpg)
        self.bounds = {}
        for field in SCORE_FIELDS:
            valid = self.values[field].dropna()
            self.bounds[field] = [float(valid.min()), float(valid.max())] if not valid.empty else None
        self.base_valid = self.values.price.notna()
        for col in ['brand', 'model', 'fuelType', 'transmission', 'source_file', 'source_row']:
            self.base_valid &= self.data[col].notna()
        self.base_valid &= self.data.source_row.ge(2) & (self.data.source_row % 1).eq(0)
        self.base_valid &= self.data.fuelType.isin(FUEL_NAMES) & self.data.transmission.isin(TRANSMISSION_NAMES)

    def _rank(self, preferences):
        mask = self.base_valid.copy()
        p = preferences
        for condition in [self.values.price.le(p.max_budget_gbp) if p.max_budget_gbp is not None else None,
                          self.data.fuelType.eq(p.fuel_type) if p.fuel_type is not None else None,
                          self.data.transmission.eq(p.transmission) if p.transmission is not None else None,
                          self.values.year.ge(p.min_year) if p.min_year is not None else None,
                          self.values.mileage.le(p.max_mileage) if p.max_mileage is not None else None]:
            if condition is not None:
                mask &= condition.fillna(False)
        ranked = self.data.loc[mask].copy()
        weights = weights_for(p.priority)
        ranked['match_score'] = 0.0
        ranked['known_weight'] = 0.0
        for field in SCORE_FIELDS:
            actual = self.values.loc[ranked.index, field]
            bound = self.bounds[field]
            if bound is None or bound[0] == bound[1]:
                score = pd.Series(.5, index=ranked.index)
            else:
                score = (actual - bound[0]) / (bound[1] - bound[0])
                if field in ['price', 'mileage']:
                    score = 1 - score
                score = score.clip(0, 1).fillna(.5)
            ranked['score_' + field] = score
            ranked['match_score'] += 100 * weights[field] * score
            ranked['known_weight'] += weights[field] * actual.notna().astype(float)
        return ranked.sort_values(['match_score', 'known_weight', 'price', 'mileage', 'year',
                                   'brand', 'model', 'fuelType', 'transmission', 'source_file', 'source_row'],
                                  ascending=[False, False, True, True, False, True, True, True, True, True, True],
                                  na_position='last', kind='stable')

    def recommend(self, preferences, top_n=5, diversify=True):
        if not isinstance(preferences, Preferences):
            raise TypeError('Utiliser Preferences pour valider les contraintes.')
        if isinstance(top_n, bool) or not isinstance(top_n, numbers.Integral) or top_n < 1:
            raise ValueError('top_n doit être un entier strictement positif.')
        ranked = self._rank(preferences)
        counts = ranked.groupby(DIVERSITY_KEY, dropna=False).size().rename('similar_listing_count')
        if not ranked.empty:
            ranked = ranked.join(counts, on=DIVERSITY_KEY)
        groups_count = len(counts)
        specification_representatives = ranked.drop_duplicates(DIVERSITY_KEY)
        representatives = specification_representatives.drop_duplicates(['brand', 'model']) if diversify else ranked
        model_counts = ranked.groupby(['brand', 'model']).size()
        chosen = representatives.head(top_n)
        records = []
        for index, row in chosen.iterrows():
            record = {}
            for field in FEATURES + ['price', 'source_file', 'source_row']:
                value = row[field]
                record[field] = None if pd.isna(value) else value.item() if isinstance(value, np.generic) else value
            record['listing_id'] = f"{row.source_file}:{int(row.source_row)}"
            record['currency'] = 'GBP'
            record['mileage_unit'] = 'miles présumés'
            record['match_score'] = float(row.match_score)
            record['known_weight'] = float(row.known_weight)
            record['score_components'] = {field: {'normalized_score': float(row['score_' + field]),
                'weight': weights_for(preferences.priority)[field],
                'available_for_scoring': bool(pd.notna(self.values.loc[index, field]))} for field in SCORE_FIELDS}
            record['similar_listing_count'] = int(row.similar_listing_count)
            record['model_listing_count'] = int(model_counts.loc[(row.brand, row.model)])
            record['warnings'] = []
            if pd.isna(self.values.loc[index, 'mpg']):
                reason = 'MPG absent' if pd.isna(row.mpg) else 'MPG non comparable ou suspect pour ce carburant selon la règle de prudence'
                record['warnings'].append(reason + ' : contribution neutre de 0,5, sans consommation inventée.')
            for field, label in [('mileage', 'Kilométrage'), ('year', 'Année')]:
                if pd.isna(self.values.loc[index, field]):
                    record['warnings'].append(label + ' absent ou suspect : contribution neutre de 0,5.')
            if pd.isna(row.engineSize):
                record['warnings'].append('Cylindrée inconnue ; aucune valeur imputée affichée comme une mesure réelle.')
            record['explanation_fr'] = self._explanation(record, preferences, diversify)
            records.append(record)
        return {'preferences': asdict(preferences), 'catalogue': self.provenance,
                'eligible_listings': len(ranked), 'eligible_groups': groups_count,
                'invalid_base_rows_excluded': int((~self.base_valid).sum()),
                'diversity_enabled': diversify, 'diversity_group_fields': DIVERSITY_KEY,
                'diversity_model_cap': 1 if diversify else None,
                'available_distinct_models': len(model_counts),
                'collapsed_listings': len(ranked) - len(representatives),
                'representative_rule': 'Best score, known weight, lower price, lower mileage, newer year, lexicographic fields and source row',
                'normalization_bounds': self.bounds, 'weights': weights_for(preferences.priority),
                'message_fr': 'Annonces historiques britanniques, pas des offres disponibles aujourd’hui.' if records else
                              'Aucun véhicule ne satisfait toutes les contraintes ; aucun filtre n’a été relâché.',
                'recommendations': records}

    def alternatives(self, preferences, recommendation):
        """Expose every eligible listing in a selected group, in the same ranked order."""
        ranked = self._rank(preferences)
        mask = pd.Series(True, index=ranked.index)
        for field in DIVERSITY_KEY:
            value = recommendation[field]
            mask &= ranked[field].isna() if value is None else ranked[field].eq(value)
        ids = [f'{row.source_file}:{int(row.source_row)}' for row in ranked.loc[mask].itertuples()]
        return ids

    @staticmethod
    def _explanation(record, p, diversify):
        parts = [f"{record['brand']} {record['model']} : prix affiché {record['price']:g} GBP"]
        if p.max_budget_gbp is not None:
            parts.append(f"respecte le budget maximal de {p.max_budget_gbp:g} GBP")
        parts.append('carburant ' + FUEL_NAMES[record['fuelType']] + (' demandé' if p.fuel_type else ''))
        parts.append('transmission ' + TRANSMISSION_NAMES[record['transmission']] + (' demandée' if p.transmission else ''))
        if p.min_year is not None:
            parts.append(f"année {record['year']:g} ≥ minimum {p.min_year}")
        if p.max_mileage is not None:
            parts.append(f"kilométrage {record['mileage']:g} ≤ plafond {p.max_mileage:g} miles présumés")
        parts.append(f"priorité « {p.priority} », score pondéré {record['match_score']:.4f}/100")
        parts.append('composantes normalisées : ' + ', '.join(f"{field}={value['normalized_score']:.4f} (poids {value['weight']:g})"
                     for field, value in record['score_components'].items()))
        if diversify and record['similar_listing_count'] > 1:
            parts.append(f"meilleure annonce du groupe parmi {record['similar_listing_count']} annonces éligibles ; alternatives accessibles sans regroupement")
        if diversify and record['model_listing_count'] > 1:
            parts.append(f"une seule annonce par marque–modèle retenue pour diversifier ; {record['model_listing_count']} variantes éligibles de ce modèle accessibles sans regroupement")
        parts.extend(record['warnings'])
        parts.append(f"source traçable {record['listing_id']} ; annonce historique, disponibilité actuelle inconnue")
        return ' ; '.join(parts) + '.'


def predict_price_categories(vehicles, root, model_name='random_forest'):
    """Optional classification of listings; never an input to recommendation ranking."""
    import joblib
    root = Path(root)
    if model_name not in ['random_forest', 'mlp']:
        raise ValueError('Modèle attendu : random_forest ou mlp.')
    if model_name == 'random_forest':
        reference_path = sorted((root / 'reports/results').glob('mission003_*/results.json'))[-1]
        reference = json.loads(reference_path.read_text(encoding='utf-8'))
        saved = reference_path.parent / 'random_forest.joblib'
        thresholds = reference['split']['thresholds_gbp']
    else:
        reference = json.loads((root / 'reports/results/mlp_metrics.json').read_text(encoding='utf-8'))
        saved = root / Path(reference['result_path']).parent / 'mlp.joblib'
        thresholds = reference['thresholds_gbp']
    path = root / 'models' / f'{model_name}.joblib'
    if sha(path) != sha(saved):
        raise ValueError('Le modèle courant ne correspond pas à son artefact versionné.')
    artifact = joblib.load(path)
    pipeline = artifact['pipeline'] if model_name == 'random_forest' else artifact
    metadata = artifact if model_name == 'random_forest' else artifact.automatch_metadata_
    if list(metadata['features']) != FEATURES or list(pipeline.feature_names_in_) != FEATURES:
        raise ValueError('Schéma des variables incompatible avec le modèle entraîné.')
    if list(metadata['thresholds_gbp']) != thresholds or set(pipeline.classes_) != set(LABELS):
        raise ValueError('Seuils ou classes incompatibles avec la référence.')
    data = pd.DataFrame(vehicles)
    if data.empty:
        return {'model': model_name, 'thresholds_gbp': thresholds, 'predictions': []}
    X = feature_matrix(data)
    X = X.replace({None: np.nan})
    predictions = pipeline.predict(X).tolist()
    if not set(predictions).issubset(LABELS):
        raise ValueError('Le modèle a retourné une classe inconnue.')
    return {'model': model_name, 'thresholds_gbp': thresholds, 'predictions': predictions,
            'note_fr': 'Segment de prix prédit, indépendant du score de recommandation et non estimation d’un prix actuel.'}
