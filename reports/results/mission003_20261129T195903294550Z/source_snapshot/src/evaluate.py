"""Evaluation from one cached set of test predictions; no model fitting here."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report
from preprocessing import LABELS, NUMERIC, CATEGORICAL


def metrics(y_true, y_pred):
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, average='macro', zero_division=0)
    return {'accuracy': float(accuracy_score(y_true, y_pred)),
            'macro_precision': float(precision), 'macro_recall': float(recall), 'macro_f1': float(f1),
            'confusion_matrix': confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
            'class_order': LABELS,
            'classification_report': classification_report(y_true, y_pred, labels=LABELS, output_dict=True, zero_division=0)}


def feature_importances(pipeline):
    prep = pipeline.named_steps['preprocessing']
    values = pipeline.named_steps['classifier'].feature_importances_
    names = prep.get_feature_names_out().tolist()
    source = list(NUMERIC)
    source += [NUMERIC[i] for i in prep.named_transformers_['numeric'].indicator_.features_]
    encoder = prep.named_transformers_['categorical'].named_steps['onehot']
    for col, categories in zip(CATEGORICAL, encoder.categories_):
        source.extend([col] * len(categories))
    assert len(source) == len(values) == len(names)
    expanded = pd.DataFrame({'encoded_feature': names, 'source_feature': source, 'importance': values})
    aggregated = expanded.groupby('source_feature').importance.sum().sort_values(ascending=False)
    return expanded.to_dict('records'), aggregated.to_dict()


def save_figures(result, directory):
    import matplotlib.pyplot as plt
    import seaborn as sns
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    def save(fig, name):
        fig.tight_layout()
        path = directory / name
        fig.savefig(path, dpi=180, bbox_inches='tight')
        paths.append(str(path))
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(result['random_forest']['confusion_matrix'], annot=True, fmt='d', cmap='Blues',
                xticklabels=LABELS, yticklabels=LABELS, ax=ax)
    ax.set(title='Random Forest — matrice de confusion sur le test', xlabel='Classe prédite', ylabel='Classe réelle')
    save(fig, 'matrice_confusion.png')
    fig, ax = plt.subplots(figsize=(8, 4))
    pd.DataFrame(result['class_distribution']).reindex(LABELS).rename(columns={'train': 'Entraînement', 'test': 'Test'}).plot.bar(ax=ax, rot=15)
    ax.set(title='Répartition des segments de prix', xlabel='Segment de prix', ylabel="Nombre d'annonces")
    save(fig, 'distribution_classes.png')
    fig, ax = plt.subplots(figsize=(9, 4))
    keys = ['accuracy', 'macro_precision', 'macro_recall', 'macro_f1']
    pd.DataFrame({name: [result[key][m] for m in keys] for key, name in [('baseline', 'Référence majoritaire'), ('random_forest', 'Random Forest')]},
                 index=['Exactitude', 'Précision macro', 'Rappel macro', 'F1 macro']).plot.bar(ax=ax, rot=15)
    ax.set(title='Comparaison des modèles sur le test réservé', xlabel='Métrique', ylabel='Score', ylim=(0, 1))
    save(fig, 'comparaison_modeles.png')
    fig, ax = plt.subplots(figsize=(9, 5))
    french = {'year': 'Année', 'mileage': 'Kilométrage', 'engineSize': 'Cylindrée', 'mpg': 'MPG', 'tax': 'Taxe',
              'brand': 'Marque', 'model': 'Modèle', 'fuelType': 'Carburant', 'transmission': 'Transmission'}
    s = pd.Series(result['feature_importance_aggregated']).sort_values().rename(index=french)
    s.plot.barh(ax=ax)
    ax.set(title='Importances internes agrégées — Random Forest', xlabel="Réduction normalisée d'impureté", ylabel='Variable')
    save(fig, 'importance_variables.png')
    return paths
