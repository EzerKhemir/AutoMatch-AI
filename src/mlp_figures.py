"""French, report-ready figures made only from measured MLP/RF results."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from preprocessing import LABELS


def save_mlp_figures(result, directory, root):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    def save(fig, filename):
        path = directory / filename
        fig.tight_layout()
        fig.savefig(path, dpi=180, bbox_inches='tight')
        plt.close(fig)
        paths.append(path.relative_to(root).as_posix())
    fig, ax = plt.subplots(figsize=(9, 4))
    history = result['training']['history']
    ax.plot([x['epoch'] for x in history], [x['loss'] for x in history])
    ax.set(title="MLP — perte d'entraînement du modèle final", xlabel='Époque', ylabel='Perte (entropie croisée avec régularisation)')
    save(fig, 'perte_entrainement_mlp.png')
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.heatmap(result['metrics']['confusion_matrix'], annot=True, fmt='d', cmap='Blues',
                xticklabels=LABELS, yticklabels=LABELS, ax=ax)
    ax.set(title='MLP — matrice de confusion sur le test réservé', xlabel='Classe prédite', ylabel='Classe réelle')
    save(fig, 'matrice_confusion_mlp.png')
    names = ['Référence majoritaire', 'Random Forest', 'Réseau MLP']
    comparison = result['comparison']
    for metric, title, ylabel, filename in [
        ('accuracy', 'Comparaison des modèles — exactitude sur le même test', 'Exactitude', 'comparaison_accuracy.png'),
        ('macro_f1', 'Comparaison des modèles — F1 macro sur le même test', 'F1 macro', 'comparaison_f1_macro.png')]:
        fig, ax = plt.subplots(figsize=(9, 4))
        values = [value[metric] for value in comparison.values()]
        bars = ax.bar(names, values, color=['#8c8c8c', '#4477aa', '#ee7733'])
        ax.bar_label(bars, labels=[f'{value:.4f}' for value in values], padding=3)
        ax.set(title=title, xlabel='Modèle', ylabel=ylabel, ylim=(0, 1))
        save(fig, filename)
    fig, ax = plt.subplots(figsize=(9, 4))
    values = {name: [value['classification_report'][label]['f1-score'] for label in LABELS]
              for name, value in zip(names, comparison.values())}
    pd.DataFrame(values, index=LABELS).plot.bar(ax=ax, rot=10)
    ax.set(title='Comparaison du F1 par segment de prix', xlabel='Classe réelle', ylabel='F1 par classe', ylim=(0, 1))
    save(fig, 'comparaison_f1_classes.png')
    fig, ax = plt.subplots(figsize=(9, 4))
    selected = result['cross_validation']['candidates'][result['cross_validation']['best_candidate_index']]
    for fold in selected['folds']:
        records = fold['training']['history']
        ax.plot([x['epoch'] for x in records], [x['validation_macro_f1'] for x in records], label=f"Pli {fold['fold']}")
    ax.set(title='MLP retenu — validation groupée pendant l’entraînement', xlabel='Époque', ylabel='F1 macro de validation')
    ax.legend(title='Validation interne')
    save(fig, 'validation_mlp.png')
    return paths
