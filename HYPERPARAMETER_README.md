# Recherche d'Hyperparamètres pour GNN et GAT PowerGrid

Ce dossier contient des scripts pour entraîner des modèles GNN et GAT avec différents hyperparamètres, les analyser et les tester sur différents cas de réseaux électriques.

## Scripts Disponibles

### 1. `hyperparameter_search.py`
Script principal qui lance une recherche automatique d'hyperparamètres pour GNN et GAT.

**Paramètres variés :**
- `lr` : Taux d'apprentissage [5e-4, 1e-3, 2e-3]
- `gamma` : Facteur de discount [0.95, 0.99, 0.995]
- `lam` : Lambda pour GAE [0.9, 0.95, 0.98]
- `clip_eps` : Epsilon pour PPO clipping [0.1, 0.2, 0.3]
- `n_layers` : Nombre de couches [2, 3, 4]
- `hidden_dim` : Dimension cachée [32, 64, 128]

**Paramètres spécifiques GAT :**
- `heads` : Nombre de têtes d'attention [2, 4, 8]
- `dropout` : Taux de dropout [0.0, 0.1, 0.2]

**Usage :**
```bash
python hyperparameter_search.py
```

### 2. `custom_experiments.py`
Script pour lancer des expériences personnalisées GNN ou GAT.

**Usage avec paramètres en ligne de commande :**
```bash
# GNN
python custom_experiments.py --model_type GNN --lr 0.001 --hidden_dim 128

# GAT
python custom_experiments.py --model_type GAT --lr 0.001 --heads 8 --dropout 0.1
```

### 3. `test_best_models.py` 🆕
Script pour tester les meilleurs modèles sur différents cas de test.

**Cas de test supportés :**
- case30, case39, case57, case300
- case1354pegase, case1888rte, case2848rte, case3120sp

**Usage :**
```bash
python test_best_models.py --top_n 3 --episodes 20
```

### 4. `analyze_results.py`
Script pour analyser les résultats d'hyperparamètres.

### 5. `run_experiments.sh`
Interface interactive complète mise à jour.

## Structure des Résultats

Après avoir lancé des expériences, la structure suivante est créée :

```
hyperparameter_results/
├── models/                     # Modèles sauvegardés
│   ├── model_GNN_exp_001.pt
│   ├── model_GAT_exp_001.pt
│   └── ...
├── data/                       # Données d'entraînement
│   ├── results_GNN_exp_001.json
│   ├── results_GAT_exp_001.json
│   └── ...
├── plots/                      # Courbes d'apprentissage
│   ├── learning_curve_GNN_exp_001.png
│   ├── learning_curve_GAT_exp_001.png
│   └── ...
├── analysis/                   # Analyses comparatives
│   ├── performance_comparison.png
│   ├── hyperparameter_effects.png
│   └── detailed_report.txt
└── experiment_config.json      # Configuration des expériences

model_evaluation_results/        # Résultats des tests
├── comprehensive_results_*.json
├── summary_*.csv
├── analysis_plots_*.png
└── evaluation_report_*.txt
```

## Exemples d'Usage

### 1. Recherche complète d'hyperparamètres (GNN + GAT)
```bash
python hyperparameter_search.py
# ou via l'interface
./run_experiments.sh
```

### 2. Tester des hyperparamètres spécifiques
```bash
# Test GNN avec learning rate élevé
python custom_experiments.py --model_type GNN --lr 0.005 --exp_name "gnn_high_lr"

# Test GAT avec plus d'attention
python custom_experiments.py --model_type GAT --heads 8 --dropout 0.0 --exp_name "gat_high_attention"
```

### 3. Tester les meilleurs modèles
```bash
# Teste les 3 meilleurs modèles de chaque type sur tous les cas
python test_best_models.py --top_n 3 --episodes 20

# Teste seulement sur certains cas
python test_best_models.py --cases case30 case39 case57
```

## Configuration Personnalisée

Vous pouvez créer votre propre fichier de configuration JSON :

```json
{
  "experiments": [
    {
      "name": "mon_experience",
      "hyperparams": {
        "lr": 0.002,
        "gamma": 0.99,
        "lam": 0.95,
        "clip_eps": 0.2,
        "n_layers": 3,
        "hidden_dim": 64
      },
      "max_steps": 20000
    }
  ]
}
```

## Sortie des Résultats

### Métriques Sauvegardées
Pour chaque expérience, les métriques suivantes sont sauvegardées :
- Récompense moyenne par épisode (fenêtre glissante de 10)
- Perte de politique et d'entropie
- Meilleure récompense moyenne atteinte
- Temps d'entraînement
- Nombre total d'épisodes

### Analyses Générées
Le script d'analyse génère :
- **Comparaison de performance** : Graphiques comparant tous les modèles
- **Effets des hyperparamètres** : Analyse de l'impact de chaque hyperparamètre
- **Courbes d'apprentissage** : Évolution de la performance pendant l'entraînement
- **Rapport détaillé** : Résumé textuel avec recommandations

## Conseils d'Utilisation

1. **Commencez petit** : Testez d'abord avec `custom_experiments.py` avant de lancer la recherche complète
2. **Surveillez les ressources** : La recherche complète peut prendre plusieurs heures
3. **Analysez régulièrement** : Utilisez `analyze_results.py` même pendant que d'autres expériences tournent
4. **Sauvegardez les résultats** : Les résultats sont dans `hyperparameter_results/`

## Dépendances Requises

Assurez-vous d'avoir installé :
- torch
- torch_geometric
- gymnasium
- pandapower
- matplotlib
- numpy
- pandas (pour l'analyse)

## Personnalisation

Pour ajouter de nouveaux hyperparamètres à optimiser, modifiez la variable `hyperparameter_grid` dans `hyperparameter_search.py`.

Pour changer les métriques d'évaluation, modifiez la fonction `train_model` dans le même fichier.
