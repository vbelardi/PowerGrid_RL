# Guide d'Utilisation du Système de Recherche d'Hyperparamètres Parallèle

## Vue d'ensemble

Ce projet fournit un système complet pour entraîner des modèles GNN et GAT sur des environnements de réseau électrique avec recherche d'hyperparamètres parallélisée.

## Scripts Disponibles

### 1. Scripts d'Entraînement Parallèle

#### `simple_parallel_search.py` (Recommandé)
Script simplifié pour l'exécution parallèle avec ProcessPoolExecutor.

```bash
# Entraînement avec 4 processus parallèles (défaut)
python simple_parallel_search.py

# Personnaliser le nombre de workers
python simple_parallel_search.py --workers 6

# Vérifier l'aide
python simple_parallel_search.py --help
```

#### `parallel_hyperparameter_search.py`
Script avancé avec gestion GPU et monitoring détaillé.

```bash
# Exécution parallèle avancée
python parallel_hyperparameter_search.py --parallel 4

# Mode séquentiel pour debugging
python parallel_hyperparameter_search.py --sequential
```

#### `hyperparameter_search.py`
Script original avec support multiprocessing intégré.

```bash
# Mode parallèle
python hyperparameter_search.py --parallel

# Mode séquentiel
python hyperparameter_search.py
```

### 2. Scripts de Test et Validation

#### `test_system.py`
Test complet du système avant exécution.

```bash
# Test complet (recommandé avant première utilisation)
python test_system.py

# Test rapide (sans entraînement)
python test_system.py --quick
```

#### `test_best_models.py`
Évaluation des meilleurs modèles sur plusieurs cas de test.

```bash
# Test de tous les meilleurs modèles
python test_best_models.py

# Test avec cas spécifiques
python test_best_models.py --cases case30 case118 case300
```

### 3. Scripts d'Analyse

#### `analyze_results.py`
Analyse et visualisation des résultats.

```bash
# Analyse standard
python analyze_results.py

# Analyser un répertoire spécifique
python analyze_results.py --results_dir mon_repertoire

# Exporter plus de configurations
python analyze_results.py --top_n 10
```

## Workflow Recommandé

### 1. Première Installation et Test

```bash
# 1. Tester le système
python test_system.py

# 2. Si les tests passent, faire un test rapide
python test_system.py --quick
```

### 2. Lancement de la Recherche d'Hyperparamètres

```bash
# Option A: Script simplifié (recommandé)
python simple_parallel_search.py --workers 4

# Option B: Script avancé avec monitoring
python parallel_hyperparameter_search.py --parallel 4
```

### 3. Monitoring de l'Exécution

Les résultats sont sauvegardés en temps réel dans :
- `hyperparameter_results/`
- `hyperparameter_results/data/` (résultats individuels)
- `hyperparameter_results/models/` (modèles sauvegardés)

Vous pouvez surveiller le progrès en temps réel :

```bash
# Surveiller les fichiers de résultats
watch -n 5 "ls -la hyperparameter_results/data/ | wc -l"

# Vérifier les derniers résultats
tail -f hyperparameter_results/*.log
```

### 4. Analyse des Résultats

```bash
# Analyser tous les résultats
python analyze_results.py

# Voir le résumé
cat hyperparameter_results/summary.json

# Voir les meilleures configurations
cat hyperparameter_results/best_configs.json
```

### 5. Test des Meilleurs Modèles

```bash
# Tester les meilleurs modèles sur différents cas
python test_best_models.py
```

## Configuration des Hyperparamètres

### Paramètres GNN
- `lr`: Learning rate (5e-4, 1e-3, 2e-3)
- `gamma`: Discount factor (0.99)
- `lam`: GAE lambda (0.95)
- `clip_eps`: PPO clipping (0.2)
- `n_layers`: Nombre de couches (2, 3, 4)
- `hidden_dim`: Dimension cachée (32, 64, 128)

### Paramètres GAT Supplémentaires
- `heads`: Nombre de têtes d'attention (4, 8)
- `dropout`: Taux de dropout (0.1, 0.2)

## Structure des Résultats

```
hyperparameter_results/
├── data/                          # Résultats individuels
│   ├── results_exp_GNN_001.json
│   ├── results_exp_GAT_001.json
│   └── ...
├── models/                        # Modèles sauvegardés
│   ├── best_power_grid_model_GNN_001.pt
│   ├── final_power_grid_model_GNN_001.pt
│   └── ...
├── all_results_final.json         # Tous les résultats finaux
├── all_results_intermediate.json  # Résultats intermédiaires
├── summary.json                   # Résumé des résultats
├── best_configs.json             # Meilleures configurations
├── experiment_config.json        # Configuration des expériences
└── analysis_plots.png            # Graphiques d'analyse
```

## Performance et Ressources

### Recommandations GPU
- **1 GPU**: 2-3 processus parallèles
- **2+ GPUs**: 4-6 processus parallèles
- **CPU only**: 2-4 processus selon les cœurs

### Gestion Mémoire
- Limitation automatique à 25% de la mémoire GPU par processus
- Monitoring de la mémoire CUDA intégré
- Nettoyage automatique entre expériences

### Temps d'Exécution Estimé
- **1 expérience**: ~15-30 minutes (12000 steps)
- **Toutes les expériences** (~15-20 total):
  - Séquentiel: 4-8 heures
  - Parallèle (4 workers): 1-2 heures

## Dépannage

### Problèmes Courants

1. **Erreur CUDA out of memory**
   ```bash
   # Réduire le nombre de workers
   python simple_parallel_search.py --workers 2
   ```

2. **Erreur d'importation**
   ```bash
   # Vérifier l'environnement
   python test_system.py --quick
   ```

3. **Résultats vides**
   ```bash
   # Vérifier les logs
   ls -la hyperparameter_results/
   cat hyperparameter_results/*.log
   ```

### Debug Mode

```bash
# Mode séquentiel pour debugging
python parallel_hyperparameter_search.py --sequential

# Test avec une seule expérience
python custom_experiments.py --model GNN --lr 1e-3 --hidden_dim 64
```

## Personnalisation

### Modifier les Hyperparamètres

Éditez les grilles de paramètres dans :
- `simple_parallel_search.py` → fonction `generate_experiment_configs()`
- `parallel_hyperparameter_search.py` → classe `ExperimentRunner`

### Ajouter de Nouveaux Cas de Test

Éditez `test_best_models.py` pour ajouter de nouveaux cas de réseau électrique.

### Ajuster les Ressources

Modifiez les paramètres de ressources dans :
- `torch.cuda.set_per_process_memory_fraction(0.25)` pour l'allocation GPU
- `max_workers` pour le nombre de processus parallèles

## Utilisation Avancée

### Exécution sur Cluster

```bash
# Avec SLURM
sbatch --gres=gpu:2 --cpus-per-task=8 run_parallel_search.sh

# Avec SGE
qsub -l gpu=2 -pe smp 8 run_parallel_search.sh
```

### Configuration Custom

```python
# Créer vos propres expériences
from hyperparameter_search import train_model

custom_params = {
    'lr': 5e-4,
    'gamma': 0.99,
    'lam': 0.95,
    'clip_eps': 0.2,
    'n_layers': 4,
    'hidden_dim': 128
}

result = train_model(custom_params, "CUSTOM_001", 15000, "GNN")
```

Pour plus d'informations, consultez les commentaires dans chaque script.
