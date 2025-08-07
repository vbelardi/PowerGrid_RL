#!/bin/bash

# Script de lancement rapide pour les expériences d'hyperparamètres

echo "=== RECHERCHE D'HYPERPARAMÈTRES POUR GNN POWERGRID ==="
echo ""

# Vérifier si Python est disponible
if ! command -v python &> /dev/null; then
    echo "Erreur: Python n'est pas installé ou n'est pas dans le PATH"
    exit 1
fi

# Fonction pour afficher le menu
show_menu() {
    echo "Choisissez une option:"
    echo "1) Lancer une recherche complète d'hyperparamètres GNN et GAT (~40 expériences)"
    echo "2) Lancer une expérience personnalisée (GNN ou GAT)"
    echo "3) Lancer des expériences prédéfinies (experiments_config.json)"
    echo "4) Tester les meilleurs modèles sur les cas de test"
    echo "5) Analyser les résultats d'hyperparamètres"
    echo "6) Nettoyer les résultats précédents"
    echo "7) Afficher l'aide"
    echo "q) Quitter"
    echo ""
    read -p "Votre choix: " choice
}

# Fonction pour lancer une expérience personnalisée
custom_experiment() {
    echo ""
    echo "=== EXPÉRIENCE PERSONNALISÉE ==="
    
    echo "Choisissez le type de modèle:"
    echo "1) GNN (Graph Neural Network)"
    echo "2) GAT (Graph Attention Network)"
    read -p "Votre choix (1 ou 2): " model_choice
    
    if [[ $model_choice == "1" ]]; then
        model_type="GNN"
    elif [[ $model_choice == "2" ]]; then
        model_type="GAT"
    else
        echo "Choix invalide, utilisation de GNN par défaut"
        model_type="GNN"
    fi
    
    echo ""
    echo "Paramètres généraux:"
    read -p "Learning rate (défaut: 0.001): " lr
    lr=${lr:-0.001}
    
    read -p "Gamma (défaut: 0.99): " gamma
    gamma=${gamma:-0.99}
    
    read -p "Lambda (défaut: 0.95): " lam
    lam=${lam:-0.95}
    
    read -p "Clip epsilon (défaut: 0.2): " clip_eps
    clip_eps=${clip_eps:-0.2}
    
    read -p "Nombre de couches (défaut: 3): " n_layers
    n_layers=${n_layers:-3}
    
    read -p "Dimension cachée (défaut: 64): " hidden_dim
    hidden_dim=${hidden_dim:-64}
    
    # Paramètres spécifiques GAT
    if [[ $model_type == "GAT" ]]; then
        echo ""
        echo "Paramètres spécifiques GAT:"
        read -p "Nombre de têtes d'attention (défaut: 4): " heads
        heads=${heads:-4}
        
        read -p "Dropout rate (défaut: 0.1): " dropout
        dropout=${dropout:-0.1}
    fi
    
    read -p "Nom de l'expérience (défaut: custom): " exp_name
    exp_name=${exp_name:-custom}
    
    echo ""
    echo "Lancement de l'expérience $model_type avec les paramètres:"
    echo "  modèle: $model_type"
    echo "  lr: $lr"
    echo "  gamma: $gamma"
    echo "  lam: $lam"
    echo "  clip_eps: $clip_eps"
    echo "  n_layers: $n_layers"
    echo "  hidden_dim: $hidden_dim"
    if [[ $model_type == "GAT" ]]; then
        echo "  heads: $heads"
        echo "  dropout: $dropout"
    fi
    echo "  nom: $exp_name"
    echo ""
    
    if [[ $model_type == "GAT" ]]; then
        python custom_experiments.py \
            --model_type GAT \
            --lr $lr \
            --gamma $gamma \
            --lam $lam \
            --clip_eps $clip_eps \
            --n_layers $n_layers \
            --hidden_dim $hidden_dim \
            --heads $heads \
            --dropout $dropout \
            --exp_name $exp_name
    else
        python custom_experiments.py \
            --model_type GNN \
            --lr $lr \
            --gamma $gamma \
            --lam $lam \
            --clip_eps $clip_eps \
            --n_layers $n_layers \
            --hidden_dim $hidden_dim \
            --exp_name $exp_name
    fi
}

# Fonction pour nettoyer les résultats
clean_results() {
    echo ""
    echo "Options de nettoyage:"
    echo "1) Supprimer les résultats d'hyperparamètres"
    echo "2) Supprimer les résultats de test des modèles"
    echo "3) Supprimer tous les résultats"
    read -p "Votre choix (1/2/3): " clean_choice
    
    case $clean_choice in
        1)
            read -p "Supprimer les résultats d'hyperparamètres? (y/N): " confirm
            if [[ $confirm =~ ^[Yy]$ ]]; then
                if [ -d "hyperparameter_results" ]; then
                    rm -rf hyperparameter_results
                    echo "Résultats d'hyperparamètres supprimés."
                else
                    echo "Aucun résultat d'hyperparamètres à supprimer."
                fi
            fi
            ;;
        2)
            read -p "Supprimer les résultats de test des modèles? (y/N): " confirm
            if [[ $confirm =~ ^[Yy]$ ]]; then
                if [ -d "model_evaluation_results" ]; then
                    rm -rf model_evaluation_results
                    echo "Résultats de test supprimés."
                else
                    echo "Aucun résultat de test à supprimer."
                fi
            fi
            ;;
        3)
            read -p "Supprimer TOUS les résultats? (y/N): " confirm
            if [[ $confirm =~ ^[Yy]$ ]]; then
                if [ -d "hyperparameter_results" ]; then
                    rm -rf hyperparameter_results
                fi
                if [ -d "model_evaluation_results" ]; then
                    rm -rf model_evaluation_results
                fi
                echo "Tous les résultats supprimés."
            fi
            ;;
        *)
            echo "Suppression annulée."
            ;;
    esac
}

# Fonction pour afficher l'aide
show_help() {
    echo ""
    echo "=== AIDE ==="
    echo ""
    echo "Ce script permet de lancer facilement des expériences d'entraînement"
    echo "de modèles GNN avec différents hyperparamètres."
    echo ""
    echo "Types d'expériences disponibles:"
    echo ""
    echo "1. RECHERCHE COMPLÈTE:"
    echo "   - Lance ~25 expériences automatiquement"
    echo "   - Teste différentes combinaisons d'hyperparamètres"
    echo "   - Peut prendre plusieurs heures"
    echo ""
    echo "2. EXPÉRIENCE PERSONNALISÉE:"
    echo "   - Permet de choisir manuellement les hyperparamètres"
    echo "   - Lance une seule expérience"
    echo "   - Plus rapide pour tester des idées spécifiques"
    echo ""
    echo "3. EXPÉRIENCES PRÉDÉFINIES:"
    echo "   - Utilise le fichier experiments_config.json"
    echo "   - Contient 5 expériences intéressantes"
    echo "   - Bon compromis entre vitesse et couverture"
    echo ""
    echo "4. ANALYSE:"
    echo "   - Analyse tous les résultats existants"
    echo "   - Génère des graphiques de comparaison"
    echo "   - Crée un rapport détaillé"
    echo ""
    echo "Les résultats sont sauvegardés dans le dossier 'hyperparameter_results/'"
    echo ""
    echo "Pour plus d'informations, consultez HYPERPARAMETER_README.md"
    echo ""
}

# Boucle principale
while true; do
    show_menu
    
    case $choice in
        1)
            echo ""
            echo "=== RECHERCHE COMPLÈTE D'HYPERPARAMÈTRES GNN ET GAT ==="
            echo "Attention: Cela peut prendre plusieurs heures!"
            echo "Environ 40 expériences seront lancées (GNN + GAT)"
            echo ""
            read -p "Continuer? (y/N): " confirm
            
            if [[ $confirm =~ ^[Yy]$ ]]; then
                python hyperparameter_search.py
            else
                echo "Recherche annulée."
            fi
            ;;
        2)
            custom_experiment
            ;;
        3)
            echo ""
            echo "=== EXPÉRIENCES PRÉDÉFINIES ==="
            
            if [ -f "experiments_config.json" ]; then
                echo "Lancement des expériences depuis experiments_config.json"
                python custom_experiments.py --config experiments_config.json
            else
                echo "Erreur: Le fichier experiments_config.json n'existe pas."
            fi
            ;;
        4)
            echo ""
            echo "=== TEST DES MEILLEURS MODÈLES ==="
            
            if [ -d "hyperparameter_results" ]; then
                echo "Lancement des tests sur les cas: case30, case39, case57, case300, case1354pegase, case1888rte, case2848rte, case3120sp"
                echo "Cela peut prendre du temps..."
                echo ""
                read -p "Continuer? (y/N): " confirm
                
                if [[ $confirm =~ ^[Yy]$ ]]; then
                    python test_best_models.py
                else
                    echo "Test annulé."
                fi
            else
                echo "Aucun résultat d'hyperparamètres trouvé. Lancez d'abord des expériences."
            fi
            ;;
        5)
            echo ""
            echo "=== ANALYSE DES RÉSULTATS D'HYPERPARAMÈTRES ==="
            
            if [ -d "hyperparameter_results" ]; then
                python analyze_results.py
            else
                echo "Aucun résultat trouvé. Lancez d'abord des expériences."
            fi
            ;;
        6)
            clean_results
            ;;
        7)
            show_help
            ;;
        q|Q)
            echo "Au revoir!"
            exit 0
            ;;
        *)
            echo "Option invalide. Essayez à nouveau."
            ;;
    esac
    
    echo ""
    read -p "Appuyez sur Entrée pour continuer..."
    echo ""
done
