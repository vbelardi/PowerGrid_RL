#!/usr/bin/env python3
"""
Script rapide pour créer quelques modèles d'exemple pour tester le système.
Utile pour tester test_best_models.py sans attendre des heures d'entraînement.
"""

import torch
import json
import os
from datetime import datetime

from Gnn import GNN
from Gat import GAT


def create_dummy_results():
    """Create dummy hyperparameter search results for testing."""
    
    # Create directories
    os.makedirs("hyperparameter_results/models", exist_ok=True)
    os.makedirs("hyperparameter_results/data", exist_ok=True)
    
    # Dummy hyperparameters
    gnn_params = [
        {'lr': 0.001, 'gamma': 0.99, 'lam': 0.95, 'clip_eps': 0.2, 'n_layers': 3, 'hidden_dim': 64},
        {'lr': 0.002, 'gamma': 0.99, 'lam': 0.95, 'clip_eps': 0.2, 'n_layers': 2, 'hidden_dim': 32},
        {'lr': 0.001, 'gamma': 0.99, 'lam': 0.95, 'clip_eps': 0.2, 'n_layers': 4, 'hidden_dim': 128},
    ]
    
    gat_params = [
        {'lr': 0.001, 'gamma': 0.99, 'lam': 0.95, 'clip_eps': 0.2, 'n_layers': 3, 'hidden_dim': 64, 'heads': 4, 'dropout': 0.1},
        {'lr': 0.002, 'gamma': 0.99, 'lam': 0.95, 'clip_eps': 0.2, 'n_layers': 3, 'hidden_dim': 64, 'heads': 8, 'dropout': 0.0},
        {'lr': 0.001, 'gamma': 0.99, 'lam': 0.95, 'clip_eps': 0.2, 'n_layers': 4, 'hidden_dim': 128, 'heads': 4, 'dropout': 0.1},
    ]
    
    device = torch.device("cpu")  # Use CPU for dummy models
    
    print("Creating dummy models for testing...")
    
    # Create GNN models
    for i, params in enumerate(gnn_params):
        exp_id = f"GNN_{i+1:03d}"
        
        # Create model
        model = GNN(
            node_feat_dim=4,
            edge_feat_dim=5,
            hidden_dim=params['hidden_dim'],
            n_layers=params['n_layers']
        )
        
        # Save model
        model_path = f"hyperparameter_results/models/model_GNN_exp_{exp_id}.pt"
        torch.save(model.state_dict(), model_path)
        
        # Create dummy results
        result = {
            'experiment_id': exp_id,
            'model_type': 'GNN',
            'hyperparams': params,
            'training_steps': list(range(0, 15000, 100)),
            'avg_rewards': [0.5 + 0.3 * (i+1) + 0.1 * j/150 for j in range(150)],  # Fake increasing rewards
            'step_losses': [2.0 - 1.5 * j/150 for j in range(150)],  # Fake decreasing losses
            'step_entropies': [1.0 - 0.5 * j/150 for j in range(150)],  # Fake decreasing entropy
            'final_avg_reward': 0.8 + 0.3 * (i+1),
            'max_avg_reward': 0.9 + 0.3 * (i+1),
            'best_episode_reward': 1.0 + 0.4 * (i+1),
            'training_time': 1800 + 300 * i,
            'total_episodes': 500 + 50 * i
        }
        
        # Save results
        results_path = f"hyperparameter_results/data/results_GNN_exp_{exp_id}.json"
        with open(results_path, 'w') as f:
            json.dump(result, f, indent=2)
        
        print(f"  Created GNN model {exp_id} with max reward {result['max_avg_reward']:.2f}")
    
    # Create GAT models
    for i, params in enumerate(gat_params):
        exp_id = f"GAT_{i+1:03d}"
        
        # Create model
        model = GAT(
            node_feat_dim=4,
            edge_feat_dim=5,
            hidden_dim=params['hidden_dim'],
            n_layers=params['n_layers'],
            heads=params['heads'],
            dropout=params['dropout']
        )
        
        # Save model
        model_path = f"hyperparameter_results/models/model_GAT_exp_{exp_id}.pt"
        torch.save(model.state_dict(), model_path)
        
        # Create dummy results
        result = {
            'experiment_id': exp_id,
            'model_type': 'GAT',
            'hyperparams': params,
            'training_steps': list(range(0, 15000, 100)),
            'avg_rewards': [0.6 + 0.2 * (i+1) + 0.15 * j/150 for j in range(150)],  # Fake increasing rewards
            'step_losses': [2.2 - 1.6 * j/150 for j in range(150)],  # Fake decreasing losses
            'step_entropies': [1.1 - 0.6 * j/150 for j in range(150)],  # Fake decreasing entropy
            'final_avg_reward': 0.9 + 0.2 * (i+1),
            'max_avg_reward': 1.0 + 0.2 * (i+1),
            'best_episode_reward': 1.1 + 0.3 * (i+1),
            'training_time': 2000 + 400 * i,
            'total_episodes': 450 + 60 * i
        }
        
        # Save results
        results_path = f"hyperparameter_results/data/results_GAT_exp_{exp_id}.json"
        with open(results_path, 'w') as f:
            json.dump(result, f, indent=2)
        
        print(f"  Created GAT model {exp_id} with max reward {result['max_avg_reward']:.2f}")
    
    print(f"\nDummy models created! You can now test with:")
    print(f"python test_best_models.py --top_n 2 --episodes 5 --cases case30 case39")


if __name__ == "__main__":
    create_dummy_results()
