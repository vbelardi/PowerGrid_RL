#!/usr/bin/env python3
"""
Script pour afficher le détail des expériences générées.
"""

import sys
import os
sys.path.append(os.getcwd())

from parallel_hyperparameter_search import load_experiment_config

def show_experiment_details():
    """Show details of all generated experiments."""
    experiments = load_experiment_config()
    
    print(f"{'='*80}")
    print(f"DETAILED EXPERIMENT LIST")
    print(f"{'='*80}")
    
    gnn_count = 0
    gat_count = 0
    
    for i, (hyperparams, experiment_id, max_steps, model_type) in enumerate(experiments):
        if model_type == 'GNN':
            gnn_count += 1
        else:
            gat_count += 1
            
        print(f"{i+1:2d}. {experiment_id} ({model_type})")
        print(f"    lr={hyperparams['lr']}, gamma={hyperparams['gamma']}, lam={hyperparams['lam']}")
        print(f"    clip_eps={hyperparams['clip_eps']}, n_layers={hyperparams['n_layers']}, hidden_dim={hyperparams['hidden_dim']}")
        
        if model_type == 'GAT':
            print(f"    heads={hyperparams['heads']}, dropout={hyperparams['dropout']}")
        print()
    
    print(f"{'='*80}")
    print(f"SUMMARY:")
    print(f"  GNN experiments: {gnn_count}")
    print(f"  GAT experiments: {gat_count}")
    print(f"  Total experiments: {len(experiments)}")
    print(f"{'='*80}")
    
    print(f"\nWith 8 parallel processes:")
    print(f"  First 8 experiments will start immediately:")
    for i in range(min(8, len(experiments))):
        exp = experiments[i]
        print(f"    Process {i+1}: {exp[1]} ({exp[3]})")
    
    if len(experiments) > 8:
        print(f"  Remaining {len(experiments) - 8} experiments will start as processes complete")

if __name__ == "__main__":
    show_experiment_details()
