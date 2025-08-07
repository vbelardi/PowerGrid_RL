#!/usr/bin/env python3
"""
Script pour lancer des expériences d'entraînement avec différents hyperparamètres.
Usage:
    python custom_experiments.py --lr 0.001 --gamma 0.99 --hidden_dim 128
    python custom_experiments.py --config experiments_config.json
"""

import argparse
import json
import os
from hyperparameter_search import train_model
from datetime import datetime


def parse_args():
    parser = argparse.ArgumentParser(description='Train GNN/GAT with custom hyperparameters')
    
    # Model type
    parser.add_argument('--model_type', type=str, default='GNN', choices=['GNN', 'GAT'], help='Model type to train')
    
    # Hyperparameters
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--gamma', type=float, default=0.99, help='Discount factor')
    parser.add_argument('--lam', type=float, default=0.95, help='GAE lambda')
    parser.add_argument('--clip_eps', type=float, default=0.2, help='PPO clip epsilon')
    parser.add_argument('--n_layers', type=int, default=3, help='Number of GNN layers')
    parser.add_argument('--hidden_dim', type=int, default=64, help='Hidden dimension')
    
    # GAT-specific parameters
    parser.add_argument('--heads', type=int, default=4, help='Number of attention heads (GAT only)')
    parser.add_argument('--dropout', type=float, default=0.1, help='Dropout rate (GAT only)')
    
    # Training parameters
    parser.add_argument('--max_steps', type=int, default=15000, help='Maximum training steps')
    parser.add_argument('--exp_name', type=str, default=None, help='Experiment name')
    
    # Configuration file
    parser.add_argument('--config', type=str, default=None, help='JSON config file with experiments')
    
    return parser.parse_args()


def load_config(config_file):
    """Load experiments from JSON config file."""
    with open(config_file, 'r') as f:
        config = json.load(f)
    return config


def main():
    args = parse_args()
    
    if args.config:
        # Load experiments from config file
        config = load_config(args.config)
        experiments = config.get('experiments', [])
        
        print(f"Loading {len(experiments)} experiments from {args.config}")
        
        for i, exp in enumerate(experiments):
            hyperparams = exp.get('hyperparams', {})
            exp_name = exp.get('name', f"config_exp_{i+1}")
            max_steps = exp.get('max_steps', 15000)
            model_type = exp.get('model_type', 'GNN')
            
            print(f"\nRunning experiment: {exp_name} ({model_type})")
            train_model(hyperparams, exp_name, max_steps, model_type)
            
    else:
        # Single experiment with command line args
        hyperparams = {
            'lr': args.lr,
            'gamma': args.gamma,
            'lam': args.lam,
            'clip_eps': args.clip_eps,
            'n_layers': args.n_layers,
            'hidden_dim': args.hidden_dim
        }
        
        # Add GAT-specific parameters if needed
        if args.model_type == 'GAT':
            hyperparams.update({
                'heads': args.heads,
                'dropout': args.dropout
            })
        
        exp_name = args.exp_name or f"custom_{args.model_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        print(f"Running single experiment: {exp_name} ({args.model_type})")
        print(f"Hyperparameters: {hyperparams}")
        
        train_model(hyperparams, exp_name, args.max_steps, args.model_type)


if __name__ == "__main__":
    main()
