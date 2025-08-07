#!/usr/bin/env python3
"""
Script pour analyser et comparer les résultats des expériences d'hyperparamètres.
"""

import json
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path


def load_all_results():
    """Load all experiment results."""
    results_dir = Path("hyperparameter_results/data")
    all_results = []
    
    if not results_dir.exists():
        print("No results directory found. Run experiments first.")
        return []
    
    for file_path in results_dir.glob("results_exp_*.json"):
        try:
            with open(file_path, 'r') as f:
                result = json.load(f)
                all_results.append(result)
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
    
    return all_results


def create_comparison_plots(all_results):
    """Create comparison plots for all experiments."""
    if not all_results:
        print("No results to plot.")
        return
    
    os.makedirs("hyperparameter_results/analysis", exist_ok=True)
    
    # 1. Final performance comparison
    plt.figure(figsize=(15, 10))
    
    # Sort by max average reward
    sorted_results = sorted(all_results, key=lambda x: x['max_avg_reward'], reverse=True)
    
    exp_names = [r['experiment_id'] for r in sorted_results]
    max_rewards = [r['max_avg_reward'] for r in sorted_results]
    final_rewards = [r['final_avg_reward'] for r in sorted_results]
    
    x = np.arange(len(exp_names))
    width = 0.35
    
    plt.subplot(2, 2, 1)
    plt.bar(x - width/2, max_rewards, width, label='Max Avg Reward', alpha=0.8)
    plt.bar(x + width/2, final_rewards, width, label='Final Avg Reward', alpha=0.8)
    plt.xlabel('Experiment ID')
    plt.ylabel('Reward')
    plt.title('Performance Comparison')
    plt.xticks(x, exp_names, rotation=45)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 2. Hyperparameter analysis
    plt.subplot(2, 2, 2)
    lrs = [r['hyperparams']['lr'] for r in all_results]
    rewards = [r['max_avg_reward'] for r in all_results]
    plt.scatter(lrs, rewards, alpha=0.7)
    plt.xlabel('Learning Rate')
    plt.ylabel('Max Avg Reward')
    plt.title('Learning Rate vs Performance')
    plt.grid(True, alpha=0.3)
    
    plt.subplot(2, 2, 3)
    hidden_dims = [r['hyperparams']['hidden_dim'] for r in all_results]
    plt.scatter(hidden_dims, rewards, alpha=0.7, color='orange')
    plt.xlabel('Hidden Dimension')
    plt.ylabel('Max Avg Reward')
    plt.title('Hidden Dimension vs Performance')
    plt.grid(True, alpha=0.3)
    
    plt.subplot(2, 2, 4)
    n_layers = [r['hyperparams']['n_layers'] for r in all_results]
    plt.scatter(n_layers, rewards, alpha=0.7, color='green')
    plt.xlabel('Number of Layers')
    plt.ylabel('Max Avg Reward')
    plt.title('Network Depth vs Performance')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig("hyperparameter_results/analysis/performance_comparison.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # 3. Learning curves comparison (top 5 experiments)
    plt.figure(figsize=(12, 8))
    
    top_5 = sorted_results[:5]
    colors = ['blue', 'red', 'green', 'orange', 'purple']
    
    for i, result in enumerate(top_5):
        if result['training_steps'] and result['avg_rewards']:
            plt.plot(result['training_steps'], result['avg_rewards'], 
                    color=colors[i], label=f"Exp {result['experiment_id']}", linewidth=2)
    
    plt.xlabel('Training Steps')
    plt.ylabel('Average Reward')
    plt.title('Learning Curves - Top 5 Experiments')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig("hyperparameter_results/analysis/top_learning_curves.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    print("Comparison plots saved to hyperparameter_results/analysis/")


def create_hyperparameter_heatmaps(all_results):
    """Create heatmaps showing hyperparameter effects."""
    if not all_results:
        return
    
    # Create DataFrame for easier analysis
    data = []
    for result in all_results:
        row = result['hyperparams'].copy()
        row['max_avg_reward'] = result['max_avg_reward']
        row['experiment_id'] = result['experiment_id']
        data.append(row)
    
    df = pd.DataFrame(data)
    
    # Group by hyperparameters and compute mean performance
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    hyperparams = ['lr', 'gamma', 'lam', 'clip_eps', 'n_layers', 'hidden_dim']
    
    for i, param in enumerate(hyperparams):
        if i < len(axes):
            grouped = df.groupby(param)['max_avg_reward'].agg(['mean', 'std', 'count'])
            
            x = list(grouped.index)
            y_mean = grouped['mean'].values
            y_std = grouped['std'].values
            
            axes[i].bar(x, y_mean, yerr=y_std, alpha=0.7, capsize=5)
            axes[i].set_xlabel(param)
            axes[i].set_ylabel('Mean Max Avg Reward')
            axes[i].set_title(f'Effect of {param}')
            axes[i].grid(True, alpha=0.3)
            
            # Add count annotations
            for j, (val, count) in enumerate(zip(x, grouped['count'].values)):
                axes[i].text(j, y_mean[j] + (y_std[j] if not np.isnan(y_std[j]) else 0), 
                           f'n={count}', ha='center', va='bottom', fontsize=8)
    
    plt.tight_layout()
    plt.savefig("hyperparameter_results/analysis/hyperparameter_effects.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    print("Hyperparameter effect plots saved.")


def generate_report(all_results):
    """Generate a detailed text report."""
    if not all_results:
        return
    
    sorted_results = sorted(all_results, key=lambda x: x['max_avg_reward'], reverse=True)
    
    report = []
    report.append("="*80)
    report.append("HYPERPARAMETER SEARCH ANALYSIS REPORT")
    report.append("="*80)
    report.append(f"Total experiments: {len(all_results)}")
    report.append("")
    
    # Best experiments
    report.append("TOP 5 EXPERIMENTS:")
    report.append("-" * 50)
    for i, result in enumerate(sorted_results[:5]):
        report.append(f"{i+1}. Experiment {result['experiment_id']}")
        report.append(f"   Max Avg Reward: {result['max_avg_reward']:.3f}")
        report.append(f"   Final Avg Reward: {result['final_avg_reward']:.3f}")
        report.append(f"   Hyperparams: {result['hyperparams']}")
        report.append(f"   Training time: {result['training_time']:.1f}s")
        report.append("")
    
    # Worst experiments
    report.append("WORST 3 EXPERIMENTS:")
    report.append("-" * 50)
    for i, result in enumerate(sorted_results[-3:]):
        report.append(f"{i+1}. Experiment {result['experiment_id']}")
        report.append(f"   Max Avg Reward: {result['max_avg_reward']:.3f}")
        report.append(f"   Hyperparams: {result['hyperparams']}")
        report.append("")
    
    # Statistics
    max_rewards = [r['max_avg_reward'] for r in all_results]
    final_rewards = [r['final_avg_reward'] for r in all_results]
    training_times = [r['training_time'] for r in all_results]
    
    report.append("OVERALL STATISTICS:")
    report.append("-" * 50)
    report.append(f"Max reward - Mean: {np.mean(max_rewards):.3f}, Std: {np.std(max_rewards):.3f}")
    report.append(f"Max reward - Best: {np.max(max_rewards):.3f}, Worst: {np.min(max_rewards):.3f}")
    report.append(f"Final reward - Mean: {np.mean(final_rewards):.3f}, Std: {np.std(final_rewards):.3f}")
    report.append(f"Training time - Mean: {np.mean(training_times):.1f}s, Total: {np.sum(training_times):.1f}s")
    report.append("")
    
    # Hyperparameter insights
    df = pd.DataFrame([{**r['hyperparams'], 'reward': r['max_avg_reward']} for r in all_results])
    
    report.append("HYPERPARAMETER INSIGHTS:")
    report.append("-" * 50)
    
    for param in ['lr', 'gamma', 'lam', 'clip_eps', 'n_layers', 'hidden_dim']:
        if param in df.columns:
            grouped = df.groupby(param)['reward'].mean().sort_values(ascending=False)
            report.append(f"{param.upper()}:")
            for val, mean_reward in grouped.head(3).items():
                count = (df[param] == val).sum()
                report.append(f"  {val}: {mean_reward:.3f} (n={count})")
            report.append("")
    
    # Save report
    report_text = "\n".join(report)
    with open("hyperparameter_results/analysis/detailed_report.txt", 'w') as f:
        f.write(report_text)
    
    print("Detailed report saved to hyperparameter_results/analysis/detailed_report.txt")
    
    # Also print summary to console
    print("\n" + "="*50)
    print("EXPERIMENT SUMMARY")
    print("="*50)
    if sorted_results:
        best = sorted_results[0]
        print(f"Best experiment: {best['experiment_id']}")
        print(f"Best reward: {best['max_avg_reward']:.3f}")
        print(f"Best hyperparams: {best['hyperparams']}")
    print(f"Total experiments: {len(all_results)}")
    print(f"Mean max reward: {np.mean(max_rewards):.3f} ± {np.std(max_rewards):.3f}")


def main():
    print("Loading experiment results...")
    all_results = load_all_results()
    
    if not all_results:
        print("No experiment results found. Run hyperparameter_search.py first.")
        return
    
    print(f"Found {len(all_results)} experiments.")
    
    # Create analysis directory
    os.makedirs("hyperparameter_results/analysis", exist_ok=True)
    
    # Generate all analyses
    print("Creating comparison plots...")
    create_comparison_plots(all_results)
    
    print("Creating hyperparameter effect plots...")
    try:
        create_hyperparameter_heatmaps(all_results)
    except Exception as e:
        print(f"Error creating heatmaps: {e}")
    
    print("Generating detailed report...")
    generate_report(all_results)
    
    print("\nAnalysis complete! Check hyperparameter_results/analysis/ for results.")


if __name__ == "__main__":
    main()
