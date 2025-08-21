#!/usr/bin/env python3
"""
Script de test complet pour évaluer les meilleurs modèles GNN et GAT 
sur différents cas de test du réseau électrique.
"""

import torch
import numpy as np
import pandas as pd
import json
import os
import time
import argparse
from pathlib import Path
from collections import defaultdict
from datetime import datetime
import matplotlib.pyplot as plt

from Gnn import GNN
from Gat import GAT
from PowerGridEnv import PowerGridEnv
from Train_GNN_PPO import obs_to_data, PPOAgent


class ModelTester:
    def __init__(self, test_cases=None, device=None):
        """
        Initialize the model tester.
        
        Args:
            test_cases: List of power grid test cases
            device: Torch device to use
        """
        self.test_cases = test_cases or ["case30", "case39", "case57", "case300", 
                                        "case1354pegase", "case1888rte", "case2848rte", "case3120sp"]
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.results = []
        
        print(f"Initialized ModelTester with device: {self.device}")
        print(f"Test cases: {self.test_cases}")
    
    def load_model(self, model_path, model_type, hyperparams):
        """Load a model from file."""
        try:
            if model_type == 'GAT':
                model = GAT(
                    node_feat_dim=4,
                    edge_feat_dim=5,
                    hidden_dim=hyperparams.get('hidden_dim', 64),
                    n_layers=hyperparams.get('n_layers', 3),
                    heads=hyperparams.get('heads', 4),
                    dropout=hyperparams.get('dropout', 0.1)
                )
            else:  # GNN
                model = GNN(
                    node_feat_dim=4,
                    edge_feat_dim=5,
                    hidden_dim=hyperparams.get('hidden_dim', 64),
                    n_layers=hyperparams.get('n_layers', 3)
                )
            
            # Load state dict
            state_dict = torch.load(model_path, map_location=self.device)
            model.load_state_dict(state_dict)
            model.to(self.device)
            model.eval()
            
            return model
            
        except Exception as e:
            print(f"Error loading model {model_path}: {e}")
            return None
    
    def find_best_models(self, results_dir="hyperparameter_results"):
        """Find the best GNN and GAT models from hyperparameter search results."""
        results_path = Path(results_dir) / "data"
        
        if not results_path.exists():
            print(f"Results directory {results_path} not found.")
            return {}, {}
        
        gnn_models = {}
        gat_models = {}
        
        # Scan all result files
        for result_file in results_path.glob("results_*_exp_*.json"):
            try:
                with open(result_file, 'r') as f:
                    result = json.load(f)
                
                model_type = result.get('model_type', 'GNN')
                experiment_id = result.get('experiment_id', 'unknown')
                max_reward = result.get('max_avg_reward', 0)
                
                model_path = Path(results_dir) / "models" / f"model_{model_type}_exp_{experiment_id}.pt"
                
                if model_path.exists():
                    model_info = {
                        'path': str(model_path),
                        'hyperparams': result.get('hyperparams', {}),
                        'max_reward': max_reward,
                        'experiment_id': experiment_id,
                        'result': result
                    }
                    
                    if model_type == 'GAT':
                        gat_models[experiment_id] = model_info
                    else:
                        gnn_models[experiment_id] = model_info
                        
            except Exception as e:
                print(f"Error reading {result_file}: {e}")
                continue
        
        print(f"Found {len(gnn_models)} GNN models and {len(gat_models)} GAT models")
        return gnn_models, gat_models
    
    def get_best_n_models(self, models_dict, n=3):
        """Get the top n models by max reward."""
        sorted_models = sorted(models_dict.items(), 
                             key=lambda x: x[1]['max_reward'], reverse=True)
        return dict(sorted_models[:n])
    
    def evaluate_model_on_case(self, model, model_info, case_name, episodes=20, k=3):
        """Evaluate a single model on a specific test case."""
        print(f"  Testing on {case_name}...")
        
        try:
            env = PowerGridEnv(case_list=[case_name], k=k)
            agent = PPOAgent(model=model, device=self.device)
            agent.model.eval()
            
            rewards = []
            steps_per_episode = []
            collapse_count = 0
            violation_stats = defaultdict(list)
            inference_times = []
            all_removed_lines = []
            
            for ep in range(episodes):
                obs, _ = env.reset()
                episode_reward = 0
                steps = 0
                done = False
                
                while not done and steps < k:
                    start_time = time.time()
                    
                    # Select action
                    action, _, _, _ = agent.select_action(obs)
                    
                    inference_time = time.time() - start_time
                    inference_times.append(inference_time)
                    
                    # Take step
                    obs, reward, done, _, info = env.step(action)
                    episode_reward += reward
                    steps += 1
                    
                    # Track violations
                    if 'bus_violation_ratio' in info:
                        violation_stats['bus_violation'].append(info['bus_violation_ratio'])
                    if 'line_violation_ratio' in info:
                        violation_stats['line_violation'].append(info['line_violation_ratio'])
                    
                    # Track removed lines
                    if hasattr(env, 'removed_line_ids') and env.removed_line_ids:
                        all_removed_lines.extend(list(env.removed_line_ids))
                    
                    if info.get('collapsed', False):
                        collapse_count += 1
                        break
                
                rewards.append(episode_reward)
                steps_per_episode.append(steps)
            
            # Calculate line frequency
            line_counts = defaultdict(int)
            for line_id in all_removed_lines:
                line_counts[line_id] += 1
            
            result = {
                'case_name': case_name,
                'model_type': model_info.get('result', {}).get('model_type', 'Unknown'),
                'experiment_id': model_info['experiment_id'],
                'hyperparams': model_info['hyperparams'],
                'training_max_reward': model_info['max_reward'],
                'episodes': episodes,
                'rewards': rewards,
                'mean_reward': np.mean(rewards),
                'std_reward': np.std(rewards),
                'median_reward': np.median(rewards),
                'min_reward': np.min(rewards),
                'max_reward': np.max(rewards),
                'steps_per_episode': steps_per_episode,
                'mean_steps': np.mean(steps_per_episode),
                'success_rate': collapse_count / episodes,
                'collapse_count': collapse_count,
                'mean_bus_violation': np.mean(violation_stats["bus_violation"]) if violation_stats["bus_violation"] else 0,
                'mean_line_violation': np.mean(violation_stats["line_violation"]) if violation_stats["line_violation"] else 0,
                'mean_inference_time': np.mean(inference_times),
                'std_inference_time': np.std(inference_times),
                'unique_lines_used': len(set(all_removed_lines)),
                'most_targeted_lines': sorted(line_counts.items(), key=lambda x: x[1], reverse=True)[:5]
            }
            
            return result
            
        except Exception as e:
            print(f"    Error testing {case_name}: {e}")
            return None
    
    def run_comprehensive_test(self, gnn_models, gat_models, top_n=3, episodes_per_case=20):
        """Run comprehensive testing on all models and cases."""
        print(f"\n{'='*80}")
        print(f"STARTING COMPREHENSIVE MODEL TESTING")
        print(f"{'='*80}")
        
        # Get best models
        best_gnn_models = self.get_best_n_models(gnn_models, top_n)
        best_gat_models = self.get_best_n_models(gat_models, top_n)
        
        print(f"\nSelected top {top_n} models of each type:")
        print(f"GNN models: {list(best_gnn_models.keys())}")
        print(f"GAT models: {list(best_gat_models.keys())}")
        
        all_results = []
        total_tests = len(best_gnn_models) + len(best_gat_models)
        current_test = 0
        
        # Test GNN models
        for exp_id, model_info in best_gnn_models.items():
            current_test += 1
            print(f"\n[{current_test}/{total_tests}] Testing GNN model {exp_id}")
            print(f"Training max reward: {model_info['max_reward']:.3f}")
            
            model = self.load_model(model_info['path'], 'GNN', model_info['hyperparams'])
            if model is None:
                continue
            
            for case_name in self.test_cases:
                result = self.evaluate_model_on_case(model, model_info, case_name, episodes_per_case)
                if result:
                    all_results.append(result)
        
        # Test GAT models  
        for exp_id, model_info in best_gat_models.items():
            current_test += 1
            print(f"\n[{current_test}/{total_tests}] Testing GAT model {exp_id}")
            print(f"Training max reward: {model_info['max_reward']:.3f}")
            
            model = self.load_model(model_info['path'], 'GAT', model_info['hyperparams'])
            if model is None:
                continue
            
            for case_name in self.test_cases:
                result = self.evaluate_model_on_case(model, model_info, case_name, episodes_per_case)
                if result:
                    all_results.append(result)
        
        self.results = all_results
        return all_results
    
    def save_results(self, output_dir="model_evaluation_results"):
        """Save all results to files."""
        os.makedirs(output_dir, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save raw results
        results_file = os.path.join(output_dir, f"comprehensive_results_{timestamp}.json")
        with open(results_file, 'w') as f:
            json.dump(self.results, f, indent=2, default=str)
        
        # Create summary CSV
        summary_data = []
        for result in self.results:
            summary_data.append({
                'model_type': result['model_type'],
                'experiment_id': result['experiment_id'],
                'case_name': result['case_name'],
                'training_max_reward': result['training_max_reward'],
                'test_mean_reward': result['mean_reward'],
                'test_std_reward': result['std_reward'],
                'success_rate': result['success_rate'],
                'mean_steps': result['mean_steps'],
                'mean_inference_time': result['mean_inference_time'],
                'unique_lines_used': result['unique_lines_used']
            })
        
        df = pd.DataFrame(summary_data)
        csv_file = os.path.join(output_dir, f"summary_{timestamp}.csv")
        df.to_csv(csv_file, index=False)
        
        print(f"\nResults saved:")
        print(f"  Raw results: {results_file}")
        print(f"  Summary CSV: {csv_file}")
        
        return results_file, csv_file
    
    def create_analysis_plots(self, output_dir="model_evaluation_results"):
        """Create analysis plots."""
        if not self.results:
            print("No results to plot.")
            return
        
        os.makedirs(output_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Convert to DataFrame for easier plotting
        df = pd.DataFrame(self.results)
        
        # 1. Performance comparison by model type and case
        plt.figure(figsize=(20, 12))
        
        # Plot 1: Mean reward by case and model type
        plt.subplot(2, 3, 1)
        case_model_performance = df.groupby(['case_name', 'model_type'])['mean_reward'].mean().unstack()
        case_model_performance.plot(kind='bar', ax=plt.gca())
        plt.title('Mean Reward by Case and Model Type')
        plt.xlabel('Test Case')
        plt.ylabel('Mean Reward')
        plt.xticks(rotation=45)
        plt.legend(title='Model Type')
        plt.grid(True, alpha=0.3)
        
        # Plot 2: Success rate by case and model type
        plt.subplot(2, 3, 2)
        case_success_rate = df.groupby(['case_name', 'model_type'])['success_rate'].mean().unstack()
        case_success_rate.plot(kind='bar', ax=plt.gca())
        plt.title('Success Rate by Case and Model Type')
        plt.xlabel('Test Case')
        plt.ylabel('Success Rate')
        plt.xticks(rotation=45)
        plt.legend(title='Model Type')
        plt.grid(True, alpha=0.3)
        
        # Plot 3: Inference time comparison
        plt.subplot(2, 3, 3)
        df.boxplot(column='mean_inference_time', by='model_type', ax=plt.gca())
        plt.title('Inference Time by Model Type')
        plt.ylabel('Inference Time (seconds)')
        plt.suptitle('')  # Remove auto title
        
        # Plot 4: Reward distribution by model type
        plt.subplot(2, 3, 4)
        for model_type in df['model_type'].unique():
            model_data = df[df['model_type'] == model_type]['mean_reward']
            plt.hist(model_data, alpha=0.7, label=model_type, bins=20)
        plt.xlabel('Mean Reward')
        plt.ylabel('Frequency')
        plt.title('Reward Distribution by Model Type')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Plot 5: Training vs Test performance
        plt.subplot(2, 3, 5)
        plt.scatter(df[df['model_type'] == 'GNN']['training_max_reward'], 
                   df[df['model_type'] == 'GNN']['mean_reward'], 
                   alpha=0.7, label='GNN', s=50)
        plt.scatter(df[df['model_type'] == 'GAT']['training_max_reward'], 
                   df[df['model_type'] == 'GAT']['mean_reward'], 
                   alpha=0.7, label='GAT', s=50)
        plt.xlabel('Training Max Reward')
        plt.ylabel('Test Mean Reward')
        plt.title('Training vs Test Performance')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Plot 6: Case difficulty ranking
        plt.subplot(2, 3, 6)
        case_difficulty = df.groupby('case_name')['mean_reward'].mean().sort_values()
        case_difficulty.plot(kind='bar', ax=plt.gca())
        plt.title('Case Difficulty (Lower = Harder)')
        plt.xlabel('Test Case')
        plt.ylabel('Average Mean Reward')
        plt.xticks(rotation=45)
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plot_file = os.path.join(output_dir, f"analysis_plots_{timestamp}.png")
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  Analysis plots: {plot_file}")
        
        return plot_file
    
    def generate_report(self, output_dir="model_evaluation_results"):
        """Generate a comprehensive text report."""
        if not self.results:
            print("No results to report.")
            return
        
        os.makedirs(output_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        df = pd.DataFrame(self.results)
        
        report = []
        report.append("="*100)
        report.append("COMPREHENSIVE MODEL EVALUATION REPORT")
        report.append("="*100)
        report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append(f"Total tests: {len(self.results)}")
        report.append(f"Test cases: {', '.join(self.test_cases)}")
        report.append("")
        
        # Overall performance by model type
        report.append("OVERALL PERFORMANCE BY MODEL TYPE:")
        report.append("-" * 50)
        
        for model_type in df['model_type'].unique():
            model_data = df[df['model_type'] == model_type]
            report.append(f"\n{model_type} Models:")
            report.append(f"  Tests run: {len(model_data)}")
            report.append(f"  Mean reward: {model_data['mean_reward'].mean():.3f} ± {model_data['mean_reward'].std():.3f}")
            report.append(f"  Success rate: {model_data['success_rate'].mean():.3f} ± {model_data['success_rate'].std():.3f}")
            report.append(f"  Mean inference time: {model_data['mean_inference_time'].mean():.4f}s ± {model_data['mean_inference_time'].std():.4f}s")
            report.append(f"  Avg steps per episode: {model_data['mean_steps'].mean():.2f}")
        
        # Best performing models overall
        report.append(f"\nTOP 5 INDIVIDUAL MODEL PERFORMANCES:")
        report.append("-" * 50)
        
        best_models = df.nlargest(5, 'mean_reward')
        for i, (_, row) in enumerate(best_models.iterrows()):
            report.append(f"{i+1}. {row['model_type']} {row['experiment_id']} on {row['case_name']}")
            report.append(f"   Reward: {row['mean_reward']:.3f}, Success: {row['success_rate']:.3f}")
        
        # Performance by test case
        report.append(f"\nPERFORMANCE BY TEST CASE:")
        report.append("-" * 50)
        
        case_stats = df.groupby('case_name').agg({
            'mean_reward': ['mean', 'std'],
            'success_rate': ['mean', 'std'],
            'mean_steps': 'mean'
        }).round(3)
        
        for case_name in self.test_cases:
            if case_name in case_stats.index:
                stats = case_stats.loc[case_name]
                report.append(f"\n{case_name}:")
                report.append(f"  Mean reward: {stats[('mean_reward', 'mean')]:.3f} ± {stats[('mean_reward', 'std')]:.3f}")
                report.append(f"  Success rate: {stats[('success_rate', 'mean')]:.3f} ± {stats[('success_rate', 'std')]:.3f}")
                report.append(f"  Avg steps: {stats[('mean_steps', 'mean')]:.2f}")
        
        # Model type comparison by case
        report.append(f"\nMODEL TYPE COMPARISON BY CASE:")
        report.append("-" * 50)
        
        for case_name in self.test_cases:
            case_data = df[df['case_name'] == case_name]
            if len(case_data) > 0:
                report.append(f"\n{case_name}:")
                for model_type in case_data['model_type'].unique():
                    type_data = case_data[case_data['model_type'] == model_type]
                    report.append(f"  {model_type}: {type_data['mean_reward'].mean():.3f} reward, "
                                f"{type_data['success_rate'].mean():.3f} success")
        
        # Save report
        report_text = "\n".join(report)
        report_file = os.path.join(output_dir, f"evaluation_report_{timestamp}.txt")
        with open(report_file, 'w') as f:
            f.write(report_text)
        
        print(f"  Evaluation report: {report_file}")
        
        # Also print summary to console
        print("\n" + "="*80)
        print("EVALUATION SUMMARY")
        print("="*80)
        
        overall_stats = df.groupby('model_type').agg({
            'mean_reward': ['mean', 'std'],
            'success_rate': ['mean', 'std']
        }).round(3)
        
        for model_type in df['model_type'].unique():
            stats = overall_stats.loc[model_type]
            print(f"{model_type}: {stats[('mean_reward', 'mean')]:.3f}±{stats[('mean_reward', 'std')]:.3f} reward, "
                  f"{stats[('success_rate', 'mean')]:.3f}±{stats[('success_rate', 'std')]:.3f} success")
        
        return report_file


def main():
    parser = argparse.ArgumentParser(description='Test best models on multiple power grid cases')
    
    parser.add_argument('--results_dir', type=str, default='hyperparameter_results',
                       help='Directory with hyperparameter search results')
    parser.add_argument('--output_dir', type=str, default='model_evaluation_results',
                       help='Output directory for test results')
    parser.add_argument('--top_n', type=int, default=3,
                       help='Number of top models to test per type')
    parser.add_argument('--episodes', type=int, default=20,
                       help='Episodes per test case')
    parser.add_argument('--cases', nargs='+', 
                       default=["case30", "case39", "case57", "case300", 
                               "case1354pegase", "case1888rte", "case2848rte", "case3120sp"],
                       help='Test cases to run')
    
    args = parser.parse_args()
    
    print(f"Testing best models from: {args.results_dir}")
    print(f"Output directory: {args.output_dir}")
    print(f"Top {args.top_n} models per type")
    print(f"Episodes per case: {args.episodes}")
    print(f"Test cases: {args.cases}")
    
    # Initialize tester
    tester = ModelTester(test_cases=args.cases)
    
    # Find best models
    gnn_models, gat_models = tester.find_best_models(args.results_dir)
    
    if not gnn_models and not gat_models:
        print("No models found! Make sure to run hyperparameter search first.")
        return
    
    # Run comprehensive testing
    results = tester.run_comprehensive_test(gnn_models, gat_models, 
                                          top_n=args.top_n, 
                                          episodes_per_case=args.episodes)
    
    if not results:
        print("No test results generated.")
        return
    
    # Save and analyze results
    print(f"\n{'='*80}")
    print("SAVING RESULTS AND GENERATING ANALYSIS")
    print("="*80)
    
    tester.save_results(args.output_dir)
    tester.create_analysis_plots(args.output_dir)
    tester.generate_report(args.output_dir)
    
    print(f"\nTesting completed! Results saved in {args.output_dir}/")


if __name__ == "__main__":
    main()
