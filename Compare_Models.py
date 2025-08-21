import torch
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import time
from collections import defaultdict

from PowerGridEnv import PowerGridEnv
from Gnn import GNN
from Gat import GAT
from Train_GNN_PPO import obs_to_data, PPOAgent


def evaluate_model(model, env, episodes=50, deterministic=True, model_name=""):
    """Evaluate a model and return detailed metrics."""
    agent = PPOAgent(model=model, device=model.device if hasattr(model, 'device') else torch.device('cpu'))
    agent.model.eval()
    
    rewards = []
    steps_per_episode = []
    collapse_count = 0
    violation_stats = defaultdict(list)
    inference_times = []
    
    all_removed_lines = []
    
    print(f"Evaluating {model_name} model...")
    
    for ep in range(episodes):
        obs, _ = env.reset()
        done = False
        total_reward = 0.0
        steps = 0
        episode_inference_time = 0.0
        
        while not done:
            start_time = time.time()
            
            if deterministic:
                data = obs_to_data(obs, device=agent.device)
                with torch.no_grad():
                    logits, _ = agent.model(data)
                    mask = torch.tensor(obs["action_mask"], dtype=torch.bool, device=agent.device)
                    masked_logits = logits.masked_fill(~mask, -1e8)
                    action = torch.argmax(masked_logits).item()
            else:
                action, _, _, _ = agent.select_action(obs)
            
            inference_time = time.time() - start_time
            episode_inference_time += inference_time
            
            line_id = env.all_line_ids[action]
            all_removed_lines.append(line_id)
            
            next_obs, reward, done, truncated, info = env.step(action)
            done = done or truncated
            
            total_reward += reward
            steps += 1
            
            if not info.get("collapsed", False):
                violation_stats["bus_violation"].append(info.get("bus_violation_ratio", 0))
                violation_stats["line_violation"].append(info.get("line_violation_ratio", 0))
            
            obs = next_obs
        
        rewards.append(total_reward)
        steps_per_episode.append(steps)
        inference_times.append(episode_inference_time / steps if steps > 0 else 0)
        
        if info.get("collapsed", False):
            collapse_count += 1
    
    success_rate = collapse_count / episodes
    
    line_counts = defaultdict(int)
    for line_id in all_removed_lines:
        line_counts[line_id] += 1
    
    return {
        "model_name": model_name,
        "rewards": rewards,
        "mean_reward": np.mean(rewards),
        "std_reward": np.std(rewards),
        "steps_per_episode": steps_per_episode,
        "mean_steps": np.mean(steps_per_episode),
        "success_rate": success_rate,
        "collapse_count": collapse_count,
        "mean_bus_violation": np.mean(violation_stats["bus_violation"]) if violation_stats["bus_violation"] else 0,
        "mean_line_violation": np.mean(violation_stats["line_violation"]) if violation_stats["line_violation"] else 0,
        "mean_inference_time": np.mean(inference_times),
        "std_inference_time": np.std(inference_times),
        "line_frequencies": sorted(line_counts.items(), key=lambda x: x[1], reverse=True),
        "unique_lines_used": len(set(all_removed_lines))
    }


def plot_comparison(gnn_results, gat_results):
    """Create comparison plots between GNN and GAT models."""
    plt.style.use('default')
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # Reward distribution
    axes[0,0].hist(gnn_results["rewards"], alpha=0.7, label="GNN", bins=20, color='blue')
    axes[0,0].hist(gat_results["rewards"], alpha=0.7, label="GAT", bins=20, color='red')
    axes[0,0].set_xlabel("Episode Reward")
    axes[0,0].set_ylabel("Frequency")
    axes[0,0].set_title("Reward Distribution")
    axes[0,0].legend()
    axes[0,0].grid(True, alpha=0.3)
    
    # Success rate comparison
    models = ["GNN", "GAT"]
    success_rates = [gnn_results["success_rate"], gat_results["success_rate"]]
    bars = axes[0,1].bar(models, success_rates, color=['blue', 'red'], alpha=0.7)
    axes[0,1].set_ylabel("Success Rate")
    axes[0,1].set_title("Grid Collapse Success Rate")
    axes[0,1].set_ylim(0, 1)
    for bar, rate in zip(bars, success_rates):
        axes[0,1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                      f"{rate:.2%}", ha='center', va='bottom')
    axes[0,1].grid(True, alpha=0.3)
    
    # Mean reward comparison
    mean_rewards = [gnn_results["mean_reward"], gat_results["mean_reward"]]
    std_rewards = [gnn_results["std_reward"], gat_results["std_reward"]]
    bars = axes[0,2].bar(models, mean_rewards, yerr=std_rewards, capsize=5, 
                        color=['blue', 'red'], alpha=0.7)
    axes[0,2].set_ylabel("Mean Reward")
    axes[0,2].set_title("Mean Episode Reward")
    for bar, reward in zip(bars, mean_rewards):
        axes[0,2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, 
                      f"{reward:.2f}", ha='center', va='bottom')
    axes[0,2].grid(True, alpha=0.3)
    
    # Inference time comparison
    inference_times = [gnn_results["mean_inference_time"], gat_results["mean_inference_time"]]
    inference_stds = [gnn_results["std_inference_time"], gat_results["std_inference_time"]]
    bars = axes[1,0].bar(models, inference_times, yerr=inference_stds, capsize=5,
                        color=['blue', 'red'], alpha=0.7)
    axes[1,0].set_ylabel("Inference Time (seconds)")
    axes[1,0].set_title("Mean Inference Time per Action")
    for bar, time_val in zip(bars, inference_times):
        axes[1,0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001, 
                      f"{time_val:.4f}", ha='center', va='bottom')
    axes[1,0].grid(True, alpha=0.3)
    
    # Steps per episode
    axes[1,1].hist(gnn_results["steps_per_episode"], alpha=0.7, label="GNN", bins=15, color='blue')
    axes[1,1].hist(gat_results["steps_per_episode"], alpha=0.7, label="GAT", bins=15, color='red')
    axes[1,1].set_xlabel("Steps per Episode")
    axes[1,1].set_ylabel("Frequency")
    axes[1,1].set_title("Steps per Episode Distribution")
    axes[1,1].legend()
    axes[1,1].grid(True, alpha=0.3)
    
    # Violation comparison
    violation_metrics = ['Bus Violations', 'Line Violations']
    gnn_violations = [gnn_results["mean_bus_violation"], gnn_results["mean_line_violation"]]
    gat_violations = [gat_results["mean_bus_violation"], gat_results["mean_line_violation"]]
    
    x = np.arange(len(violation_metrics))
    width = 0.35
    
    bars1 = axes[1,2].bar(x - width/2, gnn_violations, width, label='GNN', color='blue', alpha=0.7)
    bars2 = axes[1,2].bar(x + width/2, gat_violations, width, label='GAT', color='red', alpha=0.7)
    
    axes[1,2].set_ylabel('Mean Violation Ratio')
    axes[1,2].set_title('Voltage and Line Violations')
    axes[1,2].set_xticks(x)
    axes[1,2].set_xticklabels(violation_metrics)
    axes[1,2].legend()
    axes[1,2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig("plots/model_comparison.png", dpi=300, bbox_inches='tight')
    plt.show()


def create_comparison_table(gnn_results, gat_results):
    """Create a detailed comparison table."""
    comparison_data = {
        "Metric": [
            "Mean Reward",
            "Std Reward", 
            "Success Rate (%)",
            "Mean Steps per Episode",
            "Mean Bus Violations",
            "Mean Line Violations",
            "Mean Inference Time (ms)",
            "Unique Lines Used"
        ],
        "GNN": [
            f"{gnn_results['mean_reward']:.2f}",
            f"{gnn_results['std_reward']:.2f}",
            f"{gnn_results['success_rate']*100:.1f}%",
            f"{gnn_results['mean_steps']:.1f}",
            f"{gnn_results['mean_bus_violation']:.4f}",
            f"{gnn_results['mean_line_violation']:.4f}",
            f"{gnn_results['mean_inference_time']*1000:.2f}",
            f"{gnn_results['unique_lines_used']}"
        ],
        "GAT": [
            f"{gat_results['mean_reward']:.2f}",
            f"{gat_results['std_reward']:.2f}",
            f"{gat_results['success_rate']*100:.1f}%",
            f"{gat_results['mean_steps']:.1f}",
            f"{gat_results['mean_bus_violation']:.4f}",
            f"{gat_results['mean_line_violation']:.4f}",
            f"{gat_results['mean_inference_time']*1000:.2f}",
            f"{gat_results['unique_lines_used']}"
        ]
    }
    
    df = pd.DataFrame(comparison_data)
    print("\n" + "="*60)
    print("MODEL COMPARISON RESULTS")
    print("="*60)
    print(df.to_string(index=False))
    print("="*60)
    
    return df


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Create environment
    env = PowerGridEnv(case_list=["case14", "case30", "case39"], k=5)
    
    # Load GNN model
    try:
        gnn_model = GNN(node_feat_dim=4, edge_feat_dim=5, hidden_dim=64, n_layers=3)
        gnn_model.load_state_dict(torch.load("best_power_grid_model.pt", map_location=device))
        gnn_model.to(device)
        print("GNN model loaded successfully")
    except FileNotFoundError:
        print("GNN model file not found. Please train the GNN model first.")
        return
    
    # Load GAT model
    try:
        gat_model = GAT(node_feat_dim=4, edge_feat_dim=5, hidden_dim=64, n_layers=3, heads=4, dropout=0.1)
        gat_model.load_state_dict(torch.load("best_power_grid_gat_model.pt", map_location=device))
        gat_model.to(device)
        print("GAT model loaded successfully")
    except FileNotFoundError:
        print("GAT model file not found. Please train the GAT model first.")
        return
    
    # Ensure plots directory exists
    import os
    os.makedirs("plots", exist_ok=True)
    
    # Evaluate both models
    episodes = 100
    gnn_results = evaluate_model(gnn_model, env, episodes=episodes, deterministic=True, model_name="GNN")
    gat_results = evaluate_model(gat_model, env, episodes=episodes, deterministic=True, model_name="GAT")
    
    # Create comparison plots and table
    plot_comparison(gnn_results, gat_results)
    comparison_df = create_comparison_table(gnn_results, gat_results)
    
    # Save results to CSV
    comparison_df.to_csv("plots/model_comparison_results.csv", index=False)
    
    # Print top line selections for each model
    print(f"\nTop 5 lines selected by GNN:")
    for line_id, count in gnn_results["line_frequencies"][:5]:
        print(f"  Line {line_id}: {count} times")
    
    print(f"\nTop 5 lines selected by GAT:")
    for line_id, count in gat_results["line_frequencies"][:5]:
        print(f"  Line {line_id}: {count} times")


if __name__ == "__main__":
    main()
