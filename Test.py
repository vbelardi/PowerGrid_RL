import torch
import numpy as np
from collections import defaultdict
import argparse

from PowerGridEnv import PowerGridEnv
from Gnn import GNN
from Gat import GAT
from Train_GNN_PPO import PPOAgent, obs_to_data


def evaluate(agent, env, episodes=100, deterministic=True, render=False, model_name=""):
    rewards = []
    steps_per_episode = []
    collapse_count = 0
    violation_stats = defaultdict(list)

    # Track removed lines
    all_removed_lines = []
    lines_per_episode = []

    print(f"Evaluating {model_name} model...")

    for ep in range(episodes):
        obs, _ = env.reset()
        done = False
        total_reward = 0.0
        steps = 0

        # Track lines removed in this episode
        episode_lines = []

        while not done:
            # Get action based on policy
            if deterministic:
                # For deterministic evaluation, use the highest probability action
                data = obs_to_data(obs, device=agent.device)
                with torch.no_grad():
                    logits, _ = agent.model(data)
                    mask = torch.tensor(
                        obs["action_mask"], dtype=torch.bool, device=agent.device
                    )
                    masked_logits = logits.masked_fill(~mask, -1e8)
                    action = torch.argmax(masked_logits).item()
            else:
                # Use the stochastic policy from the agent
                action, _, _, _ = agent.select_action(obs)

            # Get the actual line ID that was removed
            line_id = env.all_line_ids[action]
            episode_lines.append(line_id)
            all_removed_lines.append(line_id)

            # Take action in environment
            next_obs, reward, done, truncated, info = env.step(action)
            done = done or truncated

            # Track stats
            total_reward += reward
            steps += 1

            # Track voltage and loading violations
            if not info.get("collapsed", False):
                violation_stats["bus_violation"].append(info["bus_violation_ratio"])
                violation_stats["line_violation"].append(info["line_violation_ratio"])

            if render:
                env.render()

            obs = next_obs

        # Episode complete
        rewards.append(total_reward)
        steps_per_episode.append(steps)
        if info.get("collapsed", False):
            collapse_count += 1

        # Store lines removed in this episode
        lines_per_episode.append(episode_lines)

        # Progress update
        print(
            f"Episode {ep + 1}/{episodes} reward: {total_reward:.2f}, steps: {steps}, collapsed: {info.get('collapsed', False)}"
        )
        print(f"  Lines removed: {episode_lines}")

    # Calculate success rate (in this case, causing grid collapse)
    success_rate = collapse_count / episodes

    # Get unique removed lines
    unique_lines = sorted(list(set(all_removed_lines)))

    # Count frequency of each line being removed
    line_counts = defaultdict(int)
    for line_id in all_removed_lines:
        line_counts[line_id] += 1

    # Sort by frequency
    sorted_lines = sorted(line_counts.items(), key=lambda x: x[1], reverse=True)

    return {
        "rewards": rewards,
        "steps_per_episode": steps_per_episode,
        "success_rate": success_rate,
        "collapse_count": collapse_count,
        "mean_bus_violation": np.mean(violation_stats["bus_violation"])
        if violation_stats["bus_violation"]
        else 0,
        "mean_line_violation": np.mean(violation_stats["line_violation"])
        if violation_stats["line_violation"]
        else 0,
        "unique_lines": unique_lines,
        "line_frequencies": sorted_lines,
        "lines_per_episode": lines_per_episode,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Test GNN or GAT model')
    parser.add_argument('--model', choices=['gnn', 'gat', 'both'], default='both',
                        help='Which model to test (default: both)')
    parser.add_argument('--episodes', type=int, default=10,
                        help='Number of episodes to test (default: 10)')
    args = parser.parse_args()

    # Set device
    device = torch.device(
        "mps"
        if torch.backends.mps.is_available()
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    # Create environment
    env = PowerGridEnv(k=5)
    print(f"Testing on case: {env.case_name}")

    results = {}

    if args.model in ['gnn', 'both']:
        try:
            # Test GNN model
            print("\n=== Testing GNN Model ===")
            gnn_model = GNN(node_feat_dim=4, edge_feat_dim=5, hidden_dim=64, n_layers=3)
            gnn_model.load_state_dict(torch.load("best_power_grid_model.pt", map_location=device))
            gnn_model.to(device)
            gnn_agent = PPOAgent(model=gnn_model, device=device)
            gnn_agent.model.eval()

            # Run stochastic evaluation
            print("\n--- GNN Stochastic Evaluation ---")
            gnn_stochastic = evaluate(
                gnn_agent, env, episodes=args.episodes, deterministic=False, model_name="GNN"
            )

            print("\n--- GNN Deterministic Evaluation ---")
            gnn_deterministic = evaluate(
                gnn_agent, env, episodes=1, deterministic=True, model_name="GNN"
            )

            results['gnn'] = {
                'stochastic': gnn_stochastic,
                'deterministic': gnn_deterministic
            }

        except FileNotFoundError:
            print("GNN model file not found. Please train the GNN model first.")

    if args.model in ['gat', 'both']:
        try:
            # Test GAT model
            print("\n=== Testing GAT Model ===")
            gat_model = GAT(node_feat_dim=4, edge_feat_dim=5, hidden_dim=64, n_layers=3, heads=4, dropout=0.1)
            gat_model.load_state_dict(torch.load("best_power_grid_gat_model.pt", map_location=device))
            gat_model.to(device)
            gat_agent = PPOAgent(model=gat_model, device=device)
            gat_agent.model.eval()

            # Run stochastic evaluation
            print("\n--- GAT Stochastic Evaluation ---")
            gat_stochastic = evaluate(
                gat_agent, env, episodes=args.episodes, deterministic=False, model_name="GAT"
            )

            print("\n--- GAT Deterministic Evaluation ---")
            gat_deterministic = evaluate(
                gat_agent, env, episodes=1, deterministic=True, model_name="GAT"
            )

            results['gat'] = {
                'stochastic': gat_stochastic,
                'deterministic': gat_deterministic
            }

        except FileNotFoundError:
            print("GAT model file not found. Please train the GAT model first.")

    # Print comparison results
    print("\n" + "="*80)
    print("EVALUATION RESULTS COMPARISON")
    print("="*80)

    for model_name, model_results in results.items():
        print(f"\n{model_name.upper()} Model Results:")
        
        stoch = model_results['stochastic']
        deter = model_results['deterministic']
        
        print("Stochastic Policy:")
        mean_reward = np.mean(stoch["rewards"])
        std_reward = np.std(stoch["rewards"])
        mean_steps = np.mean(stoch["steps_per_episode"])
        print(f"- Mean Reward: {mean_reward:.2f}, Std: {std_reward:.2f}")
        print(f"- Mean Steps per Episode: {mean_steps:.2f}")
        print(f"- Collapse Success Rate: {stoch['success_rate']:.2%}")
        print(f"- Mean Bus Violation Ratio: {stoch['mean_bus_violation']:.4f}")
        print(f"- Mean Line Violation Ratio: {stoch['mean_line_violation']:.4f}")

        print("\nDeterministic Policy:")
        mean_reward = np.mean(deter["rewards"])
        print(f"- Reward: {mean_reward:.2f}")
        print(f"- Steps: {np.mean(deter['steps_per_episode']):.1f}")
        print(f"- Collapse Success Rate: {deter['success_rate']:.2%}")

        # Save model-specific results
        with open(f"{model_name}_test_results.txt", "w") as f:
            f.write(f"{model_name.upper()} Model Test Results\n")
            f.write("="*50 + "\n\n")
            
            f.write("Stochastic Policy Results:\n")
            f.write(f"Mean Reward: {np.mean(stoch['rewards']):.2f}\n")
            f.write(f"Success Rate: {stoch['success_rate']:.2%}\n")
            f.write(f"Unique Lines Used: {len(stoch['unique_lines'])}\n\n")
            
            f.write("Top Line Selections:\n")
            for line_id, count in stoch["line_frequencies"][:10]:
                f.write(f"Line {line_id}: {count} times\n")

    print(f"\nDetailed results saved to individual model files.")
