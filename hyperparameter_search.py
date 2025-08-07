import torch
import torch.optim as optim
from torch.distributions import Categorical
from torch_geometric.data import Data
import matplotlib.pyplot as plt
import numpy as np
import os
import json
import time
from datetime import datetime
import itertools
import multiprocessing as mp
from multiprocessing import Pool, Manager
import queue
import threading

from Gnn import GNN
from Gat import GAT
from PowerGridEnv import PowerGridEnv


def obs_to_data(obs, device=torch.device("cpu")):
    # Convert environment observation to PyG Data object
    x = torch.tensor(obs["bus_features"], dtype=torch.float32, device=device)
    edge_index = torch.tensor(obs["topology"].T, dtype=torch.long, device=device)
    edge_attr = torch.tensor(obs["line_features"], dtype=torch.float32, device=device)
    # Single graph, so batch is all zeros
    batch = torch.zeros(x.size(0), dtype=torch.long, device=device)

    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, batch=batch)


def plot_learning_curves(steps, rewards, losses=None, entropies=None, experiment_name="experiment"):
    """Plot and save learning curves."""
    os.makedirs("hyperparameter_results/plots", exist_ok=True)
    
    plt.figure(figsize=(12, 8))
    
    # Plot rewards
    plt.subplot(2, 1, 1)
    plt.plot(steps, rewards, 'b-', label='Average Reward (10 episodes)')
    plt.xlabel('Training Steps')
    plt.ylabel('Average Reward')
    plt.title(f'Learning Curve - Rewards ({experiment_name})')
    plt.grid(True)
    plt.legend()
    
    # Plot loss and entropy if available
    if losses and entropies:
        # Create x-axis for update steps
        update_steps = np.linspace(0, steps[-1], len(losses)) if steps else []
        
        plt.subplot(2, 1, 2)
        plt.plot(update_steps, losses, 'r-', label='Loss')
        plt.plot(update_steps, entropies, 'g-', label='Entropy')
        plt.xlabel('Training Steps')
        plt.ylabel('Value')
        plt.title('Loss and Entropy')
        plt.grid(True)
        plt.legend()
    
    plt.tight_layout()
    plt.savefig(f"hyperparameter_results/plots/learning_curve_{experiment_name}.png")
    plt.close()


class PPOAgent:
    def __init__(
        self,
        model,
        lr=3e-4,
        gamma=0.99,
        lam=0.95,
        clip_eps=0.2,
        c1=0.5,
        c2=0.05,
        device=None,
    ):
        self.model = model
        self.gamma = gamma
        self.lam = lam
        self.clip_eps = clip_eps
        self.c1 = c1
        self.c2 = c2
        self.device = device or torch.device("cpu")
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.model.to(self.device)

    def select_action(self, obs):
        data = obs_to_data(obs, device=self.device)
        with torch.no_grad():  # No need to track gradients during inference
            logits, value = self.model(data)

            mask = torch.tensor(
                obs["action_mask"], dtype=torch.bool, device=self.device
            )
            # Mask invalid actions
            masked_logits = logits.masked_fill(~mask, -1e8)
            dist = Categorical(logits=masked_logits)
            action = dist.sample()
            log_prob = dist.log_prob(action)
            entropy = dist.entropy()

        return action.item(), log_prob, entropy, value

    def compute_gae(self, rewards, values, dones, last_value):
        if torch.is_tensor(values):
            values = values.squeeze().tolist()
        if torch.is_tensor(last_value):
            last_value = last_value.item()

        returns = []
        gae = 0
        next_val = last_value

        for i in reversed(range(len(rewards))):
            delta = rewards[i] + self.gamma * next_val * (1 - dones[i]) - values[i]
            gae = delta + self.gamma * self.lam * (1 - dones[i]) * gae
            ret = gae + values[i]
            returns.insert(0, ret)
            next_val = values[i]
        return torch.tensor(returns, dtype=torch.float32, device=self.device)

    def update(self, trajectories, epochs=4, batch_size=32):
        # trajectories: list of dicts with keys: obs, action, logp, value, reward, done
        obs_list = [t["obs"] for t in trajectories]
        actions = torch.tensor(
            [t["action"] for t in trajectories], dtype=torch.long, device=self.device
        )
        old_logps = torch.stack([t["logp"] for t in trajectories]).detach()
        values = torch.stack([t["value"] for t in trajectories]).detach()
        rewards = [t["reward"] for t in trajectories]
        dones = [t["done"] for t in trajectories]

        # Compute last value for bootstrapping
        with torch.no_grad():
            last_data = obs_to_data(trajectories[-1]["obs"], device=self.device)
            _, last_value = self.model(last_data)
            last_value = last_value.detach()

        # Compute returns using GAE
        returns = self.compute_gae(rewards, values, dones, last_value)
        advantages = returns - values.squeeze(-1)  # Ensure dimensions match

        data_list = [obs_to_data(o, device=self.device) for o in obs_list]

        mask_list = [
            torch.tensor(o["action_mask"], dtype=torch.bool, device=self.device)
            for o in obs_list
        ]

        dataset = list(
            zip(data_list, actions, old_logps, returns, advantages, mask_list)
        )

        total_loss = 0
        total_policy_loss = 0
        total_value_loss = 0
        total_entropy = 0
        update_count = 0

        for _ in range(epochs):
            indices = torch.randperm(len(dataset))

            for start_idx in range(0, len(dataset), batch_size):
                mb_indices = indices[start_idx : start_idx + batch_size]
                mb_data = [data_list[i] for i in mb_indices]
                mb_actions = actions[mb_indices]
                mb_old_logps = old_logps[mb_indices]
                mb_returns = returns[mb_indices]
                mb_advantages = advantages[mb_indices]
                mb_masks = [mask_list[i] for i in mb_indices]

                logits_list = []
                values_pred = []
                log_probs = []
                entropies = []

                for i, data in enumerate(mb_data):
                    logits, value = self.model(data)

                    masked_logits = logits.masked_fill(~mb_masks[i], -1e8)
                    dist = Categorical(logits=masked_logits)

                    log_prob = dist.log_prob(mb_actions[i])
                    entropy = dist.entropy()

                    logits_list.append(logits)
                    values_pred.append(value.squeeze(0))
                    log_probs.append(log_prob)
                    entropies.append(entropy)

                # Stack tensors
                log_probs = torch.stack(log_probs)
                values_pred = torch.stack(values_pred)
                entropies = torch.stack(entropies)

                # Compute PPO policy loss
                ratio = torch.exp(log_probs - mb_old_logps)
                surr1 = ratio * mb_advantages
                surr2 = (
                    torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps)
                    * mb_advantages
                )
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = self.c1 * ((mb_returns - values_pred) ** 2).mean()
                entropy_bonus = -self.c2 * entropies.mean()

                loss = policy_loss + value_loss + entropy_bonus

                # Update model
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

                # Update metrics
                total_loss += loss.item()
                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                total_entropy += entropies.mean().item()
                update_count += 1

        return {
            "loss": total_loss / update_count,
            "policy_loss": total_policy_loss / update_count,
            "value_loss": total_value_loss / update_count,
            "entropy": total_entropy / update_count,
        }


def train_model_wrapper(args):
    """Wrapper function for multiprocessing."""
    hyperparams, experiment_id, max_steps, model_type = args
    try:
        return train_model(hyperparams, experiment_id, max_steps, model_type)
    except Exception as e:
        print(f"Error in experiment {experiment_id}: {str(e)}")
        return None


def train_model(hyperparams, experiment_id, max_steps=15000, model_type='GNN'):
    """Train a single model with given hyperparameters."""
    print(f"\n{'='*50}")
    print(f"Starting experiment {experiment_id} ({model_type})")
    print(f"Hyperparameters: {hyperparams}")
    print(f"{'='*50}")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = PowerGridEnv(k=5)

    if model_type == 'GAT':
        model = GAT(
            node_feat_dim=4, 
            edge_feat_dim=5, 
            hidden_dim=hyperparams['hidden_dim'], 
            n_layers=hyperparams['n_layers'],
            heads=hyperparams.get('heads', 4),
            dropout=hyperparams.get('dropout', 0.1)
        )
    else:  # GNN
        model = GNN(
            node_feat_dim=4, 
            edge_feat_dim=5, 
            hidden_dim=hyperparams['hidden_dim'], 
            n_layers=hyperparams['n_layers']
        )
    
    agent = PPOAgent(
        model, 
        lr=hyperparams['lr'], 
        gamma=hyperparams['gamma'], 
        lam=hyperparams['lam'], 
        clip_eps=hyperparams['clip_eps'],
        device=device
    )

    update_every = 256
    obs, _ = env.reset()
    trajectories = []
    total_steps = 0
    best_reward = float("-inf")
    episode_rewards = []
    current_episode_reward = 0
    
    # Data for plotting
    training_steps = []
    avg_rewards = []
    step_losses = []
    step_entropies = []
    max_avg_reward = float("-inf")

    start_time = time.time()

    while total_steps < max_steps:
        # Collect rollout
        steps_this_batch = 0
        while steps_this_batch < update_every:
            action, logp, entropy, value = agent.select_action(obs)
            next_obs, reward, done, _, info = env.step(action)

            # Track episode rewards
            current_episode_reward += reward

            trajectories.append(
                {
                    "obs": obs,
                    "action": action,
                    "logp": logp,
                    "value": value,
                    "reward": reward,
                    "done": done,
                }
            )

            obs = next_obs
            total_steps += 1
            steps_this_batch += 1

            if done:
                # Track episode metrics
                episode_rewards.append(current_episode_reward)
                if current_episode_reward >= best_reward:
                    best_reward = current_episode_reward

                # Store data for plotting
                training_steps.append(total_steps)
                if len(episode_rewards) >= 10:
                    avg_rewards.append(sum(episode_rewards[-10:]) / 10)
                else:
                    avg_rewards.append(sum(episode_rewards) / len(episode_rewards))
                
                # Reset for new episode
                obs, _ = env.reset()
                current_episode_reward = 0

        # Update policy
        if trajectories:  # Make sure we collected some data
            metrics = agent.update(trajectories)
            trajectories = []
            
            # Store metrics for plotting
            step_losses.append(metrics['loss'])
            step_entropies.append(metrics['entropy'])
            
            if len(avg_rewards) > 0:
                if avg_rewards[-1] > max_avg_reward:
                    max_avg_reward = avg_rewards[-1]
                    # Save the best model
                    best_model_path = f"hyperparameter_results/models/best_model_{experiment_id}.pt"
                    torch.save(model.state_dict(), best_model_path)

                print(
                    f"Exp {experiment_id} - Steps: {total_steps}, "
                    f"Avg Reward: {avg_rewards[-1]:.2f}, "
                    f"Loss: {metrics['loss']:.4f}, "
                    f"Best Avg: {max_avg_reward:.2f}"
                )

    training_time = time.time() - start_time
    
    # Create results directory
    os.makedirs("hyperparameter_results/models", exist_ok=True)
    os.makedirs("hyperparameter_results/data", exist_ok=True)
    
    # Save model
    model_path = f"hyperparameter_results/models/final_model_{model_type}_exp_{experiment_id}.pt"
    torch.save(model.state_dict(), model_path)
    
    # Save training data
    results = {
        'experiment_id': experiment_id,
        'model_type': model_type,
        'hyperparams': hyperparams,
        'training_steps': training_steps,
        'avg_rewards': avg_rewards,
        'step_losses': step_losses,
        'step_entropies': step_entropies,
        'final_avg_reward': avg_rewards[-1] if avg_rewards else 0,
        'max_avg_reward': max_avg_reward,
        'best_episode_reward': best_reward,
        'training_time': training_time,
        'total_episodes': len(episode_rewards)
    }
    
    # Save results as JSON
    results_path = f"hyperparameter_results/data/results_{model_type}_exp_{experiment_id}.json"
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    # Plot learning curves
    experiment_name = f"{model_type}_exp_{experiment_id}"
    plot_learning_curves(training_steps, avg_rewards, step_losses, step_entropies, experiment_name)
    
    print(f"Experiment {experiment_id} ({model_type}) completed!")
    print(f"Final avg reward: {avg_rewards[-1] if avg_rewards else 0:.2f}")
    print(f"Max avg reward: {max_avg_reward:.2f}")
    print(f"Training time: {training_time:.1f}s")
    print(f"Model saved to: {model_path}")
    print(f"Results saved to: {results_path}")
    
    return results


def run_hyperparameter_search(num_parallel=4):
    """Run hyperparameter search with different combinations for both GNN and GAT."""
    
    print(f"Running hyperparameter search with {num_parallel} parallel processes")
    
    # Define hyperparameter ranges
    hyperparameter_grid = {
        'lr': [5e-4, 1e-3, 2e-3],
        'gamma': [0.95, 0.99, 0.995],
        'lam': [0.9, 0.95, 0.98],
        'clip_eps': [0.1, 0.2, 0.3],
        'n_layers': [2, 3, 4],
        'hidden_dim': [32, 64, 128]
    }
    
    # GAT-specific hyperparameters
    gat_hyperparameter_grid = {
        'heads': [2, 4, 8],
        'dropout': [0.0, 0.1, 0.2]
    }
    
    # Generate all combinations (this will be a lot!)
    # For demonstration, let's sample some combinations
    import random
    
    print(f"Generating hyperparameter combinations for GNN and GAT...")
    
    # Create some strategic combinations instead of all possible ones
    # to avoid too many experiments
    gnn_combinations = []
    gat_combinations = []
    
    # Add some default/baseline combinations
    baseline_params = {
        'lr': 1e-3,
        'gamma': 0.99,
        'lam': 0.95,
        'clip_eps': 0.2,
        'n_layers': 3,
        'hidden_dim': 64
    }
    gnn_combinations.append(baseline_params)
    
    # GAT baseline with attention-specific params
    gat_baseline_params = baseline_params.copy()
    gat_baseline_params.update({'heads': 4, 'dropout': 0.1})
    gat_combinations.append(gat_baseline_params)
    
    # Vary learning rate for both models
    for lr in hyperparameter_grid['lr']:
        if lr != baseline_params['lr']:
            params = baseline_params.copy()
            params['lr'] = lr
            gnn_combinations.append(params)
            
            gat_params = params.copy()
            gat_params.update({'heads': 4, 'dropout': 0.1})
            gat_combinations.append(gat_params)
    
    # Vary network architecture for both models
    for n_layers in hyperparameter_grid['n_layers']:
        if n_layers != baseline_params['n_layers']:
            params = baseline_params.copy()
            params['n_layers'] = n_layers
            gnn_combinations.append(params)
            
            gat_params = params.copy()
            gat_params.update({'heads': 4, 'dropout': 0.1})
            gat_combinations.append(gat_params)
    
    for hidden_dim in hyperparameter_grid['hidden_dim']:
        if hidden_dim != baseline_params['hidden_dim']:
            params = baseline_params.copy()
            params['hidden_dim'] = hidden_dim
            gnn_combinations.append(params)
            
            gat_params = params.copy()
            gat_params.update({'heads': 4, 'dropout': 0.1})
            gat_combinations.append(gat_params)
    
    # GAT-specific variations
    for heads in gat_hyperparameter_grid['heads']:
        if heads != 4:
            params = baseline_params.copy()
            params.update({'heads': heads, 'dropout': 0.1})
            gat_combinations.append(params)
    
    for dropout in gat_hyperparameter_grid['dropout']:
        if dropout != 0.1:
            params = baseline_params.copy()
            params.update({'heads': 4, 'dropout': dropout})
            gat_combinations.append(params)
    
    # Add some random combinations for both models
    random.seed(42)
    for _ in range(5):
        params = {
            'lr': random.choice(hyperparameter_grid['lr']),
            'gamma': random.choice(hyperparameter_grid['gamma']),
            'lam': random.choice(hyperparameter_grid['lam']),
            'clip_eps': random.choice(hyperparameter_grid['clip_eps']),
            'n_layers': random.choice(hyperparameter_grid['n_layers']),
            'hidden_dim': random.choice(hyperparameter_grid['hidden_dim'])
        }
        gnn_combinations.append(params)
        
        gat_params = params.copy()
        gat_params.update({
            'heads': random.choice(gat_hyperparameter_grid['heads']),
            'dropout': random.choice(gat_hyperparameter_grid['dropout'])
        })
        gat_combinations.append(gat_params)
    
    total_experiments = len(gnn_combinations) + len(gat_combinations)
    print(f"Total experiments to run: {total_experiments} (GNN: {len(gnn_combinations)}, GAT: {len(gat_combinations)})")
    
    # Create main results directory
    os.makedirs("hyperparameter_results", exist_ok=True)
    
    # Save experiment configuration
    config = {
        'timestamp': datetime.now().isoformat(),
        'total_experiments': total_experiments,
        'hyperparameter_grid': hyperparameter_grid,
        'gat_hyperparameter_grid': gat_hyperparameter_grid,
        'gnn_combinations': gnn_combinations,
        'gat_combinations': gat_combinations
    }
    
    with open("hyperparameter_results/experiment_config.json", 'w') as f:
        json.dump(config, f, indent=2)
    
    # Prepare all experiments for parallel execution
    all_experiments = []
    
    # Add GNN experiments
    for i, hyperparams in enumerate(gnn_combinations):
        experiment_id = f"GNN_{i+1:03d}"
        all_experiments.append((hyperparams, experiment_id, 15000, 'GNN'))
    
    # Add GAT experiments
    for i, hyperparams in enumerate(gat_combinations):
        experiment_id = f"GAT_{i+1:03d}"
        all_experiments.append((hyperparams, experiment_id, 15000, 'GAT'))
    
    print(f"Starting {len(all_experiments)} experiments with {num_parallel} parallel processes...")
    
    # Run experiments in parallel
    all_results = []
    completed_count = 0
    
    def result_callback(result):
        nonlocal completed_count, all_results
        if result is not None:
            all_results.append(result)
        completed_count += 1
        print(f"Progress: {completed_count}/{len(all_experiments)} experiments completed")
        
        # Save intermediate results
        if all_results:
            try:
                with open("hyperparameter_results/all_results_intermediate.json", 'w') as f:
                    json.dump(all_results, f, indent=2)
            except Exception as e:
                print(f"Warning: Could not save intermediate results: {e}")
    
    def error_callback(error):
        nonlocal completed_count
        completed_count += 1
        print(f"Error in experiment: {error}")
        print(f"Progress: {completed_count}/{len(all_experiments)} experiments completed")
    
    # Use multiprocessing Pool
    if num_parallel > 1:
        # Set start method to 'spawn' for better CUDA compatibility
        try:
            mp.set_start_method('spawn', force=True)
        except RuntimeError:
            pass  # Start method already set
        
        with Pool(processes=num_parallel) as pool:
            # Submit all jobs
            async_results = []
            for experiment_args in all_experiments:
                async_result = pool.apply_async(
                    train_model_wrapper, 
                    args=(experiment_args,),
                    callback=result_callback,
                    error_callback=error_callback
                )
                async_results.append(async_result)
            
            # Wait for all to complete
            for async_result in async_results:
                try:
                    async_result.wait()
                except Exception as e:
                    print(f"Exception waiting for result: {e}")
    else:
        # Sequential execution for debugging
        for experiment_args in all_experiments:
            result = train_model_wrapper(experiment_args)
            result_callback(result)
    
    # Save final results
    with open("hyperparameter_results/all_results_final.json", 'w') as f:
        json.dump(all_results, f, indent=2)
    
    # Create summary
    create_summary(all_results)
    
    print(f"\n{'='*50}")
    print(f"HYPERPARAMETER SEARCH COMPLETED!")
    print(f"Total experiments run: {len(all_results)}")
    print(f"Results saved in: hyperparameter_results/")
    print(f"{'='*50}")


def create_summary(all_results):
    """Create a summary of all experiments."""
    if not all_results:
        return
    
    # Sort by final average reward
    sorted_results = sorted(all_results, key=lambda x: x['max_avg_reward'], reverse=True)
    
    summary = {
        'timestamp': datetime.now().isoformat(),
        'total_experiments': len(all_results),
        'best_experiments': sorted_results[:5],  # Top 5
        'worst_experiments': sorted_results[-5:],  # Bottom 5
    }
    
    # Calculate statistics
    max_rewards = [r['max_avg_reward'] for r in all_results]
    final_rewards = [r['final_avg_reward'] for r in all_results]
    
    summary['statistics'] = {
        'max_reward_mean': float(np.mean(max_rewards)),
        'max_reward_std': float(np.std(max_rewards)),
        'max_reward_best': float(np.max(max_rewards)),
        'max_reward_worst': float(np.min(max_rewards)),
        'final_reward_mean': float(np.mean(final_rewards)),
        'final_reward_std': float(np.std(final_rewards)),
    }
    
    with open("hyperparameter_results/summary.json", 'w') as f:
        json.dump(summary, f, indent=2)
    
    # Print summary
    print(f"\n{'='*50}")
    print(f"EXPERIMENT SUMMARY")
    print(f"{'='*50}")
    print(f"Best experiment: ID {sorted_results[0]['experiment_id']}")
    print(f"Best hyperparams: {sorted_results[0]['hyperparams']}")
    print(f"Best max avg reward: {sorted_results[0]['max_avg_reward']:.2f}")
    print(f"Mean max reward: {summary['statistics']['max_reward_mean']:.2f} ± {summary['statistics']['max_reward_std']:.2f}")
    print(f"{'='*50}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Run hyperparameter search for GNN and GAT models')
    parser.add_argument('--parallel', type=int, default=4, 
                       help='Number of parallel processes (default: 4)')
    parser.add_argument('--sequential', action='store_true',
                       help='Run experiments sequentially (disable parallel)')
    
    args = parser.parse_args()
    
    num_parallel = 1 if args.sequential else args.parallel
    
    print(f"Starting hyperparameter search...")
    print(f"Parallel processes: {num_parallel}")
    
    run_hyperparameter_search(num_parallel)
