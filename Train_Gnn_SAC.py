from collections import deque
from tqdm import trange
import torch
import numpy as np
import matplotlib.pyplot as plt
import os

from Agents import DiscreteSACAgent, ReplayBuffer
from PowerGridEnv import PowerGridEnv
from Gnn import GNN 

def plot_learning_curves(steps, rewards, actor_losses=None, critic1_losses=None, critic2_losses=None, entropies=None):
    """Plot and save learning curves."""
    os.makedirs("plots", exist_ok=True)
    
    plt.figure(figsize=(12, 8))
    
    # Plot rewards
    plt.subplot(2, 1, 1)
    plt.plot(steps, rewards, 'b-', label='Average Reward (10 episodes)')
    plt.xlabel('Training Steps')
    plt.ylabel('Average Reward')
    plt.title('Learning Curve - Rewards')
    plt.grid(True)
    plt.legend()
    
    # Plot loss and entropy if available
    if actor_losses and critic1_losses and critic2_losses and entropies:
        # Create x-axis for update steps
        update_steps = np.linspace(0, steps[-1], len(actor_losses)) if steps else []
        
        plt.subplot(2, 1, 2)
        plt.plot(update_steps, actor_losses, 'r-', label='Loss')
        plt.plot(update_steps, entropies, 'g-', label='Entropy')
        plt.plot(update_steps, critic1_losses, 'c-', label='Critic 1 Loss')
        plt.plot(update_steps, critic2_losses, 'm-', label='Critic 2 Loss')
        plt.xlabel('Training Steps')
        plt.ylabel('Value')
        plt.title('Losses and Entropy')
        plt.grid(True)
        plt.legend()
    
    plt.tight_layout()
    plt.savefig(f"plots/learning_curve_{len(steps)}.png")
    plt.close()

# Initialize
device = torch.device("cpu" if not torch.cuda.is_available() else "cuda:0")
env = PowerGridEnv(k=5)
obs_space = env.observation_space
action_space = env.action_space

model = GNN(node_feat_dim=4, edge_feat_dim=5, hidden_dim=64, n_layers=3)
agent = DiscreteSACAgent(model, action_dim=action_space.n, device=device)  # Customize this

replay_buffer = ReplayBuffer(capacity=100_000)

obs, _ = env.reset()
total_steps = 0
max_steps = 300_000
update_after = 256       # How many steps before starting updates
update_every = 64         # Update every 64 env steps
updates_per_step = 1      # How many gradient steps per env step
batch_size = 256
episode_rewards = []
current_episode_reward = 0
best_reward = -np.inf

# Data for plotting
training_steps = []
avg_rewards = []
step_actor_losses = []
step_critic1_losses = []
step_critic2_losses = [] 
step_entropies = []

print(f"Starting SAC training on {device}")

for step in trange(max_steps):
    # Sample action from current policy
    action, logp, entropy, _ = agent.select_action(obs)
    next_obs, reward, done, _, info = env.step(action)

    # Store transition
    replay_buffer.push(
        obs=obs, action=action, reward=reward, next_obs=next_obs, done=done, logp=logp
    )

    obs = next_obs
    current_episode_reward += reward
    total_steps += 1

    if done:
        episode_rewards.append(current_episode_reward)
        if current_episode_reward >= best_reward:
            best_reward = current_episode_reward

        training_steps.append(total_steps)
        if len(episode_rewards) >= 10:
            avg_rewards.append(sum(episode_rewards[-10:]) / 10)
        else:
            avg_rewards.append(sum(episode_rewards) / len(episode_rewards))

        obs, _ = env.reset()
        current_episode_reward = 0

    # Update policy and critics
    if total_steps > update_after and total_steps % update_every == 0:
        for _ in range(update_every * updates_per_step):
            batch = replay_buffer.sample(batch_size)
            metrics = agent.update(batch)  # agent.update handles target computation, backprop, etc.
            step_actor_losses.append(metrics['actor_loss'])
            step_critic1_losses.append(metrics['q1_loss'])
            step_critic2_losses.append(metrics['q2_loss'])
            step_entropies.append(metrics['entropy'])
    # Log progress
    if step % 1000 == 0:
        avg_reward = np.mean(episode_rewards[-10:]) if episode_rewards else 0
        print(f"Step: {step}, Avg Reward: {avg_reward:.2f}, Total Steps: {total_steps}")

torch.save(model.state_dict(), "final_power_grid_model_SAC.pt")

# Plotting the learning curve
plot_learning_curves(
    training_steps, avg_rewards, 
    actor_losses=step_actor_losses, 
    critic1_losses=step_critic1_losses, 
    critic2_losses=step_critic2_losses, 
    entropies=step_entropies
)