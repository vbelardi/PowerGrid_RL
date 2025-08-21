import copy
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical
import os
import numpy as np
from torch_geometric.data import Data
import matplotlib.pyplot as plt
import random
from collections import deque


def obs_to_data(obs, device=torch.device("cpu")):
    # Convert environment observation to PyG Data object
    x = torch.tensor(obs["bus_features"], dtype=torch.float32, device=device)
    edge_index = torch.tensor(obs["topology"].T, dtype=torch.long, device=device)
    edge_attr = torch.tensor(obs["line_features"], dtype=torch.float32, device=device)
    # Single graph, so batch is all zeros
    batch = torch.zeros(x.size(0), dtype=torch.long, device=device)

    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, batch=batch)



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
    
    
class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, obs, action, reward, next_obs,logp, done):
        self.buffer.append({
            "obs": obs,
            "action": action,
            "reward": reward,
            "next_obs": next_obs,
            "logp": logp,
            "done": done
        })

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        return {
            "obs": [item["obs"] for item in batch],
            "actions": [item["action"] for item in batch],
            "rewards": [item["reward"] for item in batch],
            "next_obs": [item["next_obs"] for item in batch],
            "dones": [item["done"] for item in batch],
        }

    def __len__(self):
        return len(self.buffer)
 

class DiscreteSACAgent:
    def __init__(
        self, model, action_dim, lr=3e-4, gamma=0.99, tau=0.005, alpha=0.2,
        target_entropy=None, device=None
    ):
        self.device = device or torch.device("cpu")
        self.gamma = gamma
        self.tau = tau
        self.alpha = alpha  # can be learnable
        self.target_entropy = target_entropy or -float(action_dim)

        # Models
        self.model = model.to(self.device) # Actor model
        self.q1 = copy.deepcopy(model).to(self.device) # Q1 model
        self.q2 = copy.deepcopy(model).to(self.device) # Q2 model
        self.q1_target = copy.deepcopy(self.q1).eval().to(self.device) # Target Q1 model
        self.q2_target = copy.deepcopy(self.q2).eval().to(self.device) # Target Q2 model

        self.q1_opt = torch.optim.Adam(self.q1.parameters(), lr=lr) # Optimizer for Q1
        self.q2_opt = torch.optim.Adam(self.q2.parameters(), lr=lr) # Optimizer for Q2
        self.actor_opt = torch.optim.Adam(self.model.parameters(), lr=lr) # Optimizer for actor

        # Optional: entropy tuning
        self.learn_alpha = False  # set to True if using entropy autotuning
        if self.learn_alpha:
            self.log_alpha = torch.tensor(np.log(alpha), requires_grad=True, device=self.device) # Log alpha for entropy tuning
            self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=lr) # Optimizer for alpha
        

    def select_action(self, obs):
        data = obs_to_data(obs, device=self.device) # Convert observation to Data object
        with torch.no_grad(): # Disable gradient computation for inference

            logits, _ = self.model(data) # Get action logits from the model

            # Apply action mask
            mask = torch.tensor(obs["action_mask"], dtype=torch.bool, device=self.device) 
            masked_logits = logits.masked_fill(~mask, -1e8)

            dist = Categorical(logits=masked_logits) # Create categorical distribution from logits
            action = dist.sample() # Sample action from the distribution
            log_prob = dist.log_prob(action) # Log probability of the action
            entropy = dist.entropy() # Entropy of the distribution

        return action.item(), log_prob, entropy, None  # no value estimate in SAC
    

    def update(self, batch):
        device = self.device

        # Prepare data and masks per sample
        data_list = [obs_to_data(obs, device) for obs in batch["obs"]]
        masks_list = [torch.tensor(obs["action_mask"], dtype=torch.bool, device=device) for obs in batch["obs"]]

        next_data_list = [obs_to_data(obs, device) for obs in batch["next_obs"]]
        next_masks_list = [torch.tensor(obs["action_mask"], dtype=torch.bool, device=device) for obs in batch["next_obs"]]

        actions = torch.tensor(batch["actions"], dtype=torch.long, device=device)
        rewards = torch.tensor(batch["rewards"], dtype=torch.float32, device=device)
        dones = torch.tensor(batch["dones"], dtype=torch.float32, device=device)

        # --------- Compute target Q values ---------
        with torch.no_grad():
            target_qs = []
            for nd, next_mask in zip(next_data_list, next_masks_list):
                # Get target Q1, Q2 and actor logits
                q1_target_vals, _ = self.q1_target(nd) # Q1(s', -)
                q2_target_vals, _ = self.q2_target(nd) # Q2(s', -)
                logits, _ = self.model(nd)  # pi(s') as logits

                # Mask 
                masked_logits = logits.masked_fill(~next_mask, -1e8)
                dist = Categorical(logits=masked_logits)

                probs = dist.probs  # shape: (num_actions,)
                log_probs = dist.logits.log_softmax(dim=-1)  # stable log probs

                min_q = torch.min(q1_target_vals, q2_target_vals)

                # Compute V from policy and Q values
                v = (probs * (min_q - self.alpha * log_probs)).sum()

                target_q = rewards[target_qs.__len__()] + self.gamma * (1 - dones[target_qs.__len__()]) * v
                target_qs.append(target_q)

            target_qs = torch.stack(target_qs)  # shape: (batch_size,)

        # --------- Update critics ---------
        q1_losses = []
        q2_losses = []

        self.q1_opt.zero_grad()
        self.q2_opt.zero_grad()

        for d, a, target_q in zip(data_list, actions, target_qs):
            q1_pred_vals, _ = self.q1(d)
            q2_pred_vals, _ = self.q2(d)

            # Q-values for taken action
            q1_val = q1_pred_vals[a]
            q2_val = q2_pred_vals[a]

            q1_losses.append(F.mse_loss(q1_val, target_q))
            q2_losses.append(F.mse_loss(q2_val, target_q))

        q1_loss = torch.stack(q1_losses).mean()
        q2_loss = torch.stack(q2_losses).mean()

        q1_loss.backward()
        self.q1_opt.step()

        q2_loss.backward()
        self.q2_opt.step()

        # --------- Update actor ---------
        actor_losses = []
        entropies = []

        self.actor_opt.zero_grad()

        with torch.no_grad():
            q1_vals_list = [self.q1(d)[0] for d in data_list]
            q2_vals_list = [self.q2(d)[0] for d in data_list]
            q_vals_list = [torch.min(q1v, q2v) for q1v, q2v in zip(q1_vals_list, q2_vals_list)]

        for d, mask, q_vals in zip(data_list, masks_list, q_vals_list):
            logits, _ = self.model(d)
            masked_logits = logits.masked_fill(~mask, -1e8)
            dist = torch.distributions.Categorical(logits=masked_logits)

            probs = dist.probs
            log_probs = dist.logits.log_softmax(dim=-1)

            # Actor loss: sum over actions of probs * (alpha * log_probs - q_vals)
            actor_loss = (probs * (self.alpha * log_probs - q_vals)).sum()
            entropy = dist.entropy()

            actor_losses.append(actor_loss)
            entropies.append(entropy)

        actor_loss = torch.stack(actor_losses).mean()
        entropy_mean = torch.stack(entropies).mean()

        actor_loss.backward()
        self.actor_opt.step()

        # --------- Optional alpha update ---------
        alpha_loss_val = None
        if self.learn_alpha:
            # Compute mean entropy from last actor update
            alpha_loss = -(self.log_alpha * (entropy_mean + self.target_entropy).detach())
            self.alpha_opt.zero_grad()
            alpha_loss.backward()
            self.alpha_opt.step()
            self.alpha = self.log_alpha.exp().item()
            alpha_loss_val = alpha_loss.item()

        # --------- Soft update of target networks ---------
        self.soft_update(self.q1, self.q1_target)
        self.soft_update(self.q2, self.q2_target)

        # --------- Return metrics ---------
        metrics = {
            "q1_loss": q1_loss.item(),
            "q2_loss": q2_loss.item(),
            "actor_loss": actor_loss.item(),
            "entropy": entropy_mean.item(),
        }
        if self.learn_alpha:
            metrics["alpha_loss"] = alpha_loss_val

        return metrics


    def soft_update(self, net, target_net):
        for param, target_param in zip(net.parameters(), target_net.parameters()):
            target_param.data.copy_(
                self.tau * param.data + (1.0 - self.tau) * target_param.data
            )