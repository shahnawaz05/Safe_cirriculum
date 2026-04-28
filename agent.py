import os
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam

from network import ActorCritic


@dataclass
class Transition:
    state: np.ndarray
    action: int
    log_prob: float
    reward: float
    cost: float
    value: float
    done: bool


class PPOLagrangianAgent:
    """
    PPO with Lagrangian constraint penalty.

    FULL LOSS:
        L = -L_CLIP + λ × C_mean + 0.5 × L_value - 0.01 × entropy

    Advantages are computed from REWARD ONLY via GAE.
    The constraint penalty enters through the explicit loss term λ × C_mean
    AND through the penalized advantage (reward_adv - λ * cost_adv).
    """

    def __init__(
        self,
        state_dim=8,
        action_dim=4,
        lr=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_eps=0.2,
        entropy_coef=0.01,
        value_coef=0.5,
        n_epochs=4,
        device=None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.network = ActorCritic(state_dim, action_dim).to(self.device)
        self.optimizer = Adam(self.network.parameters(), lr=lr)
        self.gamma = float(gamma)
        self.gae_lambda = float(gae_lambda)
        self.clip_eps = float(clip_eps)
        self.entropy_coef = float(entropy_coef)
        self.value_coef = float(value_coef)
        self.n_epochs = int(n_epochs)

    def collect_episode(self, env, max_steps=200):
        self.network.eval()
        transitions = []
        state = env.reset()
        ep_reward, ep_cost = 0.0, 0.0

        for _ in range(max_steps):
            action, log_prob, value = self.network.get_action(state)
            next_state, reward, cost, done, _ = env.step(action)
            transitions.append(
                Transition(
                    state=state,
                    action=int(action),
                    log_prob=float(log_prob.item()),
                    reward=float(reward),
                    cost=float(cost),
                    value=float(value.item()),
                    done=bool(done),
                )
            )
            ep_reward += reward
            ep_cost += cost
            state = next_state
            if done:
                break

        return transitions, float(ep_reward), float(ep_cost)

    def _gae(self, rewards, values, dones):
        """Generalized Advantage Estimation."""
        advantages = np.zeros_like(rewards, dtype=np.float32)
        returns = np.zeros_like(rewards, dtype=np.float32)
        gae = 0.0
        next_value = 0.0
        for t in reversed(range(len(rewards))):
            nonterminal = 1.0 - dones[t]
            delta = rewards[t] + self.gamma * next_value * nonterminal - values[t]
            gae = delta + self.gamma * self.gae_lambda * nonterminal * gae
            advantages[t] = gae
            returns[t] = advantages[t] + values[t]
            next_value = values[t]
        return returns, advantages

    def compute_returns_and_advantages(self, transitions, constraint_handler):
        """
        Compute penalized advantages: reward_adv - λ * cost_adv.
        Cost advantages use raw scale (not independently normalized)
        so that λ controls a meaningful penalty magnitude.
        """
        values = np.array([t.value for t in transitions], dtype=np.float32)
        rewards = np.array([t.reward for t in transitions], dtype=np.float32)
        costs = np.array([t.cost for t in transitions], dtype=np.float32)
        dones = np.array([t.done for t in transitions], dtype=np.float32)

        # Reward GAE with learned value baseline
        reward_returns, reward_adv = self._gae(rewards, values, dones)

        # Cost GAE with zero baseline — DO NOT normalize independently.
        # Keeping raw scale lets λ control a meaningful penalty magnitude.
        _, cost_adv = self._gae(costs, np.zeros_like(values, dtype=np.float32), dones)

        # Normalize reward advantages only (standard PPO practice)
        if reward_adv.size > 1:
            reward_adv = (reward_adv - reward_adv.mean()) / (reward_adv.std() + 1e-8)

        # Combine: penalized advantage = reward_adv - λ * cost_adv
        lam = float(constraint_handler.lambda_val)
        policy_adv = reward_adv - lam * cost_adv

        # Normalize combined advantage for gradient stability
        if policy_adv.size > 1:
            policy_adv = (policy_adv - policy_adv.mean()) / (policy_adv.std() + 1e-8)

        returns_t = torch.as_tensor(reward_returns, dtype=torch.float32, device=self.device)
        policy_adv_t = torch.as_tensor(policy_adv, dtype=torch.float32, device=self.device)
        return returns_t, policy_adv_t

    def update(self, transitions, constraint_handler, episode):
        """
        Standard PPO-Lagrangian update.
        Total loss = -L_CLIP + λ * C_mean + α_v * L_value - α_e * H(π)
        """
        self.network.train()

        states_t = torch.as_tensor(
            np.array([t.state for t in transitions]), dtype=torch.float32, device=self.device
        )
        actions_t = torch.as_tensor([t.action for t in transitions], dtype=torch.long, device=self.device)
        old_log_probs_t = torch.as_tensor(
            [t.log_prob for t in transitions], dtype=torch.float32, device=self.device
        )
        costs_t = torch.as_tensor([t.cost for t in transitions], dtype=torch.float32, device=self.device)

        returns_t, advantages_t = self.compute_returns_and_advantages(transitions, constraint_handler)
        violation_rate = float(costs_t.mean().item())
        mean_cost = costs_t.mean()

        p_loss_sum = 0.0
        v_loss_sum = 0.0
        c_loss_sum = 0.0

        for _ in range(self.n_epochs):
            new_log_probs, values, entropy = self.network.evaluate(states_t, actions_t)
            ratio = torch.exp(new_log_probs - old_log_probs_t)

            s1 = ratio * advantages_t
            s2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * advantages_t
            policy_loss = -torch.min(s1, s2).mean()

            value_loss = nn.MSELoss()(values, returns_t)
            constraint_loss = constraint_handler.compute_constraint_loss(mean_cost)

            # constraint_loss IS added to total_loss (critical fix)
            total_loss = (
                policy_loss + self.value_coef * value_loss + constraint_loss - self.entropy_coef * entropy
            )

            self.optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), max_norm=0.5)
            self.optimizer.step()

            p_loss_sum += float(policy_loss.item())
            v_loss_sum += float(value_loss.item())
            c_loss_sum += float(
                constraint_loss.item() if isinstance(constraint_loss, torch.Tensor) else constraint_loss
            )

        # Update λ after all PPO epochs for this episode
        constraint_handler.update(violation_rate, episode)

        return {
            "policy_loss": p_loss_sum / self.n_epochs,
            "value_loss": v_loss_sum / self.n_epochs,
            "constraint_loss": c_loss_sum / self.n_epochs,
            "violation_rate": violation_rate,
        }

    def save_checkpoint(self, path, episode, metrics, constraint_handler):
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        torch.save(
            {
                "episode": int(episode),
                "network_state_dict": self.network.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "constraint_handler_state": constraint_handler.get_state_dict(),
                "metrics": metrics,
            },
            path,
        )

    def load_checkpoint(self, path, constraint_handler=None):
        checkpoint = torch.load(path, map_location="cpu")
        self.network.load_state_dict(checkpoint["network_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.network.to(self.device)
        if constraint_handler is not None and "constraint_handler_state" in checkpoint:
            constraint_handler.load_state_dict(checkpoint["constraint_handler_state"])
        print(f"Resumed from episode {checkpoint['episode']}")
        return int(checkpoint["episode"]) + 1, checkpoint.get("metrics", {})
