import torch
import torch.nn as nn
from torch.distributions import Categorical


class ActorCritic(nn.Module):
    """
    Shared backbone, separate actor and critic heads.

    Input (8,) → Dense(128,ReLU) → Dense(64,ReLU)
                                  ↙              ↘
                        Actor Dense(64→4)   Critic Dense(64→1)
                        (action logits)    (state value V(s))
    """

    def __init__(self, state_dim=8, action_dim=4, hidden_dim=128):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
        )
        self.actor_head = nn.Linear(64, action_dim)
        self.critic_head = nn.Linear(64, 1)

    def forward(self, state):
        features = self.backbone(state)
        return self.actor_head(features), self.critic_head(features)

    def get_action(self, state_np, deterministic=False):
        """Single state inference during episode collection."""
        model_device = next(self.parameters()).device
        s = torch.as_tensor(state_np, dtype=torch.float32, device=model_device).unsqueeze(0)
        with torch.no_grad():
            logits, value = self.forward(s)
        dist = Categorical(logits=logits)
        if deterministic:
            a = torch.argmax(logits, dim=-1)
        else:
            a = dist.sample()
        return a.item(), dist.log_prob(a), value.squeeze()

    def evaluate(self, states_t, actions_t):
        """Batch inference during PPO update."""
        logits, values = self.forward(states_t)
        dist = Categorical(logits=logits)
        return dist.log_prob(actions_t), values.squeeze(), dist.entropy().mean()
