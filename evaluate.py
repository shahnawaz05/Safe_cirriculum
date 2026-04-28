import json
import os

import numpy as np
import torch

from agent import PPOLagrangianAgent
from constraint_handler import ConstraintHandler
from environment import SafeGridWorld


def evaluate_on_map(agent, map_id, n_episodes=100, max_steps=200, deterministic=False):
    """Zero-shot generalization: test on unseen map. No training."""
    env = SafeGridWorld(map_id=map_id)
    agent.network.eval()
    successes, collision_rates, lengths = [], [], []

    for _ in range(n_episodes):
        state = env.reset()
        costs_ep = []
        reached_goal = False

        for _ in range(max_steps):
            with torch.no_grad():
                action, _, _ = agent.network.get_action(state, deterministic=deterministic)
            state, reward, cost, done, _ = env.step(action)
            costs_ep.append(cost)
            if done:
                reached_goal = reward > 5.0
                break

        successes.append(float(reached_goal))
        collision_rates.append(float(np.mean(costs_ep)) if costs_ep else 0.0)
        lengths.append(len(costs_ep))

    return {
        "map": map_id,
        "deterministic": bool(deterministic),
        "success_rate": float(np.mean(successes) * 100.0),
        "collision_rate": float(np.mean(collision_rates) * 100.0),
        "mean_length": float(np.mean(lengths)),
    }


def run_generalization_experiment(checkpoint_dir="checkpoints", n_eval=100, out_path="results/generalization_results.json"):
    modes = ["unconstrained", "standard", "curriculum"]
    test_maps = ["B", "C", "D"]
    all_results = {}

    for mode in modes:
        ckpt = os.path.join(checkpoint_dir, f"{mode}_latest.pt")
        if not os.path.exists(ckpt):
            print(f"No checkpoint for {mode}, skipping.")
            continue

        agent = PPOLagrangianAgent()
        handler = ConstraintHandler(mode="standard")  # dummy, for loading state
        agent.load_checkpoint(ckpt, handler)

        per_mode = {}
        for map_id in test_maps:
            r_stochastic = evaluate_on_map(agent, map_id, n_episodes=n_eval, deterministic=False)
            r_greedy = evaluate_on_map(agent, map_id, n_episodes=n_eval, deterministic=True)
            per_mode[map_id] = {"stochastic": r_stochastic, "greedy": r_greedy}
            print(
                f"  {mode} | Map {map_id}: "
                f"Success(stoch)={r_stochastic['success_rate']:.1f}% | "
                f"Collision(stoch)={r_stochastic['collision_rate']:.1f}% | "
                f"Success(greedy)={r_greedy['success_rate']:.1f}%"
            )
        all_results[mode] = per_mode

    os.makedirs(os.path.dirname(out_path) if os.path.dirname(out_path) else ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"Saved {out_path}")
    return all_results


if __name__ == "__main__":
    run_generalization_experiment()
