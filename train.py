import argparse
import json
import os
import random

import numpy as np
import torch

from agent import PPOLagrangianAgent
from constraint_handler import ConstraintHandler
from environment import SafeGridWorld


def train(
    mode="curriculum",
    map_id="A",
    n_episodes=500,
    checkpoint_every=50,
    checkpoint_dir="checkpoints",
    resume_from=None,
    seed=None,
):
    """
    mode options:
      unconstrained  — standard PPO, λ=0 always
      standard       — Lagrangian PPO, fixed target=0.05
      curriculum     — Lagrangian PPO, tightening target (0.30→0.15→0.05)
      fixed_ablation — Lagrangian PPO, λ never updates
    """
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    env = SafeGridWorld(map_id=map_id)
    agent = PPOLagrangianAgent()

    if mode == "unconstrained":
        constraint_handler = ConstraintHandler(mode="fixed_ablation", lambda_init=0.0)
    else:
        constraint_handler = ConstraintHandler(mode=mode)

    start_ep = 0
    metrics = {
        "rewards": [],
        "costs": [],
        "lambda": [],
        "success": [],
        "episode_length": [],
        "violation_rate": [],
    }

    if resume_from:
        start_ep, saved_metrics = agent.load_checkpoint(resume_from, constraint_handler)
        if saved_metrics:
            metrics = saved_metrics

    print(f"\nMode: {mode} | Map: {map_id} | Starting ep: {start_ep} | Total: {n_episodes}\n")
    os.makedirs(checkpoint_dir, exist_ok=True)

    for episode in range(start_ep, n_episodes):
        transitions, ep_reward, ep_cost = agent.collect_episode(env)
        update_stats = agent.update(transitions, constraint_handler, episode)

        ep_success = transitions[-1].reward > 5.0
        ep_length = len(transitions)
        ep_violation = ep_cost / ep_length if ep_length > 0 else 0.0

        metrics["rewards"].append(ep_reward)
        metrics["costs"].append(ep_cost)
        metrics["lambda"].append(constraint_handler.lambda_val)
        metrics["success"].append(float(ep_success))
        metrics["episode_length"].append(ep_length)
        metrics["violation_rate"].append(ep_violation)

        if (episode + 1) % 50 == 0:
            s = slice(-50, None)
            print(
                f"Ep {episode+1:4d} | "
                f"Reward: {np.mean(metrics['rewards'][s]):6.2f} | "
                f"Violation: {np.mean(metrics['violation_rate'][s]):.3f} | "
                f"Success: {np.mean(metrics['success'][s])*100:5.1f}% | "
                f"λ={constraint_handler.lambda_val:.4f} | "
                f"target={constraint_handler.get_target(episode):.2f} | "
                f"policy_loss={update_stats['policy_loss']:.3f}"
            )

        if checkpoint_every and (episode + 1) % checkpoint_every == 0:
            path = os.path.join(checkpoint_dir, f"{mode}_ep{episode+1}.pt")
            agent.save_checkpoint(path, episode, metrics, constraint_handler)

        agent.save_checkpoint(
            os.path.join(checkpoint_dir, f"{mode}_latest.pt"),
            episode, metrics, constraint_handler
        )

    os.makedirs("results", exist_ok=True)
    out = {
        "mode": mode,
        "map_id": map_id,
        "n_episodes": int(n_episodes),
        "seed": seed,
        "final_50ep_reward": float(np.mean(metrics["rewards"][-50:])),
        "final_50ep_violation": float(np.mean(metrics["violation_rate"][-50:])),
        "final_50ep_success": float(np.mean(metrics["success"][-50:])),
        "lambda_stability": constraint_handler.compute_stability_metric(200),
        "lambda_history": metrics["lambda"],
        "reward_history": metrics["rewards"],
        "violation_history": metrics["violation_rate"],
        "success_history": metrics["success"],
    }

    suffix = f"_seed{seed}" if seed is not None else ""
    out_path = f"results/{mode}_metrics{suffix}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"\nDone. Results saved to {out_path}")
    return agent, metrics, constraint_handler


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        default="curriculum",
        choices=["unconstrained", "standard", "curriculum", "fixed_ablation"],
    )
    parser.add_argument("--map_id", default="A", choices=["A", "B", "C", "D"])
    parser.add_argument("--n_episodes", type=int, default=500)
    parser.add_argument("--checkpoint_every", type=int, default=50)
    parser.add_argument("--checkpoint_dir", default="checkpoints")
    parser.add_argument("--resume_from", default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    train(
        mode=args.mode,
        map_id=args.map_id,
        n_episodes=args.n_episodes,
        checkpoint_every=args.checkpoint_every,
        checkpoint_dir=args.checkpoint_dir,
        resume_from=args.resume_from,
        seed=args.seed,
    )
