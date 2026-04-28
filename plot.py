import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np


def _load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _moving_avg(x, w):
    x = np.asarray(x, dtype=np.float32)
    if len(x) < w:
        return x
    k = np.ones(w, dtype=np.float32) / float(w)
    return np.convolve(x, k, mode="valid")


def _curriculum_target(ep_idx):
    if ep_idx < 150:
        return 0.30
    if ep_idx < 300:
        return 0.15
    return 0.05


def plot_mode_metrics(metrics_path, out_dir="results", smooth=25):
    d = _load_json(metrics_path)
    mode = d.get("mode", os.path.basename(metrics_path).split("_metrics")[0])

    rewards = d.get("reward_history", [])
    violations = d.get("violation_history", [])
    successes = d.get("success_history", [])
    lambdas = d.get("lambda_history", [])

    os.makedirs(out_dir, exist_ok=True)

    # reward curve
    plt.figure(figsize=(8, 4))
    plt.plot(rewards, alpha=0.35, linewidth=1, label="reward")
    if smooth and len(rewards) >= smooth:
        plt.plot(
            np.arange(smooth - 1, len(rewards)),
            _moving_avg(rewards, smooth),
            linewidth=2,
            label=f"reward (MA{smooth})",
        )
    plt.title(f"Reward over episodes ({mode})")
    plt.xlabel("Episode")
    plt.ylabel("Episode reward")
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"{mode}_reward_curve.png"), dpi=140)
    plt.close()

    # violation curve
    plt.figure(figsize=(8, 4))
    plt.plot(violations, alpha=0.35, linewidth=1, label="violation rate")
    if smooth and len(violations) >= smooth:
        plt.plot(
            np.arange(smooth - 1, len(violations)),
            _moving_avg(violations, smooth),
            linewidth=2,
            label=f"violation rate (MA{smooth})",
        )
    plt.title(f"Violation rate over episodes ({mode})")
    plt.xlabel("Episode")
    plt.ylabel("Violation rate (mean cost per step)")
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"{mode}_violation_curve.png"), dpi=140)
    plt.close()

    # success curve (moving average)
    plt.figure(figsize=(8, 4))
    plt.plot(successes, alpha=0.25, linewidth=1, label="success (0/1)")
    if smooth and len(successes) >= smooth:
        plt.plot(
            np.arange(smooth - 1, len(successes)),
            _moving_avg(successes, smooth),
            linewidth=2,
            label=f"success rate (MA{smooth})",
        )
    plt.title(f"Success over episodes ({mode})")
    plt.xlabel("Episode")
    plt.ylabel("Success")
    plt.ylim(-0.05, 1.05)
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"{mode}_success_curve.png"), dpi=140)
    plt.close()

    # λ curve with curriculum target overlay (main enhancement)
    if lambdas:
        plt.figure(figsize=(8, 4))
        plt.plot(lambdas, linewidth=1.5, label="λ")
        if d.get("mode") == "curriculum" or "curriculum" in mode:
            targets = [_curriculum_target(i) for i in range(len(lambdas))]
            ax2 = plt.gca().twinx()
            ax2.plot(targets, linestyle="--", color="tab:orange", alpha=0.9, label="target d_t")
            ax2.set_ylabel("Target constraint d_t")
            ax2.set_ylim(0.0, max(0.35, max(targets) * 1.05))
            # merge legends
            lines, labels = plt.gca().get_legend_handles_labels()
            lines2, labels2 = ax2.get_legend_handles_labels()
            plt.gca().legend(lines + lines2, labels + labels2, loc="upper right")
        else:
            plt.legend(loc="upper right")

        plt.title(f"Lagrange multiplier λ (and curriculum targets) ({mode})")
        plt.xlabel("Episode")
        plt.ylabel("λ")
        plt.grid(True, alpha=0.25)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"{mode}_lambda_curve.png"), dpi=140)
        plt.close()


def plot_all_in_results(results_dir="results", smooth=25):
    for fn in os.listdir(results_dir):
        if (fn.endswith("_metrics.json") and fn.endswith(".json")) or (
            fn.endswith(".json") and "_metrics_seed" in fn
        ):
            plot_mode_metrics(os.path.join(results_dir, fn), out_dir=results_dir, smooth=smooth)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics_path", default=None, help="Path to a single *_metrics.json file")
    parser.add_argument("--results_dir", default="results", help="Directory containing metrics JSONs")
    parser.add_argument("--smooth", type=int, default=25)
    args = parser.parse_args()

    if args.metrics_path:
        plot_mode_metrics(args.metrics_path, out_dir=os.path.dirname(args.metrics_path) or "results", smooth=args.smooth)
    else:
        plot_all_in_results(args.results_dir, smooth=args.smooth)
