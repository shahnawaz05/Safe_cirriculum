# Curriculum Constraint Tightening for Safe RL

**A Controlled Empirical Study of Lagrangian PPO in Discrete Navigation**

## Overview

This project investigates whether a 3-stage curriculum schedule for constraint budget
tightening improves the stability and zero-shot generalization of PPO-Lagrangian
in a minimal discrete gridworld environment.

**Key Finding:** Curriculum scheduling stabilizes the Lagrange multiplier λ (2× lower
variance) but does NOT improve zero-shot generalization over standard fixed-target
Lagrangian PPO. Standard Lagrangian's consistently higher λ produces a stronger
safety signal that transfers better to unseen maps.

## Project Structure

```
├── environment.py        # SafeGridWorld (10×10, 4 maps, 8D state)
├── network.py            # ActorCritic (shared backbone, actor + critic heads)
├── constraint_handler.py # Lagrange multiplier manager + curriculum schedule
├── agent.py              # PPO-Lagrangian agent (GAE, clipped objective)
├── train.py              # Training loop with checkpointing
├── evaluate.py           # Zero-shot generalization evaluation
├── plot.py               # Matplotlib plotting utilities
├── colab_all_in_one.py   # Single-file version for Google Colab
├── demo/
│   └── make_video.py     # Side-by-side demo video generation
├── checkpoints/          # Saved model checkpoints
└── results/              # Metrics JSONs and plot PNGs
```

## Results Summary (3 seeds)

| Method | Final Success | Final Violation | λ Stability (std) |
|--------|--------------|----------------|--------------------|
| Unconstrained | 17% | 56% | 0.000 |
| Standard Lagrangian | **62%** | 9.0% | 0.013 |
| Curriculum Lagrangian | 54% | **8.3%** | **0.014** |
| Fixed Ablation (λ=0.5) | 29% | 7.3% | 0.000 |

### Generalization (seed 2, unseen maps)

| Method | Map B | Map C | Map D |
|--------|-------|-------|-------|
| Unconstrained | 23% | 11% | 23% |
| Standard | **72%** | **74%** | **80%** |
| Curriculum | 48% | 61% | 60% |

## Quick Start

```bash
pip install torch numpy matplotlib

# Train all modes
python train.py --mode unconstrained --n_episodes 500 --seed 0
python train.py --mode standard --n_episodes 500 --seed 0
python train.py --mode curriculum --n_episodes 500 --seed 0
python train.py --mode fixed_ablation --n_episodes 500 --seed 0

# Evaluate generalization
python evaluate.py

# Generate plots
python plot.py

# Generate demo video (requires ffmpeg)
cd demo && python make_video.py
```

## Citation

If referencing this work, please cite:
> "Curriculum Constraint Tightening for Stable and Generalizable Safe Navigation:
> A Controlled Empirical Study of Lagrangian PPO in Discrete Environments"
