import numpy as np
from collections import deque


class ConstraintHandler:
    """
    Manages Lagrange multiplier λ and the constraint budget curriculum.

    λ UPDATE RULE (dual gradient ascent):
        λ_{t+1} = max(0, λ_t + β × (violation_rate - target))

    MODES:
        standard:       target fixed at 0.05 from ep 1
        curriculum:     target tightens in 3 stages (0.30 → 0.15 → 0.05)
        fixed_ablation: λ never updates (stays at lambda_init)
    """

    def __init__(
        self,
        mode="curriculum",
        beta=0.01,
        lambda_init=0.5,
        beta_up=0.005,
        beta_down=0.005,
        lambda_max=5.0,
        violation_window=20,
    ):
        if mode not in ("standard", "curriculum", "fixed_ablation"):
            raise ValueError("mode must be one of: standard, curriculum, fixed_ablation")
        self.mode = mode
        self.beta = float(beta)
        self.beta_up = float(beta_up)
        self.beta_down = float(beta_down)
        self.lambda_max = float(lambda_max)
        self.violation_window = int(violation_window)
        self._recent_violations = deque(maxlen=self.violation_window)
        self.lambda_val = float(lambda_init)
        self.lambda_history = []
        self.target_history = []

    def get_target(self, episode):
        if self.mode == "standard":
            return 0.05
        if self.mode == "curriculum":
            if episode < 150:
                return 0.30
            if episode < 300:
                return 0.15
            return 0.05
        return 0.05

    def update(self, violation_rate, episode):
        target = float(self.get_target(episode))
        self.target_history.append(target)
        self._recent_violations.append(float(violation_rate))
        smooth_violation = float(np.mean(self._recent_violations))
        if self.mode != "fixed_ablation":
            delta = smooth_violation - target
            step = self.beta_up * delta if delta > 0 else self.beta_down * delta
            self.lambda_val = min(self.lambda_max, max(0.0, self.lambda_val + step))
        self.lambda_history.append(self.lambda_val)
        return self.lambda_val

    def compute_constraint_loss(self, mean_cost_batch):
        """λ × mean_cost. λ is a Python float, updated via dual ascent (not backprop)."""
        return self.lambda_val * mean_cost_batch

    def compute_stability_metric(self, last_n=200):
        """Std of λ in last last_n episodes. Lower = more stable."""
        recent = self.lambda_history[-last_n:] if len(self.lambda_history) >= last_n else self.lambda_history
        return float(np.std(recent)) if recent else 0.0

    def get_state_dict(self):
        return {
            "lambda_val": self.lambda_val,
            "lambda_history": self.lambda_history,
            "target_history": self.target_history,
            "mode": self.mode,
            "beta": self.beta,
            "beta_up": self.beta_up,
            "beta_down": self.beta_down,
            "lambda_max": self.lambda_max,
            "violation_window": self.violation_window,
            "recent_violations": list(self._recent_violations),
        }

    def load_state_dict(self, d):
        self.lambda_val = float(d["lambda_val"])
        self.lambda_history = list(d.get("lambda_history", []))
        self.target_history = list(d.get("target_history", []))
        self.mode = d.get("mode", self.mode)
        self.beta = float(d.get("beta", self.beta))
        self.beta_up = float(d.get("beta_up", self.beta_up))
        self.beta_down = float(d.get("beta_down", self.beta_down))
        self.lambda_max = float(d.get("lambda_max", self.lambda_max))
        self.violation_window = int(d.get("violation_window", self.violation_window))
        recent = d.get("recent_violations", [])
        self._recent_violations = deque(recent, maxlen=self.violation_window)
