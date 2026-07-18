"""DAEG v1.0 — the two-product surface (local library API, no network).

Every profile below is a MEASURED, isolated mode (see docs/RESULTS.md):

    Hybrid(params, total_steps=N)                      # plain: Adam + psyche
    Hybrid(params, profile="accuracy", total_steps=N)  # warm restarts: 0.6767
    Hybrid(params, profile="noisy",    total_steps=N)  # restart+si:    0.5942
    Hybrid(params, profile="stream")                   # retention: 1.63x EWC

    Pure(params, total_steps=N)                        # max accuracy:  0.6773

MEASURED LAW (2026-07-18, 3/3 seeds): the warm restart BREAKS the synaptic
anchors (Task-IL 0.2445 vs 0.3041). Therefore "accuracy"/"noisy" can never be
combined with "stream" — this module enforces it with an exception, not a
warning.
"""
from __future__ import annotations

import copy

import torch

from daeg.configs import CONFIG_DEFAULT
from daeg.core import DAEGOptimizer
from daeg.hybrid import AdamWithDAEGModulation
from daeg.rhythm import RhythmRestart, RhythmScheduler

PROFILES = (None, "accuracy", "stream", "noisy")


class MeasuredIncompatibilityError(ValueError):
    """Raised for combinations we MEASURED to harm (not a style opinion)."""


class Hybrid(AdamWithDAEGModulation):
    """Drop-in Adam replacement with self-aware states, in one line:

        opt = daeg.Hybrid(model.parameters(), profile="accuracy",
                          total_steps=epochs * len(loader))

    profile:
        None        Adam + psyche gate (baseline product).
        "accuracy"  + warm restarts on a phi cadence. Needs total_steps.
        "noisy"     + restarts + self-inhibition denoising. Needs total_steps.
        "stream"    + synaptic retention (learn without forgetting; no task
                    boundaries required). Incompatible with restarts by
                    measured law.
    """

    def __init__(self, params, lr=1e-3, profile=None, total_steps=None,
                 **kwargs):
        if profile not in PROFILES:
            raise ValueError(f"unknown profile {profile!r}; use one of "
                             f"{PROFILES}")
        if profile in ("accuracy", "noisy") and kwargs.get("synaptic"):
            raise MeasuredIncompatibilityError(
                "restart-based profiles cannot run with synaptic retention: "
                "the LR leap breaks the synaptic anchors (measured 3/3 seeds,"
                " Task-IL 0.2445 vs 0.3041). Use profile='stream' alone.")
        if profile in ("accuracy", "noisy") and not total_steps:
            raise ValueError(f"profile={profile!r} needs total_steps "
                             "(epochs * batches per epoch) to pace the "
                             "restart cadence")
        if profile == "stream":
            kwargs.setdefault("synaptic", True)
        if profile == "noisy":
            kwargs.setdefault("neuroplastic",
                              dict(self_inhibition=True,
                                   surround_suppression=False))
        kwargs.setdefault("use_meta_tuner", False)
        super().__init__(params, lr=lr, **kwargs)
        self.profile = profile
        self._daeg_sched = (
            RhythmScheduler(self, total_steps,
                            rhythm=RhythmRestart(total_steps))
            if profile in ("accuracy", "noisy") else None)

    def step(self, closure=None):
        loss = super().step(closure)
        if self._daeg_sched is not None:
            self._daeg_sched.step()
        return loss


class Pure(torch.optim.SGD):
    """Maximum-accuracy engine: SGD whose gradients pass through the full
    per-parameter DAEG modulator. PURE listens to the model's OUTPUT, so its
    step takes two extra arguments:

        opt = daeg.Pure(model.parameters(), total_steps=N)
        logits = model(x); loss = criterion(logits, y); loss.backward()
        opt.step(logits=logits, loss=loss)
    """

    def __init__(self, params, total_steps, lr=None, momentum=None,
                 config=None):
        cfg = copy.deepcopy(config or CONFIG_DEFAULT)
        cfg["training"]["total_steps"] = int(total_steps)
        if lr is None:
            lr = cfg["model_params"]["base_lr"]
        if momentum is None:
            momentum = cfg["model_params"]["mu"]
        super().__init__(params, lr=lr, momentum=momentum)
        self.modulator = DAEGOptimizer(cfg)
        self._total_steps = max(1, int(total_steps))
        self._step_no = 0

    def step(self, closure=None, logits=None, loss=None):
        if logits is not None and loss is not None:
            probs = torch.softmax(logits.detach(), dim=1).mean(0)
            rhythm = min(1.0, self._step_no / self._total_steps)
            for group in self.param_groups:
                for p in group["params"]:
                    if p.grad is not None:
                        p.grad = self.modulator.modulate_gradient(
                            p.grad, probs, float(loss.detach()), rhythm,
                            id(p))
        self._step_no += 1
        return super().step(closure)

    @property
    def current_state(self):
        return self.modulator.state_manager.current_state
