"""
daeg/modulated.py -- generic DAEG modulation over ANY base optimizer.

DAEG HYBRID is "Adam + DAEG gate". DAEGModulated generalizes it: wrap any
torch optimizer (Lion, Muon, AdamW, ...) and scale that optimizer's per-step
parameter delta by the DAEG gate g_daeg (state -> Continuum -> damping). This
answers "does the DAEG modulation LAYER improve modern optimizers, not only
Adam?" -- Kirill's ask (2026-07-11): "гибрид так же делай обёртку для каждого".

Math: for a base step producing delta = p_after - p_before,
      p_new = p_before + g_daeg * delta,   g_daeg in (0, 1].
For Adam this reproduces AdamWithDAEGModulation (g scales lr*m/(sqrt(v)+eps));
for Lion it damps the sign-step; for Muon it damps the orthogonalized step.
"""
from __future__ import annotations

import torch

from daeg.hybrid import AdamWithDAEGModulation


class DAEGModulated(torch.optim.Optimizer):
    """Modulate an existing optimizer's updates with the DAEG gate.

    Parameters
    ----------
    base_optimizer : torch.optim.Optimizer
        The optimizer whose step is modulated (Lion, Muon, AdamW, SGD, ...).
    **daeg_kwargs :
        Passed to the internal gate engine (AdamWithDAEGModulation); e.g.
        debug=True. The gate engine's OWN optimizer step is never called --
        it exists purely to compute g_daeg, so no Adam update ever happens.
    """

    def __init__(self, base_optimizer, **daeg_kwargs):
        self.base = base_optimizer
        params = [p for group in base_optimizer.param_groups
                  for p in group["params"]]
        # gate engine over the SAME tensors, used ONLY for its g_daeg gate
        self._gate = AdamWithDAEGModulation(params, **daeg_kwargs)
        # behave like a normal optimizer over the base's groups/state
        self.param_groups = base_optimizer.param_groups
        self.state = base_optimizer.state
        self.defaults = getattr(base_optimizer, "defaults", {})

    # ── telemetry proxies (benchmarks read these off the optimizer) ──────────
    @property
    def current_state(self):
        return self._gate.current_state

    @property
    def state_manager(self):
        return self._gate.state_manager

    @property
    def g_daeg(self):
        return self._gate.g_daeg

    def zero_grad(self, set_to_none: bool = True):
        self.base.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        # 1. DAEG gate from the current gradients (updates state/telemetry)
        self._gate._run_gate()
        g = self._gate.g_daeg

        # 2. snapshot -> base step -> scale the delta by the gate
        before = {}
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is not None:
                    before[p] = p.data.clone()
        self.base.step()
        for group in self.param_groups:
            for p in group["params"]:
                if p in before:
                    p.data = before[p] + g * (p.data - before[p])
        return loss
