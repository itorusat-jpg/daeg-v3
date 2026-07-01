"""
daeg/memory.py — Living Memory (M_t^L) with φ-growth law + Resonant Kernel.

Growth law:   |M_t^L| = M_0 · φ^{⌊t / τ_M⌋}
Balance law:  balance_factor = ξ · (|M_t^L| / (C_t · φ))   capped at φ⁻¹  [R1]

Resonant extension (DAEG-RESONANT):
    x_ref   — reference input vector (EMA-smoothed)
    kernel  — Gaussian similarity k(x_t, x_ref) = exp(-||x_t - x_ref||² / 2σ²)

    k ≈ 1.0  → familiar context  → full DAEG modulation
    k → 0.0  → novel context     → DAEG modulation suppressed (free adaptation)
"""

import math
import numpy as np
import torch
import warnings

PHI     = (1 + math.sqrt(5)) / 2
PHI_INV = 1.0 / PHI


class DAEGMemory:
    """
    Living Memory for DAEG RESONANT.

    Extends DAEGMemory with a resonant context kernel:
    - x_ref: EMA-smoothed reference input
    - kernel(x_current): Gaussian similarity score in [0, 1]
    - update_x_ref(x, alpha): soft update of reference input

    Parameters
    ----------
    params : dict
        Standard DAEG config dict. Optionally includes:
        params['resonance']['sigma']   — kernel width (default 1.0)
        params['resonance']['enabled'] — bool (default True)
    """

    def __init__(self, params: dict):
        mr  = params['meta_regulator']
        mem = params['memory_system']
        res = params.get('resonance', {})

        self.phi = float(mr['phi'])
        self.m_0 = float(mem['m_0'])
        self.xi  = float(mem['xi'])
        self.t_0 = float(mem['t_0'])

        raw_tau = float(mem['tau_m'])
        if raw_tau < 10.0:
            warnings.warn(
                f"DAEGMemory: tau_m={raw_tau} < 10 — clamped to 10.",
                RuntimeWarning, stacklevel=2,
            )
        self.tau_m = max(raw_tau, 10.0)

        self.current_step  = 0
        self.memory_volume = self.m_0

        # ── Resonant kernel state ─────────────────────────────────────────────
        self.sigma   = float(res.get('sigma', 1.0))
        self.enabled = bool(res.get('enabled', True))
        self.x_ref   = None   # set on first update_x_ref() call

    # ── Growth ────────────────────────────────────────────────────────────────
    # Max exponent chosen so phi**exponent stays well within float64 range
    # (phi**700 ~ 1e146, still far from overflow at ~1e308) while remaining
    # effectively "unbounded" for any realistic training run.
    _MAX_GROWTH_EXPONENT = 700.0

    def update_growth(self) -> float:
        self.current_step += 1
        exponent = np.floor(self.current_step / self.tau_m)
        exponent = min(exponent, self._MAX_GROWTH_EXPONENT)
        self.memory_volume = self.m_0 * (self.phi ** exponent)
        return self.memory_volume

    # ── Balance ───────────────────────────────────────────────────────────────
    def calculate_balance(self, confidence: float) -> float:
        if confidence <= 0.0 or not np.isfinite(confidence):
            return PHI_INV
        if not np.isfinite(self.memory_volume):
            return PHI_INV
        ratio  = self.memory_volume / confidence
        factor = self.xi * (ratio / self.phi)
        if not np.isfinite(factor):
            return PHI_INV
        return min(factor, PHI_INV)

    # ── Update detection ──────────────────────────────────────────────────────
    def at_update_point(self) -> bool:
        return (self.current_step % int(self.tau_m)) == 0

    # ── Resonant kernel ───────────────────────────────────────────────────────
    def kernel(self, x_current: torch.Tensor) -> float:
        """
        Gaussian similarity between x_current and stored x_ref.

        k(x_t, x_ref) = exp( -||mean(x_t) - mean(x_ref)||² / (2σ²) )

        Returns 1.0 if resonance disabled or x_ref not yet set.
        """
        if not self.enabled or self.x_ref is None:
            return 1.0

        x_curr = x_current.detach().float()
        x_ref  = self.x_ref.float()

        # Collapse batch dimension if present
        if x_curr.dim() > 1:
            x_curr = x_curr.mean(dim=0)
        if x_ref.dim() > 1:
            x_ref = x_ref.mean(dim=0)

        # Match shapes (truncate to shorter if mismatch)
        min_len = min(x_curr.numel(), x_ref.numel())
        x_curr  = x_curr.flatten()[:min_len]
        x_ref   = x_ref.flatten()[:min_len]

        dist_sq = float(torch.norm(x_curr - x_ref).item() ** 2)
        k = math.exp(-dist_sq / (2.0 * self.sigma ** 2))
        return k

    def update_x_ref(self, x_current: torch.Tensor, alpha: float = 0.05) -> None:
        """
        EMA update of reference input.

        x_ref ← (1 - α) · x_ref + α · x_current

        On first call, x_ref is initialised to x_current directly.
        """
        if not self.enabled:
            return

        x_new = x_current.detach().float()
        if x_new.dim() > 1:
            x_new = x_new.mean(dim=0)

        if self.x_ref is None:
            self.x_ref = x_new.clone()
        else:
            x_ref_f = self.x_ref.float()
            min_len  = min(x_new.numel(), x_ref_f.numel())
            self.x_ref = (
                (1.0 - alpha) * x_ref_f.flatten()[:min_len]
                + alpha       * x_new.flatten()[:min_len]
            )

    def reset_x_ref(self) -> None:
        """Hard-reset the reference input (e.g. on task boundary)."""
        self.x_ref = None
