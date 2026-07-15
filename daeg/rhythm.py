"""
daeg/rhythm.py — RhythmModulator (v6 opt-in, DeepSeek 2026-07 rhythm layer).

A rhythmic learning-rate modulation: a Pi-wave (sine) whose amplitude DECAYS
over training, on a Fibonacci-derived auto-period. Multiplies the base lr each
step so the optimizer breathes instead of grinding at a constant interval
(anti-plateau). Pure and standalone -- opt-in; nothing uses it unless attached
(bench variant `rhythm`/`symbiosis`).

Period auto-scales to run length; amplitude fades to ~half by the end so late
training is quiet (no thrash near convergence).
"""
import math

from daeg._constants import PHI

# Fibonacci ladder -- the natural cadence of the rhythm (durations, period).
_FIB = [1, 1, 2, 3, 5, 8, 13, 21, 34, 55]


class RhythmModulator:
    """Multiplicative lr rhythm. Call ``lr_factor()`` once per optimizer step;
    multiply the base lr by the returned factor.

    Parameters
    ----------
    total_steps : int
        Length of training in steps (for amplitude decay + auto-period).
    base_amplitude : float
        Peak relative lr swing (default 0.1 = +/-10% early, fading to +/-5%).
    period : int, optional
        Steps per Pi-wave cycle. Default: Fibonacci-scaled auto-period
        (~total_steps / phi^4, floored at 20).
    """

    def __init__(self, total_steps: int, base_amplitude: float = 0.1,
                 period: int | None = None):
        self.total_steps = max(1, int(total_steps))
        self.base_amplitude = base_amplitude
        if period is None:
            period = max(20, int(self.total_steps * PHI ** -4))
        self.period = max(2, int(period))
        self.step = 0

    def amplitude(self) -> float:
        """Amplitude fades from base to base/2 over the run (quiet at the end)."""
        progress = min(1.0, self.step / self.total_steps)
        return self.base_amplitude * (1.0 - 0.5 * progress)

    def lr_factor(self) -> float:
        """One rhythm tick -> multiplicative lr factor in [1-A, 1+A]."""
        self.step += 1
        phase = math.pi * self.step / self.period
        return 1.0 + self.amplitude() * math.sin(phase)


class RhythmScheduler:
    """Attach a RhythmModulator to an optimizer like a torch lr_scheduler:
    call ``step()`` after each ``optimizer.step()``. Sets every param group's
    lr to ``base_lr * rhythm.lr_factor()``. Composable with the DAEG gate
    (the gate damps the STEP; the rhythm breathes the LR)."""

    def __init__(self, optimizer, total_steps: int, base_amplitude: float = 0.1):
        self.optimizer = optimizer
        self.rhythm = RhythmModulator(total_steps, base_amplitude)
        self._base_lrs = [g["lr"] for g in optimizer.param_groups]

    def step(self) -> None:
        f = self.rhythm.lr_factor()
        for base_lr, group in zip(self._base_lrs, self.optimizer.param_groups):
            group["lr"] = base_lr * f
