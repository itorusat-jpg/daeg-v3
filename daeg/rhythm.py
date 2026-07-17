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


class RhythmRestart:
    """The REAL rollback (Kirill's conception: "два вперёд, один назад").

    RhythmModulator above is a +/-10% wobble around the base lr -- it never
    steps back. This one does: within a cycle the lr anneals down (cosine, as
    in SGDR -- Loshchilov & Hutter 2017), then at the cycle boundary it JUMPS
    back up to the base. The jump is the step back: the system leaves the
    basin it settled into and must climb out along a different path. Cycle
    lengths grow by phi (SGDR uses T_mult=2; our cadence is golden), so early
    training restarts often and late training is left in peace.

    Call ``lr_factor()`` once per optimizer step, like RhythmModulator.
    """

    def __init__(self, total_steps: int, n_restarts: int = 5,
                 eta_min_factor: float = 0.1):
        self.total_steps = max(1, int(total_steps))
        # n_restarts=0 -> a single cosine cycle spanning the whole run: the
        # timer never restarts on its own. That is the BoredScheduler mode,
        # where restarts come from the psyche via force_restart() instead.
        n = max(0, int(n_restarts))
        # n+1 cycles growing by phi must fill total_steps:
        # T0 * (phi^(n+1) - 1) / (phi - 1) = total_steps
        t0 = self.total_steps * (PHI - 1.0) / (PHI ** (n + 1) - 1.0)
        self.cycles = [max(2, int(round(t0 * PHI ** i))) for i in range(n + 1)]
        self.eta_min_factor = float(eta_min_factor)
        self.step = 0
        self._cycle = 0
        self._cycle_step = 0
        self.restarts_fired = 0    # telemetry: did the rollback ever happen?

    def force_restart(self) -> None:
        """v7: an external (psyche) rollback -- the cycle restarts NOW, the
        next lr_factor() returns 1.0 (the jump back up). Used by
        BoredScheduler: the timer proposes nothing, boredom decides."""
        self._cycle_step = 0
        self.restarts_fired += 1

    def lr_factor(self) -> float:
        """Cosine within the cycle from 1.0 down to eta_min_factor; the next
        call after a cycle ends returns 1.0 again (the jump back up)."""
        self.step += 1
        t = self.cycles[min(self._cycle, len(self.cycles) - 1)]
        frac = self._cycle_step / t
        lo = self.eta_min_factor
        factor = lo + 0.5 * (1.0 - lo) * (1.0 + math.cos(math.pi * frac))
        self._cycle_step += 1
        if self._cycle_step >= t:            # boundary: restart
            self._cycle_step = 0
            self._cycle += 1
            self.restarts_fired += 1
        return factor


class BoredScheduler:
    """v7: the macro layer of the layered rollback -- warm restarts driven by
    the PSYCHE instead of the phi timer. The lr anneals along one long cosine;
    when the state machine commits BORED (a real, earned plateau), the cycle
    restarts and the lr leaps back to base. Compare against RhythmScheduler(
    RhythmRestart): same rollback, blind cadence vs measured cadence."""

    def __init__(self, optimizer, total_steps: int, state_manager,
                 eta_min_factor: float = 0.1):
        self.optimizer = optimizer
        self.sm = state_manager
        self.rhythm = RhythmRestart(total_steps, n_restarts=0,
                                    eta_min_factor=eta_min_factor)
        self._base_lrs = [g["lr"] for g in optimizer.param_groups]

    def step(self) -> None:
        if self.sm.consume_bored_restart():
            self.rhythm.force_restart()
        f = self.rhythm.lr_factor()
        for base_lr, group in zip(self._base_lrs, self.optimizer.param_groups):
            group["lr"] = base_lr * f


class RhythmScheduler:
    """Attach a RhythmModulator to an optimizer like a torch lr_scheduler:
    call ``step()`` after each ``optimizer.step()``. Sets every param group's
    lr to ``base_lr * rhythm.lr_factor()``. Composable with the DAEG gate
    (the gate damps the STEP; the rhythm breathes the LR)."""

    def __init__(self, optimizer, total_steps: int, base_amplitude: float = 0.1,
                 rhythm=None):
        self.optimizer = optimizer
        # rhythm: any object with lr_factor() -- pass a RhythmRestart to get
        # real SGDR-style rollbacks instead of the default wobble.
        self.rhythm = rhythm or RhythmModulator(total_steps, base_amplitude)
        self._base_lrs = [g["lr"] for g in optimizer.param_groups]

    def step(self) -> None:
        f = self.rhythm.lr_factor()
        for base_lr, group in zip(self._base_lrs, self.optimizer.param_groups):
            group["lr"] = base_lr * f
