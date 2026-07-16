"""K4: RhythmRestart -- the REAL rollback (Kirill: "два вперёд, один назад").

daeg_rhythm's RhythmModulator is a +/-10% wobble that never steps back;
running it would have falsely buried the conception (the Fisher/meta_tuner
pattern, third time). This one is SGDR-style: lr anneals down inside a cycle,
then JUMPS back to base at the boundary. Cycles grow by phi.
"""
import sys

import torch
import torch.nn as nn

sys.path.insert(0, "benchmarks")

from daeg._constants import PHI  # noqa: E402
from daeg.rhythm import RhythmRestart, RhythmScheduler  # noqa: E402


def test_the_rollback_actually_happens():
    # the whole point: within a cycle lr only falls; across the boundary it
    # JUMPS back up. A wobble cannot produce a jump of (1 - eta_min) size.
    r = RhythmRestart(total_steps=200, n_restarts=3, eta_min_factor=0.1)
    factors = [r.lr_factor() for _ in range(200)]
    jumps = [b - a for a, b in zip(factors, factors[1:]) if b > a]
    assert r.restarts_fired >= 3
    assert max(jumps) > 0.5          # a real leap back to base, not a ripple
    assert max(factors) <= 1.0       # never exceeds the base lr
    assert min(factors) >= 0.099     # floors at eta_min_factor


def test_cycles_grow_by_phi_and_fill_the_run():
    r = RhythmRestart(total_steps=1000, n_restarts=4)
    for a, b in zip(r.cycles, r.cycles[1:]):
        assert abs(b / a - PHI) < 0.25    # golden cadence (integer rounding)
    assert abs(sum(r.cycles) - 1000) <= len(r.cycles)  # fills the run


def test_scheduler_moves_the_real_optimizer_lr():
    model = nn.Linear(4, 2)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = RhythmScheduler(opt, total_steps=100,
                            rhythm=RhythmRestart(100, n_restarts=2))
    seen = []
    for _ in range(100):
        sched.step()
        seen.append(opt.param_groups[0]["lr"])
    assert min(seen) < 5e-4          # annealed well below base
    ups = [b - a for a, b in zip(seen, seen[1:]) if b > a]
    assert max(ups) > 4e-4           # and jumped back up


def test_wobble_untouched_by_default():
    # RhythmScheduler without an explicit rhythm still runs the old wobble --
    # daeg_rhythm numbers stay reproducible.
    model = nn.Linear(4, 2)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = RhythmScheduler(opt, total_steps=100)
    for _ in range(100):
        sched.step()
        lr = opt.param_groups[0]["lr"]
        assert 0.88e-3 <= lr <= 1.12e-3   # stays a +/-10% breath, no rollback
