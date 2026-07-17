"""v7 BOREDOM -- the macro layer of the layered rollback (Kirill 2026-07-17).

A machine does not tire, but it CAN be bored: calm + a long stretch without
improvement = an EARNED plateau. BORED is a one-tick junction: it arms the
warm-restart signal for the LR scheduler and exits straight to CURIOUS.
The restart stops being a timer -- the psyche decides when to step back.
"""
import torch
import torch.nn as nn

from daeg.rhythm import BoredScheduler
from daeg.states import DAEGState


def _stall(sm, n, omega=0.944, resonance=0.9):
    out = []
    for _ in range(n):
        out.append(sm.update_state_by_frequency(omega, resonance=resonance,
                                                improving=None))
    return out


def test_off_by_default_no_bored_ever():
    sm = DAEGState()
    sm.bored_after = 3
    seq = _stall(sm, 20)
    assert "BORED" not in seq


def test_bored_fires_on_earned_plateau_and_is_a_transit():
    sm = DAEGState()
    sm.bored = True
    sm.bored_after = 5
    seq = _stall(sm, 12)
    assert "BORED" in seq
    # a junction, not a residence: committed for one tick, then CURIOUS
    i = seq.index("BORED")
    assert seq[i + 1] == "CURIOUS"
    # the restart signal is armed exactly once and is one-shot
    assert sm.consume_bored_restart() is True
    assert sm.consume_bored_restart() is False


def test_improvement_resets_the_clock():
    sm = DAEGState()
    sm.bored = True
    sm.bored_after = 5
    for _ in range(20):
        sm.update_state_by_frequency(0.944, resonance=0.9, improving=True)
    assert sm.consume_bored_restart() is False   # never got bored: growing


def test_second_boredom_must_be_earned_again():
    sm = DAEGState()
    sm.bored = True
    sm.bored_after = 5
    seq = _stall(sm, 30)
    fired_ticks = [i for i, s in enumerate(seq) if s == "BORED"]
    assert len(fired_ticks) >= 2                 # plateau persists -> refires
    assert fired_ticks[1] - fired_ticks[0] >= sm.bored_after


def test_scheduler_leaps_on_boredom_not_on_timer():
    model = nn.Linear(4, 2)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sm = DAEGState()
    sm.bored = True
    sched = BoredScheduler(opt, total_steps=1000, state_manager=sm)
    lrs = []
    for _ in range(800):        # deep into the anneal, so the leap is visible
        sched.step()
        lrs.append(opt.param_groups[0]["lr"])
    # no psyche signal -> pure anneal, никаких прыжков от таймера
    assert all(b <= a + 1e-12 for a, b in zip(lrs, lrs[1:]))
    # boredom fires -> the next step leaps back to base
    sm._bored_restart_pending = True
    sched.step()
    assert opt.param_groups[0]["lr"] > lrs[-1] * 2
    assert sched.rhythm.restarts_fired == 1
