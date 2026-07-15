"""v6 composable mechanisms (opt-in, default OFF): synaptic shadow, rhythm
layer, contextual reflection, soft transitions. Each toggles behaviour
independently; all-OFF == the validated default product; symbiosis (all ON)
trains without breaking."""
import torch
import torch.nn as nn

from daeg.states import DAEGState
from daeg.rhythm import RhythmModulator, RhythmScheduler
from daeg.hybrid import AdamWithDAEGModulation
from daeg.synaptic import SynapticConsolidator


# ── default: everything OFF (validated product unchanged) ────────────────────

def test_all_v6_flags_off_by_default():
    sm = DAEGState()
    assert sm.context_reflect is False
    assert sm.soft_transitions is False
    cons = SynapticConsolidator(torch.Size([4]))
    assert cons.shadow is False and cons._shadow_tag is None


# ── rhythm layer ─────────────────────────────────────────────────────────────

def test_rhythm_swings_both_ways_and_amplitude_decays():
    r = RhythmModulator(total_steps=100, base_amplitude=0.2)
    factors = [r.lr_factor() for _ in range(100)]
    assert max(factors) > 1.0 and min(factors) < 1.0     # breathes up and down
    assert all(0.5 < f < 1.5 for f in factors)           # bounded
    r2 = RhythmModulator(100, 0.2)
    a_early = r2.amplitude()
    r2.step = 99
    assert r2.amplitude() < a_early                      # fades to the end


def test_rhythm_scheduler_actually_modulates_lr():
    opt = torch.optim.SGD(nn.Linear(4, 2).parameters(), lr=0.1)
    sched = RhythmScheduler(opt, total_steps=50, base_amplitude=0.2)
    lrs = []
    for _ in range(20):
        sched.step()
        lrs.append(opt.param_groups[0]["lr"])
    assert max(lrs) != min(lrs) and all(l > 0 for l in lrs)


# ── contextual reflection ────────────────────────────────────────────────────

def test_context_reflect_breaks_stuck_oscillation():
    sm = DAEGState(context_reflect=True)
    sm.current_state = "BALANCE"
    sm._state_history.extend(["UNCERT", "BALANCE", "UNCERT", "BALANCE"])
    s = sm.update_state_by_frequency(0.944, resonance=0.9, improving=True)
    assert s == "CURIOUS"                               # reflex out of the loop


def test_context_reflect_off_leaves_the_loop_alone():
    sm = DAEGState(context_reflect=False)
    sm.current_state = "BALANCE"
    sm._state_history.extend(["UNCERT", "BALANCE", "UNCERT", "BALANCE"])
    s = sm.update_state_by_frequency(0.944, resonance=0.9, improving=True)
    assert s == "BALANCE"                               # no forced break


# ── soft transitions ─────────────────────────────────────────────────────────

def _train(opt, steps=40):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 4))
    opt = opt(model.parameters())
    x, y = torch.randn(32, 16), torch.randint(0, 4, (32,))
    crit = nn.CrossEntropyLoss()
    l0 = crit(model(x), y).item()
    for _ in range(steps):
        opt.zero_grad()
        crit(model(x), y).backward()
        opt.step()
    return crit(model(x), y).item(), l0, opt


def test_soft_transitions_trains_and_gate_valid():
    def make(p):
        o = AdamWithDAEGModulation(p, lr=1e-2)
        o.state_manager.soft_transitions = True
        return o
    lf, l0, opt = _train(make)
    assert lf < l0                                       # still trains
    assert 0.0 < opt.g_daeg <= 1.0                       # gate stays valid


# ── symbiosis: ALL flags ON, still trains ────────────────────────────────────

def test_symbiosis_all_flags_on_trains():
    def make(p):
        o = AdamWithDAEGModulation(p, lr=1e-2)
        o.state_manager.soft_transitions = True
        o.state_manager.context_reflect = True
        o.state_manager.generative_balance = True
        o.state_manager.fool_reset = True
        return o
    lf, l0, _ = _train(make)
    assert lf < l0
