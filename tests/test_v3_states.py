"""v3 detector recalibration — locks the conceptions agreed with Kirill
(2026-07-10 states dialog): bold infant, master-split, CONF's shadow,
UNCERT->CURIOUS routing, INIT->CURIOUS exit, membrane law, fruit-gated
OVER, philosophy-consistent multiplier table."""
import torch

from daeg.hybrid import (AdamWithDAEGModulation, STATE_DAMPING,
                         STATE_LR_MULTIPLIER)
from daeg.states import DAEGState


def test_membrane_law_and_bold_infant():
    # never a wall, never satsang: all damping strictly inside (0, 1)
    assert all(0.0 < v < 1.0 for v in STATE_DAMPING.values())
    assert STATE_DAMPING["INIT"] == 0.93
    assert STATE_DAMPING["BALANCE"] == 0.98


def test_multiplier_table_philosophy_consistent():
    # no amplification on PRIDE (guard restrains) or SURPRISE (flooded)
    assert STATE_LR_MULTIPLIER["PRIDE"] < 1.0
    assert STATE_LR_MULTIPLIER["SURPRISE"] < 1.0


def test_conf_has_a_shadow_now():
    sm = DAEGState()
    sm.current_state = "CONF"
    # low resonance at CONF's frequency: confidence's subtle foolishness
    for _ in range(3):
        state = sm.update_state_by_frequency(0.222, resonance=0.2)
    assert state == "FOOL"


def test_master_split_by_resonance():
    # old system + quiet gradients: trust-flow with resonance held...
    sm = DAEGState()
    sm._age = 5000
    for _ in range(3):
        s_trust = sm.update_state_by_frequency(0.056, resonance=0.9)
    assert s_trust == "BALANCE"
    # ...master's pride with resonance in the mid band (no shadow shift)
    sm2 = DAEGState()
    sm2._age = 5000
    for _ in range(3):
        s_pride = sm2.update_state_by_frequency(0.056, resonance=0.5)
    assert s_pride == "PRIDE"


def test_young_init_stays_init_then_exits_to_curious():
    sm = DAEGState()
    for _ in range(3):
        s = sm.update_state_by_frequency(0.056, resonance=0.9)
    assert s == "INIT"  # young silence IS infancy
    # infant's designed exit: heading to a calm state lands in CURIOUS
    for _ in range(3):
        s = sm.update_state_by_frequency(0.500, resonance=0.9)
    assert s == "CURIOUS"


def test_uncert_resolves_to_curious_unless_collapsing():
    sm = DAEGState()
    sm.current_state = "UNCERT"
    for _ in range(3):
        s = sm.update_state_by_frequency(0.500, resonance=0.2, improving=True)
    assert s == "CURIOUS"  # fog heals through small steps, not collapse
    sm2 = DAEGState()
    sm2.current_state = "UNCERT"
    for _ in range(3):
        s = sm2.update_state_by_frequency(0.500, resonance=0.2,
                                          improving=False)
    assert s == "FOOL"  # FOOL is EARNED by an actual collapse


def test_over_fruit_gate():
    model = torch.nn.Linear(4, 2)
    opt = AdamWithDAEGModulation(model.parameters(), lr=1e-3)
    opt.current_state = "OVER"
    opt.improving = True
    g_flow = opt._compute_g_daeg(total_norm=1.0)
    opt.improving = False
    g_clamp = opt._compute_g_daeg(total_norm=1.0)
    assert g_flow > g_clamp  # flow is let through, decay is clamped
