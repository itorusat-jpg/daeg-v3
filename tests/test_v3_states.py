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


def test_conf_threshold_locked_at_092():
    # v6 fix (2026-07-12): 0.85 fired CONF ~400x/run and cost pure ResNet
    # ~1.3pp (measured +2.1pp vs v2.3 +3.4pp). Locked at 0.92 -- a silent
    # revert to 0.85 must fail this test, not just fail in a Colab run.
    sm = DAEGState()
    assert sm.conf_resonance == 0.92
    # below the new threshold: no CONF flash
    sm.current_state = "CURIOUS"
    for _ in range(3):
        s = sm.update_state_by_frequency(0.722, resonance=0.87, improving=True)
    assert s != "CONF"
    # at/above the new threshold: CONF still fires
    sm2 = DAEGState()
    sm2.current_state = "CURIOUS"
    for _ in range(3):
        s2 = sm2.update_state_by_frequency(0.722, resonance=0.95, improving=True)
    assert s2 == "CONF"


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


# ── v4: LAZY, the shadow of PRIDE (Kirill 2026-07-11) ───────────────────────

def test_laziness_is_prides_shadow_when_still_gaining():
    # master's pride while STILL improving is the coasting trap -> LAZY
    # (two steps to commit; a third would instantly eject it back to action)
    sm = DAEGState()
    sm._age = 5000
    for _ in range(2):
        s = sm.update_state_by_frequency(0.056, resonance=0.5, improving=True)
    assert s == "LAZY"


def test_no_laziness_when_losing_ground():
    # confident but no longer improving: laziness is not the danger -> PRIDE
    sm = DAEGState()
    sm._age = 5000
    for _ in range(3):
        s = sm.update_state_by_frequency(0.056, resonance=0.5, improving=False)
    assert s == "PRIDE"


def test_laziness_does_not_linger_it_acts():
    # once lazy, act -- eject to the hunt and stay there (no settling back)
    sm = DAEGState()
    sm.current_state = "LAZY"
    for _ in range(3):
        s = sm.update_state_by_frequency(0.722, resonance=0.6, improving=True)
    assert s == "CURIOUS"  # act now, surpass yourself -- don't defer


def test_lazy_tables_present_and_anti_coast():
    # membrane law still holds; LAZY keeps the step alive and nudges action
    assert 0.0 < STATE_DAMPING["LAZY"] < 1.0
    assert STATE_DAMPING["LAZY"] >= STATE_DAMPING["PRIDE"]  # do not restrain more
    assert STATE_LR_MULTIPLIER["LAZY"] > 1.0                # a push to surpass


# ── v4: the curiosity<->surprise refinement spiral (Kirill 2026-07-11) ──────

def test_surprise_returns_to_curiosity_to_refine():
    # after meeting a surprise, hunt EVEN MORE precisely -- do not settle
    sm = DAEGState()
    sm.current_state = "SURPRISE"
    for _ in range(3):
        s = sm.update_state_by_frequency(0.722, resonance=0.6, improving=True)
    assert s == "CURIOUS"          # returns to the hunt, not to BALANCE
    assert sm.refine_cycles >= 1   # one localise-truth-better pass counted


def test_surprise_collapse_is_not_forced_into_curiosity():
    # if the fruits actually turned, the spiral does not force the return
    sm = DAEGState()
    sm.current_state = "SURPRISE"
    for _ in range(3):
        s = sm.update_state_by_frequency(0.944, resonance=0.9, improving=False)
    assert s == "BALANCE"          # no forced CURIOUS when not improving
    assert sm.refine_cycles == 0


def test_surprise_is_an_instant_mig():
    # surprise must not linger: ONE step is enough to birth curiosity
    sm = DAEGState()
    sm.current_state = "SURPRISE"
    s = sm.update_state_by_frequency(0.722, resonance=0.5, improving=True)
    assert s == "CURIOUS"          # committed in a single call (a "миг")
    assert sm.refine_cycles == 1


def test_lazy_is_ejected_in_an_instant():
    # laziness is a stretched-out surprise -- eject it at once, no dwell wait
    sm = DAEGState()
    sm.current_state = "LAZY"
    s = sm.update_state_by_frequency(0.944, resonance=0.9, improving=True)
    assert s == "CURIOUS"          # single-step ejection to action


def test_new_task_snaps_to_curiosity():
    # a new task starts the hunt at once -- BALANCE is left behind
    sm = DAEGState()
    sm.current_state = "BALANCE"
    sm.notify_new_task()
    assert sm.current_state == "CURIOUS"


def test_confirmation_does_not_linger_in_conf():
    # CONF is a flash: it returns to CURIOUS to re-check, never rests there
    sm = DAEGState()
    sm.current_state = "CONF"
    for _ in range(2):
        s = sm.update_state_by_frequency(0.944, resonance=0.9, improving=True)
    assert s == "CURIOUS"          # confirmation loop, not settled certainty


# ── v5 (opt-in): generative BALANCE / "поток покоя" (Kirill 2026-07-11) ──────

def test_generative_balance_is_off_by_default():
    # default: BALANCE is passive rest, exactly as validated in v4
    sm = DAEGState()
    assert sm.generative_balance is False
    sm.current_state = "BALANCE"
    for _ in range(20):
        s = sm.update_state_by_frequency(0.944, resonance=0.9, improving=True)
    assert s == "BALANCE"          # never probes when the flag is off


def test_generative_balance_probes_for_growth_when_on():
    # rest that reaches: while resting AND still improving, it periodically
    # sends a light CURIOUS probe to scan for a growth path
    sm = DAEGState(generative_balance=True)
    sm.current_state = "BALANCE"
    seen_curious = any(
        sm.update_state_by_frequency(0.944, resonance=0.9, improving=True)
        == "CURIOUS" for _ in range(30))
    assert seen_curious


def test_generative_balance_just_rests_when_no_growth():
    # a touch of confidence: nothing to reach for -> stay at rest
    sm = DAEGState(generative_balance=True)
    sm.current_state = "BALANCE"
    for _ in range(20):
        s = sm.update_state_by_frequency(0.944, resonance=0.9, improving=False)
    assert s == "BALANCE"


# ── v5 (opt-in): fool_reset -- FOOL as a warm restart (Kirill 2026-07-11) ────

def test_fool_reset_is_off_by_default():
    # default: an earned collapse stays in FOOL, exactly as validated in v4
    sm = DAEGState()
    assert sm.fool_reset is False
    sm.current_state = "FOOL"
    for _ in range(10):
        s = sm.update_state_by_frequency(0.611, resonance=0.2, improving=False)
    assert s == "FOOL"             # no time-box, no rebound when flag off


def test_fool_reset_timeboxes_and_rebounds_when_on():
    # a machine's collapse must not drag: FOOL is short, then rebounds to
    # growth (CURIOUS) -- and it never lasts more than fool_max_dwell steps
    sm = DAEGState(fool_reset=True)
    sm.current_state = "FOOL"
    states = [
        sm.update_state_by_frequency(0.611, resonance=0.2, improving=False)
        for _ in range(6)]
    assert "CURIOUS" in states     # short collapse -> instant rebound to growth
    # and it rebounded within the time-box (by step fool_max_dwell)
    assert states[sm.fool_max_dwell - 1] == "CURIOUS"


def test_curiosity_that_finds_flashes_confirmation():
    # a strong resonance match turns the hunt into a brief CONF confirmation
    sm = DAEGState()
    sm.current_state = "CURIOUS"
    for _ in range(3):
        s = sm.update_state_by_frequency(0.722, resonance=0.95, improving=True)
    assert s == "CONF"
