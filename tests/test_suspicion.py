"""v6 SUSPICION (opt-in) — the good shadow of FOOL (Kirill 2026-07-16).

Conception: a machine that detects "this doesn't ring true" has no chemical
reason to deflate. Its native answer is to RE-CHECK while still moving. So low
resonance WITHOUT an actual collapse becomes SUSPICION; FOOL keeps only the
earned fall (which Kirill reframed as detachment/reassembly — regression as a
forced measure to see from another side, since permanent forward motion is
itself PRIDE).

It ADDS, never replaces: derived like LAZY (no frequency slot), default OFF.
"""
from daeg.hybrid import STATE_DAMPING
from daeg.states import DAEGState


def test_suspicion_is_off_by_default_and_fool_still_fires():
    # default: the validated v4 flow is untouched -- a non-ringing confident
    # state still falls to FOOL exactly as before.
    sm = DAEGState()
    assert sm.suspicion is False
    sm.current_state = "CONF"
    for _ in range(3):
        s = sm.update_state_by_frequency(0.222, resonance=0.2, improving=True)
    assert s == "FOOL"


def test_suspicion_takes_the_not_yet_failing_case():
    # ON: same signal, but the fruits have NOT turned -> verify in motion
    # instead of deflating.
    sm = DAEGState(suspicion=True)
    sm.current_state = "CONF"
    for _ in range(3):
        s = sm.update_state_by_frequency(0.222, resonance=0.2, improving=True)
    assert s == "SUSPICION"


def test_fool_keeps_the_earned_fall():
    # ON: when the metric ACTUALLY collapsed, FOOL is still the answer --
    # suspicion does not steal the earned fall (detachment/reassembly).
    sm = DAEGState(suspicion=True)
    sm.current_state = "CONF"
    for _ in range(3):
        s = sm.update_state_by_frequency(0.222, resonance=0.2, improving=False)
    assert s == "FOOL"


def test_validated_uncert_healing_keeps_priority():
    # the v3 rule "fog heals through curiosity, not collapse" must still win
    # over suspicion -- it runs first and is validated.
    sm = DAEGState(suspicion=True)
    sm.current_state = "UNCERT"
    for _ in range(3):
        s = sm.update_state_by_frequency(0.500, resonance=0.2, improving=True)
    assert s == "CURIOUS"


def _drive(sm, n, omega=0.222, resonance=0.2, improving=True):
    s = None
    for _ in range(n):
        s = sm.update_state_by_frequency(omega, resonance=resonance,
                                         improving=improving)
    return s


def test_junction_resolves_to_learn_when_still_growing():
    # v6.1 (Kirill 2026-07-17): sustained suspicion is a verdict, not a home.
    # Growing -> the problem is small -> study it in motion (LEARN).
    sm = DAEGState(suspicion=True)
    sm.suspicion_junction = True
    sm.current_state = "CONF"
    s = _drive(sm, 12, improving=True)
    assert s == "LEARN"


def test_junction_resolves_to_curious_when_stalled():
    # Stalled (improving unknown) -> need another angle (CURIOUS).
    sm = DAEGState(suspicion=True)
    sm.suspicion_junction = True
    sm.current_state = "CONF"
    s = _drive(sm, 12, improving=None)
    assert s == "CURIOUS"


def test_collapse_mid_check_still_falls_to_fool():
    # The junction never shields an earned fall: collapse during the check
    # -> FOOL immediately, as before.
    sm = DAEGState(suspicion=True)
    sm.suspicion_junction = True
    sm.current_state = "CONF"
    _drive(sm, 4, improving=True)          # committed in SUSPICION, checking
    s = _drive(sm, 3, improving=False)
    assert s == "FOOL"


def test_dissolved_signal_exits_through_normal_flow():
    # False alarm: the signal rings true again -> ordinary flow, no forced
    # LEARN/CURIOUS verdict, and the check counter resets.
    sm = DAEGState(suspicion=True)
    sm.suspicion_junction = True
    sm.current_state = "CONF"
    _drive(sm, 2, improving=True)          # suspicion begins
    s = _drive(sm, 6, omega=0.944, resonance=0.9, improving=None)
    assert s == "BALANCE"
    assert sm._suspicion_dwell == 0


def test_default_is_v1_the_check_may_last():
    # VERDICT 2026-07-17 (daeg_s6/suspicion_v2): the junction LOST 3/3 seeds
    # (0.6564 vs v1 0.6619; FOOL 84/85/67 vs 63/65/59). The incubation IS the
    # value -- sustained damped caution protects against subtle self-deception
    # ("ложная эврика"). Default flag False = the PROVEN v1: suspicion may
    # last as long as the signal does, no forced verdict.
    sm = DAEGState(suspicion=True)
    assert sm.suspicion_junction is False
    sm.current_state = "CONF"
    s = _drive(sm, 12, improving=True)
    assert s == "SUSPICION"                # still checking -- and that's right


def test_junction_does_not_exist_when_suspicion_off():
    sm = DAEGState()
    sm.current_state = "CONF"
    s = _drive(sm, 12, improving=True)
    assert s == "FOOL"                     # validated v4 flow untouched


def test_suspicion_moves_it_does_not_freeze():
    # the whole point: guard up but STILL MOVING. Not FOOL's near-freeze.
    sm = DAEGState(suspicion=True)
    sm.current_state = "SUSPICION"
    assert sm.get_state_multiplier() == 1.0        # keeps working
    assert STATE_DAMPING["SUSPICION"] == 0.85
    assert STATE_DAMPING["SUSPICION"] > STATE_DAMPING["FOOL"]      # not a freeze
    assert STATE_DAMPING["SUSPICION"] > STATE_DAMPING["UNCERT"]    # past hesitation
    assert STATE_DAMPING["SUSPICION"] < STATE_DAMPING["CURIOUS"]   # guard still up
    assert 0.0 < STATE_DAMPING["SUSPICION"] < 1.0                  # membrane law
