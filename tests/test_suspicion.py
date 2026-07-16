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
