"""De-waste pass: free (byte-identical) speedups in the PURE hot path, plus the
dwell knob for the machine-native-rhythm experiment. These lock that the cheaper
code produces the SAME numbers (no Colab re-run needed) and that dwell defaults
to 2 (unchanged behaviour)."""
import numpy as np
import torch

from daeg.metrics import DAEGMetrics
from daeg.oscillators import PhiOscillator
from daeg.states import DAEGState


def test_confidence_cache_is_byte_identical():
    m = DAEGMetrics()
    probs = torch.softmax(torch.randn(10), 0)
    ref_ent = m.calculate_entropy_confidence(probs)
    ref_marg = m.calculate_marginal_confidence(probs)
    ref = (0.7 * ref_ent + 0.3 * ref_marg + 0.1 * np.exp(-1.5)).clamp(0, 1)
    a = m.get_bayesian_confidence(probs, 1.5)   # populates cache
    b = m.get_bayesian_confidence(probs, 1.5)   # cache hit
    assert torch.equal(a, b)
    assert torch.allclose(a, ref)


def test_confidence_correction_still_per_grad_norm():
    # the cached part is probs-only; the grad_norm correction must still vary
    m = DAEGMetrics()
    probs = torch.softmax(torch.randn(10), 0)
    a = m.get_bayesian_confidence(probs, 1.0)
    b = m.get_bayesian_confidence(probs, 4.0)   # same probs (cache), diff grad
    assert not torch.equal(a, b)


def test_new_probs_invalidates_cache():
    m = DAEGMetrics()
    p1 = torch.softmax(torch.randn(10), 0)
    p2 = torch.softmax(torch.randn(10), 0)
    v1 = m.get_bayesian_confidence(p1, 1.0)
    v2 = m.get_bayesian_confidence(p2, 1.0)     # different object -> recompute
    ref2 = (0.7 * m.calculate_entropy_confidence(p2)
            + 0.3 * m.calculate_marginal_confidence(p2)
            + 0.1 * np.exp(-1.0)).clamp(0, 1)
    assert torch.allclose(v2, ref2)
    assert not torch.equal(v1, v2)


def test_oscillator_vectorised_matches_loop():
    osc = PhiOscillator(n_freqs=8, method="cantor")
    for t, s in [(0.1, 0.3), (0.7, 1.2), (0.5, 0.0), (0.9, -0.4)]:
        f, r = osc.get_current_state(t, s)
        scores = [abs(np.cos(2 * np.pi * w * t + s)) for w in osc.frequencies]
        bi = int(np.argmax(scores))
        assert f == osc.frequencies[bi]
        assert abs(float(r) - scores[bi]) < 1e-12


def test_dwell_min_defaults_to_2_and_is_configurable():
    assert DAEGState()._dwell_min == 2                 # unchanged default
    assert DAEGState(dwell_min=0)._dwell_min == 0
    assert DAEGState(dwell_min=1)._dwell_min == 1


def test_dwell_zero_lets_state_change_immediately():
    # the rhythm knob: with no dwell, a requested transition commits in one step
    # (default dwell=2 would need two). Locks the knob actually loosens pacing.
    sm = DAEGState(dwell_min=0)
    sm.current_state = "BALANCE"
    s = sm.update_state_by_frequency(0.167, resonance=0.8)   # -> LEARN freq
    assert s != "BALANCE"                                    # moved at once
