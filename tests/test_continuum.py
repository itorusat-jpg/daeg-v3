"""Unit-lock for daeg/continuum.py — the active/passive balance module.

The ablation identified Continuum's active-depth damping as ~85% of the
continual-forgetting effect, yet it had no dedicated test. These lock its
math so an "improvement" elsewhere can't silently change the load-bearing
behavior (same guard the CONF-0.92 lock gives states.py).
"""
import math

import pytest

from daeg.continuum import Continuum


def test_init_defaults_balanced():
    c = Continuum()
    assert c.alpha == 0.5 and c.beta == 0.5
    assert c.P == 0.0


def test_init_rejects_out_of_range_and_non_unit_sum():
    with pytest.raises(ValueError):
        Continuum(alpha0=1.5, beta0=-0.5)      # out of [0,1]
    with pytest.raises(ValueError):
        Continuum(alpha0=0.7, beta0=0.7)       # sum != 1.0


def test_alpha_beta_partition_holds_after_update():
    # invariant: active depth + passive depth == 1 at all times
    c = Continuum()
    for A, I in [(1.0, 0.2), (0.1, 0.9), (5.0, 0.0), (0.0, 1.0)]:
        alpha, beta = c.update(A=A, I=I)
        assert alpha == pytest.approx(1.0 - beta)
        assert 0.0 <= alpha <= 1.0


def test_update_formula_exact():
    # alpha = A / (A + P + eps); on the first step P == 0
    c = Continuum(eps=1e-8)
    alpha, beta = c.update(A=3.0, I=1.0)
    assert alpha == pytest.approx(3.0 / (3.0 + 0.0 + 1e-8))
    # P becomes beta*P + (1-beta)*I = alpha*I here (P was 0, 1-beta == alpha)
    assert c.P == pytest.approx(alpha * 1.0)


def test_high_action_drives_active_low_action_accumulates():
    # the load-bearing behavior: strong action -> active depth dominates;
    # weak action against accumulated context -> passive/accumulation wins
    c = Continuum()
    c.P = 1.0                                   # pretend context accumulated
    alpha_strong, _ = c.update(A=10.0, I=0.0)
    c2 = Continuum()
    c2.P = 1.0
    alpha_weak, _ = c2.update(A=0.05, I=0.0)
    assert alpha_strong > 0.8                   # action dominates
    assert alpha_weak < 0.2                     # accumulation dominates


def test_predict_transition_non_converging_is_inf():
    c = Continuum()
    assert c.predict_transition(dalpha_dt=0.0) == float("inf")
    assert c.predict_transition(dalpha_dt=-0.1) == float("inf")


def test_reset_returns_to_balanced_zero_context():
    c = Continuum()
    c.update(A=2.0, I=0.5)
    c.reset()
    assert c.alpha == 0.5 and c.beta == 0.5 and c.P == 0.0


def test_state_dict_round_trip():
    c = Continuum()
    c.update(A=1.3, I=0.4)
    c.update(A=0.7, I=0.9)
    d = c.state_dict()
    c2 = Continuum()
    c2.load_state_dict(d)
    assert c2.alpha == pytest.approx(c.alpha)
    assert c2.beta == pytest.approx(c.beta)
    assert c2.P == pytest.approx(c.P)
