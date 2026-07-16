"""The lambda must actually move the penalty (found 2026-07-17).

--ewc-lambda reached FisherMemory(lambda_r_base=...) but get_penalty never
read it: a lambda sweep (1/10/100) returned byte-identical benchmark results.
The contract test then checked the flag reaches the SIGNATURE, not that the
signature reaches the FORMULA. This test pins the formula.
"""
import numpy as np

from daeg.fisher import FisherMemory


def _fed_fisher(lam):
    fm = FisherMemory(lambda_r_base=lam)
    fm.accumulate({"w": np.array([1.0, 2.0, 3.0])})
    fm.finalise()
    fm.snapshot_weights({"w": np.zeros(3)})
    return fm


def test_lambda_scales_the_penalty_linearly():
    theta = np.array([1.0, 1.0, 1.0])
    p1 = _fed_fisher(1.0).get_penalty("w", theta)
    p100 = _fed_fisher(100.0).get_penalty("w", theta)
    assert np.abs(p1).sum() > 0            # the pull exists at all
    assert np.allclose(p100, 100.0 * p1)   # and lambda actually scales it


def test_default_reproduces_old_numbers():
    # every historical daeg_fisher run was effectively lambda=1; default must
    # stay bit-identical to phi_inv * F * diff so those numbers remain valid.
    fm = _fed_fisher(1.0)
    theta = np.array([0.5, -0.5, 2.0])
    f = fm.fisher_norm["w"]
    expected = (1.0 / 1.61803398875) * f * theta
    assert np.allclose(fm.get_penalty("w", theta), expected)
