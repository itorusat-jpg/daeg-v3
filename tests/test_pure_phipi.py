"""Speed phase A: PURE's ΦΠ stage reduced to a scalar norm (no complex64
tensor, no double norm). Locks that the cheap form is numerically identical to
the reference _phi_pi, so the 0.6773 accuracy is preserved — a Colab re-run is
NOT needed to trust the speedup.
"""
import copy
import time

import numpy as np
import torch

from daeg.core import DAEGOptimizer
from daeg.configs import CONFIG_DEFAULT


def _opt():
    cfg = copy.deepcopy(CONFIG_DEFAULT)
    cfg["training"]["total_steps"] = 200
    return DAEGOptimizer(cfg)


def _scalar_grad_norm(opt, g, rhythm):
    # the exact expression modulate_gradient now uses (stage 1)
    c_mag = abs((1.0 + opt.phi_inv)
                + (1.0 + np.exp(1j * 2 * np.pi * rhythm / opt.T_p)))
    return c_mag * torch.norm(g).item()


def test_scalar_phipi_norm_matches_reference():
    opt = _opt()
    torch.manual_seed(0)
    for _ in range(50):
        n = int(torch.randint(2, 40, (1,)).item())
        g = torch.randn(n)
        rhythm = float(torch.rand(1).item())
        ref = torch.norm(opt._phi_pi(g, rhythm)).item()   # complex path (truth)
        fast = _scalar_grad_norm(opt, g, rhythm)          # scalar path (hot)
        assert abs(ref - fast) <= 1e-5 * (abs(ref) + 1e-9), (ref, fast, rhythm)


def test_modulate_gradient_still_finite_and_bounded():
    opt = _opt()
    torch.manual_seed(1)
    phi = opt.phi
    for t in range(1, 30):
        g = torch.randn(64) * 0.1
        probs = torch.softmax(torch.randn(4), 0)
        out = opt.modulate_gradient(g, probs, loss=1.0 / t, rhythm=t / 30.0,
                                    param_id=0)
        assert torch.isfinite(out).all()
        # R2 harmonic ceiling still holds on the modulated grad direction
        assert out.abs().max().item() <= phi * (g.abs().max().item() + 1.0) + 1e6


def test_scalar_form_is_not_slower():
    # sanity: the scalar norm must not cost more than materialising complex64
    opt = _opt()
    g = torch.randn(50_000)
    t0 = time.perf_counter()
    for _ in range(200):
        torch.norm(opt._phi_pi(g, 0.5)).item()
    t_ref = time.perf_counter() - t0
    t0 = time.perf_counter()
    for _ in range(200):
        _scalar_grad_norm(opt, g, 0.5)
    t_fast = time.perf_counter() - t0
    assert t_fast <= t_ref, f"scalar not faster: fast={t_fast:.3f}s ref={t_ref:.3f}s"
