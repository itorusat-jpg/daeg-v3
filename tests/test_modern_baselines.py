"""Modern optimizer baselines (Lion, Muon) and DAEG wrapped around them --
closes the gap flagged in the 2026-07-12 inventory: these were built and
smoke-run manually but had ZERO unit test coverage."""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "benchmarks"))

import pytest
import torch
import torch.nn as nn

from baselines import Lion, Muon
from daeg.modulated import DAEGModulated


def _toy():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 4))
    x = torch.randn(32, 16)
    y = torch.randint(0, 4, (32,))
    return model, x, y, nn.CrossEntropyLoss()


def test_muon_trains_on_matrix_params():
    model, x, y, crit = _toy()
    opt = Muon(model.parameters())
    l0 = crit(model(x), y).item()
    for _ in range(40):
        opt.zero_grad()
        crit(model(x), y).backward()
        opt.step()
    assert crit(model(x), y).item() < l0 * 0.7


def test_muon_orthogonalizes_2d_grads_not_1d():
    # a 2D (matrix) param goes through Newton-Schulz; a 1D (bias) param uses
    # the AdamW fallback -- both must move the weights, neither should NaN
    model, x, y, crit = _toy()
    opt = Muon(model.parameters())
    w0 = model[0].weight.detach().clone()
    b0 = model[0].bias.detach().clone()
    opt.zero_grad()
    crit(model(x), y).backward()
    opt.step()
    assert not torch.isnan(model[0].weight).any()
    assert not torch.isnan(model[0].bias).any()
    assert not torch.allclose(model[0].weight, w0)
    assert not torch.allclose(model[0].bias, b0)


def test_lion_trains():
    model, x, y, crit = _toy()
    opt = Lion(model.parameters(), lr=1e-3)
    l0 = crit(model(x), y).item()
    for _ in range(60):
        opt.zero_grad()
        crit(model(x), y).backward()
        opt.step()
    assert crit(model(x), y).item() < l0 * 0.7


def test_daeg_wraps_real_lion_and_trains():
    # DAEGModulated was only tested against plain SGD before -- verify it
    # actually works with the modern optimizers it's wired to in both
    # benchmarks (daeg_lion / daeg_muon variants). The gate damps the step
    # (STATE_DAMPING < 1), so a gated run needs more steps / a looser bound
    # than the raw optimizer to show real training -- that's the gate doing
    # its job, not a weaker test.
    model, x, y, crit = _toy()
    opt = DAEGModulated(Lion(model.parameters(), lr=1e-3))
    l0 = crit(model(x), y).item()
    for _ in range(150):
        opt.zero_grad()
        crit(model(x), y).backward()
        opt.step()
    assert crit(model(x), y).item() < l0 * 0.85
    assert hasattr(opt, "current_state")


def test_daeg_wraps_real_muon_and_trains():
    model, x, y, crit = _toy()
    opt = DAEGModulated(Muon(model.parameters()))
    l0 = crit(model(x), y).item()
    for _ in range(100):
        opt.zero_grad()
        crit(model(x), y).backward()
        opt.step()
    assert crit(model(x), y).item() < l0 * 0.85
    assert hasattr(opt, "current_state")


# ─────────────────────────────────────────────────────────────────────────
# SAM (Foret et al., ICLR 2021) — соперник по обобщению.
# Двухфазный шаг легко сломать незаметно, поэтому проверяем механику.
# ─────────────────────────────────────────────────────────────────────────
def test_sam_step_refuses_single_phase_use():
    """Молчаливое неверное использование хуже падения: SAM обязан ругаться."""
    from baselines import SAM
    m = torch.nn.Linear(3, 2)
    opt = SAM(m.parameters(), lr=0.1)
    with pytest.raises(RuntimeError):
        opt.step()


def test_sam_first_step_perturbs_and_second_step_restores():
    """first_step поднимает на гребень, second_step обязан снять возмущение.

    При momentum=0 итог должен быть РОВНО w0 - lr * grad(в возмущённой точке).
    Если e_w не снять — веса уползут, и «SAM» станет другим алгоритмом.
    """
    from baselines import SAM
    torch.manual_seed(0)
    m = torch.nn.Linear(3, 2, bias=False)
    w0 = m.weight.detach().clone()
    opt = SAM(m.parameters(), lr=0.1, momentum=0.0, rho=0.05)

    x, y = torch.randn(8, 3), torch.randint(0, 2, (8,))
    torch.nn.functional.cross_entropy(m(x), y).backward()
    opt.first_step(zero_grad=True)
    w_perturbed = m.weight.detach().clone()
    assert not torch.allclose(w_perturbed, w0), "first_step не возмутил веса"

    torch.nn.functional.cross_entropy(m(x), y).backward()
    g2 = m.weight.grad.detach().clone()
    opt.second_step(zero_grad=True)

    expected = w0 - 0.1 * g2
    assert torch.allclose(m.weight.detach(), expected, atol=1e-6), \
        "second_step не снял возмущение — это уже не SAM"


def test_sam_rho_is_not_a_dead_knob():
    """rho обязан менять результат, иначе мы меряем обычный SGD под именем SAM."""
    from baselines import SAM
    outs = []
    for rho in (0.0, 0.5):
        torch.manual_seed(0)
        m = torch.nn.Linear(3, 2, bias=False)
        opt = SAM(m.parameters(), lr=0.1, momentum=0.0, rho=rho)
        x, y = torch.randn(8, 3), torch.randint(0, 2, (8,))
        torch.nn.functional.cross_entropy(m(x), y).backward()
        opt.first_step(zero_grad=True)
        torch.nn.functional.cross_entropy(m(x), y).backward()
        opt.second_step(zero_grad=True)
        outs.append(m.weight.detach().clone())
    assert not torch.allclose(outs[0], outs[1]), "rho — мёртвый кноб!"
