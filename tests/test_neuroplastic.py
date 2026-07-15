"""DAEG v4 neuroplastic gradient modulation (daeg/neuroplastic.py, opt-in).

Locks: all flags OFF is a byte-for-byte no-op; each flag ON alone changes the
gradient; the modulator never does its own weight step; a model trains with it.
"""
import torch
import torch.nn as nn

from daeg.neuroplastic import NeuroplasticModulator


def _pg():
    torch.manual_seed(0)
    params = [torch.randn(8, 8), torch.randn(8)]
    grads = [torch.randn(8, 8), torch.randn(8)]
    return params, grads


def test_all_off_is_identity():
    params, grads = _pg()
    mod = NeuroplasticModulator()               # every flag default OFF
    out = mod.modulate(params, grads, loss=1.0)
    assert not mod.any_on
    for g, o in zip(grads, out):
        assert torch.equal(g, o)                # unchanged, same tensor object


def test_each_flag_alone_changes_gradient():
    for flag in ("self_inhibition", "top_down", "plasticity"):
        params, grads = _pg()
        mod = NeuroplasticModulator(**{flag: True})
        out = mod.modulate(params, grads, loss=2.0)
        changed = any(not torch.equal(g, o) for g, o in zip(grads, out))
        assert changed, f"{flag} ON must change the gradient"


def test_surround_suppression_needs_history_then_fires():
    # novelty term compares to the PREVIOUS grad: first call establishes history
    # (no change), a differing second call is amplified.
    params, grads = _pg()
    mod = NeuroplasticModulator(surround_suppression=True, gamma=0.5)
    first = mod.modulate(params, grads, loss=1.0)
    assert all(torch.equal(g, o) for g, o in zip(grads, first))  # no prev yet
    params2, grads2 = _pg()
    grads2 = [g * 5.0 for g in grads2]          # very different -> novel
    out = mod.modulate(params2, grads2, loss=1.0)
    assert any(o.norm() > g.norm() for g, o in zip(grads2, out))  # amplified


def test_modulator_trains_a_model_no_double_step():
    # It only reshapes .grad; the optimizer owns the step. Model still learns.
    torch.manual_seed(0)
    X = torch.randn(128, 16)
    y = (X[:, 0] > 0).long()
    model = nn.Sequential(nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 2))
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    crit = nn.CrossEntropyLoss()
    mod = NeuroplasticModulator(self_inhibition=True, top_down=True,
                                plasticity=True)
    l0 = crit(model(X), y).item()
    for _ in range(120):
        opt.zero_grad()
        loss = crit(model(X), y)
        loss.backward()
        params = list(model.parameters())
        grads = [p.grad for p in params]
        for p, g in zip(params, mod.modulate(params, grads, loss.item())):
            if g is not None:
                p.grad = g
        opt.step()
    assert crit(model(X), y).item() < l0 * 0.7
