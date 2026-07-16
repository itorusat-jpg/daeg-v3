"""Ring-1 core modes: mechanisms folded INTO pure/hybrid as opt-in, state-aware
modes. Contract: OFF is the unchanged product; ON is genuinely active and still
trains. The measured "does it IMPROVE" verdict is a Colab job, not a unit test --
these only lock the wiring.
"""
import torch
import torch.nn as nn

from daeg.hybrid import AdamWithDAEGModulation


def _run(opt_factory, steps=60):
    # identical init + data every call: the ONLY difference between runs is the
    # optimizer config, so any divergence isolates the mode under test.
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 2))
    X = torch.randn(128, 16)
    y = (X[:, 0] > 0).long()
    opt = opt_factory(model)
    crit = nn.CrossEntropyLoss()
    l0 = crit(model(X), y).item()
    for _ in range(steps):
        opt.zero_grad()
        crit(model(X), y).backward()
        opt.step()
    return model, crit(model(X), y).item(), l0


def test_neuroplastic_mode_off_by_default():
    opt = AdamWithDAEGModulation(nn.Linear(4, 2).parameters())
    assert opt._neuro is None                       # mode absent unless asked


def test_neuroplastic_off_trains():
    _, lf, l0 = _run(lambda m: AdamWithDAEGModulation(m.parameters(), lr=1e-2))
    assert lf < l0 * 0.7


def test_neuroplastic_on_is_active_and_still_trains():
    m_off, _, _ = _run(lambda m: AdamWithDAEGModulation(m.parameters(), lr=1e-2))
    m_on, lf_on, l0 = _run(
        lambda m: AdamWithDAEGModulation(m.parameters(), lr=1e-2,
                                         neuroplastic=True))
    diverged = any(not torch.equal(a, b)
                   for a, b in zip(m_off.parameters(), m_on.parameters()))
    assert diverged                                 # the mode really fired
    assert lf_on < l0 * 0.7                          # and it still learns


def test_neuroplastic_accepts_explicit_terms():
    opt = AdamWithDAEGModulation(
        nn.Linear(4, 2).parameters(),
        neuroplastic=dict(self_inhibition=True, top_down=True))
    assert opt._neuro is not None
    assert opt._neuro.self_inhibition and opt._neuro.top_down
    assert not opt._neuro.surround_suppression


def test_synaptic_mode_off_by_default():
    opt = AdamWithDAEGModulation(nn.Linear(4, 2).parameters())
    assert opt._synaptic_on is False and opt._synaptic is None


def test_synaptic_on_is_active_and_still_trains():
    # retention mode trades some single-task convergence for holding power
    # (the pull leans toward lagging anchors); it must still learn clearly.
    # Whether it IMPROVES retention is a Colab Task-IL verdict, not a unit test.
    m_off, _, _ = _run(lambda m: AdamWithDAEGModulation(m.parameters(), lr=1e-2))
    m_on, lf_on, l0 = _run(
        lambda m: AdamWithDAEGModulation(m.parameters(), lr=1e-2, synaptic=True))
    diverged = any(not torch.equal(a, b)
                   for a, b in zip(m_off.parameters(), m_on.parameters()))
    assert diverged                                 # consolidators fired
    assert lf_on < l0 * 0.85                          # still learns, not stalled


def test_both_modes_compose_and_train():
    _, lf, l0 = _run(
        lambda m: AdamWithDAEGModulation(m.parameters(), lr=1e-2,
                                         neuroplastic=True, synaptic=True))
    assert lf < l0 * 0.85                             # modes don't fight to a halt
