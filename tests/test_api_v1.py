"""v1.0 product surface: two products, measured profiles, enforced law.

Every profile maps to ONE isolated, proven mode (RESULTS.md). The
accuracy/stream ban is a MEASURED law (Task-IL 0.2445 vs 0.3041), enforced
with an exception at construction -- a buyer cannot ship the broken combo.
"""
import pytest
import torch
import torch.nn as nn

from daeg import Hybrid, MeasuredIncompatibilityError, Pure


def _model():
    return nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4))


def _train_steps(model, opt, n=6, pure=False):
    for _ in range(n):
        x, y = torch.randn(8, 8), torch.randint(0, 4, (8,))
        opt.zero_grad()
        logits = model(x)
        loss = nn.functional.cross_entropy(logits, y)
        loss.backward()
        if pure:
            opt.step(logits=logits, loss=loss)
        else:
            opt.step()


def test_every_profile_constructs_and_trains():
    for profile in (None, "accuracy", "stream", "noisy"):
        m = _model()
        opt = Hybrid(m.parameters(), profile=profile, total_steps=100)
        _train_steps(m, opt)
        assert opt.profile == profile


def test_restart_profiles_actually_move_the_lr():
    # the profile is not a label: accuracy/noisy anneal the lr (dead-knob law)
    m = _model()
    opt = Hybrid(m.parameters(), profile="accuracy", total_steps=20)
    lr0 = opt.param_groups[0]["lr"]
    seen = []
    for _ in range(15):
        x, y = torch.randn(8, 8), torch.randint(0, 4, (8,))
        opt.zero_grad()
        loss = nn.functional.cross_entropy(m(x), y)
        loss.backward()
        opt.step()
        seen.append(opt.param_groups[0]["lr"])
    # somewhere along the cadence the lr must anneal below base (a cycle
    # boundary can legally return it to exactly lr0 -- check the path,
    # not the endpoint)
    assert min(seen) < lr0


def test_stream_profile_enables_synaptic():
    m = _model()
    opt = Hybrid(m.parameters(), profile="stream")
    assert opt._synaptic_on


def test_measured_law_is_enforced():
    m = _model()
    with pytest.raises(MeasuredIncompatibilityError):
        Hybrid(m.parameters(), profile="accuracy", total_steps=100,
               synaptic=True)
    with pytest.raises(MeasuredIncompatibilityError):
        Hybrid(m.parameters(), profile="noisy", total_steps=100,
               synaptic=True)


def test_restart_profiles_require_total_steps():
    with pytest.raises(ValueError):
        Hybrid(_model().parameters(), profile="accuracy")


def test_unknown_profile_rejected():
    with pytest.raises(ValueError):
        Hybrid(_model().parameters(), profile="turbo")


def test_pure_trains_and_reports_state():
    m = _model()
    opt = Pure(m.parameters(), total_steps=100)
    _train_steps(m, opt, pure=True)
    assert isinstance(opt.current_state, str)


def test_pure_step_works_without_signals_too():
    # graceful: without logits/loss the modulator is skipped, SGD still steps
    m = _model()
    opt = Pure(m.parameters(), total_steps=100)
    _train_steps(m, opt, pure=False)
