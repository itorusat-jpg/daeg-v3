"""K2: canonical Muon (Keller Jordan's recipe) vs our legacy configuration.

The author's recipe: Muon for HIDDEN matrix layers only; the first layer, the
head and every 1D param go to AdamW. Our old 'muon' baseline pushed the first
conv AND the head through Muon -- non-canonical, so every "we beat Muon" was
against a mis-configured opponent. muon_param_groups builds the fair one.

The routing is verified BEHAVIORALLY: after a step, a Muon-path param carries
the momentum buffer "m"; an AdamW-path param carries "step"/"ea"/"eas".
"""
import sys

import torch
import torch.nn as nn

sys.path.insert(0, "benchmarks")

from baselines import Muon, muon_param_groups  # noqa: E402


def _tiny_cnn():
    torch.manual_seed(0)
    return nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(),
        nn.Conv2d(8, 8, 3, padding=1), nn.ReLU(),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        nn.Linear(8, 16), nn.ReLU(),
        nn.Linear(16, 10),
    )


def _step(model, opt):
    x = torch.randn(4, 3, 8, 8)
    loss = model(x).sum()
    loss.backward()
    opt.step()


def test_groups_follow_the_authors_recipe():
    model = _tiny_cnn()
    groups = muon_param_groups(model)
    mats = [p for p in model.parameters() if p.ndim >= 2]
    first, last = mats[0], mats[-1]
    muon_g = next(g for g in groups if g["use_muon"])
    adamw_g = next(g for g in groups if not g["use_muon"])
    # hidden matrices (conv2 + hidden linear) -> Muon
    assert all(p.ndim >= 2 for p in muon_g["params"])
    assert len(muon_g["params"]) == len(mats) - 2
    # first layer, head and every bias -> AdamW
    ids = {id(p) for p in adamw_g["params"]}
    assert id(first) in ids and id(last) in ids
    assert all(id(p) in ids for p in model.parameters() if p.ndim < 2)
    # nothing lost, nothing doubled
    assert len(muon_g["params"]) + len(adamw_g["params"]) == \
        len(list(model.parameters()))


def test_canonical_routing_is_behavioral_not_cosmetic():
    model = _tiny_cnn()
    opt = Muon(muon_param_groups(model), muon_lr=0.02)
    _step(model, opt)
    mats = [p for p in model.parameters() if p.ndim >= 2]
    hidden, head = mats[1], mats[-1]
    assert "m" in opt.state[hidden]          # hidden matrix took the Muon path
    assert "step" in opt.state[head]         # head took the AdamW path
    assert "m" not in opt.state[head]


def test_legacy_heuristic_is_untouched():
    # without the flag, old behavior stands (old numbers stay reproducible):
    # EVERY ndim>=2 param -- head included -- goes through Muon.
    model = _tiny_cnn()
    opt = Muon(model.parameters(), muon_lr=0.02)
    _step(model, opt)
    mats = [p for p in model.parameters() if p.ndim >= 2]
    assert all("m" in opt.state[p] for p in mats)


def test_too_shallow_model_is_rejected():
    # a net with no hidden matrix has nothing for Muon to train -- fail loud,
    # not silently degenerate into pure AdamW labeled "muon_canon".
    shallow = nn.Sequential(nn.Flatten(), nn.Linear(12, 10))
    try:
        muon_param_groups(shallow)
        assert False, "expected ValueError"
    except ValueError:
        pass
