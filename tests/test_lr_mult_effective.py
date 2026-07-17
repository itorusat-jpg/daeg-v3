"""Dead-knob hunt, generalized (third one found 2026-07-17).

History: EWC lambda never reached get_penalty; --lr-mult never reached any
daeg_* variant (make_optimizer built them with a bare lr=1e-3 while the
competitors honestly got lr * m) -- so OUR half of the P2 LR sweep returned
byte-identical numbers and measured nothing.

Contract: for EVERY optimizer name the benchmark exposes, lr_mult=0.3 must
produce different param-group LRs than lr_mult=1.0. If someone adds a new
variant with a hardcoded lr, this test catches it before it burns credits.
"""
import sys

import torch.nn as nn

sys.path.insert(0, "benchmarks")

from full_benchmark import make_optimizer  # noqa: E402

NAMES = [
    "adam", "adamw", "lion", "muon", "muon_canon", "neuroplastic",
    "daeg_hybrid", "daeg_hybrid_tuner", "daeg_suspicion",
    "daeg_balance_flow", "daeg_fool_reset",
    "daeg_soft", "daeg_reflect", "daeg_rhythm", "daeg_restart",
    "daeg_symbiosis",
    "daeg_hybrid_neuro", "daeg_hybrid_synaptic", "daeg_hybrid_modes",
    "daeg_hybrid_neuro_si", "daeg_hybrid_neuro_sur", "daeg_restart_si",
    "daeg_bored",
    "daeg_alchemy", "daeg_goldbal",
    "daeg_pure", "daeg_pure_balance_flow",
]

# Contract: lr_mult scales each optimizer's PRIMARY lr. For the Muon family
# that is muon_lr (the author's most sensitive knob); the auxiliary AdamW side
# (adam_lr, for 1D/first/head params) keeps its own default -- deliberately:
# sweeping only the primary knob while the auxiliary stays at its tuned
# default FAVORS the competitor, which is the safe direction for our claims.
_SCALED_KEYS = ("lr", "muon_lr")
_FIXED_KEYS = ("adam_lr",)


def _model():
    return nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(),
        nn.Conv2d(8, 8, 3, padding=1), nn.ReLU(),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        nn.Linear(8, 16), nn.ReLU(),
        nn.Linear(16, 10),
    )


def _lrs(opt, keys):
    return [float(g[k]) for g in opt.param_groups for k in keys if k in g]


def test_lr_mult_moves_every_variant():
    dead = []
    for name in NAMES:
        base, _ = make_optimizer(name, _model(), total_steps=100, lr_mult=1.0)
        scaled, _ = make_optimizer(name, _model(), total_steps=100, lr_mult=0.3)
        b, s = _lrs(base, _SCALED_KEYS), _lrs(scaled, _SCALED_KEYS)
        assert b, f"no primary lr keys in param_groups of {name}"
        if not all(abs(sv - 0.3 * bv) < 1e-12 for bv, sv in zip(b, s)):
            dead.append((name, b, s))
        bf, sf = _lrs(base, _FIXED_KEYS), _lrs(scaled, _FIXED_KEYS)
        assert bf == sf, f"auxiliary lr of {name} must stay at its default"
    assert not dead, f"lr_mult is a dead knob for: {dead}"
