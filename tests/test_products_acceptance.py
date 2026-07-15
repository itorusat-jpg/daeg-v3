"""Product acceptance tests -- the contract for the THREE DAEG products.
Small, deterministic, CPU. Not exhaustive science (that's the Colab runs);
these lock that each product's public entry point actually does its job.

  PURE     -- DAEGOptimizer (modulator + SGD): trains.
  HYBRID   -- AdamWithDAEGModulation AND DAEGModulated overlay: both train.
  SYNAPTIC -- SynapticConsolidator: retains an old task better than no pull.
"""
import copy

import torch
import torch.nn as nn

from daeg import (DAEGOptimizer, CONFIG_DEFAULT, AdamWithDAEGModulation,
                  DAEGModulated, SynapticConsolidator)


def _cls_data(feature=0, n=128):
    torch.manual_seed(0)
    X = torch.randn(n, 16)
    y = (X[:, feature] > 0).long()      # linearly learnable per feature
    return X, y


def _mlp():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 2))


# ── PRODUCT 1: PURE ──────────────────────────────────────────────────────────

def test_pure_product_trains():
    X, y = _cls_data()
    model = _mlp()
    cfg = copy.deepcopy(CONFIG_DEFAULT)
    cfg["training"]["total_steps"] = 150
    mod = DAEGOptimizer(cfg)
    sgd = torch.optim.SGD(model.parameters(),
                          lr=cfg["model_params"]["base_lr"],
                          momentum=cfg["model_params"]["mu"])
    crit = nn.CrossEntropyLoss()
    l0 = crit(model(X), y).item()
    for t in range(150):
        sgd.zero_grad()
        logits = model(X)
        loss = crit(logits, y)
        loss.backward()
        probs = torch.softmax(logits.detach(), dim=1).mean(0)
        for i, p in enumerate(model.parameters()):
            if p.grad is not None:
                p.grad = mod.modulate_gradient(p.grad, probs, float(loss),
                                               t / 150.0, id(p))
        sgd.step()
    assert crit(model(X), y).item() < l0 * 0.7


# ── PRODUCT 2: HYBRID (drop-in + generic overlay) ────────────────────────────

def test_hybrid_dropin_and_overlay_both_train():
    X, y = _cls_data()
    crit = nn.CrossEntropyLoss()

    def run(make):
        model = _mlp()
        opt = make(model.parameters())
        l0 = crit(model(X), y).item()
        for _ in range(150):
            opt.zero_grad()
            crit(model(X), y).backward()
            opt.step()
        return crit(model(X), y).item(), l0

    lf_dropin, l0 = run(lambda p: AdamWithDAEGModulation(p, lr=1e-2))
    lf_overlay, _ = run(lambda p: DAEGModulated(torch.optim.Adam(p, lr=1e-2)))
    assert lf_dropin < l0 * 0.7          # drop-in HYBRID trains
    assert lf_overlay < l0 * 0.7         # the SAME gate as an overlay trains


# ── PRODUCT 3: SYNAPTIC (retention) ──────────────────────────────────────────

def test_synaptic_retains_old_task_better_than_no_pull():
    # 2-task: learn task A (feature 0), then task B (feature 5). Measure how
    # much of task A survives. Synaptic pull must retain >= the no-pull control.
    Xa, ya = _cls_data(feature=0)
    Xb, yb = _cls_data(feature=5)
    crit = nn.CrossEntropyLoss()

    def acc(model, X, y):
        with torch.no_grad():
            return float((model(X).argmax(1) == y).float().mean())

    def run(use_synaptic):
        model = _mlp()
        opt = torch.optim.Adam(model.parameters(), lr=5e-3)
        cons = ([SynapticConsolidator(p.shape) for p in model.parameters()]
                if use_synaptic else None)
        # task A
        for _ in range(120):
            opt.zero_grad()
            crit(model(Xa), ya).backward()
            if cons is not None:
                for c, p in zip(cons, model.parameters()):
                    if p.grad is not None:
                        c.observe(p.grad)
            opt.step()
            if cons is not None:
                with torch.no_grad():
                    for c, p in zip(cons, model.parameters()):
                        c.capture(p)
        acc_a_learned = acc(model, Xa, ya)
        # task B (with synaptic pull protecting A)
        for _ in range(120):
            opt.zero_grad()
            crit(model(Xb), yb).backward()
            if cons is not None:
                for c, p in zip(cons, model.parameters()):
                    if p.grad is not None:
                        c.observe(p.grad)
            opt.step()
            if cons is not None:
                with torch.no_grad():
                    for c, p in zip(cons, model.parameters()):
                        c.capture(p)
                        p.add_(c.pull(p))
        return acc_a_learned, acc(model, Xa, ya)

    learned_s, retained_s = run(use_synaptic=True)
    _, retained_plain = run(use_synaptic=False)
    assert learned_s > 0.8                       # synaptic still learns task A
    assert retained_s >= retained_plain          # and forgets it no more
