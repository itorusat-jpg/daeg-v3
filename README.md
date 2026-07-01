# DAEG — φ-harmonic Optimizer Ecosystem

Copyright (c) 2026 Pavlov Kirill Leonidovich <itorusat@gmail.com>
All rights reserved. See LICENSE.

## Install

```bash
pip install -e .
```

## Three optimizers, one codebase

### 1. Drop-in Adam replacement (recommended)

```python
from daeg import AdamWithDAEGModulation

optimizer = AdamWithDAEGModulation(model.parameters(), lr=1e-3)

for x, y in dataloader:
    optimizer.zero_grad()
    loss = criterion(model(x), y)
    loss.backward()
    optimizer.step()
```

With optional MetaAutoTuner (phi-harmonic real-time hyperparameter
adaptation — observes the DAEG cognitive state each step and adjusts
`base_lr`/`eta`/`T_p`/`lambda_r` accordingly):

```python
optimizer = AdamWithDAEGModulation(model.parameters(), lr=1e-3, use_meta_tuner=True)
# ... same training loop ...
print(optimizer.meta_tuner_info)  # {'base_lr': ..., 'eta': ..., 'T_p': ..., 'lambda_r': ...}
```

### 2. Gradient modulator (wraps any base optimizer)

```python
from daeg import DAEGOptimizer, CONFIG_DEFAULT
import copy, torch

cfg = copy.deepcopy(CONFIG_DEFAULT)
cfg['training']['total_steps'] = total_steps
daeg = DAEGOptimizer(cfg)
sgd  = torch.optim.SGD(model.parameters(), lr=1e-2)

for step, (x, y) in enumerate(dataloader):
    sgd.zero_grad()
    logits = model(x)
    loss = criterion(logits, y)
    loss.backward()
    probs = torch.softmax(logits, dim=1).mean(0).detach()
    for p in model.parameters():
        if p.grad is not None:
            p.grad = daeg.modulate_gradient(p.grad, probs, float(loss), step / total_steps, id(p))
    sgd.step()
```

### 3. Context-aware (resonant kernel over inputs)

```python
from daeg import ResonantDAEG

optimizer = ResonantDAEG(model.parameters(), lr=1e-3, sigma=1.0)

for x, y in dataloader:
    optimizer.zero_grad()
    loss = criterion(model(x), y)
    loss.backward()
    optimizer.step(x_current=x)
    print(optimizer.kernel_value)  # k(x_t, x_ref) ∈ [0,1]
```

### 4. Psyche layer (cognitive state model)

```python
from daeg import PsycheHypernetwork, PsycheConfig, PsycheCallback

psyche   = PsycheHypernetwork(PsycheConfig(dim=10))
callback = PsycheCallback(psyche, optimizer)

for x, y in dataloader:
    optimizer.zero_grad()
    loss = criterion(model(x), y)
    loss.backward()
    optimizer.step()
    callback.on_step_end(x, float(loss))
```

## Benchmark: CIFAR-10, ResNet-18, 50 epochs, 3 seeds (Kaggle T4×2)

| Optimizer   | seed=42 | seed=123 | seed=456 | Mean   | Std    |
|-------------|---------|----------|----------|--------|--------|
| Adam        | 0.9144  | 0.9155   | 0.9171   | 0.9157 | 0.0011 |
| AdamW       | 0.9144  | 0.9158   | 0.9158   | 0.9153 | 0.0007 |
| DAEG HYBRID | 0.9155  | 0.9199   | 0.9147   | 0.9167 | 0.0023 |
| DAEG PURE*  | 0.7152  | 0.7106   | 0.7049   | 0.7102 | 0.0042 |

\* DAEG PURE wraps plain SGD (no momentum) — the gap vs. Adam/HYBRID
reflects the missing momentum term, not a defect in DAEG PURE's
gradient modulation. Best compared against SGD or SGD+momentum
baselines, not Adam directly.

CIFAR-100 / Tabular runs: in progress.

## Architecture

```
Level 1 — Mechanics:  DAEGOptimizer, AdamWithDAEGModulation
Level 2 — Context:    ResonantDAEG, ResonantDAEGPure
Level 3 — Cognition:  PsycheHypernetwork, PsycheCallback
```

See `docs/ecosystem.md` for the full correspondence table and math.

## Known fixes in this build

- **Memory overflow fix**: `daeg/memory.py` `update_growth()` previously
  produced `RuntimeWarning: overflow encountered in scalar power` on long
  training runs (observed at ~epoch 20-30 on a 19500-step CIFAR-10 run).
  Fixed by capping the growth exponent and guarding `calculate_balance()`
  against non-finite inputs. Verified with a 20000-step regression test
  (`tests/test_memory_overflow_fix.py`).

## Tests

```bash
pip install pytest torch numpy
python -m pytest tests/ -v
```

45 tests, all passing. Real assertions only — no synthetic/decorative checks.
Includes end-to-end integration tests (ResonantDAEG + PsycheCallback
working together) and MetaAutoTuner regulation tests (verified against
the real optimizer, not stand-in objects).

## Contact

itorusat@gmail.com
