# DAEG v1.0 — Self-Aware Optimizers for PyTorch

Copyright (c) 2026 Pavlov Kirill Leonidovich <itorusat@gmail.com>
All rights reserved. Proprietary. See LICENSE.

Two products in one package: **DAEG-HYBRID** (a drop-in Adam replacement
with switchable, individually proven capabilities) and **DAEG-PURE**
(the maximum-accuracy engine). Local library only — no network, no
telemetry export, nothing leaves your machine.

Русскоязычная версия: [README_RU.md](README_RU.md) (краткая) и
[ИНСТРУКЦИЯ_ПОШАГОВО.md](ИНСТРУКЦИЯ_ПОШАГОВО.md) (подробная, для тех,
кто впервые видит терминал).

## Install

```bash
pip install -e .
```

## DAEG-HYBRID — replace Adam in two lines

```python
from daeg import Hybrid

opt = Hybrid(model.parameters(), lr=1e-3,
             profile="accuracy",                    # pick a profile below
             total_steps=epochs * len(train_loader))
# ...the rest of your training loop is unchanged
```

| profile | what you get | measured (CIFAR-100, vs honestly tuned rivals) |
|---|---|---|
| `None` | Adam + self-aware step gating | 0.6592 vs Adam 0.6464 (50 ep, 3 seeds) |
| `"accuracy"` | + warm restarts | **0.6767 (5 seeds)** — above canonically configured, LR-tuned Muon (0.6655) on every seed, at Adam-class cost (+7%) |
| `"noisy"` | + restarts + gradient denoising | **0.5942** @ 20% label noise — the best result we measured on that profile, above even PURE (0.5930) |
| `"stream"` | learn-without-forgetting | **1.63×** a λ-swept EWC baseline; **2.25×** Adam on ResNet-18 split-CIFAR-100 (Task-IL); no replay buffer, no task-boundary signals |

`"accuracy"`/`"noisy"` cannot be combined with `"stream"`: we measured the
combination to harm retention (Task-IL 0.2445 vs 0.3041), and the library
enforces the ban with an exception rather than a warning.

## DAEG-PURE — maximum accuracy

```python
from daeg import Pure

opt = Pure(model.parameters(), total_steps=epochs * len(train_loader))
logits = model(x); loss = criterion(logits, y); loss.backward()
opt.step(logits=logits, loss=loss)     # PURE listens to the model's output
```

Measured: **0.6773** on clean CIFAR-100 (top of every optimizer we tested,
every seed above canonical Muon's best seed) and **0.5930** at 20% label
noise, where the margin is genuine generalization (matched-fit verified),
at +24% wall-time vs Adam.

## Why teams pick DAEG (all measured; protocols in docs/)

- **Works out of the box.** Accuracy range across a 10× learning-rate span:
  DAEG 2–3pp; Muon 6.7pp; Adam 18+pp. No hyperparameter sweep needed.
- **Dirty data is the native profile.** On hard tasks with noisy labels
  DAEG leads the 2023–24 optimizer field; the frontier competitor (Muon)
  finished last on noise on both datasets we tested.
- **Continual streams without oracles.** Retention needs no replay buffer,
  no sleep phases, no "new task started" signals — verified by ablation.
- **Zero memory premium.** Peak GPU memory equals Adam's (459 vs 458 MB
  on the reference profile).
- **Honest scope.** On easy tasks (CIFAR-10-class) expect parity with
  Adam, not gains; HYBRID wall-time overhead is +2–7%. Numbers above are
  research-benchmark scale; domain validation is the current work.

## Companion tooling

```python
from daeg.studio import TelemetryRecorder, write_dashboard

rec = TelemetryRecorder(optimizer, tier="pro")
rec.record(loss.item())                 # in the loop, after optimizer.step()
write_dashboard(rec.rows, "run.html", tier="pro")   # offline HTML, no network
```

Advanced/legacy surfaces (`AdamWithDAEGModulation`, `DAEGOptimizer`,
`ResonantDAEG`, psyche telemetry) remain available for power users; the
supported v1.0 surface is `Hybrid` and `Pure` above.

## Reproduce every number

```bash
python benchmarks/full_benchmark.py --smoke              # plumbing check, CPU
python benchmarks/full_benchmark.py --datasets cifar100  # main profile
python benchmarks/full_benchmark.py --datasets cifar100 --label-noise 0.2
python benchmarks/split_cifar_continual.py --dataset cifar100
```

Benchmarks stream incremental CSVs and resume via skip-logic — point
`--results-dir` at persistent storage. Full measured record:
`docs/BENCHMARK_REPORT_v1.md`.

## Tests

```bash
python -m pytest -q            # 198 tests
```

## Contact

itorusat@gmail.com
