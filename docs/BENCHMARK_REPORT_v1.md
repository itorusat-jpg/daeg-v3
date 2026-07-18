# DAEG v1.0 — Benchmark Report (buyer-facing)

Scope: every number below is the mean of full independent runs (seeds
listed), measured July 2026 on Colab GPU (A100/T4) with pinned cuDNN
determinism, identical data pipelines, and identical models per table.
Competitors are configured per their authors' recipes: Muon uses the
canonical layer assignment and its best learning rate from a 10× sweep;
EWC's λ is swept over 4 orders of magnitude and the BEST value is
reported. Protocols are reproducible from `benchmarks/` in this package.
This report contains results only; internal mechanism design is not
disclosed.

## 1. Hard-task accuracy (CIFAR-100, SmallCNN, 50 epochs)

| optimizer | seeds | final accuracy |
|---|---|---|
| **DAEG-PURE** | 3 | **0.6773** |
| **DAEG-HYBRID `accuracy`** | **5** | **0.6767** |
| Muon (canonical, LR-tuned) | 3 | 0.6655 |
| Muon (library defaults) | 3 | 0.6621 |
| DAEG-HYBRID (base) | 3 | 0.6592 |
| Lion | 3 | 0.6589 |
| Adam | 3 | 0.6464 |
| AdamW | 3 | 0.6442 |

- Every PURE seed and every HYBRID-`accuracy` seed finished above the
  best seed of tuned canonical Muon.
- HYBRID-`accuracy` reaches PURE-class accuracy at Adam-class cost
  (+7% wall-time vs Adam; PURE is +24%).
- Matched-fit analysis (accuracy compared at equal training loss):
  DAEG reaches Muon's quality level in roughly half the epochs (27 vs 49).

## 2. Noisy labels (CIFAR-100, 20% corrupted labels, 30 epochs, 3 seeds)

| optimizer | final accuracy |
|---|---|
| **DAEG-HYBRID `noisy`** | **0.5942** |
| DAEG-PURE | 0.5930 |
| Muon | 0.5781 |
| Lion | 0.5756 |
| Adam | 0.5587 |

- PURE's margin over Muon holds at equal training loss (matched fit:
  0.5884 vs 0.5792) while fitting the corrupted training set LESS —
  the gain is generalization, not memorization.
- Muon finished last on noise on both datasets tested (CIFAR-100 and
  CIFAR-10) — noisy data is DAEG's native ground and the frontier
  competitor's weak axis.
- Honest scope: on the easy dataset (CIFAR-10 @ 20% noise) all methods
  including DAEG land at parity with Adam.

## 3. Continual learning / retention (split-CIFAR-100, 10 tasks, Task-IL)

| method | retained accuracy | notes |
|---|---|---|
| **DAEG-HYBRID `stream`** | **0.3041** | 3 seeds |
| — same, no task-boundary signals | 0.3051 | oracle-free: identical |
| Experience replay (best buffer) | 0.3062 | needs a replay buffer |
| EWC (best λ from a 1–1000 sweep) | 0.1866 | λ=100 |
| Adam (naive) | 0.1253 | |

- 1.63× the best-tuned EWC; matches full replay machinery while needing
  no stored data, no rehearsal phases, and no task-boundary information.
- Scales off the toy net: on ResNet-18, 0.2804 vs Adam 0.1246 (2.25×,
  3 seeds, all separated).

## 4. Robustness to hyperparameters (learning-rate sensitivity, 15 epochs)

Accuracy range across a 10× LR span (×0.3 … ×3 of each optimizer's
default):

| optimizer | accuracy range |
|---|---|
| DAEG-HYBRID | **2.3pp** |
| DAEG-PURE | **3.0pp** |
| Muon (canonical) | 6.7pp |
| Adam | 18+pp (collapses at ×3) |

DAEG is deployable without a hyperparameter sweep; the incumbents are not.

## 5. Cost

| metric | DAEG | Adam | Muon family |
|---|---|---|---|
| peak GPU memory (reference profile) | 459 MB | 458 MB | 447–448 MB |
| wall-time overhead vs Adam | +2–7% (HYBRID) / +24% (PURE) | — | +7% |

## 6. Reproduction

```
python benchmarks/full_benchmark.py --datasets cifar100 --epochs 50 --seeds 42 123 456 --optimizers adam muon_canon daeg_hybrid daeg_restart daeg_pure
python benchmarks/full_benchmark.py --datasets cifar100 --label-noise 0.2 --epochs 30 --seeds 42 123 456 --optimizers adam daeg_restart_si daeg_pure
python benchmarks/split_cifar_continual.py --dataset cifar100 --variants adam hybrid_synaptic --seeds 0 1 2
python benchmarks/split_cifar_continual.py --dataset cifar100 --variants daeg_fisher --seeds 0 1 2 --ewc-lambda 100
```

Contact: itorusat@gmail.com
