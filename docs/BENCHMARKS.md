# DAEG — Canonical Benchmarks (the correct tests to run)

The exact runs each claim must come from. Run these, not ad-hoc variants, so
results stay comparable and honest. Every claim in [RESULTS.md](RESULTS.md)
names one of these; every candidate in [CANDIDATES.md](CANDIDATES.md) is waiting
on one.

## Lessons — each one cost us a wrong verdict

Read these before trusting any number. Every one is a real mistake we made.

1. **A blind metric hides the thing you are measuring.** Continual class-IL
   (single head, argmax over all classes) scores old tasks ~0 for EVERY method —
   it cannot see retention. We ran replay/synaptic/resonant verdicts on it for
   weeks. **Retention is judged on Task-IL only.**
2. **A non-monotonic response to a knob = STOP and find the confound. Do not take
   the best number.** The `--replay-batches` sweep gave 8→0.2877, 32→0.2606,
   64→0.3030. Taking rb64 as "replay works, ship 64" would have shipped a number
   driven by a BUG (the sleep phase was burning the new-task CURIOUS snap). A knob
   that doesn't answer monotonically is being driven by something else.
3. **Check whether our own mechanisms fight each other.** `notify_new_task()` and
   `sleep_consolidate` were each correct alone; together the sleep's optimizer
   steps advanced the psyche straight out of the CURIOUS snap the new task was
   supposed to start in. Before judging a mechanism, look at its NEIGHBOURS in the
   loop.
4. **Never judge a mechanism useless from numbers without checking the CONCEPTION
   first.** meta_tuner and Fisher were both declared dead while implemented as
   something other than what was intended (meta_tuner = an lr-scaler instead of a
   self-learned state rhythm; Fisher = a static EWC penalty instead of a
   mutual-touch importance map). The embodiment was wrong, not the idea.
5. **A mechanism must be measured on ITS OWN profile — and starved mechanisms lie.**
   Replay looked dead at buffer 64 (for 90 classes). At a fair buffer it helps.
   Conversely neuroplastic was given its native noise profile, gained nothing, and
   is therefore OUT — that verdict is honest precisely because the profile was right.
6. **Do the arithmetic before spending a run.** We swept replay capacity to 5000;
   only ~1950 batches are ever banked (10 tasks × 195), so 2000 already held
   everything and 5000 was byte-identical. One credit for a guaranteed no-op.
7. **Faster is not automatically better.** Free-flowing states (`--dwell 0/1`) cost
   retention 3/3 seeds. `dwell=2` is a fix for real thrash, not a human affectation.

## Rules that make a run valid
- **Fresh `--results-dir` every run.** Reusing a folder makes the resume-skip
  print stale rows as "results" and compute nothing.
- **`--num-workers 0`** (crash-safe; workers can deadlock the GPU with the HF
  dataset). On a dedicated A100 you may use 4, but then no mid-run interrupts.
- **Determinism is built in** (cudnn pinned in both benches since 2026-07-16) —
  so seed-variance is the optimizer's, not the backend's. Do not disable it.
- **Retention = Task-IL, never class-IL.** The single-head class-IL number is
  blind (old tasks overwritten by the last head). Read `mean_final_acc_ti` /
  `forgetting_ti`, not the plain columns.
- Colab: `!cd /content/daegv3 && git pull -q` first, so you run current code.

## 1. Hard-task accuracy (the PURE-beats-Muon claim)
```
python benchmarks/full_benchmark.py --num-workers 0 --datasets cifar100 \
  --optimizers adam adamw lion muon daeg_hybrid daeg_pure --seeds 42 123 456 \
  --results-dir <fresh>
```
Reads: `finals.csv` (final_acc mean±std). This is the competitive table.

## 2. Honest continual retention (synaptic / replay / resonant verdicts)
```
python benchmarks/split_cifar_continual.py --num-workers 0 --dataset cifar100 \
  --variants adam daeg_full synaptic synaptic_replay resonant --seeds 0 1 2 \
  --results-dir <fresh>
```
Reads: `continual_summary_cifar100.csv` → `mean_final_acc_ti` / `forgetting_ti`
(Task-IL, honest). The plain `mean_final_acc` is kept only for continuity.

## 3. Noise robustness (neuroplastic mode — its native profile)
```
python benchmarks/full_benchmark.py --num-workers 0 --datasets cifar100 \
  --label-noise 0.2 --optimizers adam daeg_hybrid daeg_hybrid_neuro \
  --seeds 42 123 456 --results-dir <fresh>
```
ДО/ПОСЛЕ: `daeg_hybrid` vs `daeg_hybrid_neuro`. The mode is justified only if it
WINS here (it loses on clean data by design).

## 4. Retention mode ДО/ПОСЛЕ on continual (synaptic mode in HYBRID)
```
python benchmarks/split_cifar_continual.py --num-workers 0 --dataset cifar100 \
  --variants adam synaptic --seeds 0 1 2 --results-dir <fresh>
```
(HYBRID synaptic-mode continual variant to be added; today the `synaptic`
mechanism variant is the stand-in. Read Task-IL.)

## 5. Low-data regime (weak-signal sphere)
Add `--data-frac 0.1` to run 1 or 3.

## 6. Big backbone (prove it holds off the toy net)
Single-task: add `--model resnet18` to run 1. Continual retention on a real
backbone (both benches now support it):
```
python benchmarks/split_cifar_continual.py --num-workers 0 --dataset cifar100 \
  --model resnet18 --variants adam daeg_full synaptic --seeds 0 1 2 \
  --results-dir <fresh>
```
Read Task-IL. Confirms the continual verdict isn't a TinyCNN artefact.

## 7. Reproducibility mode (goldbal, regulated sphere)
5 seeds under determinism; the claim is tight seed-variance, not accuracy.

## Health check before trusting any run
`python -m pytest tests/ -q` must be green (145+ at time of write). A red suite
means the code under test is not the code you think you are measuring.
