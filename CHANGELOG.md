# Changelog

## 1.0.0 — 2026-07-18 (first product freeze)

Two products, one package. Every capability shipped here won its own
benchmark against honestly configured rivals (canonical LR-tuned Muon,
λ-swept EWC); the full record is docs/BENCHMARK_REPORT_v1.md.

### Added
- `daeg.Hybrid(params, profile=..., total_steps=...)` — the product
  surface for the drop-in Adam replacement. Profiles: `None`,
  `"accuracy"` (warm restarts, 0.6767 @ 5 seeds), `"noisy"` (restarts +
  gradient denoising, 0.5942 @ 20% label noise), `"stream"` (retention,
  1.63× λ-swept EWC, 2.25× Adam on ResNet-18, oracle-free).
- `daeg.Pure(params, total_steps=...)` — the maximum-accuracy engine
  (0.6773 clean CIFAR-100) as a drop-in SGD subclass;
  `opt.step(logits=..., loss=...)`.
- `MeasuredIncompatibilityError`: the accuracy/stream combination is
  banned at construction — measured to break retention (0.2445 vs
  0.3041 Task-IL, 3/3 seeds).
- Warm-restart engine (`RhythmRestart`, phi cadence) and psyche-triggered
  variant (`BoredScheduler` — experimental, ties the timer).
- Peak-GPU-memory column in benchmark finals; v7 shadow telemetry
  (trigger frequencies for future states, observability only).
- 198 tests (from 94 in 2.x), including dead-knob contract tests for
  every benchmark flag and the measured-law ban.

### Changed
- Version scheme resets to product 1.0.0 (research line was 2.x).
- README rewritten around the two-product surface with current numbers;
  superseded 2.x claims (blind-metric retention "+53%", cifar10-only
  stability "5×") removed or honest-sized.

### Known limits (stated, not hidden)
- Easy tasks (CIFAR-10-class): parity with Adam, not gains.
- Numbers are research-benchmark scale (CIFAR/SmallCNN/ResNet-18);
  domain validation (finance fraud stream) is the next milestone.
