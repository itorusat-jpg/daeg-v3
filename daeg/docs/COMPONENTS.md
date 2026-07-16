# DAEG — Components catalog (no dead weight, only unused parts)

Kirill's principle: there is no dead code, only information not yet used —
a Lego box. This catalogs the modules that are NOT in the shipped product path,
what each actually is, and the direction it can serve. Nothing here is deleted;
it is inventory for rings 1-3 and the own-model track.

| Module | What it actually is | Direction (which ring / track) |
|---|---|---|
| `_engine.py` | numpy mirror of the PURE pipeline (`DAEGPort.modulate`, per-param). 567 lines, no live import. | **Reference / ground truth.** The equivalence tests (`test_fast_engine`, `test_pure_phipi`) check the fast paths against it. Source of truth for the Phase-B GPU port. Teaching model of the full math. |
| `_fast_engine.py` | vectorised numpy engine — whole pipeline in ONE flat-array call (`FastDAEGEngine`). | **Speed Phase B prototype.** Proves the one-pass design (~20×). Needs a torch/GPU (`_foreach_*`) port + Colab re-validation (global vs per-param norm changes behaviour). |
| `embeddings.py` | `PhiEmbedding` — Zeckendorf φ-decay positional coding (fractal coordinate system for integers). Vestigial. | **Own-model track (Stage B).** Seed for the ΦΠ/Zeckendorf embeddings of a bespoke small transformer. Not an optimizer piece. |
| `telemetry.py` | `TelemetryCallback` — framework-agnostic per-step logger of DAEG state (alpha/beta/state/g_daeg). Superseded by `daeg/studio/telemetry.py`. | **Observability product** ("training-health monitor"): is my run healthy / stuck / overconfident — sellable independent of the optimizer. |
| `meta_tuner.py` | `MetaAutoTuner` — as built, an lr-scaler that reacted to state transitions (cost −6/−8pp, off everywhere). | **REFRAMED (Kirill 2026-07-16):** its real intent = the machine self-learns its own STATE RHYTHM (dwell / freedom of transitions) under observed result. Rebuild as a rhythm-tuner (ring 1/2), not delete. The old lr-scaler was the wrong implementation, not the wrong idea (same lesson as Fisher). |
| `resonant.py` | `ResonantDAEG` — full resonant optimizer; near-zero forgetting via strong preservation (`preserve=True`). | **Ring 2/3 sphere mode:** "maximum preservation" for regulated domains (med devices, avionics, finance compliance) where zero-regression is the requirement — its over-conservatism is a FEATURE there. |
| `resonant_pure.py` | `ResonantDAEGPure` — resonant as a pure grad-modulator variant (parity with the PURE architecture). | Same sphere as above; the modulator-shaped variant. Keep both, document which is which so they don't drift. |
| `oscillators.generate_phi_frequencies` | module-level duplicate of the in-class freq generator. | Minor: fold into the class or drop when touched (not urgent). |

## Live core (NOT components — for contrast, do not "reuse elsewhere")
`core.py` (PURE), `hybrid.py` (HYBRID), `states.py` (psyche), `continuum.py`,
`psyche.py`, `logic.py` (PhiLogic membrane — used in the hot path),
`metrics.py`, `memory.py`, `oscillators.PhiOscillator`, `synaptic.py`,
`neuroplastic.py`, `replay.py`, `rhythm.py`, `modulated.py`, `fisher.py`.

## Rule
A component leaves this box only when a proof run (see `BENCHMARKS.md`) shows it
helps on its sphere's profile — then it becomes a named mode (ring 1/2) or a
separate product. Until then it stays inventory, not clutter.
