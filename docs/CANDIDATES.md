# DAEG — Candidates (built, NOT yet proven on their profile)

Everything here is wired and unit-tested (the code runs, contracts hold) but has
NO scale verdict on its native profile yet. Nothing promotes to a product claim
in [RESULTS.md](RESULTS.md) until it wins the run named in its "proof" row. Rule:
profile-first — a mechanism is judged only on the task it is FOR, honest metric.

Ring model: 0 = core (pure/hybrid + states) · 1 = folded into core, helps
generally in conjunction with states · 2 = toggleable sphere function · 3 =
other-sphere / own-model track. A ring-2 that proves broadly useful migrates in.

## Ring 1 — modes folded into HYBRID (opt-in, state-aware, OFF = unchanged product)

| Candidate | What it is | Sphere / profile | Proof run (must win) | Status |
|---|---|---|---|---|
| `neuroplastic=True` | grad denoise + novelty amplify, state-gated | noisy / weak-signal (medicine, defense sensors) | `--label-noise 0.2` ДО/ПОСЛЕ vs plain hybrid | ❌ **RAN 2026-07-16 — FAILED its own profile.** 0.5824 vs 0.5830 plain hybrid (seeds mixed) = zero gain; −14pp on clean. **Stays OFF.** Last check: per-term (below) |
| `daeg_hybrid_neuro_si` / `_sur` | the two terms ALONE | noise | `--label-noise 0.2` | UNRUN — hypothesis from the mechanism: self_inhibition DAMPS while surround AMPLIFIES, so they may be CANCELLING; alone one may win. Closes the psilocybin question either way |
| `synaptic=True` (HYBRID's own mode) | tag-and-capture retention pull | continual / learn-without-forgetting | continual **Task-IL** ДО/ПОСЛЕ (`hybrid` vs `hybrid_synaptic` variants) | ✅ **RAN 2026-07-16 — 0.3041**, ties the FULL replay machinery (rb64 0.3062) with no buffer/sleep. **New retention champion / product pick** (RESULTS §0c). Remaining gates: `--no-task-signal` oracle test + honest EWC (`--ewc-lambda` sweep) — code for both landed 2026-07-17 |
| both modes | compose | mixed | both profiles | UNRUN (low priority — neuro half is dead) |

## Mechanisms awaiting an HONEST re-measure (old verdict was on a blind ruler)

**✓ ALL RE-MEASURED 2026-07-16 — verdicts in [RESULTS.md](RESULTS.md) §0b.**

| Candidate | Old (blind class-IL) claim | Honest Task-IL verdict | Status |
|---|---|---|---|
| synaptic mechanism | "2.18× retention" | **0.2770 = 2.21× Adam, 2.0× daeg_full**, every seed | ✅ **PROVEN** → promoted to RESULTS §0b |
| replay / sleep | "no gain" (RETRACTED) | buffer 64 → 0.2717 (starved); **2000 → 0.2877, +1.07pp over synaptic, 3/3 seeds**. Ceiling: only ~1950 batches are ever banked, so 2000 = "everything" | ✅ **HELPS, at a fair buffer.** Ring-2 sphere function (stream retention). Remaining lever: `--replay-batches` (8 → sweep) |
| resonant | "zero forgetting" | 0.1404 — barely above Adam (0.1253), far below synaptic | ❌ not a retention champion; its only case stays zero-regression (regulated), unproven |
| daeg_full (core) | "retention champion +53%" | 0.1393 = **only +1.4pp over Adam** | ❌ **SUPERSEDED** — the core is NOT the retention source; synaptic is |
| state rhythm (`--dwell`) | — (new) | dwell 2 → 0.1393; dwell 0/1 → 0.1253, 3/3 worse | ❌ faster flow COSTS retention; dwell earns its keep. Accuracy-profile question still open |

## Ring 2/3 — sphere functions & open items

| Candidate | Sphere | Proof run | Status |
|---|---|---|---|
| neuroplastic per-term (self_inhib / surround / top_down / plasticity) | isolate which term helps on noise | `--label-noise` per-term | UNRUN |
| goldbal `reproducible=True` | regulated / science (tight variance) | 5-seed under determinism | UNRUN |
| resonant preservation mode | regulated (med devices, avionics) | zero-regression continual | mechanism exists, sphere unproven |
| synaptic on ResNet-18 continual | prove retention on a real backbone (now TinyCNN-only) | `--model resnet18` continual | UNRUN — code lever landed (`--model resnet18`), probe pending |
| `daeg_restart` (RhythmRestart) | anti-plateau: REAL SGDR-style rollback on a φ cadence (Kirill's "два вперёд, один назад"; `daeg_rhythm`'s ±10% wobble is NOT it and is not run) | clean 50 ep (plateau profile) | UNRUN — code landed 2026-07-17, tests green |
| `daeg_suspicion` | low resonance w/o collapse → re-check in motion (FOOL keeps the earned fall) | **clean only** — П0 probe 2026-07-17: clean 3ep = SUSPICION 13 / FOOL 18 (split works: suspicion takes the not-yet-failing case, FOOL keeps earned falls); noise 3ep = **0 of both** (psyche sits in INIT 33%, never reaches the confident states falls come from → trigger does not arise on noise) | PROBED ✅ — full run: clean 50 ep × 3 seeds (П5); noise run cancelled, ~10 credits saved |
| `muon_canon` baseline | fairness: canonical Muon (hidden→Muon, first+head+1D→AdamW) | П2 LR sweep, then full | UNRUN — until it runs, "beats Muon" stays unclaimed |
| PURE mode integration | architecture: PURE is a grad-modulator, not an optimizer → modes fold at loop level, not in-step | decide after ring-1 numbers | OPEN decision |
| DAEG-wrap-of-Lion/Muon (`modulated.py`) | — | — | SHELVED (Kirill: no wrappers on others) |

## DeepSeek trio (assessed, no new optimizer test)
- Holistic → frame for the premium "all modes" product; the assembly test is
  already `omnis`. Duality → weaker single-anchor synaptic (beaten); concept
  for the own-model / dialog track. DualInteraction → the cut arbiter pattern;
  concept only.
