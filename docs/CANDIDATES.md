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
| `neuroplastic=True` | grad denoise + novelty amplify, state-gated | noisy / weak-signal (medicine, defense sensors) | `--label-noise 0.2` ДО/ПОСЛЕ vs plain hybrid | UNRUN. Baseline known: on CLEAN data it LOSES −14pp, so it MUST win on noise to justify the mode |
| `synaptic=True` | tag-and-capture retention pull | continual / learn-without-forgetting | continual **Task-IL** ДО/ПОСЛЕ | UNRUN |
| both modes | compose | mixed | both profiles | UNRUN |

## Mechanisms awaiting an HONEST re-measure (old verdict was on a blind ruler)

| Candidate | Old (blind class-IL) claim | Honest re-measure | Status |
|---|---|---|---|
| synaptic mechanism | "2.18× retention" | continual **Task-IL** (added 2026-07-16) | must re-run; old number invalid as retention |
| replay / sleep | "no gain" (RETRACTED) | Task-IL **and** a fair buffer (was 64 for 90 classes; sweep 256/512/2000) | UNRUN — was double-handicapped |
| resonant | "zero forgetting" | Task-IL; and its real sphere is zero-regression (regulated) | re-run |
| daeg_full / fisher continual | "retention champion / no gain" | Task-IL | re-run |

## Ring 2/3 — sphere functions & open items

| Candidate | Sphere | Proof run | Status |
|---|---|---|---|
| neuroplastic per-term (self_inhib / surround / top_down / plasticity) | isolate which term helps on noise | `--label-noise` per-term | UNRUN |
| goldbal `reproducible=True` | regulated / science (tight variance) | 5-seed under determinism | UNRUN |
| resonant preservation mode | regulated (med devices, avionics) | zero-regression continual | mechanism exists, sphere unproven |
| synaptic on ResNet-18 continual | prove retention on a real backbone (now TinyCNN-only) | `--model resnet18` continual | UNRUN — code lever missing in split_cifar |
| PURE mode integration | architecture: PURE is a grad-modulator, not an optimizer → modes fold at loop level, not in-step | decide after ring-1 numbers | OPEN decision |
| DAEG-wrap-of-Lion/Muon (`modulated.py`) | — | — | SHELVED (Kirill: no wrappers on others) |

## DeepSeek trio (assessed, no new optimizer test)
- Holistic → frame for the premium "all modes" product; the assembly test is
  already `omnis`. Duality → weaker single-anchor synaptic (beaten); concept
  for the own-model / dialog track. DualInteraction → the cut arbiter pattern;
  concept only.
