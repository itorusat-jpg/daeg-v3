# DAEG — Spheres map (which mechanism serves which field)

A mechanism that doesn't win the general accuracy metric can still be decisive
for a specific field. This maps each mechanism to the sphere it serves and the
profile that proves it. Ring placement follows the MEASURED result, never the
story. Test-status: see [CANDIDATES.md](../../docs/CANDIDATES.md); proven numbers:
[RESULTS.md](../../docs/RESULTS.md).

## The optimizer market (verified 2026-07, not from memory)

| Optimizer | Where it is actually used | Our relation |
|---|---|---|
| **Adam / AdamW** | THE world default: transformers/LLM, fine-tuning, NLP, general DL, RL, GAN. The largest market by far | **HYBRID's zone** — "Adam + self-aware states". Biggest market |
| **SGD + momentum** | Classic vision classification (ResNet/ImageNet); generalises well | **PURE's zone** |
| **Muon** | NEW: in PyTorch core since 2.9 (`torch.optim.Muon`). Frontier LLM pretraining: ~2× cheaper, ~2/3 of Adam's steps, −33% optimizer memory. Kimi K2, GLM-4.5, Moonlight. Variants NorMuon/AdaMuon/Dion | **TWO AXES** — see below |
| **Lion / Adam-mini / GaLore** | Memory-efficient, large vision/LLM | Comparison baselines |
| **Adafactor / LAMB** | Memory-bound, large-batch (T5) | Not our field |

## Positioning (two axes vs the market)
- **Speed / cost of LLM pretraining** — Muon owns this (PyTorch-core, ~2× cheaper).
  We do NOT compete here.
- **Accuracy on hard tasks** — PURE owns this: measured 0.6773 > Muon 0.6621, every
  seed (at +24% wall-time). Plus the moat no incumbent has: **self-aware states +
  low variance + toggleable sphere modes**. The huge applied market (fine-tune,
  non-frontier DL) runs on Adam/AdamW and suffers from forgetting, dirty data,
  non-reproducibility — that is our ground.
- **HYBRID = Adam's speed (+2–3% overhead) with better-than-Adam accuracy**
  (+1.3pp clean, **+2.4pp on dirty labels**); −0.3pp behind Muon on clean.
  Whether our noise win holds against Muon/Lion is the open question being measured.

## Core (all fields)
- **PURE** — hard-task accuracy (vision / difficult classification). Slower.
- **HYBRID** — drop-in Adam with lower variance + awareness. Largest market.
- **States/psyche + Continuum** — adaptivity & stability everywhere.

## Sphere modes (toggle on for the field that needs them)

| Mode | Field / who needs it | Why it fits | Proof profile |
|---|---|---|---|
| **synaptic** (retention) | Medicine (models updated on new patient cohorts), defense (adapt to new threats), personal assistants (learn a user), robotics/edge | learn new without forgetting old — redundancy memory, never a freeze | continual **Task-IL** |
| **neuroplastic** (noise) | Medical imaging (noisy annotation), defense sensors (low SNR, faint signal), remote sensing, any dirty-label data | denoise weak gradients + amplify genuine novelty (weak-signal detection). Confirmed −14pp on CLEAN data → strictly a noisy-field toggle | `--label-noise`, `--data-frac` |
| **replay / sleep** (stream retention) | Finance / news drift (Kirill's Stage-A sentiment), MLOps continual retraining | rehearse the past so a data stream doesn't erase it | continual stream, Task-IL |
| **resonant** (max preservation) | Regulated: medical devices, avionics / defense certification, finance compliance | zero-regression guarantee — over-conservatism is the FEATURE here | zero-regression continual |
| **goldbal** (reproducibility) | Clinical ML, defense procurement, scientific reproducibility | tight seed-variance — same run, same result | variance under determinism, 5 seeds |
| **rhythm-tuner** (self-paced states) | Non-experts / any field wanting the machine to self-optimize | the machine learns its own state rhythm (no chemical latency → can go faster if meaning holds) | dwell sweep under result |

## Fields → recommended stack (once proven)
- **Medicine:** HYBRID + synaptic (+ neuroplastic if imaging is noisy) + resonant for certified models.
- **Defense:** neuroplastic (faint signal / jamming) + synaptic (new threats) + goldbal (procurement reproducibility).
- **Finance / markets (Stage-A):** replay/sleep (drift) + goldbal (auditability).
- **General applied / fine-tune (biggest):** HYBRID default; PURE for the hard cases.

## Gaming & graphics (analyzed 2026-07-17, hypotheses until their profile runs)

| Application | Structure of the task | Our fit | Status |
|---|---|---|---|
| **Anti-cheat** | new cheats = drift w/o boundaries; old cheats must stay caught; labels noisy (report-based bans) | synaptic + noise — literally the fraud profile | **rides the finance validation for free** — one run, two industries |
| Game AI / RL (NPC, bots) | notorious seed instability + LR fragility (reproducibility crisis) | stability 5× + out-of-the-box 2-3pp LR spread | hypothesis — needs one cheap RL probe; NEVER measured on RL |
| Player-stream models (matchmaking, churn, recs) | meta shifts with patches = drift; old cohorts must not be forgotten | stream/synaptic | hypothesis, same profile as fraud |
| Neural rendering (NeRF/3DGS, upscalers) | per-scene optimization runs; convergence time = render-farm money | restart (plateau escape) + "2× faster to the level" | hypothesis — needs a NeRF-profile probe |
| Path-tracing denoisers | trained on noisy pairs natively | si noise mode | hypothesis |
| Generative assets / fine-tunes | Adam market | HYBRID drop-in | covered by core claims |

Other unmapped real fields with the same measured structures: retail/streaming
recommenders (drift+retention), industrial IoT / predictive maintenance (weak
noisy sensor signal — si), telecom anomaly detection (stream drift, same shape
as anti-cheat), ASR dialect fine-tuning without forgetting the base language
(synaptic verbatim).

## Discipline
No mode ships to a field until it wins that field's profile on the honest metric.
The map is the hypothesis; the proof run is the verdict.
