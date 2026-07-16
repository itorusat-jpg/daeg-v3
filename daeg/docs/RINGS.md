# DAEG — the ring model, tracks, and open conceptions

How we decide what belongs in the product. Numbers live in
[RESULTS.md](../../docs/RESULTS.md); unproven things in
[CANDIDATES.md](../../docs/CANDIDATES.md); how to measure in
[BENCHMARKS.md](../../docs/BENCHMARKS.md).

## The method: breathe from the core outward

Kirill's direction (2026-07-16): the goal is **our own products that replace the
other optimizers for people** — not wrappers around competitors. Work moves from
the centre outward: settle the core, then the ring closest to it, then further.
A mechanism that loses the general metric is **not worthless** — it may be
decisive for a specific field (see [SPHERES.md](SPHERES.md)). Rings are
**migratory**: a strong general helper moves inward; a field-specific one stays out.

| Ring | What lives here | Rule to enter |
|---|---|---|
| **0 — core** | PURE, HYBRID, `states.py` (the self-aware states), `continuum.py`, `psyche.py` | it IS the product |
| **1 — folded into the core** | modes that help generally **in conjunction with the states** | must win its profile AND compose with the psyche |
| **2 — sphere functions** | toggleable modes that solve one field's problem (retention, noise, preservation, reproducibility) | must win THAT field's profile |
| **3 — other spheres / own-model track** | fisher/arbiter (interpretability), embeddings (φ, Stage B), Duality/DualInteraction (philosophy/dialogue), telemetry (monitor product) | inventory, not clutter — see [COMPONENTS.md](COMPONENTS.md) |

**Migration:** a ring-2 layer that strongly helps and complements the states moves
toward ring 1. Field-specific ones stay at 2. "Helps, but in another field" → 3.

**Cancelled (Kirill):** wrappers over Lion/Muon/AdamW (`modulated.py` variants).
We keep them as comparison baselines, never as product. Muon's matrix method is
not grafted into PURE either — that would be a new optimizer, not our product.

## Status of the rings (measured 2026-07-16)

- **Ring 0 ✓ settled:** honest Task-IL metric, determinism, `continuum` locked,
  core mapped ([CORE_MAP.md](CORE_MAP.md)).
- **Ring 1:** `synaptic` **earned it** (2.21× Adam retention on the honest metric).
  `neuroplastic` **did NOT** — zero on its own noise profile, −14pp on clean → it
  stays OFF. The noise field turned out to belong to **plain HYBRID** (+2.4pp over
  Adam), no add-on needed.
- **Ring 2:** replay/sleep helps at a fair buffer; resonant/goldbal unproven.

## Track: LLM fine-tuning via TRL (gated behind the ring-1 verdicts)

**The fit:** TRL is a *trainer* (SFT/DPO/GRPO/PPO post-training loops); we are an
*optimizer*. Every TRL trainer holds an optimizer (AdamW by default) → **HYBRID
drops in as a one-line replacement.** Not competitors — they compose.

**Why it matters:** (1) it is exactly our declared market — not pretraining speed
(Muon owns that) but **fine-tuning stability**, where the world runs on AdamW. We
already have a prior measurement there: DistilBERT/AG-News → parity with Adam at
**5× lower variance**. (2) It is the tool for **Stage A** (a small FinBERT-class
model on financial sentiment via `SFTTrainer`).

**Limits (honest):** only HYBRID fits (PURE is a grad-modulator needing its own
loop). RL methods (GRPO/PPO/DPO) are a **foreign profile** — the psyche was
calibrated on image classification; SFT is the kindred one. LLM runs are expensive.

**Compute (checked 2026-07-16):** HF PRO ($9/mo) is **not** a machine for this —
ZeroGPU gives ~25 min of H200 **per day** and only for Spaces (inference demos),
while we need hours of continuous compute. Colab remains the vehicle; price-compare
Colab Pro+ / RunPod / vast.ai, not HF PRO.

**The test:** HYBRID vs AdamW inside `SFTTrainer` on a small model → measure
**variance/stability** (our claim), not speed.

## Open conception: the machine's native state rhythm (Kirill, 2026-07-16)

States are currently paced by human analogy (`min_dwell=2` in `states.py`, an
anti-thrash guard). But a machine has **no chemical or emotional latency** holding
it in a state — so it may traverse states faster without losing their meaning.
That would be both an optimization and truer to its nature.

Irony found in the code: the psyche currently ticks **per parameter** (N times per
step), i.e. already fast — but *accidentally*, not by design. So the real question
for phase B (see [SPEED.md](SPEED.md)) is not "collapse it for speed" but **find
the machine's own rhythm**.

**Honest caveat, now measured:** `dwell=2` is not an imitation of human sluggishness
— it was a fix for real INIT↔UNCERT thrash. And the measurement agrees: dwell 0/1
**cost** retention (0.1253 vs 0.1393, 3/3 seeds worse); at dwell 0 the core's edge
over Adam vanishes entirely. So faster ≠ better — there is a real
responsiveness↔stability tension. The rhythm is measured, never guessed. The
accuracy-profile question stays open. Knob: `--dwell` in both benches.

## Corrected verdict: meta_tuner (Kirill, 2026-07-16)

Its **real intent** was that the **machine itself measures how it should pass
through states** and finds the rhythm that leads to the best result — a
self-learned rhythm, not our hand-set dwell. What was actually built was an
lr-scaler that jerked on every noisy state transition (−6/−8pp), and it was
declared dead.

That is the **same pattern as Fisher**: judged useless while implemented as
something other than the conception. The idea was not bad — the embodiment was.
So meta_tuner is **not dead, it is not-built-to-spec**. The real version: a meta
loop over the **state rhythm** (dwell / freedom of transitions) as the parameter
the system turns by observed result (loss descent), keeping the best. Build it
carefully (the old one thrashed) and measure it. Ring-1/2 experiment, not a
ring-3 lesson.

**The rule this yields:** never judge a mechanism useless from numbers without
checking it against Kirill's conception first.
