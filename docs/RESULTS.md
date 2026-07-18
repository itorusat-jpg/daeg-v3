# DAEG — Measured Results (source of truth)

Internal master record of every benchmark. Public materials derive from
this file through the IP filter (no mechanism structure, no ablation
attribution). All runs: Colab T4, seeds 42/123/456 (main) or 0-4
(continual), incremental CSVs on Drive. Dates: 2026-07-03 … 2026-07-05.
Package state: v2.2.0.dev0 (post meta-tuner fix, use_meta_tuner=False
everywhere unless stated).

Companion files: [CANDIDATES.md](CANDIDATES.md) (built-but-unproven, awaiting
their profile run) and [BENCHMARKS.md](BENCHMARKS.md) (the canonical runs —
the exact commands each claim must come from). Only PROVEN numbers live here.

## 0. UPDATE 2026-07-16 — VERDICT run (v4/daeg-v3) + honest-metric correction

New measured facts (Colab, clean CIFAR-100, SmallCNN, 50 ep, seeds 42/123/456):

| final acc, mean | CIFAR-100 |
|---|---|
| **DAEG_PURE** | **0.6773** (0.6829 / 0.6748 / 0.6741) |
| Muon (2024, now `torch.optim.Muon`) | 0.6621 |
| DAEG_HYBRID | 0.6592 |
| Lion | 0.6589 |
| Adam | 0.6464 |
| AdamW | 0.6442 |

- **PURE beats Muon by +1.5pp, every PURE seed above every Muon seed.** Muon is
  the current frontier optimizer (PyTorch-core since 2.9, ~2× cheaper LLM
  pretraining). Positioning: Muon owns the SPEED axis, PURE owns the ACCURACY
  axis on hard tasks (~1.24× Muon wall-time here). Strongest competitive fact.
- neuroplastic (all 4 bio grad terms ON, **CLEAN** data) = 0.50–0.53, **−14pp
  below baselines.** Not a failure — proof that noise-robustness belongs to a
  toggleable NOISY-data mode (ring 2), never an always-on default.
- ResNet-18 block (pure/hybrid regression check) still running at time of write.

**CORRECTION to §2 (continual):** those retention numbers were measured with the
single-head **class-IL** metric, which is BLIND to real retention (old tasks are
overwritten by the last task's head → ~0 for everyone). An honest **Task-IL**
metric was added 2026-07-16 — see §0b for the RE-MEASURED verdicts, which
**overturn §2's attribution**. Determinism (cudnn) was also OFF in all runs →
variance figures include backend noise; now pinned, pending re-measure.

## 0b. RE-MEASURED 2026-07-16 on the HONEST metric (Task-IL) — supersedes §2/§3

### Retention (split-CIFAR-100, 10 tasks, 3 seeds, `mean_final_acc_ti`)

| variant | seeds | mean |
|---|---|---|
| **synaptic** | 0.2730 / 0.2716 / 0.2863 | **0.2770** |
| synaptic_replay (buffer 2000) | 0.2821 / 0.2830 / 0.2980 | **0.2877** |
| resonant | 0.1327 / 0.1370 / 0.1514 | 0.1404 |
| daeg_full (core) | 0.1315 / 0.1434 / 0.1430 | 0.1393 |
| Adam | 0.1000 / 0.1325 / 0.1435 | 0.1253 |

- **synaptic = 2.21× Adam and 2.0× daeg_full**, every seed above every seed of
  both. Retention is REAL and it belongs to **synaptic — not to the DAEG core**.
- **§2 SUPERSEDED:** "daeg_full = retention champion, +53% over Adam" (CIFAR-10,
  class-IL) does NOT replicate: the core gives only +1.4pp over Adam here.
- **replay was STARVED, not broken.** Buffer 64 → 0.2717 (worse than plain
  synaptic); 256 → 0.2783; 512 → 0.2787; **2000 → 0.2877** (+1.07pp over
  synaptic, 3/3 seeds). Ceiling reached: capacity 5000 gives byte-identical
  numbers because only ~1950 batches are ever banked (10 tasks × 195) — at 2000
  the buffer already holds EVERYTHING. Remaining lever is `--replay-batches` (8).
- **State rhythm:** daeg_full at dwell 2 → 0.1393; at dwell 0 and 1 → 0.1253
  (3/3 seeds worse). Faster state flow COSTS retention; the anti-thrash dwell
  earns its keep. (dwell 0≡1 by construction: the counter hits 1 before the check.)

**Sleep-depth sweep (`--replay-batches`) — VOIDED by a bug we found through it.**
Results were non-monotonic (8 → 0.2877, 32 → 0.2606, 64 → 0.3030), systematic per
seed. Cause: the task loop snapped the psyche to CURIOUS and only THEN ran the
sleep, whose optimizer steps advanced the state machine straight back out — so
`--replay-batches` silently controlled which state the new task began in. The sweep
measured a state lottery, not rehearsal depth. **rb64 = 0.3030 is NOT claimed.**
Fixed in `bd74c2f` (sleep runs first — it belongs to the boundary; the CURIOUS snap
fires when the new task genuinely begins); sweep to be re-run clean. The capacity
verdict above STANDS — all of it ran at n_batches=8, so the confound was constant.

### Label noise (CIFAR-100, 20% corrupted, 30 ep, 3 seeds) — §3 OVERTURNED

| optimizer | seeds | mean | time |
|---|---|---|---|
| **DAEG_HYBRID** | 0.5919 / 0.5773 / 0.5797 | **0.5830** | 1370s |
| DAEG_HYBRID + neuro mode | 0.5775 / 0.5847 / 0.5850 | 0.5824 | 1455s |
| Adam | 0.5623 / 0.5424 / 0.5715 | 0.5587 | 1327s |

- **HYBRID beats Adam by +2.4pp on dirty labels**; the worst HYBRID seed (0.5773)
  is above the best Adam seed (0.5715) — clean separation.
- **§3 OVERTURNED:** "label noise: parity, slogan retired" was measured on
  CIFAR-10. On CIFAR-100 @ 20% noise HYBRID wins decisively → **the "better on
  dirty data" claim is REINSTATED, and it belongs to plain HYBRID — no add-on.**
- **neuro mode earns nothing on its OWN native profile** (0.5824 ≈ 0.5830, seeds
  mixed). −14pp on clean + zero on noise → stays OFF. (Its seed-spread is tighter
  — 0.0035 vs 0.0064 — but 3 seeds is too few to claim variance; not claimed.)

### Product shape (measured, both axes)
- **HYBRID = Adam's speed + better-than-Adam accuracy.** Overhead +2–3%
  (2124s vs 2089s clean; 1370s vs 1327s noisy) — it is Adam plus one scalar.
  Accuracy +1.3pp clean, **+2.4pp noisy**. Caveat: −0.3pp behind Muon on clean.
- **PURE = maximum accuracy** (0.6773 > Muon 0.6621, every seed) at **+24%** time.
- Muon costs +7% time and is UNTESTED on noise — the open question.

## 0c. UPDATE 2026-07-17 — noise field, retention champion, gen-gap analysis

### Noise field completed (CIFAR-100 @ 20% noise, 30 ep, 3 seeds, `daeg_s4/noise_field`)

| optimizer | mean | final train_loss |
|---|---|---|
| **DAEG_PURE** | **0.5930** | 2.1423 |
| Muon | 0.5781 | 2.0724 |
| Lion | 0.5756 | 2.2299 |

Closes §0b's open question: **Muon tested on noise — PURE beats it by +1.5pp**,
same margin as clean. PURE leads BOTH profiles over the whole 2023–24 frontier.
(Caveat below: our Muon config is non-canonical.)

### Clean sleep-depth sweep (post-`bd74c2f` re-run) + new retention champion

- Sweep re-ran clean: rb8 → 0.2805, rb32 → 0.2726, rb64 → **0.3062**. The shape
  did NOT change → **my §0b causal diagnosis was WRONG** (the state-lottery bug
  was real but was not the cause). Honest read: rb8/rb32 seed-ranges overlap
  (= noise), rb64 stands apart (= a real rehearsal-depth threshold).
- **hybrid_synaptic → 0.3041**, statistically tied with rb64's 0.3062 — the
  full replay machinery (buffer + sleep + boundary oracle) adds NOTHING over
  the simple mode. **Product pick: hybrid_synaptic** (no buffer, no sleep; its
  pull is step-counter gated, not boundary gated). Pending the `--no-task-signal`
  oracle test before it's claimed product-ready.

### Generalization analysis (`analyze_gap.py`, from already-paid epochs.csv)

Matched-fit readout: test_acc at the same train_loss for everyone — separates
"generalizes better" from "merely fits harder". (Method caveat learned: exclude
dead variants or the WORST learner sets the comparison level.)

- **PURE / noise: the win is REAL generalization.** At train_loss≈2.217: pure
  0.5884 > muon 0.5792 > lion 0.5763 — and pure fits the train set LESS than
  Muon while testing higher. Strongest claim we own.
- **PURE / clean: the win is SPEED, not generalization.** At train_loss≈0.740:
  muon 0.6659 (epoch 49) ≈ pure 0.6647 (epoch **27**) — a tie in quality, but
  PURE arrives ~2× sooner, then keeps improving (final 0.6773). Final +1.5pp is
  mostly deeper fitting (benign: test acc keeps rising; pure's final train_loss
  0.3729 is half everyone else's — a regularization-rebuttal risk to watch).
- **HYBRID's noise win is mostly fitting**: +2.4pp final shrinks to +0.3pp at
  matched fit (inside seed spread). Its honest product claim is cost/finish
  ("Adam's price, higher finish"), NOT generalization. PURE and HYBRID are
  different products on different axes.

### Honest EWC baseline (λ-swept) — retention now beats the FIELD (2026-07-17)

split-CIFAR-100, 10 tasks, seeds 0-2, `mean_final_acc_ti` (`daeg_s5/ewc100_*`):

| EWC λ | 1 | 10 | **100** | 1000 |
|---|---|---|---|---|
| mean | 0.1382 | 0.1740 | **0.1866 (peak)** | 0.1623 (over-tightened) |

- The λ-curve is a proper dome → the sweep is closed; **best honest EWC = 0.1866.**
- **hybrid_synaptic 0.3041 = 1.63× the best EWC** (every seed above every seed),
  with EWC's main hyperparameter swept and ours at defaults. The retention claim
  is now vs the field's standard mechanism, not vs naive Adam (which was 0.1253;
  EWC λ=100 = 1.49× Adam, i.e. the baseline itself works honestly).
- **Found via this sweep**: λ was silently absent from `FisherMemory.get_penalty`
  (λ=1/10/100 returned byte-identical results under determinism). Fixed 2026-07-17;
  default λ=1 is bit-identical to old behavior, so all historical daeg_fisher/
  arbiter/breath/omnis numbers remain valid — now labeled "λ≡1". Their old verdict
  "Fisher earns no retention" was measured at one arbitrary pull strength; at
  λ=100 the same mechanism earns +6.1pp over Adam.

### Oracle test PASSED — retention needs no task boundaries (2026-07-17)

`--no-task-signal` (skip `notify_new_task`), same profile, seeds 0-2
(`daeg_s5/no_oracle`): **0.3051 vs 0.3041 with the signal** — identical within
noise. The pull is step-counter gated; the boundary signal only snapped the
psyche to CURIOUS, which turns out to be cosmetic for retention.

**Product claim COMPLETE: hybrid_synaptic retains 1.63× a λ-swept EWC with no
buffer, no sleep, and no task-boundary signals of any kind — stream-ready.**
Remaining scale-up (not gates): ResNet backbone, seeds 3-4.

### Big session 2026-07-17 (daeg_s5) — claim-hardening results

**Claim #1 SURVIVED its own attack.** Canonical Muon (author's layer recipe) at
its swept-best LR (×0.3), 50 ep × 3 seeds: **0.6655** (0.6623/0.6654/0.6689) vs
PURE 0.6773 — every PURE seed above every Muon seed. Margin narrowed 1.5→1.2pp
but stands vs a fully-fed opponent. (muon_canon tuned > legacy muon 0.6621.)

**Out-of-the-box claim PROVEN (15-ep LR sweep ×0.3/×1/×3, seed 42):** accuracy
range across LR: hybrid **2.3pp** (best at its default ×1), pure **3.0pp** (mildly
prefers ×0.3) vs muon_canon **6.7pp**, adam **≥18pp** (0.5863→0.4043 at ×3).
Fixed en route: --lr-mult was a dead knob for every daeg_* variant (dead-knob #3);
Muon's auxiliary adam_lr deliberately stays at its default (favors the competitor).

**Memory (Д4) CLOSED:** peak GPU pure/hybrid 459MB = adam 458MB; muon family
447-448MB (−2.4%). Our memory cost over Adam is zero; Muon's saving is marginal
here (activations dominate). Muon's axis confirmed: early speed (3-ep probe:
muon_canon 0.53 vs our 0.35).

**Second dataset (cifar10 @ 20% noise, 30 ep × 3 seeds):** adam 0.8489 ≈ pure
0.8481 ≈ hybrid 0.8455 > muon_canon 0.8410. Honest scope for claim #2: "better
on dirty data" is a HARD-task property (cifar100); easy tasks give parity —
matches our own old cifar10 history. Two extras: **Muon is last on noise on both
datasets** (a repeatable weakness of the frontier competitor), and **pure's seed
spread is 5× tighter than Adam's** (0.0026 vs 0.0134) — stability as its own
emerging claim (regulated spheres).

**Retention scales to a real backbone (ResNet-18, split-CIFAR-100, Task-IL):**
hybrid_synaptic **0.2804** (0.2736/0.2973/0.2704) vs adam 0.1246 = **2.25×**,
all seeds separated. The "toy-net-only" caveat on claim #4 is closed
(TinyCNN gave 2.43×; the mechanism transfers nearly 1:1).

### daeg_restart — Kirill's rollback conception WINS (2026-07-17, daeg_s5)

HYBRID + RhythmRestart (SGDR-style warm restarts on a φ cadence — the real
"два вперёд, один назад"), clean CIFAR-100, 50 ep × 3 seeds:

| seed | hybrid | muon_canon | **daeg_restart** | pure |
|---|---|---|---|---|
| 42 | 0.6618 | 0.6623 | **0.6761** | 0.6829 |
| 123 | 0.6584 | 0.6654 | **0.6706** | 0.6748 |
| 456 | 0.6575 | 0.6689 | **0.6774** | 0.6741 |
| mean | 0.6592 | 0.6655 | **0.6747** | 0.6773 |

- **+1.55pp over hybrid, fully separated** (min 0.6706 > max hybrid 0.6618).
- **Beats canonical tuned Muon every-seed-above-every-seed** (min 0.6706 >
  max 0.6689) — the second headline-grade claim.
- **≈PURE accuracy (−0.26pp, inside seed spread) at hybrid+7% cost** (2270s
  vs pure 2596s, hybrid 2126s) → "PURE-class accuracy at Adam-class cost".
  Candidate flagship config for v1.0.
- The rollback is visible in the curves: loss jumps at each restart
  (e.g. s456 ep31: 1.01→1.32), accuracy dips, then re-climbs HIGHER.
- v1.1 direction (layered rollback): the φ-timer restart is BLIND and already
  earns +1.55pp; psyche-triggered layers (suspicion micro / fool_reset meso /
  boredom macro / grief memory) each add a measured "when to step back".

### suspicion — final verdict (2026-07-17): v1 stands, v2 junction REJECTED

v1 (check may last), 50 ep × 3 seeds vs hybrid seed-to-seed: +0.77 / −0.09 /
+0.12pp (mean +0.27, 0.6619). Does no harm; the split works (SUSPICION takes
~78% of former falls, FOOL keeps 59-65 earned ones); below the every-seed bar
for default-ON → stays opt-in.

v2 "junction" (force a verdict after 3 ticks → LEARN/CURIOUS), same protocol
(`daeg_s6/suspicion_v2`): **0.6616 / 0.6539 / 0.6536 = 0.6564 — LOST 3/3
seeds to v1** and 2/3 to plain hybrid. Cause measured: FOOL rose 63/65/59 →
84/85/67 — the early verdict returns the system under fire before the find is
trustworthy. Kirill predicted the mechanism ("ложная эврика": the smarter the
system, the thinner its self-deception; a quick 'found it' is often pride).
**The incubation IS the value** — third instance of the duration law (after
dwell 0/1). Junction kept behind `suspicion_junction=False` as the archived
experiment; it also mandates the incubation step in any future EUREKA state.

### Per-term neuro verdict (2026-07-17, daeg_s5/neuro_terms) — mutual cancellation

CIFAR-100 @ 20% noise, 30 ep × 3 seeds, vs plain hybrid seed-to-seed:

| variant | seeds | mean | vs hybrid |
|---|---|---|---|
| **neuro_si** (self-inhibition alone) | 0.5962/0.5898/0.5845 | **0.5902** | **+0.72pp, 3/3 seeds up** |
| neuro_sur (surround alone) | 0.5841/0.5887/0.5913 | 0.5880 | +0.50pp, 2/3 seeds |
| hybrid (no neuro) | 0.5919/0.5773/0.5797 | 0.5830 | — |
| si+sur together (old run) | — | 0.5824 | ~0 |

**Each term alone beats both together** — mutual cancellation confirmed
(Kirill's hypothesis from the mechanism: si damps what sur amplifies). §0b's
"neuro mode earns nothing" verdict is superseded: the MODE was dead, the
TERMS are alive. **Noise-mode pick: si** (3/3 separation, higher mean; noise
run at 0.5902 sits within 0.3pp of pure's 0.5930 at hybrid cost). The
psilocybin branch ships — as one term, not two.

### Final block daeg_s6 (2026-07-17/18) — the freeze-v1.0 harvest

- **BOREDOM ties the timer**: daeg_bored 0.6770/0.6682/0.6781 = **0.6744** vs
  daeg_restart 0.6747 — statistically equal, achieved with ~1 psyche-earned
  restart vs 6 scheduled ones (s123: trigger never fired — bored_after=200 is
  strict; calibration is the v1.1 lever). The layered-rollback macro layer is
  validated as the timer's equal.
- **RESTART at 5 seeds: 0.6767** (0.6706/0.6761/0.6774/0.6781/**0.6815**) —
  every seed above canonical tuned Muon's best (0.6689); statistically at
  PURE's level (0.6773) at hybrid+7% cost. Flagship confirmed.
- **restart+si = NEW NOISE CHAMPION: 0.5942** (0.5945/0.5909/0.5971) — above
  si alone (0.5902) and above PURE itself (0.5930) at hybrid cost. First
  composition that did NOT strangle (vs si: 2/3 seeds, mean +0.40pp; vs plain
  hybrid: 3/3, +1.1pp). Universal-profile candidate is real.
- **restart+synaptic INCOMPATIBLE**: Task-IL 0.2445 vs 0.3041 plain synaptic
  (−6pp, 3/3 seeds worse). **The LR leap breaks the synaptic anchors** — the
  risk-junction is real. `accuracy` and `stream` profiles stay separate BY
  MEASURED LAW, not caution. Never ship them combined.
- **Stability claim honest-sized**: pure noise at 5 seeds 0.5843–0.5992
  (mean 0.5897), spread ~2× tighter than Adam on cifar100 (the 5× figure was
  cifar10 3-seed). Still an edge; smaller words.
- suspicion v2 junction rejected 3/3 (see verdict above); v1 restored.

### Standing caveat on every Muon comparison

Our `muon` baseline is **non-canonical** (first layer + head go through Muon;
the author's recipe sends them to AdamW) and its LR was never swept. Fixed in
code 2026-07-17 (`muon_canon` variant + `--lr-mult` protocol); until П2 runs,
**"beats Muon" is not claimed publicly** — current numbers are vs a
mis-configured opponent. Tooling debts also closed: `--no-task-signal` (oracle
test), `--ewc-lambda` (EWC was a λ=1.0 strawman), `RhythmRestart`/`daeg_restart`
(real SGDR-style rollback; `daeg_rhythm`'s ±10% wobble was NOT the conception).

## 1. Main benchmark — 45 runs (SmallCNN 50 ep / TabularMLP 50 ep)

| final acc, mean ± std | CIFAR-10 | CIFAR-100 | covtype |
|---|---|---|---|
| Adam | 0.9009 ± .0048 | 0.6436 ± .0040 | **0.9330 ± .0013** |
| AdamW | 0.9012 ± .0033 | 0.6380 ± .0103 | 0.9247 ± .0004 |
| Lion (2023, paper defaults) | 0.9052 ± .0011 | 0.6575 ± .0011 | 0.9306 ± .0007 |
| DAEG_HYBRID | 0.9044 ± .0022 | 0.6608 ± .0030 | 0.9314 ± .0005 |
| DAEG_PURE | **0.9063 ± .0018** | **0.6796 ± .0019** | 0.9282 ± .0014 |

Findings:
- PURE wins both image datasets against Adam, AdamW **and Lion**;
  CIFAR-100 margin +3.6pp over Adam with every seed above every baseline
  seed. Advantage grows with task difficulty (+0.5 → +3.6).
- covtype (easy tabular): Adam marginally ahead of HYBRID (−0.16pp),
  PURE mid-pack — honest parity; pattern "simple task → no edge".
- Seed variance shrinks monotonically with DAEG machinery on images.
- Cost: PURE 1.4–2.7× slower per run (fast engine integration planned).

## 2. Continual learning — split-CIFAR-10, 5 tasks × 2 classes, 5 seeds

| variant | retention (mean final acc) e5 | e10 | forgetting e5 |
|---|---|---|---|
| Adam | 0.116 ± .031 | 0.134 ± .042 | +0.67 |
| daeg_full | **0.178 ± .005** | **0.188 ± .002** | +0.88* |
| daeg_fisher | 0.179 ± .003 | — | +0.89 |
| resonant | 0.162 ± .003 | 0.164 ± .011 | **+0.02 / −0.02** |
| continuum_only | 0.133 ± .040 | — | — |

\* forgetting metric penalises higher acc_after_learning; retention is
the decision metric.

Findings:
- daeg_full = retention champion on both budgets: +53% (e5) / +40% (e10)
  over Adam, 5/5 seeds consistent while Adam is chaotic (3/5 collapse).
- Fisher elastic pull: unit-verified mechanism, **no retention gain**
  in this regime → stays off.
- Resonant: **zero forgetting on both budgets** — achieved by extreme
  conservatism (barely learns tasks 2–5 at e10). Niche mode: "maximum
  preservation", not a continual champion.
- Real-data ablation kills single-driver story: no_continuum ≈ full,
  no_rubber unstable (2/5 collapse), continuum_only unstable (3/5) —
  **ensemble effect**; contradicts the synthetic ablation (which credited
  continuum ~85%). Mechanism attribution is regime-dependent → no "lite"
  product versions.

## 3. Label noise — CIFAR-10, 20% corrupted labels, 30 ep

| optimizer | final | best |
|---|---|---|
| Adam | **0.8516 ± .0011** | 0.8591 |
| DAEG_HYBRID | 0.8482 ± .0026 | 0.8578 |
| DAEG_HYBRID + meta-tuner | 0.8468 ± .0056 | 0.8580 |
| DAEG_PURE | 0.8511 ± .0014 | **0.8636** |

Findings: parity; the "better on noisy labels" hypothesis did NOT
confirm at this budget (PURE leads only on best-epoch). Slogan retired
in favour of the proven "better on hard tasks". Meta-tuner is worst even
on its designed scenario → off everywhere, removal candidate for v3.

## 4. Transformer fine-tune — DistilBERT, AG News, 8k train, 3 seeds

| | 3 epochs | 8 epochs |
|---|---|---|
| Adam | **0.9110 ± .0025** | 0.9097 ± .0062 |
| AdamW | 0.9112 ± .0026 | — |
| DAEG_HYBRID | 0.9025 ± .0050 | 0.9082 ± **.0012** |

Findings: short budgets favour Adam (damping needs distance — deficit
−0.85pp at 3 ep shrinks to −0.15pp at 8 ep). At normal budgets: parity
with **5× lower run-to-run variance**. Claim: predictability, not speed.

## 5. Engineering verifications

- MetaAutoTuner fix (2026-07-03): broken tuner cost 6-8pp on CIFAR-10
  (seed 42: 0.8349 broken → 0.9076 fixed); PRIDE/OVER no longer touch lr
  (unit-tested), FOOL gated by min_dwell_lr=8.
- FastDAEGEngine: numerically matches reference pipeline (rel < 1e-6,
  40 steps) and is faster on multi-tensor loads; integration in v2.3.
- Fisher mechanics: 9 unit tests incl. two-task toy retention.
- Suite: 94 tests green locally and in CI, fresh-clone verified.

## Verdict table for the modes README

| Mode | Verdict |
|---|---|
| HYBRID | default; never worse than Adam beyond noise, wins on hard tasks |
| PURE | hard-task champion; slower; mid-pack on easy tabular |
| Fisher | works, no measured benefit → off |
| Meta-tuner | no benefit anywhere → off, removal candidate |
| Resonant | zero-forgetting preservation mode (niche) |
| Psyche/Studio | telemetry value, no accuracy claims |
| Fast engine | verified equivalent, not yet default |
