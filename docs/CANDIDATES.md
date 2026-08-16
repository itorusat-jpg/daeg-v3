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
| `daeg_hybrid_neuro_si` / `_sur` | the two terms ALONE | noise | `--label-noise 0.2` | ✅ **RAN 2026-07-17 — MUTUAL CANCELLATION CONFIRMED.** si alone 0.5902 (3/3 seeds over hybrid), sur alone 0.5880 (2/3), together 0.5824 (~0). Each term alone beats the pair. **si = the noise-mode pick**; the psilocybin branch ships as ONE term |
| `synaptic=True` (HYBRID's own mode) | tag-and-capture retention pull | continual / learn-without-forgetting | continual **Task-IL** ДО/ПОСЛЕ (`hybrid` vs `hybrid_synaptic` variants) | ✅ **ALL GATES PASSED 2026-07-17** — 0.3041, ties full replay machinery (rb64 0.3062) with no buffer/sleep; **1.63× the best λ-swept EWC (0.1866)**; **oracle test passed** (0.3051 without task signals). PRODUCT (RESULTS §0c). Scale-up left: ResNet, seeds 3-4 |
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
| synaptic on ResNet-18 continual | prove retention on a real backbone (now TinyCNN-only) | `--model resnet18` continual | ✅ **RAN — RETENTION SCALES TO A REAL BACKBONE: 0.2804 vs adam 0.1246 = 2.25×**, all seeds separated (RESULTS §Big session). The "TinyCNN-only" caveat is CLOSED |
| `daeg_restart` (RhythmRestart) | anti-plateau: REAL SGDR-style rollback on a φ cadence (Kirill's "два вперёд, один назад"; `daeg_rhythm`'s ±10% wobble is NOT it and is not run) | clean 50 ep (plateau profile) | ✅ **RAN & WON: 0.6747** (+1.55pp over hybrid, fully separated; 5-seed 0.6767) — beats canonical tuned Muon every-seed at hybrid+7% cost. FLAGSHIP (RESULTS §daeg_restart) |
| `daeg_suspicion` v1 (check may last) | low resonance w/o collapse → re-check in motion (FOOL keeps the earned fall) | clean only (probe: noise trigger does not arise) | ✅ CLOSED 2026-07-17: +0.27pp mean, 2/3 seeds — stays **opt-in** (below the every-seed bar for default-ON). Mechanism proven (takes ~78% of former falls) |
| `daeg_suspicion` v2 «стык» (junction) | force a verdict after 3 ticks → LEARN/CURIOUS | clean 50ep×3 | ❌ **REJECTED 3/3 seeds 2026-07-17** (0.6564 < v1 0.6619; FOOL 63→84). **The incubation IS the value** — sustained damped caution guards against thin self-deception («ложная эврика», Kirill). Archived behind `suspicion_junction=False`; mandates the incubation step in future EUREKA |
| `daeg_bored` (BOREDOM → psyche restart) | earned plateau fires the warm restart instead of the φ timer | clean 50ep×3 vs daeg_restart 0.6747 | ✅ **RAN 2026-07-17/18 — TIES THE TIMER: 0.6744** (0.6770/0.6682/0.6781) with ~1 psyche restart vs 6 scheduled. s123: trigger never fired (bored_after=200 strict) → **calibration is the v1.1 lever to beat the timer** |
| `daeg_restart_si` (composition F) | warm restart over the si noise mode | noise 30ep×3 | ✅ **NEW NOISE CHAMPION 2026-07-18: 0.5942** > si 0.5902 > PURE 0.5930, at hybrid cost. First composition that did not strangle → **HYBRID profile `noisy` ships as restart+si** |
| `hybrid_synaptic_restart` (composition G) | warm restart over the retention mode | continual Task-IL ×3 | ❌ **INCOMPATIBLE BY MEASURED LAW 2026-07-18: 0.2445 vs 0.3041** (−6pp, 3/3) — the LR leap breaks the synaptic anchors. `accuracy` and `stream` profiles are NEVER combined |
| `muon_canon` baseline | fairness: canonical Muon (hidden→Muon, first+head+1D→AdamW) | П2 LR sweep, then full | ✅ **RAN at its swept-best LR (×0.3), 50ep×3: 0.6655** — every PURE seed (0.6773) above it. Published in BENCHMARK_REPORT_v1 §1 |
| PURE mode integration | architecture: PURE is a grad-modulator, not an optimizer → modes fold at loop level, not in-step | decide after ring-1 numbers | OPEN decision |
| DAEG-wrap-of-Lion/Muon (`modulated.py`) | — | — | SHELVED (Kirill: no wrappers on others) |

## From the DeepSeek "fractal optimizer" file (assessed 2026-07-18)

Verdict on the file: parameter poetry — ~90% of its knobs are dead BY
CONSTRUCTION (its state never updates from training signals; our checklist
lesson #1 verbatim), and its "architecture growth" multiplies weights by
φ^k (destroys learning — never take). Duplicates of solved ground: rhythmic
LR (our wobble ≈0, restart +1.55pp), entropy anti-stuck (restart/BORED),
phase loss (PURE's ΦΠ engine is already complex-phase). Two honest seeds:

| Candidate | What it is | Proof path | Status |
|---|---|---|---|
| AWAKENING (weight dormancy) | sleep = \|grad\|<ε₁ AND \|Δw\|<ε₂ over a window (thresholds calibrated by probe); dormant weights woken per-weight by a plain gaussian kick (phase-coupling deferred by law G) | shadow sleep_ratio/wake_events → probe → mechanism → 50ep×3 seed-to-seed | UNRUN — **v1.1 candidate #1** (DeepSeek seed, protocol-confirmed 2026-07-18) |
| Partial-reset rollback layers | intermediate rollback depths: momentum-only / momentum+sq / full LR-restart, fired by PSYCHE TRIGGERS not timers | one layer at a time into the layered-rollback architecture | UNRUN — v1.1 (replaces the fixed-period "multi-scale cadence" form) |
| AWAKENING iter-2: adaptive dormancy depth | deeper layers sleep longer (more inertia), shallow wake faster — layer-wise windows; kinship with synaptic's golden-timescale anchors τ_k=τ₀·φ^k | ONLY IF iter-1 proves dormancy exists; A/B vs uniform window | QUEUED behind iter-1 (DeepSeek seed #2a) |
| AWAKENING iter-2: resonant wake | wake on the weight's own gradient INFLECTION (signal returning) instead of scheduled noise — trigger-based, matches the earned-trigger law | A/B vs plain noise wake inside iter-2 | QUEUED (DeepSeek seed #2b — the more promising wake variant) |
| Sleeper triage via synaptic tags | dormant + high importance-tag = MEMORY (protect/keep asleep); dormant + never-important = decay toward zero (recycle) — bridges dormancy to existing SynapticConsolidator tags | after iter-1; continual + clean profiles | QUEUED (DeepSeek seed #3, mapped onto our synaptic machinery) |
| OVER junction (enriched) | DeepSeek 3-phase conception: rise → peak (grad mean≈0, variance high = the hang) → resolution. Layer 1 = shadow the phase detector (variance-based) + exit to BALANCE-cooling by trigger; dump/freeze-focus variants deferred (one layer at a time); his tick numbers (300/700) are placeholders — probe calibrates. No new RECOVERY state slot — cooling IS BALANCE (derive, don't add) | shadow → probe → junction → 50ep×3 | QUEUED v1.1 — replaces the bare "OVER→BALANCE after N" sketch |
| Incubation × maturity — COMPETING HYPOTHESES | H1 (Kirill, «глупость утончается»): checks TIGHTEN with maturity. H2 (DeepSeek): τ_inc = τ_base/(1+α·maturity), floor ≥1. **DeepSeek's valid correction (2026-07-18): our v2-junction data tested τ=0 vs τ=3 — it does NOT rule out τ=1.** A/B therefore needs THREE arms: fixed-3 / maturity-growing / maturity-shrinking-floor-1. H1 steelman for interpretation: the master's adversary (his own self-deception) also matured — detector AND deception both improve, so check time may hold for thinner lies. His concrete bet on record: master confirms in 1-2 ticks, novice 3-4 | 3-arm A/B inside EUREKA iter-1 | REGISTERED, design refined |
| OVER diagnostic (O(n)) | DeepSeek seed: temporal_stability = cos(g_t,g_{t-1}) per layer; spatial_correlation between adjacent layers; approx rank = trace(GᵀG)²/trace((GᵀG)²) (participation ratio, no SVD). Noise→dump, structure→cool, low-rank→narrow. Thresholds (0.3/0.5/0.7) = placeholders; his own gate accepted: "если диагностика не разделяет состояния → механизм не строится" | shadow the 3 metrics during OVER episodes → do they separate? | QUEUED — completes the 3-phase OVER junction |
| Golden tempo (φ per state) | DeepSeek seed #4 — **MOSTLY DUPLICATE**: per-state step scaling already exists AND is measured (STATE_DAMPING in hybrid, get_state_multiplier in PURE — tuned per state MEANING, not by index ladder). Novel residue: re-parametrize the table as a φ-ladder — low value, high risk (replaces meaning-tuned values with a formula; his state ordering incl. nonexistent RECOVERY is invented) | only if ever: A/B φ-ladder vs current table | PARKED ring 3 |
| Quantized dormant memory | DeepSeek seed #5: sleeping weights quantized to 2-3 bits ("skeleton"); dequantize+noise on wake — the dequant noise IS a free wake kick (synergy with AWAKENING). Value = MEMORY savings on edge (AITSPIN pitch), measured in RAM not pp | after sleeper triage; edge/continual profile; metric = memory + retention | QUEUED ring 2 (edge sphere) |
| Anti-symmetry regularizer | DeepSeek seed #6 — WEAK as posed: premise "w_i≈−w_j ⇒ redundant" is not generally true (NN redundancy is permutation symmetry, not sign symmetry), and pair enumeration is O(n²), violating his own O(n) bar | refinement requested from author; not queued | PARKED pending refinement |
| Parity prediction thresholds | DeepSeek: >50 state switches → DAEG earns +1.5-3pp; <10 → parity; 10-50 grey. Falsifiable numbers for the difficulty-score analysis (free, existing telemetry) | check inside the difficulty-score correlation | REGISTERED prediction |
| Phase impulse wake (awakening iter-3) | DeepSeek seed #7, SEQUENTIAL and self-gated: refined wake FORM — impulse A·sign(Δgrad)·exp(−Δt/τ) at the inflection, 1-3 steps — only IF awakening-2 shows inflection beats noise; author withdraws it himself otherwise. Probe note: impulse DIRECTION (along the returning gradient vs against) to be settled at probe design | strictly after awakening-2 A/B | REGISTERED, dormant by design |
| Difficulty score from psyche telemetry | DeepSeek parity conception (easy = unimodal → all optimizers reach the same pit; our matched-fit data agrees: clean = same quality, different SPEED, ep27 vs 49). Measurable score from EXISTING telemetry: state-switch counts + calm-domination onset + grad variance per profile; correlate with our margin across cifar10/cifar100/noise CSVs | FREE (0 credits) — analysis script over paid epochs.csv | QUEUED — product value: predict where DAEG is needed before training |

## DeepSeek FINAL PACKAGE (5 orders, received & assessed 2026-07-18)

**Order 1 — emotion triage (8 transfer / 4 ballast).** Verdicts on his verdicts:

| Emotion | His trigger (our vocabulary) | Our verdict |
|---|---|---|
| **РЕШИМОСТЬ (resolve)** | improving=None AND resonance>0.7 → hold course, ignore noise | **#1 pick — SUSPICION's mirror twin** (susp: low-res+not-failing → check; resolve: high-res+not-growing → hold). Fills the real gap: good-resonance plateau currently reads LAZY/BALANCE and gets shaken — resolve says don't touch |
| ДОВЕРИЕ (trust) | resonance stable >0.7 for N ticks → freeze high-EMA-tag weights | strong, retention axis, cheap; probe: freeze-vs-not on continual |
| БЛАГОГОВЕНИЕ (awe) | rarity>3σ AND significance AND improving → anchor tag ×2 | strong, retention; feeds synaptic directly |
| СТЫД (shame) | improving=False AND recent PRIDE → raised regularization (memorize the mistake) | good: links the earned fall to a memory write |
| ВИНА (guilt) | expectation-actual divergence → micro-rollback of last K steps | overlaps fool_reset/restart layers; queue low |
| НАДЕЖДА (hope) | resonance rising AND improving | NOT a state — it is the NAME of EUREKA's incubation phase; folds into EUREKA design |
| СТРАХ (fear) | grad spike + sign flip + low resonance | questionable by his own Order-5 criterion: high overlap with SURPRISE; measure uniqueness first |
| СМИРЕНИЕ (humility) | post-PRIDE failure → **cut importance tags −30%** | ⚠️ DANGER-FLAGGED: the action ERASES memory (conflicts with 1.63× claim); PRIDE already healed measured (LAZY→CURIOUS). Idea kept, action parked |
| гнев/отвращение/зависть/тоска | — | ballast, agreed on all four (гнев≈OVER; тоска = energy-saving without exit) |

**Order 2 — transition matrix.** 3 independent CONVERGENCES with measured
rules (UNCERT→FOOL only via CURIOUS = our v3 rule; OVER→BALANCE = our queued
junction; PRIDE→OVER via CONF) — convergence is our best truth-predictor.
2 CONTRADICTIONS with measured behavior, kept as falsifiable counter-hypotheses,
NOT adopted (measured wins): his "CONF↔BALANCE = noise" vs our productive
CONF-flash/CURIOUS recheck loop; his SURPRISE→LEARN vs our measured
SURPRISE→CURIOUS refine spiral. His "PRIDE→FOOL inevitable" is contradicted
by our LAZY escape when improving.

**Order 3 — maturity = d′ (ADOPTED as working metric).** d′ = z(HR)−z(FAR):
HR ← confirmed finds (DeepSeek's metric), FAR ← pride-overturns (Kirill's
metric) — both absorbed by signal detection theory, O(1) smoothed updates.
H1/H2 dispute reframed cleanly: "how does τ_incubation depend on d′" —
same 3 arms, one scientific x-axis.

**Order 4 — RECONSOLIDATION (next memory mechanism).** Trigger: high-tag
weight actively used (tag>θ AND ||g||>ε AND resonance>0.5) → tag temporarily
softened (memory becomes plastic when recalled). Closes the loop
store→sleep→use→update. ⚠️ Probe MUST include a retention-regression guard —
softening tags can eat the 1.63× claim. Continual profile.

**Order 5 — slot criterion (ADOPTED as house rule).** A derived state earns
its own frequency slot iff frequency>5% AND uniqueness>0.3 (cos-sim of
action vectors [lr,momentum,reg,noise]) AND coverage<0.8 (composition of
existing states explains <80%). Thresholds = placeholders. His worked
examples match our past decisions (СКУКА stays derived ✓).

## DeepSeek trio (assessed, no new optimizer test)
- Holistic → frame for the premium "all modes" product; the assembly test is
  already `omnis`. Duality → weaker single-anchor synaptic (beaten); concept
  for the own-model / dialog track. DualInteraction → the cut arbiter pattern;
  concept only.

## Переоткрытие вердиктов, объявленных ПО КРАЯМ (2026-08-14)

Класс дефекта найден Кириллом: механизм включают целиком, выключают
целиком, и по двум точкам объявляют закон про всю линию. Промежуток не
обследован. Подробно — `docs/МЕТОДИКА_ПРОВЕРКИ.md`.

| Кандидат | Что переоткрываем | Промежуточные точки | Статус |
|---|---|---|---|
| `restart+synaptic` середина | «НИКОГДА не совмещать» (−6пп, 3/3) держится на двух точках. Диагноз в самом вердикте — «скачок LR ломает якоря» — прямо указывает, что амплитуда есть и она не пробована | рестарт на 1/3 и 2/3 амплитуды; рестарт В ОБХОД весов с высоким тегом; чередование по фазам вместо одновременности | UNRUN — снимает или подтверждает самый громкий закон проекта |
| инкубация τ=1 | v2-стык отвергнут по τ=0 vs τ=3; τ=1 никогда не проверялся (отмечено ещё DeepSeek и не исполнено) | τ=1, τ=2 | UNRUN — дешевле всех |
| буфер replay середина | 64 «голодный» vs 2000 «всё»; между ними ничего | 256, 512 + свип `--replay-batches` | UNRUN |
| `neuroplastic` пары | режим (4 терма) провалился, термы поодиночке живые; пары не пробованы | si+top_down, si+plasticity, весовые смеси | UNRUN, низкий приоритет |
| метапластичность повесово | резиновая память γ=1/(1+λH) УЖЕ есть, но глобальная. В биологии она у каждого синапса своя | π_k = 1/(1+λ·M_k), M_k — медленная память вклада веса. Отличие от SI/MAS принципиальное: у них аддитивный штраф к потере, здесь мультипликативный гейт на шаге | UNRUN — бьёт в удержание И в ответ «это же SI» |

### Что стало возможно после починки прибора (2026-08-16)

Прибор абляции научился промежутку, и вопросы, которые раньше нельзя было
даже сформулировать, теперь измеримы:

| Кандидат | Вопрос, который стал задаваем | Как мерить | Статус |
|---|---|---|---|
| доза состояний | «нужны ли состояния» раньше отвечалось только да/нет. Настоящий вопрос — СКОЛЬКО их нужно. Может оказаться, что четверти хватает, и тогда весь спор «один продукт или два» переформулируется | `--state-scale 0 / .25 / .5 / .75 / 1`, continual, 3 сида | UNRUN, дёшево |
| доза резиновости | то же для `--rubber-scale`. Резиновость — это глобальная метапластичность; доза покажет, недо- или переприжато | свип 0..1 | UNRUN |
| порог полезности фактора | у каждого фактора найти долю, ниже которой вклад исчезает. Это ПРОФИЛЬ вклада, а не бинарный вердикт | свип по трём факторам | UNRUN |
| переоткрытие кладбища дозой | `-state`, `-rubber`, `-continuum` хоронились тумблером. Механизм, бесполезный на 100%, может быть полезен на 30% | те же варианты с долями | UNRUN — прямое следствие класса «прибор без промежутка» |

### СРОЧНО: перепрогон против НАСТРОЕННОГО Adam (2026-08-16)

| Кандидат | Зачем | Как | Статус |
|---|---|---|---|
| свип lr у Adam | наш baseline никогда не свипался и при 1e-3 местами НЕ УЧИТ. Все «xAdam» заявки предъявлять нельзя, пока не перемерено против лучшего Adam | `--variants adam` при lr 1e-3 / 3e-4 / 1e-4, continual, 3 сида; в отчёт идёт ЛУЧШИЙ Adam | UNRUN — блокирует публикацию множителей |
| пересчёт множителей | после свипа заново посчитать 2.21x и 2.25x против лучшего Adam | арифметика по новым CSV, 0 поинтов | ждёт свипа |
