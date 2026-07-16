# DAEG — PURE speed: what was slow, what was fixed, what remains

Context: our one real weakness vs the field is PURE's wall-time (+24% over Adam).
HYBRID is already at Adam's speed. This is the analysis and the ledger.

## How the fast optimizers are fast

Two different "speeds":
1. **Cheap step.** Adam: two running averages per parameter, elementwise, no matmuls,
   all params in one fused CUDA kernel (`foreach`/`fused`), minimal CPU↔GPU syncs.
   Lion: cheaper still — ONE buffer, a sign step, no divide/sqrt, half the memory.
2. **Fewer steps.** Muon: the step is *more* expensive (Newton–Schulz orthogonalisation
   of the momentum matrix) but it converges in ~2/3 of Adam's steps. Its speed is
   convergence efficiency, not a cheap step.

**Our position:** HYBRID is Adam + one scalar gate → Adam's speed (+2–3% measured).
Only PURE is slow, and **not fundamentally** — it was overhead, not algorithm.
Muon's matrix trick is NOT grafted into PURE (that would be a new optimizer — see
[RINGS.md](RINGS.md)).

## The key derivation (why the big win was free)

From `_fast_engine.py` (148–158): **ΦΠ(g,t) = g·C**, where
`C = (1 + 1/φ) + (1 + e^{i·2π·t/T_p})` is a **SCALAR** — independent of g.
Since g is real, `|ΦΠ(g)| = |g|·|C|` elementwise, hence `‖ΦΠ(g)‖ = |C|·‖g‖`.

But `core.py::_phi_pi` built a whole `complex64` tensor **only to take its norm**
(`working_grad` was used nowhere else), and the gradient norm was computed **twice**.
The entire PURE result per step is `grad · g_total · state_mult + μ·prev`, where
`g_total`/`state_mult` are **scalars** — the elementwise part is just the application.
So the complex tensor was pure overhead.

## Ledger

| Change | Gain | Behaviour |
|---|---|---|
| **Phase A ✓** — scalarise ΦΠ: one `‖g‖`, one scalar `\|C\|`, no complex tensor; `raw_gn` reused by the anti-vanishing guard | **23×** on that stage (0.81ms → 0.035ms/call, per param per step) | **byte-identical** (algebraically exact; fp diff ~1e-6). Locked by `tests/test_pure_phipi.py` |
| **De-waste ✓** — cache the probs-only confidence base (`metrics.py`): PURE passes the SAME `probs` to every parameter, so entropy+top-2 were recomputed N times | **6×** on that stage (1050ms → 175ms over 20 params × 300 steps) | byte-identical. `tests/test_dewaste.py` |
| **De-waste ✓** — vectorise the 8-frequency loop (`oscillators.py`) | marginal (tiny vector) | byte-identical |

**Product accuracy (pure 0.6773) is unchanged by all of the above** — no Colab
re-validation was needed. After this, the free waste is gone.

## Two kinds of speedup (the rule)

1. **Delete waste** — free, no downside, no behaviour change. Do it everywhere.
   (The ΦΠ complex tensor was computed and thrown away.)
2. **Do necessary work faster** — has trade-offs, can't reach zero. The remaining
   0.035ms is a real O(n) reduction over every gradient element plus one sync.

The 23× was category 1 and was a one-off: that much dead weight in one place is rare.

## Phase B (pending — needs Colab, CHANGES behaviour)

The main remaining cost is **structural**: the whole psyche (state machine,
meta_tuner, `memory.update_growth` clock) ticks **per parameter** → N times per step
instead of once (`full_benchmark.py:452` calls `modulate_gradient` per param). That
is both wasteful and semantically off — but it is baked into the measured 0.6773.

`_fast_engine.py` runs the pipeline **once per step** over a flat concatenated
gradient (~20× on the pipeline, plus no per-param syncs). **But** it uses a *global*
grad norm instead of per-parameter norms → **different state decisions → different
behaviour**. So it is not a drop-in: it requires a re-validation run proving accuracy
stays ≥ 0.6773.

Also: `_fast_engine.py` is numpy/CPU today. A GPU version needs a torch port
(`_foreach_*`, no `.item()` syncs).

**This merges with Kirill's "native state rhythm" question** (see RINGS.md): phase B
is not merely "collapse it for speed" — it is choosing how often the psyche should
tick, which is a design question to be measured, not assumed.
