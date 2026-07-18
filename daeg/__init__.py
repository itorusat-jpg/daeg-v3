"""
DAEG — φ-harmonic optimizer ecosystem.

Copyright (c) 2026 Pavlov Kirill Leonidovich <itorusat@gmail.com>
All rights reserved. Proprietary and confidential.
Unauthorized use, copying or distribution is strictly prohibited.
See LICENSE file for details.

THREE PRODUCTS, one codebase:
  1. PURE     — DAEGOptimizer: the heavy-artillery optimizer. Accurate + stable
                (per-parameter psyche modulation). Niche: hard/scientific data.
  2. HYBRID   — AdamWithDAEGModulation (drop-in Adam + DAEG gate) AND
                DAEGModulated (the same gate as an OVERLAY over ANY optimizer:
                Lion/Muon/AdamW/...). Speed on par, accuracy up.
  3. SYNAPTIC — SynapticConsolidator: redundancy-based memory that wins on
                learning + not-forgetting (continual retention champion).
                v4 "спящий синапс": tag-and-capture awake (SynapticConsolidator)
                + hippocampal replay asleep (ReplayBuffer / sleep_consolidate).

Optional additions (opt-in, judged on merit — "ничего лишнего не бывает"):
  * replay (daeg.replay)          — sleep-phase experience replay, in-core for
                                    the synaptic_replay / symbiosis2 profiles.
  * NeuroplasticModulator         — bio gradient shaping, each term its own flag
                                    (surround-suppression isolated as risky).

Support layers: ResonantDAEG (context/preserve), PsycheHypernetwork (cognition),
MetaAutoTuner, DAEGMemory.
"""

# ── 1. PURE ──────────────────────────────────────────────────────────────────
from daeg.core     import DAEGOptimizer

# ── 2. HYBRID (drop-in + generic overlay) ────────────────────────────────────
from daeg.hybrid    import AdamWithDAEGModulation, HybridLRScheduler
from daeg.modulated import DAEGModulated

# ── 3. SYNAPTIC (+ v4 replay-sleep) ──────────────────────────────────────────
from daeg.synaptic  import SynapticConsolidator
from daeg.replay    import ReplayBuffer, sleep_consolidate

# ── optional additions (opt-in) ──────────────────────────────────────────────
from daeg.neuroplastic import NeuroplasticModulator

# ── support layers ───────────────────────────────────────────────────────────
from daeg.resonant      import ResonantDAEG
from daeg.resonant_pure import ResonantDAEGPure
from daeg.psyche        import PsycheHypernetwork, PsycheConfig, PsycheCallback
from daeg.meta_tuner    import MetaAutoTuner
from daeg.memory        import DAEGMemory
from daeg.configs       import CONFIG_DEFAULT, CONFIG_MASTER
from daeg._constants    import PHI, PHI_INV, PHI_SQ

# v1.0 product surface (two products, measured profiles)
from daeg.api import Hybrid, Pure, MeasuredIncompatibilityError

__version__ = "4.0.0-rc"   # v4 "спящий синапс": replay-sleep in-core + neuroplastic opt-in
__author__  = "Pavlov Kirill Leonidovich"
__email__   = "itorusat@gmail.com"

__all__ = [
    "Hybrid", "Pure", "MeasuredIncompatibilityError",
    # 1. PURE
    "DAEGOptimizer",
    # 2. HYBRID
    "AdamWithDAEGModulation",
    "HybridLRScheduler",
    "DAEGModulated",
    # 3. SYNAPTIC (+ v4 replay-sleep)
    "SynapticConsolidator",
    "ReplayBuffer",
    "sleep_consolidate",
    # optional additions (opt-in)
    "NeuroplasticModulator",
    # support
    "ResonantDAEG",
    "ResonantDAEGPure",
    "PsycheHypernetwork",
    "PsycheConfig",
    "PsycheCallback",
    "MetaAutoTuner",
    "DAEGMemory",
    "CONFIG_DEFAULT",
    "CONFIG_MASTER",
    "PHI", "PHI_INV", "PHI_SQ",
]
