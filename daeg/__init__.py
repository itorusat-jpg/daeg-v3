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

Support layers: ResonantDAEG (context/preserve), PsycheHypernetwork (cognition),
MetaAutoTuner, DAEGMemory.
"""

# ── 1. PURE ──────────────────────────────────────────────────────────────────
from daeg.core     import DAEGOptimizer

# ── 2. HYBRID (drop-in + generic overlay) ────────────────────────────────────
from daeg.hybrid    import AdamWithDAEGModulation, HybridLRScheduler
from daeg.modulated import DAEGModulated

# ── 3. SYNAPTIC ──────────────────────────────────────────────────────────────
from daeg.synaptic  import SynapticConsolidator

# ── support layers ───────────────────────────────────────────────────────────
from daeg.resonant      import ResonantDAEG
from daeg.resonant_pure import ResonantDAEGPure
from daeg.psyche        import PsycheHypernetwork, PsycheConfig, PsycheCallback
from daeg.meta_tuner    import MetaAutoTuner
from daeg.memory        import DAEGMemory
from daeg.configs       import CONFIG_DEFAULT, CONFIG_MASTER
from daeg._constants    import PHI, PHI_INV, PHI_SQ

__version__ = "3.0.0-rc"   # v3 detector + v4 (LAZY/spiral/synaptic) + v5/v6 opt-in
__author__  = "Pavlov Kirill Leonidovich"
__email__   = "itorusat@gmail.com"

__all__ = [
    # 1. PURE
    "DAEGOptimizer",
    # 2. HYBRID
    "AdamWithDAEGModulation",
    "HybridLRScheduler",
    "DAEGModulated",
    # 3. SYNAPTIC
    "SynapticConsolidator",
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
