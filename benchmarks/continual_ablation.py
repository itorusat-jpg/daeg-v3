"""
Ablation study: which DAEG HYBRID mechanism reduces catastrophic forgetting?

AdamWithDAEGModulation's damping factor is g_daeg = state_damp * gamma_rubber
* continuum_alpha (clipped to (0, 1]). This script re-runs the continual
benchmark with each factor neutralised (set to 1.0) individually and in
combination, over the same seeds/tasks as continual_multiseed.py.

Variants:
    Adam            plain torch Adam baseline
    DAEG_full       all three mechanisms active
    -state          state damping off
    -rubber         auto-rubber off
    -continuum      continuum alpha off
    only-state      rubber+continuum off
    only-rubber     state+continuum off
    only-continuum  state+rubber off

    python benchmarks/continual_ablation.py
"""
import os
import sys


sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import torch

from daeg.hybrid import AdamWithDAEGModulation, STATE_DAMPING
from daeg.studio.continual import run_benchmark

SEEDS = [0, 1, 2, 3, 4]


class AblatedDAEG(AdamWithDAEGModulation):
    """DAEG HYBRID с ПЛАВНО ослабляемыми факторами g_daeg.

    Было (до 2026-08-16): тумблер. `state_damp = 1.0 или полное значение`,
    промежутка не существовало В ЯЗЫКЕ ПРИБОРА. Значит вопрос «нужны ли
    состояния» можно было задать только как да/нет, а «на четверть» не
    формулировался вообще. Все краевые вердикты кладбища — свойство
    прибора, а не лень измерявшего.

    Стало: у каждого фактора своя доля s в [0,1], а множитель тянется
    линейно от нейтрали к полной величине:

        eff = 1 + s * (полное - 1)

    s=0 -> ровно 1.0 (как старое «выключено»), s=1 -> полное значение
    (как старое «включено»). Старые вердикты воспроизводятся байт-в-байт,
    но между ними теперь есть где стоять.

    Принцип Кирилла «ловить мелкой ячеёй»: разрешение больше не
    выбирается тумблером на входе.
    """

    _FACTORS = ("state", "rubber", "continuum")

    def __init__(self, params, disable=(), scales=None, **kw):
        super().__init__(params, **kw)
        # disable=() остаётся как сахар: выключить == доля 0.0
        self._scale = {f: 0.0 if f in set(disable) else 1.0
                       for f in self._FACTORS}
        for f, v in (scales or {}).items():
            if f not in self._scale:
                raise ValueError(f"неизвестный фактор {f!r}; "
                                 f"есть только {self._FACTORS}")
            if not 0.0 <= float(v) <= 1.0:
                raise ValueError(f"доля {f}={v} вне [0,1]")
            self._scale[f] = float(v)

    @staticmethod
    def _lerp(full: float, s: float) -> float:
        """От нейтрали (1.0) к полной величине. s=0 -> 1.0, s=1 -> full."""
        return 1.0 + s * (full - 1.0)

    def _compute_g_daeg(self, total_norm: float) -> float:
        state_damp = self._lerp(
            STATE_DAMPING.get(self.current_state, 1.0), self._scale["state"])
        gamma_r = self._lerp(
            self._auto_rubber(total_norm), self._scale["rubber"])
        continuum_term = self._lerp(
            self.continuum.alpha, self._scale["continuum"])
        raw = state_damp * gamma_r * continuum_term
        return max(float(min(raw, 1.0)), 1e-6)


VARIANTS = {
    "Adam":           lambda p: torch.optim.Adam(p, lr=1e-3),
    "DAEG_full":      lambda p: AblatedDAEG(p, lr=1e-3),
    "-state":         lambda p: AblatedDAEG(p, lr=1e-3, disable=("state",)),
    "-rubber":        lambda p: AblatedDAEG(p, lr=1e-3, disable=("rubber",)),
    "-continuum":     lambda p: AblatedDAEG(p, lr=1e-3, disable=("continuum",)),
    "only-state":     lambda p: AblatedDAEG(p, lr=1e-3, disable=("rubber", "continuum")),
    "only-rubber":    lambda p: AblatedDAEG(p, lr=1e-3, disable=("state", "continuum")),
    "only-continuum": lambda p: AblatedDAEG(p, lr=1e-3, disable=("state", "rubber")),
}


def main():
    agg = {name: {"forgetting": [], "acc": []} for name in VARIANTS}
    for seed in SEEDS:
        for name, factory in VARIANTS.items():
            r = run_benchmark(factory, n_tasks=3, steps_per_task=200,
                              seed=seed, tier="enterprise")
            agg[name]["forgetting"].append(r["forgetting"])
            agg[name]["acc"].append(r["mean_final_acc"])
        print(f"seed {seed} done")

    print(f"\n=== ablation: {len(SEEDS)} seeds, 3 tasks x 200 steps ===")
    print(f"{'variant':16s} {'forgetting':>20s} {'final_acc':>20s}")
    for name, m in agg.items():
        f, a = np.array(m["forgetting"]), np.array(m["acc"])
        print(f"{name:16s} {f.mean():+.4f} +/- {f.std():.4f}   "
              f"{a.mean():.4f} +/- {a.std():.4f}")


if __name__ == "__main__":
    main()
