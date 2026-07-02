"""
daeg/resonant.py — DAEG RESONANT

ResonantDAEG: синтез DAEG HYBRID и ResонантSGD.

Математика:
    θ_{t+1} = θ_t - lr · g_daeg(t) · k(x_t, x_ref) · m / (√v + ε)

где:
    g_daeg(t)      — скаляр из DAEG pipeline (состояние + Continuum + memory)
    k(x_t, x_ref) — гауссово ядро сходства по входу (из DAEGMemory)

Смысл:
    k ≈ 1.0  → знакомый контекст → DAEG работает в полную силу
    k → 0.0  → новый контекст   → DAEG ослабляет модуляцию, свободная адаптация

Использование:
    optimizer = ResonantDAEG(model.parameters(), lr=1e-3)

    for x, y in dataloader:
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step(x_current=x)   # передать батч входов

    # Без x_current — работает как обычный DAEG HYBRID (k=1.0)
    optimizer.step()
"""

from __future__ import annotations

import logging
import math

import numpy as np
import torch
from torch.optim import Optimizer

from daeg._constants import PHI, PHI_INV
from daeg.continuum import Continuum
from daeg.oscillators import PhiOscillator
from daeg.states import DAEGState
from daeg.memory import DAEGMemory
from daeg.hybrid import STATE_DAMPING, AdamWithDAEGModulation

logger = logging.getLogger(__name__)

# Дефолтный конфиг резонанса
RESONANT_CONFIG_DEFAULT = {
    'sigma':   1.0,    # ширина гауссова ядра
    'alpha':   0.05,   # скорость обновления x_ref
    'enabled': True,   # можно отключить для ablation
}


class ResonantDAEG(AdamWithDAEGModulation):
    """
    DAEG HYBRID + резонансное ядро сходства по входным данным.

    Параметры
    ----------
    params : iterable
        Параметры модели (как в torch.optim.Adam).
    lr : float
        Learning rate (default 1e-3).
    betas : tuple
        Adam betas (default (0.9, 0.999)).
    eps : float
        Adam epsilon (default 1e-8).
    sigma : float
        Ширина гауссова ядра k(x_t, x_ref). Меньше = жёстче память (default 1.0).
    alpha_ref : float
        Скорость EMA-обновления x_ref. 0 = заморожен, 1 = нет памяти (default 0.05).
    resonance_enabled : bool
        Если False — идентичен обычному DAEG HYBRID (default True).
    debug : bool
        Логировать состояние каждый шаг (default False).
    use_meta_tuner : bool
        Включить MetaAutoTuner (опционально, default False, как в
        AdamWithDAEGModulation).
    """

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: tuple = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        sigma: float = 1.0,
        alpha_ref: float = 0.05,
        resonance_enabled: bool = True,
        debug: bool = False,
        use_meta_tuner: bool = False,
    ):
        super().__init__(
            params,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            debug=debug,
            use_meta_tuner=use_meta_tuner,
        )
        self._sigma            = sigma
        self._alpha_ref        = alpha_ref
        self._resonance_enabled = resonance_enabled

        # Собственный объект памяти для резонансного ядра
        from daeg._constants import PHI
        _mem_cfg = {
            'meta_regulator': {'phi': PHI, 'delta_max': 1.0, 'eta': 0.5},
            'memory_system':  {'m_0': 0.1, 'tau_m': 100, 'xi': 0.3, 't_0': 1.0},
            'resonance':      {'sigma': sigma, 'enabled': resonance_enabled},
        }
        self._resonant_memory = DAEGMemory(_mem_cfg)

        # Дополнительные телеметрические атрибуты
        self.kernel_value: float = 1.0   # последнее значение k(x_t, x_ref)
        self.g_resonant: float   = 1.0   # g_daeg * k (финальный скаляр)

    def step(self, closure=None, x_current: torch.Tensor | None = None):
        """
        Один шаг ResonantDAEG.

        Параметры
        ----------
        closure : callable, optional
            Стандартный closure как в torch.optim.
        x_current : torch.Tensor, optional
            Текущий батч входов. Используется для вычисления k(x_t, x_ref).
            Если None — k=1.0, поведение идентично DAEG HYBRID.
        """
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        # ── 1. Вычисляем g_daeg через родительский pipeline ──────────────────
        # Вызываем step() родителя — он обновит self.g_daeg
        # Но нам нужно перехватить g_daeg до применения к параметрам.
        # Поэтому реализуем свой loop.

        # Собираем градиенты
        grad_norms = []
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is not None:
                    grad_norms.append(float(p.grad.detach().norm().item()))

        if not grad_norms:
            return loss

        grad_std = float(np.std(grad_norms)) if len(grad_norms) > 1 else 0.0
        confidence = float(1.0 / (1.0 + grad_std))

        # Получаем g_daeg из родительского движка
        # (используем прямой вызов родительского step с последующим
        # применением резонансного коэффициента к уже обновлённым весам — 
        # это ablation-safe подход без дублирования Adam логики)

        # ── 2. Вычисляем резонансное ядро ─────────────────────────────────────
        if x_current is not None and self._resonance_enabled:
            k = self._resonant_memory.kernel(x_current)
            self._resonant_memory.update_x_ref(x_current, alpha=self._alpha_ref)
        else:
            k = 1.0

        self.kernel_value = k

        # ── 3. Применяем g_daeg * k к параметрам ─────────────────────────────
        # Сохраняем градиенты, вызываем родительский step (Adam + DAEG),
        # затем корректируем веса резонансным коэффициентом.

        # Запоминаем веса до шага
        params_before = {}
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is not None:
                    params_before[p] = p.data.clone()

        # Родительский шаг (Adam + DAEG модуляция)
        super_loss = super().step(closure=None)

        # Применяем резонансный коэффициент
        if k < 1.0:
            for group in self.param_groups:
                for p in group['params']:
                    if p in params_before:
                        # delta = новые_веса - старые_веса
                        # финальные_веса = старые_веса + k * delta
                        delta = p.data - params_before[p]
                        p.data = params_before[p] + k * delta

        # Обновляем телеметрию
        g_daeg = getattr(self, 'g_daeg', 1.0)
        self.g_resonant = g_daeg * k

        if getattr(self, 'debug', False) or getattr(self, '_debug', False):
            logger.debug(
                "ResonantDAEG | state=%s g_daeg=%.4f k=%.4f g_resonant=%.4f",
                getattr(self, 'current_state', '?'),
                g_daeg, k, self.g_resonant,
            )

        return loss

    def reset_context(self) -> None:
        """Сбросить опорный вход x_ref (например на границе задачи)."""
        self._resonant_memory.reset_x_ref()
        self.kernel_value = 1.0

    @property
    def resonance_info(self) -> dict:
        """Словарь с текущим состоянием резонансного модуля."""
        return {
            'kernel':     self.kernel_value,
            'g_resonant': self.g_resonant,
            'g_daeg':     getattr(self, 'g_daeg', 1.0),
            'state':      getattr(self, 'current_state', 'UNKNOWN'),
            'sigma':      self._sigma,
            'alpha_ref':  self._alpha_ref,
        }
