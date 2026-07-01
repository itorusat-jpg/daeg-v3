"""
daeg/resonant_pure.py — DAEG PURE + Resonant Kernel

ResonantDAEGPure: синтез DAEG PURE (SGD + gradient modulation) и резонансного ядра.

Математика:
    g_final = g_daeg_pure(t) · k(x_t, x_ref)

где k — гауссово ядро сходства по входу.

Использование:
    from daeg.resonant_pure import ResonantDAEGPure
    from daeg.configs import CONFIG_DEFAULT
    import copy, torch

    cfg = copy.deepcopy(CONFIG_DEFAULT)
    cfg['training']['total_steps'] = 5000

    model = MyModel()
    sgd = torch.optim.SGD(model.parameters(), lr=1e-2)
    daeg = ResonantDAEGPure(cfg, sigma=1.0, alpha_ref=0.05)

    for x, y in dataloader:
        sgd.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()

        probs  = torch.softmax(logits, dim=1).mean(0).detach()
        rhythm = step / total_steps

        for p in model.parameters():
            if p.grad is None:
                continue
            p.grad = daeg.modulate_gradient(
                p.grad, probs, float(loss), rhythm, id(p),
                x_current=x
            )

        sgd.step()
"""

from __future__ import annotations

import math
import torch
from daeg.core import DAEGOptimizer
from daeg.memory import DAEGMemory


class ResonantDAEGPure:
    """
    DAEG PURE gradient modulator + резонансное ядро сходства.

    Параметры
    ----------
    config : dict
        Стандартный DAEG config (CONFIG_DEFAULT или CONFIG_MASTER).
    sigma : float
        Ширина гауссова ядра (default 1.0).
    alpha_ref : float
        Скорость EMA-обновления x_ref (default 0.05).
    resonance_enabled : bool
        Отключить для ablation (default True).
    """

    def __init__(
        self,
        config: dict,
        sigma: float = 1.0,
        alpha_ref: float = 0.05,
        resonance_enabled: bool = True,
    ):
        # Расширяем конфиг резонансными параметрами
        cfg = dict(config)
        cfg['resonance'] = {
            'sigma':   sigma,
            'enabled': resonance_enabled,
        }

        self._base     = DAEGOptimizer(cfg)
        self._memory_r = DAEGMemory(cfg)   # отдельная память для ядра
        self._alpha    = alpha_ref
        self._enabled  = resonance_enabled
        self._sigma    = sigma

        # Телеметрия
        self.kernel_value: float = 1.0

    def modulate_gradient(
        self,
        gradient: torch.Tensor,
        probs: torch.Tensor,
        loss: float,
        rhythm: float,
        param_id: int,
        x_current: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Модулировать градиент через DAEG PURE + резонансное ядро.

        Параметры
        ----------
        gradient : torch.Tensor
            Градиент параметра p.
        probs : torch.Tensor
            Вероятности выходов (softmax).
        loss : float
            Скалярное значение потерь.
        rhythm : float
            Прогресс обучения в [0, 1].
        param_id : int
            id(p) для per-parameter состояния.
        x_current : torch.Tensor, optional
            Текущий батч входов для вычисления ядра.

        Возвращает
        ----------
        torch.Tensor
            Модулированный градиент.
        """
        # Базовая DAEG PURE модуляция
        g_mod = self._base.modulate_gradient(
            gradient, probs, loss, rhythm, param_id
        )

        # Резонансное ядро
        if x_current is not None and self._enabled:
            k = self._memory_r.kernel(x_current)
            self._memory_r.update_x_ref(x_current, alpha=self._alpha)
            self.kernel_value = k
            g_mod = g_mod * k

        return g_mod

    def reset_context(self) -> None:
        """Сбросить x_ref."""
        self._memory_r.reset_x_ref()
        self.kernel_value = 1.0

    @property
    def resonance_info(self) -> dict:
        return {
            'kernel':  self.kernel_value,
            'sigma':   self._sigma,
            'alpha':   self._alpha,
            'enabled': self._enabled,
        }
