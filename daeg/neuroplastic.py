"""
daeg/neuroplastic.py — NEUROPLASTIC GRADIENT MODULATION (DAEG v4, opt-in)

────────────────────────────────────────────────────────────────────────────
Палитра био-модуляций градиента (из идей Кирилла / DeepSeek 2026-07). Не ядро:
каждый член — ОТДЕЛЬНЫЙ флаг (дефолт OFF), чтобы оценить по достоинству каждый
сам по себе. "Есть потенциал, есть риск — пробуем, но изолированно."

Четыре члена (каждый включается независимо):
  * self_inhibition   — само-торможение: рано в обучении гасит мелкий шум
                        (g *= 1 - α·e^{-βt}·σ(‖g‖)). Успокаивает старт.
  * surround_suppression — усиление НОВИЗНЫ: градиент, резко отличный от
                        недавней истории, усиливается (k = 1 + γ·(1-e^{-Δ/2σ²})).
                        Это рисковый член — усиливает расхождение; поэтому
                        изолирован и по умолчанию выключен.
  * top_down          — нисходящая модуляция: глубокие слои (ближе к выходу)
                        получают больше веса ошибки при высокой loss.
  * plasticity        — удержание важных весов: к градиенту добавляется тяга,
                        сохраняющая крупные (важные) веса (ε·p·importance).

Применение (вне ядра, поверх обычного шага):
    mod = NeuroplasticModulator(surround_suppression=True)   # один член соло
    ...
    loss.backward()
    params = [p for p in model.parameters()]
    grads  = [p.grad for p in params]
    for p, g in zip(params, mod.modulate(params, grads, float(loss))):
        if g is not None:
            p.grad = g
    optimizer.step()

Чисто: НЕ делает своего шага весов (никакого двойного обновления) — только
форматирует .grad, а шаг остаётся за твоим оптимизатором. Все флаги OFF →
modulate() возвращает градиенты без изменений (тождество).
────────────────────────────────────────────────────────────────────────────
"""

from __future__ import annotations

import math
from typing import Optional, Sequence

import torch


class NeuroplasticModulator:
    """Опциональный модулятор градиента; каждый эффект — свой флаг (дефолт OFF)."""

    def __init__(
        self,
        alpha: float = 0.1,
        beta: float = 0.03,
        gamma: float = 0.1,
        sigma: float = 1.0,
        delta: float = 0.1,
        epsilon: float = 0.005,
        self_inhibition: bool = False,
        surround_suppression: bool = False,
        top_down: bool = False,
        plasticity: bool = False,
    ):
        self.alpha, self.beta = alpha, beta
        self.gamma, self.sigma = gamma, sigma
        self.delta, self.epsilon = delta, epsilon
        self.self_inhibition = self_inhibition
        self.surround_suppression = surround_suppression
        self.top_down = top_down
        self.plasticity = plasticity
        self._t = 0
        self._prev: Optional[list] = None

    @property
    def any_on(self) -> bool:
        return (self.self_inhibition or self.surround_suppression
                or self.top_down or self.plasticity)

    def modulate(
        self,
        params: Sequence[torch.Tensor],
        grads: Sequence[Optional[torch.Tensor]],
        loss: float,
    ) -> list[Optional[torch.Tensor]]:
        """Вернуть модулированные копии градиентов (None остаются None).

        Все флаги OFF → те же градиенты без изменений (тождество, no-op).
        """
        self._t += 1
        if not self.any_on:
            return list(grads)

        n = len(params)
        out: list[Optional[torch.Tensor]] = []
        loss_sig = 1.0 / (1.0 + math.exp(-loss))   # sigmoid(loss), scalar

        for i, (p, g) in enumerate(zip(params, grads)):
            if g is None:
                out.append(None)
                continue
            gm = g

            if self.self_inhibition:
                decay = math.exp(-self.beta * self._t)
                g_self = 1.0 - self.alpha * decay * torch.sigmoid(gm.norm())
                gm = gm * g_self

            if self.surround_suppression and self._prev is not None:
                pg = self._prev[i]
                if pg is not None:
                    diff = (gm - pg).norm() ** 2
                    novelty = 1.0 - torch.exp(-diff / (2 * self.sigma ** 2))
                    gm = gm * (1.0 + self.gamma * novelty)

            if self.top_down:
                depth = (i + 1) / n            # later params ~ deeper
                gm = gm * (1.0 + self.delta * loss_sig * depth)

            if self.plasticity:
                importance = torch.sigmoid(p.abs() / (p.abs().mean() + 1e-8))
                gm = gm + self.epsilon * p * importance

            out.append(gm)

        # remember detached grads for next-step novelty comparison
        self._prev = [g.detach().clone() if g is not None else None
                      for g in grads]
        return out
