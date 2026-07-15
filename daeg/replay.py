"""
daeg/replay.py — SLEEP-PHASE REPLAY CONSOLIDATION (DAEG v4)

────────────────────────────────────────────────────────────────────────────
Образ (Кирилл + био): мозг не только тегирует важное наяву (это делает
SynapticConsolidator) — он ещё СПИТ. Во сне гиппокамп переигрывает дневной
опыт, и кора закрепляет след. Бодрствование учит новое; сон возвращается к
старому и не даёт ему стереться.

Здесь это ровно то: `ReplayBuffer` копит прожитые батчи, а `sleep_consolidate`
периодически (обычно на стыке задач) офлайн переигрывает старое:
  * REHEARSAL — реальные шаги оптимизатора по старым данным восстанавливают
    подъеденную новым точность (классический experience-replay, измеримо
    снижает забывание).
  * STRENGTHEN — те же replay-градиенты кормятся в synaptic observe/capture,
    так что метки старого следа не выцветают, пока идёт новая задача.

Это НЕ overlay поверх шага (никакого двойного обновления весов, как в
DeepSeek-эскизе): сон — отдельная явная фаза с собственными шагами по буферу.
Device-safe и CPU-тестируемо: устройство берётся из модели или задаётся явно.
────────────────────────────────────────────────────────────────────────────
"""

from __future__ import annotations

import random
from collections import deque
from typing import Optional, Sequence

import torch


class ReplayBuffer:
    """Резервуарный буфер прожитых мини-батчей (x, y) для фазы сна.

    Хранит detached CPU-копии, чтобы не держать граф и не течь по памяти GPU.
    Резервуарная выборка: при переполнении новый батч с вероятностью
    capacity/seen вытесняет случайный старый — равномерная память обо всём
    прошлом, а не только о недавнем.

    Параметры
    ----------
    capacity : int
        Максимум хранимых батчей. default 256.
    seed : int
        Сид локального ГСЧ (детерминизм, не трогает глобальный random).
    """

    def __init__(self, capacity: int = 256, seed: int = 0):
        self.capacity = capacity
        self._buf: deque = deque()
        self._seen = 0
        self._rng = random.Random(seed)

    def add_batch(self, x: torch.Tensor, y: torch.Tensor) -> None:
        item = (x.detach().to("cpu"), y.detach().to("cpu"))
        self._seen += 1
        if len(self._buf) < self.capacity:
            self._buf.append(item)
        else:
            # Резервуар: заместить случайный элемент с верной вероятностью.
            j = self._rng.randint(0, self._seen - 1)
            if j < self.capacity:
                self._buf[j] = item

    def sample(self, k: int = 1) -> list[tuple[torch.Tensor, torch.Tensor]]:
        if not self._buf:
            return []
        k = min(k, len(self._buf))
        return self._rng.sample(list(self._buf), k)

    def __len__(self) -> int:
        return len(self._buf)


def sleep_consolidate(
    model: torch.nn.Module,
    loss_fn,
    optimizer: torch.optim.Optimizer,
    buffer: ReplayBuffer,
    *,
    n_batches: int = 8,
    sleep_lr_scale: float = 1.0,
    consolidators: Optional[Sequence] = None,
    device: Optional[torch.device | str] = None,
    min_buffer: int = 4,
) -> Optional[float]:
    """Одна фаза сна: офлайн-переигрывание старого опыта из буфера.

    За вызов делает до `n_batches` шагов оптимизатора по случайным старым
    батчам (rehearsal). Если переданы `consolidators` (по одному
    SynapticConsolidator на тензор, в порядке model.parameters()) — их метки
    и якоря тоже обновляются на replay-градиентах (strengthen), не давая
    старому следу выцвести.

    `sleep_lr_scale` временно масштабирует lr групп на время сна (например
    0.5 — сон мягче бодрствования), затем lr восстанавливается точно.

    Возвращает среднюю replay-loss (телеметрия) или None, если буфера мало.
    """
    if len(buffer) < min_buffer:
        return None
    if device is None:
        device = next(model.parameters()).device

    # Временно смягчить lr на время сна; вернуть в точности после.
    saved_lr = None
    if sleep_lr_scale != 1.0:
        saved_lr = [g["lr"] for g in optimizer.param_groups]
        for g in optimizer.param_groups:
            g["lr"] = g["lr"] * sleep_lr_scale

    was_training = model.training
    model.train()
    total, seen = 0.0, 0
    try:
        for (x, y) in buffer.sample(n_batches):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            if consolidators is not None:
                for c, p in zip(consolidators, model.parameters()):
                    if p.grad is not None:
                        c.observe(p.grad)
            optimizer.step()
            if consolidators is not None:
                with torch.no_grad():
                    for c, p in zip(consolidators, model.parameters()):
                        c.capture(p)
            total += float(loss.detach())
            seen += 1
    finally:
        if saved_lr is not None:
            for g, lr in zip(optimizer.param_groups, saved_lr):
                g["lr"] = lr
        if not was_training:
            model.eval()

    return total / seen if seen else None
