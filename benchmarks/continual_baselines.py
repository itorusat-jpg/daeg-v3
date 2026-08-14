"""
benchmarks/continual_baselines.py — MODERN CONTINUAL-LEARNING OPPONENTS

Почему отдельный файл и почему в benchmarks/, а не в daeg/:
это ЧУЖИЕ методы (наши соперники), продуктовый пакет ими не пачкаем.

Что здесь:
  * ReservoirBuffer — по-САМПЛЬНЫЙ резервуарный буфер (не по-батчевый, как
    daeg/replay.py): DER++/ER-ACE требуют независимой выборки отдельных
    примеров, и DER++ ещё хранит логиты момента записи.
  * DERPP   — Dark Experience Replay++ (Buzzega et al., NeurIPS 2020).
  * ERACE   — Asymmetric Cross-Entropy replay (Caccia et al., ICLR 2022).

ЧЕСТНОСТЬ (тот же принцип, что со свипом λ у EWC):
  1. Оба метода реализованы В НАШЕМ цикле, на тех же данных/модели/эпохах —
     иначе сравнение поймает конфаунды чужого пайплайна (аугментация,
     расписание LR), а не разницу методов.
  2. Их гиперпараметры вынесены во флаги и ДОЛЖНЫ быть свипнуты, прежде чем
     заявлять победу. Соперника, настроенного хуже нас, заявлять нельзя.
  3. Оба используют БУФЕР ПАМЯТИ. Наш synaptic — нет. Это и есть главная
     ось сравнения: победа при нулевом буфере ценнее победы по очкам.
"""

from __future__ import annotations

import random
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

_NEG = -1e9   # вместо -inf: безопаснее численно в CE


class ReservoirBuffer:
    """Резервуарная выборка ПО ОТДЕЛЬНЫМ примерам (Vitter, 1985).

    Хранит detached CPU-копии. Равномерная память обо всём потоке, а не
    только о недавнем — это стандарт для ER/DER-семейства.
    """

    def __init__(self, capacity: int = 500, seed: int = 0,
                 store_logits: bool = False):
        self.capacity = capacity
        self.store_logits = store_logits
        self._rng = random.Random(seed)
        self._x: list = []
        self._y: list = []
        self._z: list = []
        self._seen = 0

    def __len__(self) -> int:
        return len(self._x)

    def add(self, x: torch.Tensor, y: torch.Tensor,
            z: Optional[torch.Tensor] = None) -> None:
        for i in range(x.size(0)):
            self._seen += 1
            xi = x[i].detach().to("cpu")
            yi = y[i].detach().to("cpu")
            zi = (z[i].detach().to("cpu")
                  if (self.store_logits and z is not None) else None)
            if len(self._x) < self.capacity:
                self._x.append(xi)
                self._y.append(yi)
                self._z.append(zi)
            else:
                j = self._rng.randint(0, self._seen - 1)
                if j < self.capacity:
                    self._x[j] = xi
                    self._y[j] = yi
                    self._z[j] = zi

    def sample(self, k: int, device) -> Tuple[torch.Tensor, torch.Tensor,
                                              Optional[torch.Tensor]]:
        k = min(k, len(self._x))
        idx = self._rng.sample(range(len(self._x)), k)
        bx = torch.stack([self._x[i] for i in idx]).to(device)
        by = torch.stack([self._y[i] for i in idx]).to(device)
        bz = None
        if self.store_logits and self._z and self._z[idx[0]] is not None:
            bz = torch.stack([self._z[i] for i in idx]).to(device)
        return bx, by, bz


class DERPP:
    """Dark Experience Replay++ (Buzzega et al., NeurIPS 2020).

    L = CE(f(x), y)                      # текущая задача
      + alpha * MSE(f(x1_buf), z1_buf)   # тёмный опыт: логиты момента записи
      + beta  * CE(f(x2_buf), y2_buf)    # обычный rehearsal
    Две НЕЗАВИСИМЫЕ выборки из буфера — это существенно, не опечатка.
    """

    name = "derpp"

    def __init__(self, n_cls: int, capacity: int = 500, alpha: float = 0.5,
                 beta: float = 0.5, sample_batch: int = 32, seed: int = 0):
        self.buf = ReservoirBuffer(capacity, seed, store_logits=True)
        self.alpha = alpha
        self.beta = beta
        self.sample_batch = sample_batch

    def compute_loss(self, model, x, y, criterion):
        logits = model(x)
        loss = criterion(logits, y)
        if len(self.buf) > 0:
            device = x.device
            bx1, _, bz1 = self.buf.sample(self.sample_batch, device)
            if bz1 is not None:
                loss = loss + self.alpha * F.mse_loss(model(bx1), bz1)
            bx2, by2, _ = self.buf.sample(self.sample_batch, device)
            loss = loss + self.beta * criterion(model(bx2), by2)
        return loss, logits

    def observe(self, x, y, logits):
        self.buf.add(x, y, logits)


class ERACE:
    """ER-ACE — Asymmetric Cross-Entropy (Caccia et al., ICLR 2022).

    Ключ метода: для ВХОДЯЩИХ примеров логиты маскируются до
    {классы текущего батча} + {ещё не виденные классы}. Так новые классы
    не «задавливают» старые. Для примеров ИЗ БУФЕРА — обычная CE по всем.
    Асимметрия и есть весь метод.
    """

    name = "er_ace"

    def __init__(self, n_cls: int, capacity: int = 500,
                 sample_batch: int = 32, seed: int = 0):
        self.buf = ReservoirBuffer(capacity, seed, store_logits=False)
        self.n_cls = n_cls
        self.sample_batch = sample_batch
        self._seen = torch.zeros(n_cls, dtype=torch.bool)

    def compute_loss(self, model, x, y, criterion):
        device = x.device
        logits = model(x)
        present = torch.unique(y)
        seen = self._seen.to(device)
        allow = torch.zeros(self.n_cls, dtype=torch.bool, device=device)
        allow[present] = True
        allow |= ~seen                      # ещё не виденные — разрешены
        masked = logits.masked_fill(~allow.unsqueeze(0), _NEG)
        loss = criterion(masked, y)
        if len(self.buf) > 0:
            bx, by, _ = self.buf.sample(self.sample_batch, device)
            loss = loss + criterion(model(bx), by)   # буфер — БЕЗ маски
        self._seen[present.to("cpu")] = True         # обновляем ПОСЛЕ маски
        return loss, logits

    def observe(self, x, y, logits):
        self.buf.add(x, y)


def make_continual_baseline(name: str, n_cls: int, capacity: int,
                            alpha: float, beta: float, sample_batch: int,
                            seed: int):
    """Фабрика. Возвращает None, если имя не из этого набора."""
    if name == "derpp":
        return DERPP(n_cls, capacity, alpha, beta, sample_batch, seed)
    if name == "er_ace":
        return ERACE(n_cls, capacity, sample_batch, seed)
    return None
