"""
daeg/rescue.py — БУЛЕВО ПЛАТО: детектор застревания + лестница спасения

────────────────────────────────────────────────────────────────────────────
Идея Кирилла (2026-08-16): не подкручивать непрерывно, а поставить машину
МЕЖДУ машинами. Она читает, где не так, и подставляет другое. Не подошло —
следующее. Перебирает, пока не сядет. Точки между точками.

Чем это ОТЛИЧАЕТСЯ от существующего meta_tuner (который измерен и ПРОИГРАЛ,
0.8468 против 0.8482 без него, «worst even on its designed scenario»):
  meta_tuner: НЕПРЕРЫВНО крутит lr по состояниям психики, всегда, даже
              когда всё хорошо. Поэтому и мешал.
  здесь:      МОЛЧИТ, пока обучение идёт. Срабатывает только на
              измеренной сигнатуре ОТКАЗА и переключает режим дискретно.
Разные механизмы, а не переформулировка.

СИГНАТУРА ОТКАЗА — измерена 2026-08-16, не выдумана. Голый Adam при
lr=1e-3 на смене задачи садится на потерю ~ln(C) (2.34 при 2.30 для
десяти классов) и точность ровно случайную, и сам не выходит за 5 эпох.
То есть «не учит вообще» отличимо от «учит медленно» ОДНОЗНАЧНО: потеря
не опускается ниже случайной.

ЧЕСТНАЯ РАМКА. Это КАНДИДАТ, default OFF. Он обязан выиграть на своём
профиле (застревание) прежде чем что-то заявлять. Механизм, который
срабатывает когда не надо, вреден — meta_tuner ровно этим и проиграл.
────────────────────────────────────────────────────────────────────────────
"""

from __future__ import annotations

import math
from typing import Callable, List, Optional

import torch

PHI_INV = 0.6180339887498949


class StuckRescue:
    """Замечает, что обучение стоит, и перебирает средства, пока не пойдёт.

    Параметры
    ---------
    optimizer : оптимизатор, чей lr правим.
    n_classes : число классов В ТЕКУЩЕЙ ЗАДАЧЕ — задаёт уровень случайной
        потери ln(C). НЕ ширина головы! Голова у нас общая на 100 классов,
        а застревание выглядит как случайность внутри своих десяти: потеря
        садится на ln(10)=2.30, а не на ln(100)=4.61. Прогон 2026-08-16
        передал сюда 100 — порог встал на 4.375, застревание на 2.34 под
        него не подошло, спасение молчало все три сида (цифры совпали с
        контролем до пятого знака).
    window : сколько шагов усредняем потерю перед вердиктом.
    margin : насколько ниже случайной должна быть потеря, чтобы считать,
        что обучение ИДЁТ. 0.05 = на 5% ниже ln(C).
    patience : сколько подряд окон должны показать застревание, прежде чем
        сработать. Защита от ложной тревоги на трудном старте.
    steps_per_task : сколько шагов оптимизатора реально будет на задаче.
        Не для расчёта, а ДЛЯ ОТКАЗА: если warmup + window*patience больше
        этого числа, лестница не успеет никогда, и объект падает вместо
        того чтобы тихо ничего не делать. Тот же прогон: 100 + 50*2 = 200
        при 195 доступных — механизм был нем даже с верным уровнем.
        None = не проверять (вызывающий не знает бюджета).
    model : нужна только для ступеней, трогающих веса (сброс головы).
    """

    def __init__(self, optimizer, n_classes: int, window: int = 30,
                 margin: float = 0.05, patience: int = 2,
                 warmup: int = 60,
                 steps_per_task: Optional[int] = None,
                 model: Optional[torch.nn.Module] = None):
        if n_classes < 2:
            raise ValueError(f"n_classes должно быть >= 2, дано {n_classes}")
        if not 0.0 < margin < 1.0:
            raise ValueError(f"margin должен быть в (0,1), дано {margin}")
        if window < 1 or patience < 1:
            raise ValueError("window и patience должны быть >= 1")
        if warmup < 0:
            raise ValueError(f"warmup должен быть >= 0, дано {warmup}")
        # ОТКАЗ ВМЕСТО НЕМОТЫ. Молчаливо неисполнимая настройка опаснее
        # падения: она даёт CSV, неотличимый от честного «механизм не помог».
        need = warmup + window * patience
        if steps_per_task is not None and need > steps_per_task:
            raise ValueError(
                f"спасение не успеет сработать: нужно {need} шагов "
                f"(прогрев {warmup} + окно {window} x терпение {patience}), "
                f"а на задаче их {steps_per_task}. Уменьши прогрев/окно "
                f"или подними эпохи — молча промолчать нельзя.")
        self.opt = optimizer
        self._base_lr = [g["lr"] for g in optimizer.param_groups]
        self.model = model
        self.chance_loss = math.log(n_classes)
        self.window = window
        self.margin = margin
        self.patience = patience
        # ПРОГРЕВ. В самом начале необученная модель ЗАКОНОМЕРНО сидит на
        # случайной потере -- это не застревание, это старт. Без прогрева
        # детектор срабатывает на первых же шагах и калечит нормальное
        # обучение. Поймано боевым прогоном 2026-08-16: на smoke, где Adam
        # учился нормально, лестница вмешалась и сдвинула результат.
        # Ровно та ложная тревога, на которой проиграл meta_tuner.
        self.warmup = warmup
        self._seen = 0

        self._buf: List[float] = []
        self._bad_windows = 0
        self.rung = 0                 # какая ступень лестницы уже пройдена
        self.fired: List[str] = []    # телеметрия: что и когда сработало

        self.ladder: List[Callable[[], str]] = [
            self._lr_down_phi,
            self._lr_down_phi2,
            self._reset_moments,
            self._reinit_head,
        ]

    # ── детектор ──────────────────────────────────────────────────────

    def _is_stuck(self) -> bool:
        """Потеря НЕ опустилась заметно ниже случайной — обучения нет."""
        mean = sum(self._buf) / len(self._buf)
        return mean >= self.chance_loss * (1.0 - self.margin)

    # ── ступени лестницы (снизу вверх по разрушительности) ────────────

    def _scale_lr(self, k: float) -> None:
        # ДНО. Ступень сбрасывается на новой задаче ("новый шанс"), а
        # сниженный lr — нет: он и есть найденная настройка. Но без дна
        # десять задач по две ступени уводят lr в phi^-30, и спасение
        # становится замаскированным монотонным затуханием, неотличимым
        # от расписания. Поймано живым smoke 2026-08-16: ложная тревога
        # на учащейся сети роняла точность от задачи к задаче.
        # Глубже собственной лестницы (phi^-1 * phi^-2 = phi^-3) механизм
        # опускаться не вправе; даём один запас — phi^-4.
        for g, base in zip(self.opt.param_groups, self._base_lr):
            g["lr"] = max(g["lr"] * k, base * PHI_INV ** 4)

    def _lr_down_phi(self) -> str:
        self._scale_lr(PHI_INV)
        return "lr x phi^-1"

    def _lr_down_phi2(self) -> str:
        self._scale_lr(PHI_INV ** 2)
        return "lr x phi^-2"

    def _reset_moments(self) -> str:
        """Сбросить накопленные моменты: плохая оценка кривизны держит на дне."""
        n = 0
        for g in self.opt.param_groups:
            for p in g["params"]:
                st = self.opt.state.get(p)
                if not st:
                    continue
                for key in ("exp_avg", "exp_avg_sq", "momentum_buffer"):
                    if key in st and torch.is_tensor(st[key]):
                        st[key].zero_()
                        n += 1
        return f"сброс моментов ({n} тензоров)"

    @torch.no_grad()
    def _reinit_head(self) -> str:
        """Переинициализировать ПОСЛЕДНИЙ линейный слой — частое место смерти."""
        if self.model is None:
            return "сброс головы пропущен (модель не передана)"
        last = None
        for mod in self.model.modules():
            if isinstance(mod, torch.nn.Linear):
                last = mod
        if last is None:
            return "сброс головы пропущен (нет Linear)"
        last.reset_parameters()
        return "переинициализация головы"

    # ── основной вход ─────────────────────────────────────────────────

    def observe(self, loss: float) -> Optional[str]:
        """Звать каждый шаг. Возвращает описание меры, если она применена."""
        self._seen += 1
        if self._seen <= self.warmup:
            return None                      # прогрев: детектор не взведён
        if not math.isfinite(loss):
            loss = self.chance_loss          # NaN считаем застреванием
        self._buf.append(float(loss))
        if len(self._buf) < self.window:
            return None
        stuck = self._is_stuck()
        self._buf.clear()

        if not stuck:
            self._bad_windows = 0
            return None
        self._bad_windows += 1
        if self._bad_windows < self.patience:
            return None
        self._bad_windows = 0

        if self.rung >= len(self.ladder):
            return None                      # лестница исчерпана
        action = self.ladder[self.rung]()
        self.rung += 1
        self.fired.append(action)
        return action

    def reset_for_new_task(self) -> None:
        """На стыке задач лестница начинается заново: новая задача — новый шанс."""
        self._buf.clear()
        self._bad_windows = 0
        self.rung = 0
        self._seen = 0                       # прогрев и на новой задаче
