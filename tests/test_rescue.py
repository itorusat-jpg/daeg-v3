"""Булево плато: детектор застревания + перебор средств (идея Кирилла).

Главное требование — НЕ повторить провал meta_tuner. Тот крутил параметры
НЕПРЕРЫВНО, мешал нормальному обучению и проиграл по цифрам (0.8468
против 0.8482 без него). Здесь механизм обязан МОЛЧАТЬ, пока учится, и
срабатывать только на измеренной сигнатуре отказа.

Поэтому тестов два рода: что срабатывает когда надо, И что НЕ срабатывает
когда не надо. Второе важнее.
"""
import math
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..")))

from daeg.rescue import StuckRescue  # noqa: E402


def _opt(lr=1e-3):
    m = nn.Linear(4, 10)
    return m, torch.optim.Adam(m.parameters(), lr=lr)


def test_silent_while_learning():
    """ГЛАВНЫЙ ТЕСТ: пока потеря падает, механизм не трогает НИЧЕГО.

    Именно на этом проиграл meta_tuner — он вмешивался всегда.
    warmup=0 намеренно: проверяем сам детектор, а не прогрев.
    """
    m, opt = _opt()
    r = StuckRescue(opt, n_classes=10, window=20, patience=1, warmup=0,
                    model=m)
    lr0 = opt.param_groups[0]["lr"]
    loss = math.log(10)
    for _ in range(200):
        loss *= 0.99                      # обучение идёт
        assert r.observe(loss) is None, "вмешался в нормальное обучение"
    assert opt.param_groups[0]["lr"] == lr0, "lr тронут без причины"
    assert r.fired == []


def test_fires_on_the_measured_failure_signature():
    """Потеря стоит на уровне случайной -> механизм обязан вмешаться.

    Сигнатура взята из реального замера: застрявший Adam сидел на 2.34
    при случайной 2.30 для десяти классов.
    """
    m, opt = _opt()
    r = StuckRescue(opt, n_classes=10, window=20, patience=1, warmup=0,
                    model=m)
    acted = [r.observe(2.34) for _ in range(60)]
    assert any(a is not None for a in acted), "не заметил застревание"
    assert r.fired, "лестница не тронулась"


def test_ladder_escalates_and_does_not_repeat_itself():
    """Не помогло -> следующее средство, а не то же самое по кругу."""
    m, opt = _opt()
    r = StuckRescue(opt, n_classes=10, window=10, patience=1, warmup=0,
                    model=m)
    for _ in range(500):
        r.observe(math.log(10))           # застряло намертво
    assert len(r.fired) == len(set(r.fired)), f"повторы: {r.fired}"
    assert len(r.fired) >= 3, f"лестница не дошла до верха: {r.fired}"


def test_ladder_stops_when_exhausted():
    """Исчерпав средства, механизм замолкает, а не долбит бесконечно."""
    m, opt = _opt()
    r = StuckRescue(opt, n_classes=10, window=5, patience=1, warmup=0,
                    model=m)
    for _ in range(1000):
        r.observe(math.log(10))
    assert len(r.fired) == len(r.ladder)


def test_lr_actually_drops_on_the_first_rung():
    m, opt = _opt(lr=1e-2)
    r = StuckRescue(opt, n_classes=10, window=5, patience=1, warmup=0,
                    model=m)
    for _ in range(10):
        r.observe(math.log(10))
    assert opt.param_groups[0]["lr"] < 1e-2, "lr не понижен"


def test_moments_are_actually_zeroed():
    """Ступень сброса моментов обязана реально их обнулить."""
    m, opt = _opt()
    x, y = torch.randn(8, 4), torch.randint(0, 10, (8,))
    for _ in range(5):                     # накопить моменты
        opt.zero_grad(); F.cross_entropy(m(x), y).backward(); opt.step()
    before = sum(float(s["exp_avg"].abs().sum())
                 for s in opt.state.values() if "exp_avg" in s)
    assert before > 0, "моменты не накопились -- тест бессмысленен"
    r = StuckRescue(opt, n_classes=10, window=2, patience=1, warmup=0,
                    model=m)
    r.rung = 2                             # сразу на ступень сброса
    r.observe(math.log(10)); r.observe(math.log(10))
    after = sum(float(s["exp_avg"].abs().sum())
                for s in opt.state.values() if "exp_avg" in s)
    assert after == 0.0, f"моменты не обнулены: {after}"


def test_nan_counts_as_stuck():
    """NaN — это тоже застревание, а не повод молчать."""
    m, opt = _opt()
    r = StuckRescue(opt, n_classes=10, window=5, patience=1, warmup=0,
                    model=m)
    acted = [r.observe(float("nan")) for _ in range(20)]
    assert any(a is not None for a in acted), "NaN пропущен"


def test_new_task_resets_the_ladder():
    """Новая задача — новый шанс: лестница начинается сначала."""
    m, opt = _opt()
    r = StuckRescue(opt, n_classes=10, window=5, patience=1, warmup=0,
                    model=m)
    for _ in range(20):
        r.observe(math.log(10))
    assert r.rung > 0
    r.reset_for_new_task()
    assert r.rung == 0


def test_bad_params_refused_loudly():
    m, opt = _opt()
    for kw in (dict(n_classes=1), dict(n_classes=10, margin=0.0),
               dict(n_classes=10, margin=1.0), dict(n_classes=10, window=0),
               dict(n_classes=10, warmup=-1)):
        try:
            StuckRescue(opt, **kw)
            assert False, f"приняты негодные параметры {kw}"
        except ValueError:
            pass


def test_warmup_prevents_the_false_alarm_at_start():
    """Необученная модель ЗАКОНОМЕРНО сидит на случайной потере в начале.

    Реальный дефект 2026-08-16: без прогрева лестница вмешалась на smoke,
    где Adam учился нормально, и сдвинула результат. Это та самая ложная
    тревога, на которой проиграл meta_tuner.
    """
    m, opt = _opt()
    r = StuckRescue(opt, n_classes=10, window=5, patience=1, warmup=100,
                    model=m)
    for _ in range(100):                     # весь прогрев на случайной потере
        assert r.observe(math.log(10)) is None, "сработал во время прогрева"
    assert r.fired == []
    for _ in range(20):                      # прогрев кончился, всё ещё стоит
        r.observe(math.log(10))
    assert r.fired, "после прогрева застревание обязано ловиться"


def test_warmup_restarts_on_new_task():
    """Новая задача начинается с необученной головы -> прогрев нужен снова."""
    m, opt = _opt()
    r = StuckRescue(opt, n_classes=10, window=5, patience=1, warmup=50, model=m)
    for _ in range(200):
        r.observe(math.log(10))
    n_before = len(r.fired)
    r.reset_for_new_task()
    for _ in range(50):
        assert r.observe(math.log(10)) is None, "нет прогрева после сброса"
    assert len(r.fired) == n_before
