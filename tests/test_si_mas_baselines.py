"""SI и MAS — соперники НАШЕГО класса (без буфера памяти).

Зачем именно они: DER++ и ER-ACE носят буфер, наш synaptic — нет.
Сравнение с буферными отвечает "догоняем ли методы с памятью".
Только SI/MAS отвечают "лучшие ли мы в СВОЁМ классе".

И честно: наш synaptic выведен из биологии, но математическая форма —
важность повесово + штраф за уход от якоря — это ровно их семейство.
Пока не сравнились, ответить рецензенту "это не SI" нечем.

Тесты держат соперника ЖИВЫМ: важность должна реально накопиться, штраф
реально расти, lambda не быть мёртвой ручкой. Покалеченный соперник
обесценивает любую нашу победу.
"""
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "benchmarks")))

from continual_baselines import SI, MAS, make_continual_baseline  # noqa: E402


def _model():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(6, 12), nn.ReLU(), nn.Linear(12, 4))


def _train_one_task(strat, model, steps=6):
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    torch.manual_seed(1)
    x, y = torch.randn(16, 6), torch.randint(0, 4, (16,))
    strat.on_task_start(model)
    for _ in range(steps):
        opt.zero_grad()
        loss, _ = strat.compute_loss(model, x, y, F.cross_entropy)
        loss.backward()
        opt.step()
        strat.on_step(model)
    loader = [(x, y)]
    strat.on_task_end(model, loader, "cpu")


def test_factory_knows_the_buffer_free_pair():
    assert isinstance(make_continual_baseline("si", 4, 500, .5, .5, 32, 0), SI)
    assert isinstance(make_continual_baseline("mas", 4, 500, .5, .5, 32, 0), MAS)


def test_si_accumulates_importance_along_the_path():
    """Путевой интеграл обязан накопиться — иначе on_step не подключён."""
    m = _model()
    s = SI(lam=1.0)
    _train_one_task(s, m)
    assert s.omega, "важность пуста: on_task_end не отработал"
    total = sum(float(v.abs().sum()) for v in s.omega.values())
    assert total > 0, "важность нулевая: on_step не вызывается или путь не копится"
    assert s.anchor, "якорь не поставлен"


def test_mas_importance_needs_no_labels():
    """MAS считает важность по чувствительности ВЫХОДА, метки не нужны."""
    m = _model()
    s = MAS(lam=1.0)
    _train_one_task(s, m)
    total = sum(float(v.abs().sum()) for v in s.omega.values())
    assert total > 0, "MAS не накопил важность"


def test_penalty_is_zero_on_first_task_and_positive_after():
    """До первого якоря штрафовать не за что; после — есть."""
    m = _model()
    s = SI(lam=1.0)
    assert s.penalty(m) == 0.0
    _train_one_task(s, m)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.5)          # ушли от якоря
    assert float(s.penalty(m).detach()) > 0, "штраф не растёт при уходе от якоря"


def test_reg_lambda_is_not_a_dead_knob():
    """lambda обязана менять величину штрафа — иначе свип бессмысленен."""
    pens = []
    for lam in (1.0, 10.0):
        m = _model()
        s = SI(lam=lam)
        _train_one_task(s, m)
        with torch.no_grad():
            for p in m.parameters():
                p.add_(0.5)
        pens.append(float(s.penalty(m).detach()))
    assert pens[1] > pens[0] * 5, f"lambda — мёртвая ручка: {pens}"


def test_neither_uses_a_memory_buffer():
    """Ключевое отличие от DER++/ER-ACE: буфера нет вообще."""
    for s in (SI(), MAS()):
        assert not hasattr(s, "buf"), f"{s.name} завёл буфер — это уже другой класс"


def test_all_strategies_share_the_same_hook_contract():
    """Цикл зовёт хуки у ЛЮБОЙ стратегии — значит они обязаны быть у всех.

    Регрессия на реальный баг: хуки добавили только SI/MAS, и smoke упал
    с AttributeError на DER++. Юнит-тесты не поймали, потому что проверяли
    SI/MAS в изоляции, а не единство интерфейса.
    """
    m = _model()
    for nm in ("derpp", "er_ace", "si", "mas"):
        s = make_continual_baseline(nm, 4, 500, .5, .5, 32, 0)
        for hook in ("compute_loss", "observe", "on_task_start", "on_step",
                     "on_task_end"):
            assert hasattr(s, hook), f"{nm} не имеет {hook}"
        s.on_task_start(m)
        s.on_step(m)
        s.on_task_end(m, [(torch.randn(4, 6), torch.randint(0, 4, (4,)))], "cpu")
