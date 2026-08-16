"""Прибор абляции обязан уметь ПРОМЕЖУТОК, а не только края.

Дефект (2026-08-16, класс «прибор без промежутка», найден по принципу
Кирилла «ловить мелкой ячеёй»): было
    state_damp = 1.0 if "state" in disable else <полное значение>
— тумблер. Промежутка не существовало В ЯЗЫКЕ ПРИБОРА, поэтому вопрос
«нужны ли состояния» можно было задать только как да/нет, а «на четверть»
не формулировался вообще. Значит краевые вердикты кладбища — свойство
ПРИБОРА, а не лень измерявшего. Вниманием это не лечится, только заменой
прибора.

Два требования, и оба обязательны:
  1) края воспроизводятся ТОЧНО — иначе все прошлые вердикты недействительны;
  2) середина реально работает — иначе починка декоративная.
"""
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "benchmarks")))
sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..")))

from continual_ablation import AblatedDAEG  # noqa: E402


def _run(**kw):
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4))
    opt = AblatedDAEG(m.parameters(), lr=1e-3, use_meta_tuner=False, **kw)
    torch.manual_seed(1)
    x, y = torch.randn(48, 8), torch.randint(0, 4, (48,))
    for _ in range(30):
        opt.zero_grad()
        F.cross_entropy(m(x), y).backward()
        opt.step()
    return float(m[2].weight.detach().sum())


def test_old_disable_reproduces_exactly():
    """Старые вердикты обязаны совпасть БАЙТ В БАЙТ.

    Иначе переделка прибора обесценила бы всё кладбище задним числом.
    """
    assert _run() == _run(scales={"state": 1.0, "rubber": 1.0, "continuum": 1.0})
    assert _run(disable=("state",)) == _run(scales={"state": 0.0})
    assert _run(disable=("rubber", "continuum")) \
        == _run(scales={"rubber": 0.0, "continuum": 0.0})


def test_the_middle_actually_exists():
    """Пять долей — пять РАЗНЫХ исходов. Иначе промежуток декоративен."""
    vals = [_run(scales={"state": s}) for s in (0.0, 0.25, 0.5, 0.75, 1.0)]
    assert len(set(vals)) == 5, f"доли не различаются: {vals}"


def test_scale_moves_monotonically_between_the_edges():
    """Середина обязана лежать МЕЖДУ краями, а не где попало."""
    lo = _run(scales={"state": 0.0})
    mid = _run(scales={"state": 0.5})
    hi = _run(scales={"state": 1.0})
    assert min(lo, hi) < mid < max(lo, hi), f"{lo} / {mid} / {hi}"


def test_each_factor_is_independent():
    """Ослабление одного фактора не должно менять остальные."""
    a = _run(scales={"state": 0.5})
    b = _run(scales={"rubber": 0.5})
    c = _run(scales={"continuum": 0.5})
    assert len({a, b, c}) == 3, "факторы склеены — доли не независимы"


def test_out_of_range_is_refused_loudly():
    """Молча зажать в диапазон нельзя: это молчаливый откат."""
    m = nn.Linear(4, 2)
    for bad in (-0.1, 1.5):
        try:
            AblatedDAEG(m.parameters(), lr=1e-3, scales={"state": bad})
            assert False, f"доля {bad} принята молча"
        except ValueError:
            pass


def test_unknown_factor_is_refused():
    m = nn.Linear(4, 2)
    try:
        AblatedDAEG(m.parameters(), lr=1e-3, scales={"опечатка": 0.5})
        assert False, "неизвестный фактор принят молча"
    except ValueError:
        pass


# --- регрессия: доза обязана доезжать до ФЛАГМАНСКИХ вариантов ----------

def _run_variant(name, scales=None):
    import sys, os
    sys.path.insert(0, os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "benchmarks")))
    from split_cifar_continual import make_variant
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(6, 16), nn.ReLU(), nn.Linear(16, 4))
    opt = make_variant(name, m, scales=scales)
    torch.manual_seed(1)
    x, y = torch.randn(48, 6), torch.randint(0, 4, (48,))
    for _ in range(30):
        opt.zero_grad()
        F.cross_entropy(m(x), y).backward()
        opt.step()
    return float(m[2].weight.detach().sum())


def test_dose_reaches_the_flagship_variants():
    """Реальный дефект 2026-08-16: шкалы были приделаны к AblatedDAEG, а
    hybrid_synaptic строился на голом AdamWithDAEGModulation. Свип дозы на
    флагмане дал ТРИ ОДИНАКОВЫХ прогона — ручка не была подключена к
    варианту, и поинты сгорели впустую.
    """
    for name in ("hybrid", "hybrid_synaptic"):
        base = _run_variant(name)
        dosed = _run_variant(name, scales={"state": 0.5})
        assert base != dosed, f"доза не влияет на {name} — ручка не подключена"


def test_flagship_defaults_unchanged_byte_for_byte():
    """Смена класса не имеет права сдвинуть уже измеренные результаты."""
    for name in ("hybrid", "hybrid_synaptic"):
        assert _run_variant(name) == _run_variant(
            name, scales={"state": 1.0, "rubber": 1.0, "continuum": 1.0})
