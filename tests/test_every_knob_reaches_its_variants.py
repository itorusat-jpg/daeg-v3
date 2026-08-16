"""Каждая ручка обязана РЕАЛЬНО влиять на КАЖДЫЙ вариант из своей области.

Дефект случался ТРИЖДЫ за один день, каждый раз стоил прогонов:
  1. bored_after был зашит и не имел флага;
  2. rho у SAM был зашит;
  3. state_scale был объявлен для hybrid_synaptic, но приделан к другому
     классу — свип дозы дал три побитово одинаковых прогона.

Глазами этот класс не ловится: ручка есть в argparse, доезжает до
подписи, попадает в область действия — и ничего не меняет. Поэтому здесь
машина: для каждой пары (ручка, вариант из её области) конструируем
оптимизатор дважды с разными значениями и требуем РАЗНОГО поведения.

Проверяются ручки уровня ОПТИМИЗАТОРА. Ручки уровня цикла (буфер
соперников, lambda регуляризаторов, метапластичность) живут в run_one и
покрыты своими тестами.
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

from split_cifar_continual import make_variant, _TAG_SCOPE  # noqa: E402

# Список ручек ВЫВОДИТСЯ, а не пишется руками. Ручной список — та же
# ошибка, что мы уже чинили этажом ниже у ключа конфигурации: я перечислял
# поля и забыл два. Здесь перечисление устарело бы при первой новой ручке.
# Правило (Кирилл): чинить не перечислением, а сменой материала.
def _knob_builder(name):
    """Как подать ручку в make_variant, выводя это из её имени."""
    if name.endswith("_scale"):
        factor = name[:-len("_scale")]
        return lambda v: dict(scales={factor: v})
    if name == "adam_lr":
        return lambda v: dict(adam_lr=v)
    return None          # ручка уровня цикла -- покрыта своими тестами


OPTIMIZER_KNOBS = {k: b for k in _TAG_SCOPE
                   if (b := _knob_builder(k)) is not None}
PROBE = {k: (0.5 if k.endswith("_scale") else 1e-4) for k in OPTIMIZER_KNOBS}


# Ablation-варианты, которые САМИ отключают фактор: масштабировать
# выключённое законно бессмысленно, это не мёртвая ручка.
ALREADY_OFF = {
    "state_scale": {"no_state", "only_rubber", "continuum_only"},
    "rubber_scale": {"no_rubber", "only_state", "continuum_only"},
    "continuum_scale": {"no_continuum", "only_state", "only_rubber"},
}


def _behaviour(variant, **kw):
    """Стенд обязан РАЗБУДИТЬ факторы, иначе проверка ничего не значит.

    Резиновость реагирует на КОЛЕБАНИЯ нормы градиента: на одних и тех же
    данных она стоит около 1.0, и её масштабирование ничего не меняет —
    ложная тревога. Поэтому батч пересэмплируется каждый шаг, а шагов
    достаточно, чтобы память о прогибе накопилась.
    """
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(6, 16), nn.ReLU(), nn.Linear(16, 4))
    opt = make_variant(variant, m, **kw)
    g = torch.Generator().manual_seed(1)
    for i in range(120):
        scale = 1.0 + 3.0 * (i % 7) / 7.0        # рвём норму градиента
        x = torch.randn(48, 6, generator=g) * scale
        y = torch.randint(0, 4, (48,), generator=g)
        opt.zero_grad()
        F.cross_entropy(m(x), y).backward()
        opt.step()
    return float(m[2].weight.detach().sum())


def test_optimizer_knobs_reach_every_variant_in_their_scope():
    dead = []
    for knob, build in OPTIMIZER_KNOBS.items():
        scope = _TAG_SCOPE.get(knob)
        assert scope, f"{knob} не имеет объявленной области -- ключ не различит"
        for variant in scope:
            if variant in ALREADY_OFF.get(knob, ()):
                continue          # фактор выключен самой абляцией
            try:
                base = _behaviour(variant)
                moved = _behaviour(variant, **build(PROBE[knob]))
            except Exception as e:                # вариант требует иного стенда
                dead.append(f"{knob} x {variant}: не сконструировался ({e})")
                continue
            if base == moved:
                dead.append(f"{knob} x {variant}: МЁРТВАЯ РУЧКА "
                            f"(оба прогона дали {base})")
    assert not dead, (
        "ручка объявлена для варианта, но не влияет на него — свип даст "
        "одинаковые прогоны и сожжёт поинты:\n  " + "\n  ".join(dead))


def test_scope_is_declared_for_every_optimizer_knob():
    """Ручка без области действия не попадёт в ключ -> свип пропустится."""
    for knob in OPTIMIZER_KNOBS:
        assert knob in _TAG_SCOPE, f"{knob} не объявлен в _TAG_SCOPE"
