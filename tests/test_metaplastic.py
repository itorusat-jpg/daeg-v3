"""Метапластичность повесово: гейт обязан РАБОТАТЬ, а не сокращаться.

Главный тест здесь — первый. Он доказывает, что «очевидная» реализация
(умножить градиент на pi) под Adam НИЧЕГО НЕ ДЕЛАЕТ: Adam считает шаг как
m/sqrt(v), а умножение градиента даёт (m*pi)/(sqrt(v)*pi) — множитель
сокращается. Ручка доезжала бы до формулы, тесты бы проходили, эффекта
не было бы. Мёртвый кноб, спрятанный в математике оптимизатора.

Поэтому гейт применяется к фактическому смещению веса ПОСЛЕ шага.
"""
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..")))

from daeg.metaplastic import MetaplasticGate  # noqa: E402


def _net():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(6, 12), nn.ReLU(), nn.Linear(12, 4))


def _data():
    torch.manual_seed(1)
    return torch.randn(32, 6), torch.randint(0, 4, (32,))


def test_the_obvious_implementation_is_cancelled_by_adam():
    """ДОКАЗАТЕЛЬСТВО ЛОВУШКИ: умножение ГРАДИЕНТА под Adam не работает.

    Если этот тест когда-нибудь упадёт — значит поведение Adam изменилось
    и обоснование конструкции надо пересмотреть.
    """
    x, y = _data()
    outs = []
    for scale in (1.0, 0.1):          # сильно разные множители градиента
        torch.manual_seed(0)
        m = _net()
        opt = torch.optim.Adam(m.parameters(), lr=1e-2)
        for _ in range(20):
            opt.zero_grad()
            F.cross_entropy(m(x), y).backward()
            for p in m.parameters():
                p.grad.mul_(scale)     # <- «очевидная» реализация гейта
            opt.step()
        outs.append(float(m[2].weight.detach().sum()))
    rel = abs(outs[0] - outs[1]) / max(abs(outs[0]), 1e-9)
    assert rel < 0.05, (
        f"ожидали, что Adam почти сократит множитель градиента, "
        f"но расхождение {rel:.1%} -- обоснование конструкции пересмотреть")


def test_our_gate_is_not_cancelled():
    """А гейт на СМЕЩЕНИИ веса меняет результат по-настоящему."""
    x, y = _data()
    outs = []
    for lam in (0.0, 50.0):
        torch.manual_seed(0)
        m = _net()
        opt = torch.optim.Adam(m.parameters(), lr=1e-2)
        g = MetaplasticGate(m.parameters(), lam=lam, rho=0.9)
        for _ in range(20):
            opt.zero_grad()
            F.cross_entropy(m(x), y).backward()
            g.before_step()
            opt.step()
            g.after_step()
        outs.append(float(m[2].weight.detach().sum()))
    assert outs[0] != outs[1], "гейт не влияет — механизм мёртв"


def test_lambda_zero_is_exact_no_op():
    """lam=0 обязан быть ТОЧНЫМ тождеством: механизм выключен."""
    x, y = _data()
    torch.manual_seed(0)
    m1 = _net()
    o1 = torch.optim.Adam(m1.parameters(), lr=1e-2)
    torch.manual_seed(0)
    m2 = _net()
    o2 = torch.optim.Adam(m2.parameters(), lr=1e-2)
    g = MetaplasticGate(m2.parameters(), lam=0.0)
    for _ in range(10):
        o1.zero_grad(); F.cross_entropy(m1(x), y).backward(); o1.step()
        o2.zero_grad(); F.cross_entropy(m2(x), y).backward()
        g.before_step(); o2.step(); g.after_step()
    for a, b in zip(m1.parameters(), m2.parameters()):
        assert torch.allclose(a, b, atol=1e-7), "lam=0 изменил поведение"


def test_lambda_is_not_a_dead_knob():
    """Разные lam -> разная средняя пластичность."""
    x, y = _data()
    means = []
    for lam in (1.0, 100.0):
        torch.manual_seed(0)
        m = _net()
        opt = torch.optim.Adam(m.parameters(), lr=1e-2)
        g = MetaplasticGate(m.parameters(), lam=lam, rho=0.9)
        for _ in range(15):
            opt.zero_grad(); F.cross_entropy(m(x), y).backward()
            g.before_step(); opt.step(); g.after_step()
        means.append(g.mean_plasticity())
    assert means[1] < means[0], f"lam не влияет на пластичность: {means}"


def test_plasticity_stays_inside_the_bounds():
    """pi в [floor, 1]: гейт НИКОГДА не усиливает шаг и не замораживает."""
    x, y = _data()
    torch.manual_seed(0)
    m = _net()
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    g = MetaplasticGate(m.parameters(), lam=1e4, rho=0.5, floor=0.05)
    for _ in range(25):
        opt.zero_grad(); F.cross_entropy(m(x), y).backward()
        g.before_step(); opt.step(); g.after_step()
    for pi in g.plasticity():
        assert float(pi.min()) >= 0.05 - 1e-6, "пробит пол пластичности"
        assert float(pi.max()) <= 1.0 + 1e-6, "гейт УСИЛИВАЕТ шаг"


def test_loaded_weights_harden_and_idle_ones_stay_soft():
    """Суть механизма: несущий нагрузку вес твердеет, простаивающий — нет."""
    torch.manual_seed(0)
    p = nn.Parameter(torch.zeros(4))
    g = MetaplasticGate([p], lam=10.0, rho=0.5)
    for _ in range(20):
        p.grad = torch.tensor([1.0, 0.0, 0.0, 0.0])   # нагружен только 0-й
        g.before_step()
        with torch.no_grad():
            p.add_(-0.01 * p.grad)
        g.after_step()
    pi = g.plasticity()[0]
    assert float(pi[0]) < float(pi[1]), (
        f"нагруженный вес не затвердел: {pi.tolist()}")
    assert float(pi[1]) > 0.99, "простаивающий вес потерял пластичность"


def test_bad_params_are_refused_loudly():
    p = [nn.Parameter(torch.zeros(3))]
    for kw in (dict(lam=-1.0), dict(rho=1.0), dict(floor=0.0), dict(floor=2.0)):
        try:
            MetaplasticGate(p, **kw)
            assert False, f"приняты негодные параметры {kw}"
        except ValueError:
            pass
