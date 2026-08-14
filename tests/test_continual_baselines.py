"""Тесты соперников DER++/ER-ACE (benchmarks/continual_baselines.py).

Смысл: перед тем как жечь поинты Colab, механически убедиться, что мы НЕ
покалечили соперника. Ослабленный соперник = недостоверное сравнение, а
достоверность и есть наш товар.
"""
import os
import sys

import pytest
import torch
import torch.nn as nn

sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "benchmarks")))

from continual_baselines import (  # noqa: E402
    DERPP, ERACE, ReservoirBuffer, make_continual_baseline)


# --------------------------------------------------------------- buffer
def test_reservoir_respects_capacity():
    buf = ReservoirBuffer(capacity=10, seed=0)
    for _ in range(20):
        buf.add(torch.randn(4, 3), torch.randint(0, 5, (4,)))
    assert len(buf) == 10


def test_reservoir_returns_logits_only_when_asked():
    with_z = ReservoirBuffer(capacity=8, seed=0, store_logits=True)
    with_z.add(torch.randn(4, 3), torch.randint(0, 5, (4,)), torch.randn(4, 5))
    _, _, z = with_z.sample(2, "cpu")
    assert z is not None and z.shape == (2, 5)

    no_z = ReservoirBuffer(capacity=8, seed=0, store_logits=False)
    no_z.add(torch.randn(4, 3), torch.randint(0, 5, (4,)))
    _, _, z2 = no_z.sample(2, "cpu")
    assert z2 is None


def test_reservoir_sample_never_exceeds_stored():
    buf = ReservoirBuffer(capacity=100, seed=0)
    buf.add(torch.randn(3, 3), torch.randint(0, 5, (3,)))
    x, y, _ = buf.sample(32, "cpu")   # просим больше, чем есть
    assert x.shape[0] == 3 and y.shape[0] == 3


# --------------------------------------------------------------- ER-ACE
def test_erace_masks_old_seen_classes_out_of_incoming_loss():
    """ЯДРО МЕТОДА: градиент входящего батча НЕ давит старые классы.

    Это и есть асимметрия ER-ACE. Если бы маска не работала, старые классы
    получали бы отрицательный градиент и забывание росло — то есть мы бы
    померили не ER-ACE, а обычный replay.
    """
    torch.manual_seed(0)
    strat = ERACE(n_cls=10, capacity=100, sample_batch=4, seed=0)
    strat._seen[:6] = True            # задачи 1-3 уже пройдены (классы 0..5)

    model = nn.Linear(4, 10)
    x = torch.randn(8, 4)
    y = torch.randint(6, 8, (8,))     # текущая задача: классы 6,7

    loss, logits = strat.compute_loss(model, x, y, nn.CrossEntropyLoss())
    loss.backward()
    g = model.bias.grad

    assert g[:6].abs().max() < 1e-6, "старые классы должны быть замаскированы"
    assert g[6:].abs().max() > 1e-6, "разрешённые классы должны учиться"
    assert logits.shape == (8, 10)


def test_erace_first_task_has_no_mask():
    """На первой задаче маскировать нечего — обычная CE по всем классам."""
    torch.manual_seed(0)
    strat = ERACE(n_cls=10, capacity=100, sample_batch=4, seed=0)
    model = nn.Linear(4, 10)
    x, y = torch.randn(8, 4), torch.randint(0, 2, (8,))
    loss, _ = strat.compute_loss(model, x, y, nn.CrossEntropyLoss())
    loss.backward()
    # ни один класс не выключен: градиент есть по всему слою
    assert model.bias.grad.abs().max() > 1e-6


def test_erace_marks_classes_seen_after_the_batch():
    strat = ERACE(n_cls=10, capacity=100, sample_batch=4, seed=0)
    model = nn.Linear(4, 10)
    strat.compute_loss(model, torch.randn(6, 4), torch.full((6,), 3),
                       nn.CrossEntropyLoss())
    assert bool(strat._seen[3]) is True
    assert bool(strat._seen[7]) is False


# --------------------------------------------------------------- DER++
def test_derpp_adds_terms_only_when_buffer_is_filled():
    torch.manual_seed(0)
    model = nn.Linear(4, 5)
    ce = nn.CrossEntropyLoss()
    x, y = torch.randn(8, 4), torch.randint(0, 5, (8,))

    strat = DERPP(n_cls=5, capacity=64, alpha=0.5, beta=0.5,
                  sample_batch=4, seed=0)
    empty_loss, logits = strat.compute_loss(model, x, y, ce)
    plain = ce(model(x), y)
    assert torch.allclose(empty_loss, plain), "пустой буфер = чистая CE"

    strat.observe(x, y, logits.detach())
    filled_loss, _ = strat.compute_loss(model, x, y, ce)
    assert filled_loss.item() > plain.item(), "заполненный буфер добавляет члены"


def test_derpp_stores_dark_experience_logits():
    """DER++ обязан хранить ЛОГИТЫ, а не только метки — в этом весь метод."""
    model = nn.Linear(4, 5)
    strat = DERPP(n_cls=5, capacity=64, sample_batch=4, seed=0)
    x, y = torch.randn(8, 4), torch.randint(0, 5, (8,))
    _, logits = strat.compute_loss(model, x, y, nn.CrossEntropyLoss())
    strat.observe(x, y, logits.detach())
    _, _, z = strat.buf.sample(4, "cpu")
    assert z is not None and z.shape == (4, 5)


def test_derpp_alpha_beta_actually_move_the_loss():
    """Защита от мёртвого кноба: alpha/beta обязаны менять результат."""
    torch.manual_seed(0)
    model = nn.Linear(4, 5)
    ce = nn.CrossEntropyLoss()
    x, y = torch.randn(8, 4), torch.randint(0, 5, (8,))

    losses = []
    for a, b in ((0.0, 0.0), (1.0, 1.0)):
        s = DERPP(n_cls=5, capacity=64, alpha=a, beta=b,
                  sample_batch=4, seed=0)
        _, lg = s.compute_loss(model, x, y, ce)
        s.observe(x, y, lg.detach())
        l, _ = s.compute_loss(model, x, y, ce)
        losses.append(l.item())
    assert losses[0] != pytest.approx(losses[1]), "alpha/beta — мёртвые кнобы!"


# --------------------------------------------------------------- factory
def test_factory_returns_none_for_daeg_variants():
    """Фабрика не должна перехватывать наши собственные варианты."""
    assert make_continual_baseline("hybrid_synaptic", 10, 500, .5, .5, 32, 0) is None
    assert make_continual_baseline("adam", 10, 500, .5, .5, 32, 0) is None
    assert isinstance(make_continual_baseline("derpp", 10, 500, .5, .5, 32, 0), DERPP)
    assert isinstance(make_continual_baseline("er_ace", 10, 500, .5, .5, 32, 0), ERACE)
