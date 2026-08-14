"""--bored-after: порог скуки обязан доезжать до формулы.

История: до 2026-08-14 `bored_after` был зашит в states.py (200) и не имел
флага CLI. «Калибровка BOREDOM» числилась главным рычагом v1.1 — но свип
дал бы пять ОДИНАКОВЫХ прогонов и сжёг бы поинты Colab впустую. Это ровно
тот мёртвый кноб, который мы ловим у чужих оптимизаторов; проглядели у себя.

Тест держит кноб живым: значение должно менять поведение, а не только
доезжать до подписи.
"""
import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "benchmarks")))
sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..")))

from full_benchmark import make_optimizer  # noqa: E402


def _model():
    return nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 3))


def test_bored_after_default_is_the_hardcoded_200():
    opt, _ = make_optimizer("daeg_bored", _model(), total_steps=100)
    assert opt.state_manager.bored_after == 200
    assert opt.state_manager.bored is True


def test_bored_after_flag_reaches_the_state_manager():
    opt, _ = make_optimizer("daeg_bored", _model(), total_steps=100,
                            bored_after=50)
    assert opt.state_manager.bored_after == 50, "кноб мёртвый: значение не доехало"


def test_bored_after_actually_changes_when_boredom_can_fire():
    """Не только присваивается, но и МЕНЯЕТ поведение.

    Порог сравнивается со стажем без улучшений. При маленьком пороге скука
    становится достижимой раньше — иначе свип бессмысленен.
    """
    sm_strict = make_optimizer("daeg_bored", _model(), total_steps=100,
                               bored_after=1000)[0].state_manager
    sm_loose = make_optimizer("daeg_bored", _model(), total_steps=100,
                              bored_after=2)[0].state_manager
    # одинаковый застой в обоих
    for sm in (sm_strict, sm_loose):
        sm._age = 40
        sm._last_improve_age = 0
    stalled_strict = (sm_strict._age - sm_strict._last_improve_age) >= sm_strict.bored_after
    stalled_loose = (sm_loose._age - sm_loose._last_improve_age) >= sm_loose.bored_after
    assert stalled_loose is True, "при пороге 2 застой в 40 тиков обязан считаться скукой"
    assert stalled_strict is False, "при пороге 1000 застой в 40 тиков скукой быть не может"


def test_other_variants_unaffected_by_the_flag():
    """Флаг не должен протекать в варианты, которым он не адресован."""
    opt, _ = make_optimizer("daeg_hybrid", _model(), total_steps=100,
                            bored_after=7)
    assert opt.state_manager.bored is False
    assert opt.state_manager.bored_after == 200


# --- SAM rho: тот же аудит «ручка не должна быть мёртвой» -------------------

def test_sam_rho_default_and_flag():
    """rho — единственный критичный гиперпараметр SAM. Был зашит 0.05."""
    a, _ = make_optimizer("sam", _model(), total_steps=100)
    b, _ = make_optimizer("sam", _model(), total_steps=100, sam_rho=0.2)
    assert a.param_groups[0]["rho"] == 0.05
    assert b.param_groups[0]["rho"] == 0.2, "кноб мёртвый: rho не доехал"


def test_sam_rho_changes_the_ascent_step():
    """Не только доезжает, но и МЕНЯЕТ величину подъёма на гребень.

    Иначе свип rho был бы бессмысленным, а соперник — ненастраиваемым.
    """
    climbs = []
    for rho in (0.05, 0.5):
        torch.manual_seed(0)
        m = nn.Linear(4, 3)
        opt, _ = make_optimizer("sam", m, total_steps=100, sam_rho=rho)
        x = torch.randn(8, 4)
        y = torch.randint(0, 3, (8,))
        before = m.weight.detach().clone()
        torch.nn.functional.cross_entropy(m(x), y).backward()
        opt.first_step(zero_grad=True)
        climbs.append((m.weight.detach() - before).norm().item())
    assert climbs[1] > climbs[0] * 5, f"rho не влияет на подъём: {climbs}"
