"""Возобновление не должно молча пропускать свип с другими гиперпараметрами.

Дефект (найден 2026-08-14, класс «молчаливо неверный результат»):
`_already_done` помнил прогон по ключу (датасет, вариант, сид) и НЕ знал про
гиперпараметры. Последовательность:
    прогон derpp --der-buffer 500   -> строка записана
    прогон derpp --der-buffer 2000  -> ПРОПУЩЕН как "уже сделано"
давала старые числа под видом новых. Это опаснее падения: падение видно,
а здесь CSV выглядит нормально и весь аргумент «мы честно настроили
соперника» рушится незаметно.

Лечение: ключ включает НЕдефолтные гиперпараметры. Дефолты тега не
получают, поэтому ранее собранные CSV остаются валидными.
"""
import os
import sys
import types

sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "benchmarks")))
sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..")))

from split_cifar_continual import _config_tag  # noqa: E402


def _args(**over):
    d = dict(der_buffer=500, der_alpha=0.5, der_beta=0.5, ewc_lambda=1.0,
             dwell=None, no_task_signal=False)
    d.update(over)
    return types.SimpleNamespace(**d)


def test_defaults_get_no_tag_so_old_csvs_stay_valid():
    assert _config_tag("derpp", _args()) == "derpp"
    assert _config_tag("adam", _args()) == "adam"
    assert _config_tag("hybrid_synaptic", _args()) == "hybrid_synaptic"


def test_buffer_sweep_produces_distinct_keys():
    """Иначе второй прогон свипа был бы пропущен как «уже сделано»."""
    keys = {_config_tag("derpp", _args(der_buffer=b))
            for b in (200, 500, 2000)}
    assert len(keys) == 3, f"свип схлопнулся в один ключ: {keys}"


def test_alpha_beta_and_lambda_sweeps_are_distinct():
    assert _config_tag("derpp", _args(der_alpha=0.1)) != _config_tag("derpp", _args())
    assert _config_tag("derpp", _args(der_beta=1.0)) != _config_tag("derpp", _args())
    a = _config_tag("daeg_fisher", _args(ewc_lambda=100.0))
    b = _config_tag("daeg_fisher", _args(ewc_lambda=1000.0))
    assert a != b != _config_tag("daeg_fisher", _args())


def test_oracle_free_run_is_a_separate_key():
    """Прогон без сигнала о границе задачи — это ДРУГОЙ результат."""
    assert _config_tag("hybrid_synaptic", _args(no_task_signal=True)) \
        != _config_tag("hybrid_synaptic", _args())


def test_foreign_flags_do_not_leak_into_our_variants():
    """Буфер соперника не должен менять ключ нашего варианта."""
    assert _config_tag("hybrid_synaptic", _args(der_buffer=2000)) == "hybrid_synaptic"
    assert _config_tag("adam", _args(der_alpha=0.9)) == "adam"
