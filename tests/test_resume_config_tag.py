"""Ключ возобновления обязан различать конфигурации — и выводиться САМ.

Дефект (2026-08-14, класс «молчаливо неверный результат»): возобновление
помнило прогон по (датасет, вариант, сид) и не знало про гиперпараметры.
Свип в ту же папку молча ПРОПУСКАЛСЯ, старые числа выдавались за новые.
Опаснее падения: CSV выглядит нормально.

Вторая итерация (2026-08-16, принцип Кирилла «заплата из другого
материала»): первая починка перечисляла поля РУКАМИ — и я забыл model и
epochs_per_task, из-за чего прогон на ResNet-18 был бы пропущен целиком.
Список, который ведут руками, отстаёт от кода. Теперь ключ выводится
автоматически из всего, что отличается от умолчаний argparse.
"""
import os
import sys
import types

sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "benchmarks")))
sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..")))

from split_cifar_continual import _config_tag, _TAG_SCOPE as TAG_SCOPE  # noqa: E402

DEFAULTS = dict(dataset="cifar100", epochs_per_task=5, batch=128,
                model="tinycnn", replay_capacity=64, replay_batches=8,
                dwell=None, ewc_lambda=1.0, no_task_signal=False,
                der_buffer=500, der_alpha=0.5, der_beta=0.5,
                der_sample_batch=32, reg_lambda=1.0)


def tag(variant, **over):
    d = dict(DEFAULTS)
    d.update(over)
    return _config_tag(variant, types.SimpleNamespace(**d), DEFAULTS)


def test_defaults_get_no_tag_so_old_csvs_stay_valid():
    assert tag("hybrid_synaptic") == "hybrid_synaptic"
    assert tag("adam") == "adam"
    assert tag("derpp") == "derpp"


def test_sweeps_produce_distinct_keys():
    """Иначе второй прогон свипа пропустился бы как «уже сделано»."""
    assert len({tag("derpp", der_buffer=b) for b in (200, 500, 2000)}) == 3
    assert len({tag("si", reg_lambda=l) for l in (0.1, 1.0, 10.0)}) == 3
    assert len({tag("daeg_fisher", ewc_lambda=l) for l in (1.0, 100.0)}) == 2


def test_the_axis_i_forgot_by_hand_is_now_covered():
    """model и epochs — ровно то, что выпало из ручного списка."""
    assert tag("hybrid_synaptic", model="resnet18") != tag("hybrid_synaptic")
    assert tag("hybrid_synaptic", epochs_per_task=20) != tag("hybrid_synaptic")


def test_a_parameter_nobody_listed_is_still_caught():
    """Главный смысл автовывода: ловит то, о чём не подумали.

    batch никогда не вносился в ключ руками — и обязан попадать сам,
    иначе прогон при другом размере батча выдал бы старые числа.
    """
    assert tag("adam", batch=32) != tag("adam")


def test_oracle_free_is_a_separate_key():
    assert tag("hybrid_synaptic", no_task_signal=True) != tag("hybrid_synaptic")


def test_foreign_flags_do_not_leak_into_our_variants():
    """Буфер соперника и его lambda не должны менять ключ нашего варианта."""
    assert tag("hybrid_synaptic", der_buffer=2000) == "hybrid_synaptic"
    assert tag("hybrid_synaptic", reg_lambda=10.0) == "hybrid_synaptic"
    assert tag("adam", der_alpha=0.9) == "adam"


def test_paths_and_resources_never_enter_the_key():
    """Пути и число воркеров результат не меняют — в ключ не идут.

    (В split_cifar аугментаций нет, поэтому num_workers безопасен. В
    full_benchmark есть RandomCrop/Flip — там это ДРУГОЙ разговор.)
    """
    d = dict(DEFAULTS)
    d.update(results_dir="/other", data_dir="/other", num_workers=4, smoke=True)
    assert _config_tag("adam", types.SimpleNamespace(**d), DEFAULTS) == "adam"


def test_no_two_different_configs_share_a_key():
    """И2 — ИНЪЕКТИВНОСТЬ ключа.

    Найден реальный случай: meta_lambda и meta_rho обрезались до общего
    префикса "meta", и два РАЗНЫХ конфига получали ОДИН ключ. Возобновление
    молча пропустило бы второй прогон свипа.

    Проверяем внутри КАЖДОГО варианта отдельно: два параметра, оба
    применимые к нему, обязаны давать разные ключи. Параметры вне области
    действия варианта в ключ не входят и сравнивать их бессмысленно —
    на этом тест уже ловил сам себя дважды.
    """
    probe = 0.7777          # не совпадает ни с одним дефолтом
    for variant in ("derpp", "er_ace", "si", "mas", "meta", "daeg_fisher"):
        seen = {}
        for nm, val in FULL_DEFAULTS.items():
            if not isinstance(val, (int, float)) or isinstance(val, bool):
                continue
            scope = TAG_SCOPE.get(nm)
            if scope is not None and variant not in scope:
                continue        # параметр к этому варианту не относится
            k = tag_full(variant, **{nm: probe})
            if k == variant:
                continue        # параметр в ключ не входит вовсе
            assert k not in seen, (
                f"КОЛЛИЗИЯ у {variant}: '{nm}' и '{seen[k]}' дают '{k}'")
            seen[k] = nm


FULL_DEFAULTS = dict(DEFAULTS)
FULL_DEFAULTS.update(adam_lr=1e-3, meta_lambda=0.0, meta_rho=0.99,
                     meta_floor=0.05, state_scale=1.0, rubber_scale=1.0,
                     continuum_scale=1.0)


def tag_full(variant, **over):
    d = dict(FULL_DEFAULTS)
    d.update(over)
    return _config_tag(variant, types.SimpleNamespace(**d), FULL_DEFAULTS)
