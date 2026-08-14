"""Проверка самого проверяльщика инвариантов.

Смысл: И3 (acc_TaskIL >= acc_ClassIL) держится СТРОГО ПО ПОСТРОЕНИЮ —
Task-IL берёт argmax по подмножеству классов, сужение области не может
ухудшить попадание. Значит нарушение И3 = баг расчёта, и проверяльщик
обязан его ловить, а не пропускать.
"""
import csv
import os
import sys

sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "benchmarks")))

from check_invariants import check  # noqa: E402

HDR = ["dataset", "variant", "seed", "forgetting", "mean_final_acc",
       "forgetting_ti", "mean_final_acc_ti", "total_sec"]


def _write(tmp_path, rows):
    p = tmp_path / "continual_summary_cifar100.csv"
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(HDR)
        w.writerows(rows)
    return str(p)


def test_healthy_csv_passes(tmp_path):
    p = _write(tmp_path, [
        ["cifar100", "adam", 0, 0.46, 0.1024, 0.30, 0.5249, 14],
        ["cifar100", "hybrid_synaptic", 0, 0.51, 0.2153, 0.28, 0.5706, 40],
    ])
    assert check(p, "cifar100") is True


def test_violated_metric_order_is_caught(tmp_path):
    """class-IL выше task-IL физически невозможен -> баг расчёта."""
    p = _write(tmp_path, [
        ["cifar100", "adam", 0, 0.46, 0.60, 0.30, 0.40, 14],
    ])
    assert check(p, "cifar100") is False


def test_equal_metrics_are_allowed(tmp_path):
    """Равенство допустимо (одна задача / все классы совпали)."""
    p = _write(tmp_path, [
        ["cifar100", "adam", 0, 0.46, 0.5000, 0.30, 0.5000, 14],
    ])
    assert check(p, "cifar100") is True


def test_nondeterminism_is_caught(tmp_path):
    """Одна пара (вариант, сид) с разными числами -> сид не всё контролирует."""
    p = _write(tmp_path, [
        ["cifar100", "adam", 0, 0.46, 0.1024, 0.30, 0.5249, 14],
        ["cifar100", "adam", 0, 0.44, 0.1500, 0.29, 0.5300, 15],
    ])
    assert check(p, "cifar100") is False


def test_missing_sweep_is_caught(tmp_path):
    """Ждали 3 конфигурации буфера, а ключ один -> свип был пропущен."""
    p = _write(tmp_path, [
        ["cifar100", "derpp", 0, 0.15, 0.1822, 0.14, 0.4799, 25],
    ])
    assert check(p, "cifar100", expect_variants=3) is False
