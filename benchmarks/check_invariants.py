"""
benchmarks/check_invariants.py — ИНВАРИАНТЫ РЕЗУЛЬТАТОВ (0 поинтов)

Математические проверки, которые обязаны держаться в ЛЮБОМ честном
прогоне. Нарушение = баг расчёта, а не интересный результат. Запускать
на каждом CSV ДО того, как смотреть на цифры и делать выводы.

И3. ПОРЯДОК МЕТРИК:  acc_TaskIL >= acc_ClassIL   (строго по построению)
    Task-IL берёт argmax по подмножеству классов задачи Ct ⊂ C, Class-IL —
    по всем C. Сужение области argmax не может УХУДШИТЬ попадание: если
    глобальный argmax уже верен, он верен и в подмножестве; если неверен —
    маскирование может спасти. Значит неравенство обязано держаться всегда.
    Следствие, важное для заявок: Task-IL СТРОГО ЛЕГЧЕ. Называть его
    "честной метрикой" неверно математически, без ссылок на литературу.

И2. ИНЪЕКТИВНОСТЬ КЛЮЧА: разные конфигурации -> разные строки.
    Если свип буфера/lambda шёл в одну папку, а ключи совпали, второй
    прогон был ПРОПУЩЕН как "уже сделано", и старые числа выданы за новые.
    Признак: ожидали N конфигураций, а уникальных вариантов меньше.

И6. ДЕТЕРМИНИЗМ: один и тот же (вариант, сид) не может встречаться дважды
    с разными числами. Иначе сид не контролирует прогон целиком.

Использование:
    python benchmarks/check_invariants.py --results-dir <dir> --dataset cifar100
Код возврата 1, если хоть один инвариант нарушен.
"""
import argparse
import csv
import os
import sys
from collections import defaultdict

EPS = 1e-9


def check(path, dataset, expect_variants=None):
    if not os.path.exists(path):
        print(f"нет файла: {path}")
        return False
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r.get("dataset", "cifar10") != dataset:
                continue
            rows.append(r)
    if not rows:
        print(f"нет строк для датасета {dataset} в {path}")
        return False

    ok = True

    # --- И3: порядок метрик -------------------------------------------------
    if "mean_final_acc_ti" not in rows[0]:
        print("! И3 пропущен: в CSV нет колонок _ti (прогон старого формата)")
    else:
        bad = []
        for r in rows:
            cl = float(r["mean_final_acc"])
            ti = float(r["mean_final_acc_ti"])
            if ti + EPS < cl:
                bad.append((r["variant"], r["seed"], cl, ti))
        if bad:
            ok = False
            print(f"НАРУШЕН И3 (acc_TaskIL >= acc_ClassIL) в {len(bad)} строках:")
            for v, s, cl, ti in bad[:10]:
                print(f"   {v}/s{s}: class-IL={cl:.4f} > task-IL={ti:.4f}")
            print("   => это БАГ РАСЧЁТА МЕТРИКИ. Прогон недействителен.")
        else:
            print(f"И3 порядок метрик .......... ОК ({len(rows)} строк)")

    # --- И6: детерминизм ----------------------------------------------------
    seen = defaultdict(set)
    for r in rows:
        seen[(r["variant"], r["seed"])].add(
            (r["forgetting"], r["mean_final_acc"]))
    dup = {k: v for k, v in seen.items() if len(v) > 1}
    if dup:
        ok = False
        print(f"НАРУШЕН И6 (детерминизм): {len(dup)} пар (вариант, сид) "
              f"дали РАЗНЫЕ числа:")
        for (v, s), vals in list(dup.items())[:5]:
            print(f"   {v}/s{s}: {vals}")
        print("   => сид не контролирует прогон целиком, дисперсия ложная.")
    else:
        print(f"И6 детерминизм ............. ОК")

    # --- И2: инъективность ключа -------------------------------------------
    variants = sorted({r["variant"] for r in rows})
    print(f"И2 уникальных ключей ....... {len(variants)}: {', '.join(variants)}")
    if expect_variants is not None and len(variants) < expect_variants:
        ok = False
        print(f"   НАРУШЕН И2: ожидали >= {expect_variants} конфигураций.")
        print("   => свип, вероятно, БЫЛ ПРОПУЩЕН (ключ не различил конфиги),")
        print("      и старые числа выданы за новые. Проверить папки прогонов.")

    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="./results")
    ap.add_argument("--dataset", default="cifar100")
    ap.add_argument("--expect-variants", type=int, default=None,
                    help="сколько РАЗНЫХ конфигураций ожидалось (для И2)")
    a = ap.parse_args()
    sfx = "" if a.dataset == "cifar10" else f"_{a.dataset}"
    path = os.path.join(a.results_dir, f"continual_summary{sfx}.csv")
    print(f"=== ИНВАРИАНТЫ: {path} ===")
    ok = check(path, a.dataset, a.expect_variants)
    print("=== ВЕРДИКТ:", "все инварианты держатся" if ok else "ЕСТЬ НАРУШЕНИЯ", "===")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
