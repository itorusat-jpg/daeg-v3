"""
Диагностика: почему голый Adam обваливается в константу после 2-й задачи.

Наблюдение (пилот 2026-08-16, cifar100, 10 задач):
  adam:  acc_after = 0.686, 0.648, 0.100, 0.100, 0.000 ... на ОБОИХ сидах
  итог:  class-IL 0.0100 = ровно 1/100, task-IL 0.1000 = ровно 1/10

Такие РОВНЫЕ числа означают вырожденный выход: сеть отдаёт одну и ту же
метку на всё. Это не забывание (забывание видно на СТАРЫХ задачах), это
смерть обучения на ТЕКУЩЕЙ.

Гипотеза про воркеры проверена и ОТВЕРГНУТА: при num_workers 0 и 2 поток
батчей побитово одинаков.

Скрипт отвечает на три вопроса после каждой задачи:
  1. ушли ли веса в NaN/inf   -> численная расходимость
  2. сколько РАЗНЫХ меток предсказывает сеть -> вырожденный выход
  3. какова величина градиента -> взрыв или затухание
"""
import argparse
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..")))

import split_cifar_continual as SCC  # noqa: E402
from split_cifar_continual import (TinyCNN, load_split_cifar, make_tasks,  # noqa: E402
                                   _accuracy, _accuracy_masked)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--tasks", type=int, default=4)
    ap.add_argument("--epochs-per-task", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    # КРИТИЧНО: split_cifar_continual держит TASKS МОДУЛЬНОЙ переменной,
    # по умолчанию для cifar10, и перепривязывает её только внутри main().
    # Мы main() не зовём -- значит обязаны перепривязать САМИ, иначе
    # load_split_cifar нарежет данные по задачам cifar10 (по 2 класса),
    # а маска пойдёт по задачам cifar100 (по 10) -- пересечения ноль,
    # task-IL выйдет 0.0000 на ровном месте. Так и случилось в первой
    # версии этой диагностики: инструмент содержал ровно тот дефект,
    # который искал (зависимость от невидимого глобального состояния).
    SCC.TASKS = make_tasks("cifar100")
    TASKS = SCC.TASKS
    train_sets, test_sets = load_split_cifar(a.data_dir, False, "cifar100")
    model = TinyCNN(100).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)

    print(f"устройство={dev}  lr={a.lr}  воркеров={a.num_workers}\n")
    for t in range(min(a.tasks, len(train_sets))):
        dl = DataLoader(train_sets[t], batch_size=128, shuffle=True,
                        num_workers=a.num_workers, drop_last=True)
        model.train()
        last_loss, gnorm = float("nan"), float("nan")
        for _ in range(a.epochs_per_task):
            for x, y in dl:
                x, y = x.to(dev), y.to(dev)
                opt.zero_grad()
                loss = F.cross_entropy(model(x), y)
                loss.backward()
                gnorm = sum(float(p.grad.norm()) for p in model.parameters()
                            if p.grad is not None)
                opt.step()
                last_loss = float(loss.detach())

        # 1. веса конечны?
        bad = [n for n, p in model.named_parameters()
               if not torch.isfinite(p).all()]

        # 2. ТЕ ЖЕ функции точности, что в бенчмарке -- иначе улики
        #    несопоставимы (в прошлой версии диагностики так и вышло)
        model.eval()
        te_loader = DataLoader(test_sets[t], batch_size=512)
        tr_loader = DataLoader(train_sets[t], batch_size=512)
        acc_cil = _accuracy(model, te_loader, dev)
        acc_til = _accuracy_masked(model, te_loader, TASKS[t], dev)
        acc_train = _accuracy(model, tr_loader, dev)

        # 3. что именно предсказывает
        preds = []
        with torch.no_grad():
            for x, _ in te_loader:
                preds.append(model(x.to(dev)).argmax(1).cpu())
        preds = torch.cat(preds)
        uniq, cnt = torch.unique(preds, return_counts=True)
        top = uniq[cnt.argmax()].item()
        share = float(cnt.max()) / len(preds)

        print(f"задача {t} (классы {TASKS[t][0]}..{TASKS[t][-1]}):")
        print(f"   loss={last_loss:.4f}  |grad|={gnorm:.4f}  "
              f"веса не-конечные: {bad if bad else 'нет'}")
        print(f"   точность НА ОБУЧЕНИИ (class-IL): {acc_train:.4f}")
        print(f"   точность НА ТЕСТЕ  class-IL={acc_cil:.4f}  "
              f"task-IL={acc_til:.4f}")
        print(f"   разных меток: {len(uniq)}, чаще всего класс {top} "
              f"({share:.0%} предсказаний)")

        if bad:
            print("   => РАСХОДИМОСТЬ (NaN/inf в весах)")
        elif acc_train > 0.5 and acc_til < 0.2:
            print("   => УЧИТ, НО НЕ ОБОБЩАЕТ либо СЛОМАНА ОЦЕНКА")
        elif acc_train < 0.2:
            print("   => НЕ УЧИТ ВООБЩЕ (низкая точность и на обучении)")
        else:
            print("   => норма")
        print()


if __name__ == "__main__":
    main()
