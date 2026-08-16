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

from split_cifar_continual import TinyCNN, load_split_cifar, make_tasks  # noqa: E402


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
    TASKS = make_tasks("cifar100")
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
        # 2. сколько разных меток предсказывает
        model.eval()
        preds = []
        with torch.no_grad():
            for x, _ in DataLoader(test_sets[t], batch_size=512):
                preds.append(model(x.to(dev)).argmax(1).cpu())
        preds = torch.cat(preds)
        uniq = torch.unique(preds)

        print(f"задача {t}: loss={last_loss:.4f}  |grad|={gnorm:.4f}")
        print(f"   веса не-конечные: {bad if bad else 'нет'}")
        print(f"   разных предсказанных меток: {len(uniq)}"
              + (f"  -> ВЫРОЖДЕНО, всегда класс {int(uniq[0])}"
                 if len(uniq) == 1 else ""))
        if bad:
            print("   => ЧИСЛЕННАЯ РАСХОДИМОСТЬ (NaN/inf в весах)")
        elif len(uniq) == 1:
            print("   => СЕТЬ МЕРТВА: один класс на всё, градиент не учит")
        print()


if __name__ == "__main__":
    main()
