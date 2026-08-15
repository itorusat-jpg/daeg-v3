# БЛОК A — ЯДРО ДОКАЗАТЕЛЬСТВА (готовые команды для Colab)

Цель одной фразой: **честно подтвердить, что DAEG держит последовательное
обучение с меньшим забыванием — против СОВРЕМЕННЫХ методов, а не только
против EWC 2017 года.**

## Что здесь важно понять до запуска

**Один прогон даёт ОБЕ метрики.** `split_cifar_continual.py` пишет:
- `forgetting` / `mean_final_acc` — **Class-IL** (ID задачи НЕизвестен на
  тесте; жёсткий, честный режим — его и просят рецензенты);
- `forgetting_ti` / `mean_final_acc_ti` — **Task-IL** (ID задачи известен;
  облегчённый; отсюда наше старое клеймо 1.63x EWC).

Отдельно платить за Class-IL не нужно. Дальше публикуем ОБА числа.

**Главная ось сравнения — буфер.** У DER++ и ER-ACE есть буфер памяти.
У нашего `hybrid_synaptic` его НЕТ. Победа при нулевом буфере ценнее
победы по очкам; проигрыш по очкам при нулевом буфере — тоже результат,
и его надо назвать честно.

---

## 0. Установка (одна ячейка)

```bash
!nvidia-smi -L
%cd /content
!git clone -b v1.1-honest-continual <URL_РЕПО> daeg-v3 2>/dev/null || (cd daeg-v3 && git pull)
%cd /content/daeg-v3
!pip install -q -e .
!python -m pytest tests/ -q | tail -3
```
### Куда пишутся результаты (ОБЯЗАТЕЛЬНАЯ структура)

Одна папка = ОДИН логический блок прогона. Не сваливать всё в кучу.

```python
from google.colab import drive; drive.mount('/content/drive')
BASE = "/content/drive/MyDrive/DAEG_РЕЗУЛЬТАТЫ"
RES  = f"{BASE}/2026-08-14_блокA_пилот2сида"     # своя папка на каждый блок
```

Имена папок: `ГГГГ-ММ-ДД_блок_что-именно`, например
`..._блокA_5сидов`, `..._блокA_свип_буфера_2000`, `..._блокA_resnet18`,
`..._блокA_oraclefree`.

**Зачем так.** Скрипт возобновляемый: он пропускает уже посчитанные
(вариант, сид) — это спасает при обрыве сессии. Но это же и ловушка:
если в одну папку приходят прогоны с РАЗНЫМИ гиперпараметрами, второй
молча пропускается, и старые числа выдаются за новые. В коде это закрыто
ключом конфигурации (`_config_tag`), папки — второй рубеж: даже если в
ключе что-то забыли, папки физически не дадут смешать несравнимое.
Внутри одной папки возобновление работает как задумано.

## 1. ПРЕДПОЛЁТНЫЙ SMOKE — обязателен, 0 поинтов

У CLI НЕТ ограничения на имена вариантов: опечатка или рассинхрон пакета
падает НА РАНТАЙМЕ, когда поинты уже сожжены.

```bash
!python benchmarks/split_cifar_continual.py --smoke --seeds 0 \
  --variants adam hybrid_synaptic daeg_fisher synaptic_replay derpp er_ace \
  --results-dir /tmp/smoke
```
Все шесть имён должны отработать без `AttributeError`. Только после этого
запускать настоящее.

---

## 2. A1 — ГЛАВНЫЙ ПРОГОН (5 сидов, tinycnn)

```bash
!python benchmarks/split_cifar_continual.py \
  --dataset cifar100 --model tinycnn \
  --variants adam hybrid_synaptic daeg_fisher synaptic_replay derpp er_ace \
  --seeds 0 1 2 3 4 \
  --epochs-per-task 5 \
  --ewc-lambda 100 \
  --der-buffer 500 \
  --results-dir $RES
```
- `--ewc-lambda 100` — лучшее значение из нашего честного свипа 1..1000.
- `--der-buffer 500` — среднее стандартное; свип ниже.
- Скрипт РЕЗЮМИРУЕТСЯ: уже посчитанные (variant, seed) пропускаются.
  Сессия оборвалась — просто запусти ячейку снова.

## 3. A1b — ЧЕСТНЫЙ СВИП БУФЕРА СОПЕРНИКОВ (обязателен!)

Мы свипали lambda у EWC. Не свипнуть буфер у DER++/ER-ACE = выставить
недокормленного соперника. Тогда любая наша победа ничего не стоит.

```bash
for B in 200 2000; do
  !python benchmarks/split_cifar_continual.py \
    --dataset cifar100 --model tinycnn --variants derpp er_ace \
    --seeds 0 1 2 --epochs-per-task 5 --der-buffer $B \
    --results-dir $RES/buf$B
done
```
Плюс, если останутся поинты, alpha/beta у DER++ (0.1/0.5 и 0.5/1.0).
**В отчёт идёт ЛУЧШИЙ результат соперника, а не первый попавшийся.**

## 4. A2 — РЕАЛЬНЫЙ БЭКБОН (ResNet-18, 3 сида)

```bash
!python benchmarks/split_cifar_continual.py \
  --dataset cifar100 --model resnet18 \
  --variants adam hybrid_synaptic derpp er_ace \
  --seeds 0 1 2 --epochs-per-task 5 \
  --der-buffer 500 --results-dir $BASE/2026-08-14_блокA_resnet18
```
Тяжелее tinycnn в разы — запускать ПОСЛЕ A1, глядя на оставшийся бюджет.

## 5. A3 — ORACLE-FREE (5 сидов)

Проверка, что удержание не держится на подсказке о границе задачи.
Реальный поток границ не сообщает; если наше клеймо без них рушится —
это не продуктовое клеймо.

```bash
!python benchmarks/split_cifar_continual.py \
  --dataset cifar100 --model tinycnn \
  --variants hybrid_synaptic --seeds 0 1 2 3 4 \
  --epochs-per-task 5 --no-task-signal   --results-dir $BASE/2026-08-14_блокA_oraclefree
```

---

## 6. Разбор результатов

```bash
!python benchmarks/judge_battery.py --results-dir $RES \
  --dataset cifar100 --control hybrid_synaptic
```
Внимание: `judge_battery` смотрит ТОЛЬКО Class-IL колонки — то есть
жёсткую метрику. Это правильно.

Забрать с собой: `continual_summary_cifar100.csv` и
`continual_tasks_cifar100.csv` из КАЖДОЙ папки прогона.
Складывать локально в `D:\Daeg projects\РЕЗУЛЬТАТЫ_ПРОГОНОВ\<то же имя>\`
(правила — в `_ПРАВИЛА.md` там же).

## 7. Что записываем в вердикт (Шаг 8 плана)

Обе цифры, всегда рядом, с указанием режима и буфера. Например:

> Continual, split-CIFAR-100, 10 задач, 5 сидов.
> Task-IL: 1.63x лучшего EWC (lambda свипнут).
> Class-IL: X vs adam Y; против DER++ (буфер свипнут 200/500/2000) — Z.
> DAEG держит это БЕЗ буфера памяти и БЕЗ сигналов о границах задач.

Если Class-IL окажется слабее соперников с буфером — так и пишем, а
клейм сужаем до «удержание без буфера». Честный узкий клейм продаёт,
широкий и пробиваемый — убивает доверие на первом же созвоне.
