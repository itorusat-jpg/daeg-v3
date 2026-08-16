"""
Split-CIFAR-10 continual-learning benchmark — real-data validation of the
synthetic result (DAEG ~2x less catastrophic forgetting than Adam) and of
the ablation conclusion (the Continuum active-depth damping is the driver).

Protocol:
    CIFAR-10 split into 5 tasks x 2 classes ([0,1], [2,3], ... [8,9]).
    One model with a single shared 10-way head is trained on the tasks
    SEQUENTIALLY (each phase sees only that task's classes). After each
    phase we record accuracy on the just-learned task; at the end we
    re-evaluate every task.

    forgetting      = mean over tasks 1..4 of (acc_after_learning - acc_final)
    mean_final_acc  = mean over all 5 tasks of final accuracy

Variants (chosen from the ablation study in continual_ablation.py):
    adam            torch.optim.Adam baseline
    daeg_full       AdamWithDAEGModulation (all mechanisms)
    continuum_only  DAEG with state-damping and rubber disabled --
                    isolates the mechanism the ablation identified
    arbiter         daeg_full + directional gradient arbiter: the collision
                    with consolidated knowledge is softened (never zeroed)
                    while the snapshot drifts gently toward the present;
                    both sides yield in golden-ratio proportion
    breath          arbiter whose yield proportions breathe with the
                    optimizer's live Continuum alpha/beta balance
    alchemy         daeg_full + HybridLRScheduler with the alchemy-stage
                    lr table (Нигредо x10, Цитринитас x1, Рубедо x0.1)
    synaptic        daeg_full + synaptic tag-and-capture consolidation:
                    weights that repeatedly matter get tagged and grow a
                    bank of redundant golden-timescale anchors; from task 2
                    on, a capped pull holds them against forgetting (memory
                    by redundancy, never a freeze)

Incremental & resumable like full_benchmark.py: one row per finished
(variant, seed) in continual_summary.csv; already-done pairs are skipped.

Colab (after the main benchmark, same session):
    !python daeg/benchmarks/split_cifar_continual.py \
        --results-dir /content/drive/MyDrive/daeg_results

Smoke test (CPU, synthetic):
    python benchmarks/split_cifar_continual.py --smoke
"""
import argparse
import csv
import os
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, Subset


from continual_ablation import AblatedDAEG  # noqa: E402  (shared subclass)
from daeg.fisher import FisherMemory  # noqa: E402
from daeg.hybrid import HybridLRScheduler  # noqa: E402
from daeg.resonant import ResonantDAEG  # noqa: E402
from daeg.synaptic import SynapticConsolidator  # noqa: E402
from daeg.replay import ReplayBuffer, sleep_consolidate  # noqa: E402
from daeg.modulated import DAEGModulated  # noqa: E402
from daeg.metaplastic import MetaplasticGate  # noqa: E402
from daeg.rescue import StuckRescue  # noqa: E402
from baselines import Lion, Muon  # noqa: E402  (shared modern baselines)
from continual_baselines import make_continual_baseline  # noqa: E402

# Alchemy stage -> lr scaling (from the corpus doc "Интеграции систем",
# Алхимия x DAEG, table 4.7: Нигредо lr_max=0.1, Цитринитас lr_mid=0.01,
# Рубедо lr_min=0.001 -> relative x10 / x1 / x0.1 around the base lr).
# Нигредо (разложение старого): FOOL/SURPRISE; Цитринитас (накопление):
# LEARN/CONF/CURIOUS + neutral states; Рубедо (рождение нового): PRIDE/OVER.
ALCHEMY_LR = {
    "INIT": 1.0, "LEARN": 1.0, "CONF": 1.0, "CURIOUS": 1.0,
    "UNCERT": 1.0, "BALANCE": 1.0,
    "FOOL": 10.0, "SURPRISE": 10.0,
    "PRIDE": 0.1, "OVER": 0.1,
}

# ablation combos reusable via --variants (real-data ablation)
ABLATION = {
    "no_state":      ("state",),
    "no_rubber":     ("rubber",),
    "no_continuum":  ("continuum",),
    "only_state":    ("rubber", "continuum"),
    "only_rubber":   ("state", "continuum"),
    "continuum_only": ("state", "rubber"),
}

# class groups per task; cifar10 = 5 tasks x 2 classes (the original
# protocol), cifar100 = 10 tasks x 10 classes (the standard harder
# split-CIFAR-100 protocol from the continual-learning literature)
def make_tasks(dataset: str):
    if dataset == "cifar100":
        return [tuple(range(i * 10, (i + 1) * 10)) for i in range(10)]
    return [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]


TASKS = make_tasks("cifar10")  # rebound in main() from --dataset


class TinyCNN(nn.Module):
    def __init__(self, n_classes: int = 10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(128 * 4 * 4, 256), nn.ReLU(),
            nn.Linear(256, n_classes),
        )

    def forward(self, x):
        return self.net(x)


def _make_resnet18(n_classes: int):
    """CIFAR ResNet-18 (3x3 stride-1 stem, no initial maxpool) — identical to
    full_benchmark.make_resnet18, so continual results on a real backbone are
    directly comparable to the main-benchmark accuracy numbers."""
    import torchvision
    import torch.nn as _nn
    m = torchvision.models.resnet18(weights=None, num_classes=n_classes)
    m.conv1 = _nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    m.maxpool = _nn.Identity()
    return m


def _goldbal_wrap(continuum):
    """Corpus law (Интеграции с Continuum §6.7): balance = alpha/beta = phi.
    After each raw Continuum update, alpha is pulled phi^-2-gently toward
    phi^-1 (the golden point) instead of drifting freely around 0.5."""
    raw_update = continuum.update

    def update(A, I):
        raw_update(A=A, I=I)
        continuum.alpha += PHI_INV ** 2 * (PHI_INV - continuum.alpha)
        continuum.beta = 1.0 - continuum.alpha
        return continuum.alpha, continuum.beta

    continuum.update = update


def make_variant(name: str, model: nn.Module, scales=None, adam_lr=1e-3):
    if name == "meta":
        # МЕТАПЛАСТИЧНОСТЬ ИЗОЛИРОВАННО: Adam + повесовой гейт.
        # Так она напрямую сравнима с SI/MAS -- те тоже Adam+механизм,
        # и все трое БЕЗ буфера. Это и есть наш класс.
        return torch.optim.Adam(model.parameters(), lr=adam_lr)
    if name in ("adam", "derpp", "er_ace", "si", "mas"):
        # соперники живут в ФУНКЦИИ ПОТЕРЬ, а не в оптимизаторе:
        # им нужен обычный Adam, разница создаётся стратегией.
        # --adam-lr: НАШ СОБСТВЕННЫЙ baseline тоже обязан свипаться.
        # При зашитом 1e-3 Adam местами вообще не учил задачу (2026-08-16),
        # из-за чего все заявки "xAdam" оказались завышены. Мы свипали
        # гиперпараметры соперников и ни разу — свой дефолт.
        return torch.optim.Adam(model.parameters(), lr=adam_lr)
    if name in ("derpp", "er_ace"):
        # Современные соперники по continual learning. Метод живёт в ФУНКЦИИ
        # ПОТЕРЬ (см. benchmarks/continual_baselines.py), а оптимизатор у них
        # стандартный Adam -- как в оригинальных работах.
        return torch.optim.Adam(model.parameters(), lr=1e-3)
    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    if name == "lion":
        return Lion(model.parameters(), lr=1e-4, weight_decay=1e-2)
    if name == "muon":
        return Muon(model.parameters(), muon_lr=0.02)
    if name in ("daeg_adamw", "daeg_lion", "daeg_muon"):
        # DAEG modulation LAYER over a modern optimizer, on the continual
        # profile: does the gate cut forgetting for Lion/Muon/AdamW too?
        if name == "daeg_adamw":
            base = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
        elif name == "daeg_lion":
            base = Lion(model.parameters(), lr=1e-4, weight_decay=1e-2)
        else:
            base = Muon(model.parameters(), muon_lr=0.02)
        return DAEGModulated(base)
    if name in ("hybrid", "hybrid_synaptic", "hybrid_synaptic_restart"):
        # ring-1 modes measured on the CONTINUAL profile (read Task-IL).
        # Unlike the `synaptic` variant -- which wires loop-level consolidators
        # around the AblatedDAEG engine -- these use HYBRID's OWN built-in mode,
        # so this measures the SHIPPED product mode, not just the mechanism.
        # Deliberately NOT in the loop-level synaptic list below => the
        # consolidation happens once, inside the optimizer (no double pull).
        # AblatedDAEG -- это НАСЛЕДНИК AdamWithDAEGModulation, добавляющий
        # только шкалы факторов гейта. При долях 1.0 поведение БАЙТ В БАЙТ
        # совпадает с базовым классом (проверено тестом). Берём его, чтобы
        # --state-scale доезжал и до флагманских hybrid*-вариантов.
        # До 2026-08-16 здесь стоял голый AdamWithDAEGModulation, и свип дозы
        # на hybrid_synaptic давал ТРИ ОДИНАКОВЫХ прогона: ручка была
        # приделана к другому классу. Поинты сгорели впустую.
        return AblatedDAEG(model.parameters(), lr=1e-3,
                           use_meta_tuner=False,
                           synaptic=name != "hybrid",
                           scales=scales)
    if name in ("daeg_full", "daeg_fisher", "arbiter", "breath", "alchemy",
                "arbiter_pw", "synaptic", "synaptic_shadow", "synaptic_replay"):
        return AblatedDAEG(model.parameters(), lr=1e-3)
    if name == "symbiosis2":
        # v4 flagship symbiosis: the full v6 psyche + synaptic (shadow) +
        # replay-sleep consolidation (wired in run_one). "Спящий синапс":
        # tag-and-capture awake, hippocampal replay asleep.
        opt = AblatedDAEG(model.parameters(), lr=1e-3)
        opt.state_manager.soft_transitions = True
        opt.state_manager.context_reflect = True
        opt.state_manager.generative_balance = True
        opt.state_manager.fool_reset = True
        return opt
    if name in ("soft", "reflect", "symbiosis"):
        # v6 composable opt-in on the continual profile. symbiosis = all v6 on
        # (synaptic+shadow consolidators wired in run_one) + soft + reflect.
        opt = AblatedDAEG(model.parameters(), lr=1e-3)
        if name in ("soft", "symbiosis"):
            opt.state_manager.soft_transitions = True
        if name in ("reflect", "symbiosis"):
            opt.state_manager.context_reflect = True
        if name == "symbiosis":
            opt.state_manager.generative_balance = True
            opt.state_manager.fool_reset = True
        return opt
    if name == "balance_flow":
        # v5 (opt-in): generative BALANCE -- rest that reaches. Same daeg_full
        # engine, but the psyche's BALANCE lightly scans for growth instead of
        # resting inert. Does not change any other variant.
        opt = AblatedDAEG(model.parameters(), lr=1e-3)
        opt.state_manager.generative_balance = True
        return opt
    if name in ("fool_reset", "synaptic_fool"):
        # v5 (opt-in): FOOL as a short warm-restart (time-box + rebound to
        # growth). synaptic_fool also runs synaptic consolidation (wired in
        # run_one) -- the partnership: collapse is safe because anchors hold.
        opt = AblatedDAEG(model.parameters(), lr=1e-3)
        opt.state_manager.fool_reset = True
        return opt
    if name == "goldbal":
        opt = AblatedDAEG(model.parameters(), lr=1e-3)
        _goldbal_wrap(opt.continuum)
        return opt
    if name == "omnis":
        # the assembly test (corpus operator A(+)B = A + B + phi*(A(x)B)):
        # mechanisms weak alone may work as a whole. v6 upgrade (Kirill
        # 2026-07): assemble golden continuum balance + the full v6 psyche
        # (soft transitions + context reflection + generative balance +
        # fool_reset) on one optimizer -> a real verdict on the assembly.
        opt = AblatedDAEG(model.parameters(), lr=1e-3)
        _goldbal_wrap(opt.continuum)
        opt.state_manager.soft_transitions = True
        opt.state_manager.context_reflect = True
        opt.state_manager.generative_balance = True
        opt.state_manager.fool_reset = True
        return opt
    if name == "ladder":
        # phi-staggered periods, partial: of the two accessible timescales
        # (rubber EMA tau~10, Phi-Pi period T_p) only T_p is an attribute,
        # so set T_p = phi * tau_rubber. The FULL 1:phi:phi^2:phi^3 ladder
        # needs core changes (hardcoded EMA constants) -- v3 work.
        opt = AblatedDAEG(model.parameters(), lr=1e-3)
        opt.T_p = 10.0 * (1.0 / PHI_INV)
        return opt
    if name == "resonant":
        return ResonantDAEG(model.parameters(), lr=1e-3)
    if name == "preserve":
        # the product checkbox: v2.2 freeze-toward-known behavior --
        # near-zero forgetting is its PASS criterion, learning is not
        return ResonantDAEG(model.parameters(), lr=1e-3, preserve=True)
    if name in ABLATION:
        return AblatedDAEG(model.parameters(), lr=1e-3,
                           disable=ABLATION[name], scales=scales)
    if name == "daeg_scaled":
        # ПРОМЕЖУТОК: не тумблер, а доли. Заведено 2026-08-16 — до этого
        # прибор физически не мог выразить "состояния на четверть", и все
        # вердикты кладбища выходили краевыми ПО ПОСТРОЕНИЮ.
        return AblatedDAEG(model.parameters(), lr=1e-3, scales=scales)
    raise ValueError(f"unknown variant {name!r}")


PHI_INV = 1.0 / 1.61803398875
# share of a knowledge collision that is softened away at full Fisher
# importance: the new movement yields to the old by phi^-1, so at most
# 1 - phi^-2 ~ 0.618 of the colliding component is removed -- never all
# of it (a touch, not a wall)
_ARBITER_YIELD_NEW = 1.0 - PHI_INV ** 2
# rate at which the old snapshot itself drifts toward the present: the
# old yields to the new by the complementary phi^-2 share, spread over
# ~a task's worth of steps
_ARBITER_YIELD_OLD = PHI_INV ** 2 * 1e-3


def _arbiter_touch_pw(fisher, model):
    """v3 granular touch: per-WEIGHT importance map instead of one scalar
    per tensor. Each weight's colliding gradient component (sign moving it
    away from its own theta_A entry) is softened by its own importance --
    millions of brush strokes instead of a dozen."""
    for i, p in enumerate(model.parameters()):
        key = f"p{i}"
        if p.grad is None or key not in fisher.theta_A:
            continue
        fmap = fisher.fisher_map.get(key)
        if fmap is None:
            continue
        theta_a = torch.from_numpy(fisher.theta_A[key]).to(p)
        f = torch.from_numpy(fmap).to(p).reshape(p.shape)
        w = p.detach() - theta_a
        # elementwise collision: gradient pushing this weight further from
        # its snapshot value has opposite sign to w
        collide = (p.grad * w) < 0
        damp = f * _ARBITER_YIELD_NEW
        p.grad = torch.where(collide, p.grad * (1.0 - damp), p.grad)
        fisher.theta_A[key] += _ARBITER_YIELD_OLD * (
            p.detach().cpu().numpy() - fisher.theta_A[key])


def _arbiter_touch(fisher, model, alpha=None, beta=None):
    """Directional 'gentle touch' between old and new knowledge.

    Per parameter tensor, the gradient is split into the component that
    collides with consolidated knowledge (descent that pushes the weights
    further away from the task-A snapshot theta_A) and the component that
    passes by untouched. Unlike EWC-style penalties (which fight the whole
    displacement) or hard gradient projection (which zeroes the collision),
    both sides give ground in golden-ratio proportion: the colliding part
    of the new step is softened by up to phi^-1 but never zeroed, and
    theta_A itself drifts phi^-2-gently toward the present weights.

    When alpha/beta are given (the 'breath' variant), the proportions
    breathe with the optimizer's live Continuum balance instead of being
    fixed: the passive side (protection of the old) scales with beta
    (depth of accumulated context) and the active side (the snapshot's
    drift toward the present) scales with alpha (intensity of new action).
    alpha=beta=None reproduces the static arbiter exactly.
    """
    protect = _ARBITER_YIELD_NEW if beta is None else _ARBITER_YIELD_NEW * 2.0 * beta
    protect = min(protect, 0.9)  # a touch, never a wall
    drift = _ARBITER_YIELD_OLD if alpha is None else _ARBITER_YIELD_OLD * 2.0 * alpha
    for i, p in enumerate(model.parameters()):
        key = f"p{i}"
        if p.grad is None or key not in fisher.theta_A:
            continue
        f = fisher.fisher_norm.get(key, 0.0)
        if f <= 0.0:
            continue
        theta_a = torch.from_numpy(fisher.theta_A[key]).to(p)
        w = p.detach() - theta_a
        w_norm = w.norm()
        if w_norm < 1e-12:
            continue
        w_hat = w / w_norm
        # descent moves along -grad, so the collision (descent increasing
        # the distance from theta_A) is the grad component with proj < 0
        proj = torch.sum(p.grad * w_hat)
        if proj < 0:
            p.grad.sub_(f * protect * proj * w_hat)
        fisher.theta_A[key] += drift * (
            p.detach().cpu().numpy() - fisher.theta_A[key])


def _param_grads_numpy(model):
    return {f"p{i}": p.grad.detach().cpu().numpy()
            for i, p in enumerate(model.parameters()) if p.grad is not None}


def _fisher_task_end(fisher, model, dl, criterion, device, max_batches=20):
    """End-of-task Fisher pass: accumulate squared grads over the task,
    normalise, snapshot weights. Uses daeg.fisher exactly as designed."""
    fisher.reset_accumulation()
    model.train()
    for b, (x, y) in enumerate(dl):
        if b >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        model.zero_grad()
        criterion(model(x), y).backward()
        fisher.accumulate(_param_grads_numpy(model))
    model.zero_grad()
    fisher.finalise()
    fisher.snapshot_weights({f"p{i}": p.detach().cpu().numpy()
                             for i, p in enumerate(model.parameters())})


class _HFCifarSplit(torch.utils.data.Dataset):
    """CIFAR via the official uoft-cs HuggingFace mirrors -- fallback for
    when cs.toronto.edu is unreachable (same images, same splits)."""

    def __init__(self, name: str, split: str, transform):
        from datasets import load_dataset as hf_load
        self.ds = hf_load(f"uoft-cs/{name}", split=split)
        self.label_key = "label" if name == "cifar10" else "fine_label"
        self.transform = transform
        self.targets = list(self.ds[self.label_key])

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        ex = self.ds[i]
        return self.transform(ex["img"]), ex[self.label_key]


def load_split_cifar(data_dir: str, smoke: bool, dataset: str = "cifar10"):
    """Returns (train_subsets, test_subsets) — one per task."""
    n_classes = 100 if dataset == "cifar100" else 10
    if smoke:
        g = torch.Generator().manual_seed(0)
        def synth(n):
            x = torch.randn(n, 3, 32, 32, generator=g)
            y = torch.randint(0, n_classes, (n,), generator=g)
            # plant a learnable signal: shift channel 0 by the class index
            x[:, 0] += y.float().view(-1, 1, 1) * 0.5
            return TensorDataset(x, y)
        full_train, full_test = synth(2000), synth(1000)
        train_targets = full_train.tensors[1]
        test_targets = full_test.tensors[1]
    else:
        import torchvision
        import torchvision.transforms as T
        tf = T.Compose([T.ToTensor(),
                        T.Normalize((0.5, 0.5, 0.5), (0.25, 0.25, 0.25))])
        cls = (torchvision.datasets.CIFAR10 if dataset == "cifar10"
               else torchvision.datasets.CIFAR100)
        # bulletproof 3-tier load (never hard-crash on data):
        #   1. local torchvision copy (instant)   2. HuggingFace CDN (fast)
        #   3. torchvision download from source   (reliable last resort)
        try:
            full_train = cls(data_dir, train=True, download=False, transform=tf)
            full_test = cls(data_dir, train=False, download=False, transform=tf)
        except RuntimeError:
            try:
                print(f"no local {dataset}; loading from HuggingFace uoft-cs/{dataset}", flush=True)
                full_train = _HFCifarSplit(dataset, "train", tf)
                full_test = _HFCifarSplit(dataset, "test", tf)
            except Exception as e:
                print(f"HuggingFace load failed ({type(e).__name__}: {e}); "
                      f"falling back to torchvision download", flush=True)
                full_train = cls(data_dir, train=True, download=True, transform=tf)
                full_test = cls(data_dir, train=False, download=True, transform=tf)
        train_targets = torch.tensor(full_train.targets)
        test_targets = torch.tensor(full_test.targets)

    train_subsets, test_subsets = [], []
    for classes in TASKS:
        cls_t = torch.tensor(classes)
        tr_idx = torch.isin(train_targets, cls_t).nonzero().flatten()
        te_idx = torch.isin(test_targets, cls_t).nonzero().flatten()
        train_subsets.append(Subset(full_train, tr_idx.tolist()))
        test_subsets.append(Subset(full_test, te_idx.tolist()))
    return train_subsets, test_subsets


def _accuracy(model, loader, device) -> float:
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            correct += int((model(x).argmax(1) == y).sum())
            total += len(y)
    return correct / total


def _accuracy_masked(model, loader, classes, device) -> float:
    """Task-IL accuracy: the task id is GIVEN at test time, so the argmax is
    restricted to that task's own class group.

    ВАЖНО ПРО РАМКУ (исправлено 2026-08-14). Прежний докстринг называл эту
    метрику "the HONEST retention metric", а Class-IL -- "ослеплённым".
    Это перевёрнуто, и именно отсюда выросло наше уязвимое клеймо.

    Как на самом деле принято в области:
      * Class-IL (`_accuracy`, argmax по ВСЕМ классам, id задачи неизвестен)
        -- ЖЁСТКИЙ и основной режим. Его просят рецензенты и покупатели,
        по нему сравниваются DER++/ER-ACE/iCaRL.
      * Task-IL (эта функция) -- ОБЛЕГЧЁННЫЙ режим: подсказка "какая это
        задача" делает половину работы. Заявлять его как "continual
        learning" без указания режима -- значит вводить в заблуждение.

    Обе метрики считаются в одном прогоне и публикуются ВМЕСТЕ, всегда с
    названием режима. Task-IL полезен как диагностика (сохранились ли
    признаки внутри задачи), но headline-цифра -- Class-IL."""
    model.eval()
    cls = torch.tensor(classes, device=device)
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x).index_select(1, cls)   # only this task's classes
            pred = cls[logits.argmax(1)]             # map back to global labels
            correct += int((pred == y).sum())
            total += len(y)
    return correct / total


def run_one(variant, seed, epochs_per_task, batch, data_dir, device, smoke,
            dataset="cifar10", num_workers=0, model_kind="tinycnn",
            replay_capacity=64, replay_batches=8, dwell=None,
            task_signal=True, ewc_lambda=1.0,
            der_buffer=500, der_alpha=0.5, der_beta=0.5, der_sample_batch=32,
            reg_lambda=1.0, scales=None, adam_lr=1e-3,
            meta_lambda=0.0, meta_rho=0.99, meta_floor=0.05,
            rescue=False, rescue_window=30, rescue_margin=0.05,
            rescue_patience=2, rescue_warmup=60):
    torch.manual_seed(seed)
    np.random.seed(seed)
    # determinism: pin cudnn so seed-variance reflects the optimizer, not the
    # GPU backend (the low-variance claim depends on this being honest).
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    train_subsets, test_subsets = load_split_cifar(data_dir, smoke, dataset)
    n_cls = 100 if dataset == "cifar100" else 10
    model = (_make_resnet18(n_cls) if model_kind == "resnet18"
             else TinyCNN(n_cls)).to(device)
    opt = make_variant(variant, model, scales=scales, adam_lr=adam_lr)
    # machine-native state rhythm experiment (Kirill): override dwell-time.
    # None = default (2, unchanged); 0/1 = states flow faster.
    if dwell is not None:
        _sm = getattr(opt, "state_manager", None)
        if _sm is not None:
            _sm._dwell_min = dwell
    criterion = nn.CrossEntropyLoss()
    test_loaders = [DataLoader(s, batch_size=512) for s in test_subsets]

    # ewc_lambda is EWC's MAIN hyperparameter (literature sweeps 1..10000+).
    # The old default 1.0 made daeg_fisher a strawman -- sweep --ewc-lambda
    # and compare against the BEST EWC, not an arbitrary one.
    fisher = (FisherMemory(lambda_r_base=ewc_lambda)
              if variant in ("daeg_fisher", "arbiter", "breath", "omnis",
                             "arbiter_pw")
              else None)
    sched = (HybridLRScheduler(opt, multipliers=ALCHEMY_LR)
             if variant in ("alchemy", "omnis") else None)
    if variant == "hybrid_synaptic_restart":
        # composition check G: does the warm restart (LR leap) break the
        # synaptic anchors? The one real risk-junction between the two proven
        # modes -- measured before any combined profile ships.
        from daeg.rhythm import RhythmRestart, RhythmScheduler
        _steps = (len(TASKS) * epochs_per_task
                  * max(1, len(train_subsets[0]) // batch))
        sched = RhythmScheduler(opt, _steps, rhythm=RhythmRestart(_steps))
    # synaptic tag-and-capture consolidation: one consolidator per tensor.
    # observe/capture build tags+anchors on the weights that repeatedly
    # matter; from the 2nd task on, pull holds those weights against
    # forgetting -- redundancy, not a Fisher freeze.
    _shadow = variant in ("synaptic_shadow", "symbiosis", "symbiosis2")
    synaptic = ([SynapticConsolidator(p.shape, device=p.device, shadow=_shadow)
                 for p in model.parameters()]
                if variant in ("synaptic", "synaptic_fool", "synaptic_shadow",
                               "synaptic_replay", "symbiosis", "symbiosis2")
                else None)
    # v4 replay-sleep: bank each task's data; between tasks, sleep-rehearse the
    # old data offline (recovers eroded accuracy + re-strengthens synaptic
    # tags). Flagship, in-core for synaptic_replay / symbiosis2.
    _replay = variant in ("synaptic_replay", "symbiosis2")
    replay_buf = (ReplayBuffer(capacity=replay_capacity, seed=seed)
                  if _replay else None)
    # v4 telemetry: watch which states actually live across task switches --
    # LAZY (pride's shadow) and the curiosity<->surprise spiral live here.
    # Соперники DER++/ER-ACE: стратегия в функции потерь + свой буфер.
    cl_strategy = make_continual_baseline(
        variant, n_cls, der_buffer, der_alpha, der_beta, der_sample_batch, seed,
        reg_lambda)
    if cl_strategy is not None:
        if variant in ("si", "mas"):
            print(f"  {variant}/s{seed}: БЕЗ буфера, lambda={reg_lambda}", flush=True)
        else:
            print(f"  {variant}/s{seed}: buffer={der_buffer}"
                  + (f" alpha={der_alpha} beta={der_beta}" if variant == "derpp" else ""),
                  flush=True)

    # МЕТАПЛАСТИЧНОСТЬ (наш механизм, не соперник): включается либо
    # именем варианта, либо флагом поверх любого варианта.
    meta_on = (variant == "meta") or (meta_lambda > 0)
    meta = None
    if meta_on:
        lam = meta_lambda if meta_lambda > 0 else 1.0
        meta = MetaplasticGate(model.parameters(), lam=lam,
                               rho=meta_rho, floor=meta_floor)
        print(f"  {variant}/s{seed}: метапластичность lambda={lam} "
              f"rho={meta_rho} floor={meta_floor}", flush=True)

    # БУЛЕВО ПЛАТО: молчит, пока учится; на измеренной сигнатуре отказа
    # (потеря не ниже случайной) перебирает лестницу средств.
    rescuer = None
    if rescue and sched is not None:
        # Два НАШИХ механизма на один lr: расписание ставит lr из своих
        # base_lrs каждый шаг и стирает ступень лестницы до следующего
        # окна. Это уже кусало (сон против любопытства, июль): драка своих
        # даёт не падение, а тихо неверные числа. Лучше отказ.
        raise ValueError(
            f"вариант {variant} имеет расписание lr — спасение с ним "
            f"конфликтует (расписание перезапишет ступень). Гони спасение "
            f"на вариантах без расписания.")
    if rescue:
        # Уровень случайности берём от ЗАДАЧИ, а не от ширины головы:
        # голова общая на n_cls, но застревание сидит на ln(классов в задаче).
        cls_per_task = max(2, n_cls // max(1, len(train_subsets)))
        # Бюджет шагов на задачу — чтобы объект отказался, если не успеет.
        steps_per_task = (len(train_subsets[0]) // batch) * epochs_per_task
        rescuer = StuckRescue(opt, n_classes=cls_per_task, window=rescue_window,
                              margin=rescue_margin, patience=rescue_patience,
                              warmup=rescue_warmup,
                              steps_per_task=steps_per_task, model=model)
        print(f"  {variant}/s{seed}: спасение ВКЛ (классов в задаче="
              f"{cls_per_task} порог={rescuer.chance_loss * (1 - rescue_margin):.3f} "
              f"прогрев={rescue_warmup} окно={rescue_window} "
              f"терпение={rescue_patience} шагов на задачу={steps_per_task})",
              flush=True)

    stage_counter = Counter() if hasattr(opt, "current_state") else None

    acc_after = []
    acc_after_ti = []          # task-IL (masked) accuracy right after learning
    for t_idx, train_set in enumerate(train_subsets):
        # num_workers default 0: crash-safe. On a fast GPU (A100) pass
        # --num-workers 4 to feed it (but then no manual interrupts mid-run).
        dl = DataLoader(train_set, batch_size=batch, shuffle=True,
                        num_workers=num_workers, drop_last=True)
        # v4 sleep at the task boundary: replay the PAST offline -- recover
        # accuracy the coming task would erode and re-strengthen synaptic tags.
        # Buffer holds only tasks 0..t_idx-1. ORDER MATTERS: sleep belongs to the
        # BOUNDARY (it rehearses the past), so it runs BEFORE the new-task snap.
        if replay_buf is not None and t_idx >= 1:
            rl = sleep_consolidate(model, criterion, opt, replay_buf,
                                   n_batches=replay_batches, sleep_lr_scale=0.5,
                                   consolidators=synaptic, device=device)
            if rl is not None:
                print(f"  {variant}/s{seed} sleep before task {t_idx + 1}: "
                      f"replay_loss={rl:.4f}", flush=True)
        # v4: a new task snaps the psyche to CURIOUS (Kirill: "новая задача
        # сразу курьёз"); BALANCE is left behind for genuine completion.
        # FIX 2026-07-16: this MUST come after the sleep. Previously the snap ran
        # first and the sleep's optimizer.step()s then advanced the state machine
        # right back out of CURIOUS -- so the new task started in whatever state
        # the sleep happened to land in, and --replay-batches silently controlled
        # the psyche's start state (measured: non-monotonic 8/32/64 retention).
        # Two of our own mechanisms were fighting; now sleep ends, THEN curiosity.
        # --no-task-signal: the oracle test. A real data stream has no task
        # boundaries; if the retention claim needs this snap, it is not a
        # product claim. (hybrid_synaptic's pull is step-counter gated --
        # hybrid.py -- so it is the candidate to survive without the oracle.)
        _sm = getattr(opt, "state_manager", None)
        if task_signal and _sm is not None and hasattr(_sm, "notify_new_task"):
            _sm.notify_new_task()
        if rescuer is not None:
            rescuer.reset_for_new_task()       # новая задача — новый шанс
        if cl_strategy is not None:
            cl_strategy.on_task_start(model)   # SI: точка отсчёта пути
        model.train()
        for _ in range(epochs_per_task):
            for x, y in dl:
                x, y = x.to(device), y.to(device)
                opt.zero_grad()
                _logits_cl = None
                if cl_strategy is not None:
                    loss, _logits_cl = cl_strategy.compute_loss(
                        model, x, y, criterion)
                else:
                    loss = criterion(model(x), y)
                loss.backward()
                if fisher is not None and fisher.has_snapshot:
                    if variant == "arbiter":
                        _arbiter_touch(fisher, model)
                    elif variant == "arbiter_pw":
                        _arbiter_touch_pw(fisher, model)
                    elif variant in ("breath", "omnis"):
                        _arbiter_touch(fisher, model,
                                       alpha=opt.alpha, beta=opt.beta)
                    else:
                        # elastic pull toward previous-task weights,
                        # gradient-space (daeg_fisher / EWC-style)
                        for i, p in enumerate(model.parameters()):
                            if p.grad is None:
                                continue
                            pen = fisher.get_penalty(
                                f"p{i}", p.detach().cpu().numpy())
                            p.grad.add_(torch.from_numpy(pen).to(p.grad))
                if synaptic is not None:
                    for c, p in zip(synaptic, model.parameters()):
                        if p.grad is not None:
                            c.observe(p.grad)
                if meta is not None:
                    meta.before_step()
                if isinstance(opt, ResonantDAEG):
                    opt.step(x_current=x)
                else:
                    opt.step()
                if meta is not None:
                    meta.after_step()   # прижать смещение пластичностью
                if rescuer is not None:
                    act = rescuer.observe(float(loss.detach()))
                    if act:
                        print(f"    [спасение] задача {t_idx + 1}: {act}",
                              flush=True)
                if cl_strategy is not None:
                    # SI копит путевой интеграл: ПОСЛЕ шага, до zero_grad
                    cl_strategy.on_step(model)
                if sched is not None:
                    sched.step()
                if synaptic is not None:
                    with torch.no_grad():
                        for c, p in zip(synaptic, model.parameters()):
                            c.capture(p)
                            if t_idx >= 1:   # protect once a past exists
                                p.add_(c.pull(p))
                if replay_buf is not None:
                    replay_buf.add_batch(x, y)   # bank current task for sleep
                if cl_strategy is not None:
                    # логиты ДО обновления -- это и есть "тёмный опыт" DER++
                    cl_strategy.observe(x, y, _logits_cl.detach())
                if stage_counter is not None:
                    stage_counter[opt.current_state] += 1
        if cl_strategy is not None:
            cl_strategy.on_task_end(model, dl, device)   # SI/MAS: важность+якорь
        if fisher is not None:
            _fisher_task_end(fisher, model, dl, criterion, device)
        acc = _accuracy(model, test_loaders[t_idx], device)
        acc_after.append(acc)
        acc_after_ti.append(
            _accuracy_masked(model, test_loaders[t_idx], TASKS[t_idx], device))
        print(f"  {variant}/s{seed} task {t_idx + 1}/{len(TASKS)} "
              f"learned: acc={acc:.4f}", flush=True)

    if stage_counter is not None:
        counts = ", ".join(f"{s}={n}" for s, n in stage_counter.most_common())
        sm = getattr(opt, "state_manager", None)
        lazy = stage_counter.get("LAZY", 0)
        refine = getattr(sm, "refine_cycles", 0) if sm is not None else 0
        print(f"  {variant}/s{seed} stage counts: {counts}", flush=True)
        print(f"  {variant}/s{seed} v4: LAZY={lazy} refine_cycles={refine}",
              flush=True)
        shadow = getattr(sm, "shadow", None) if sm is not None else None
        if shadow:
            sc = ", ".join(f"{k}={v}" for k, v in shadow.items())
            print(f"  {variant}/s{seed} v7 shadow: {sc}", flush=True)

    # v7 GRIEF shadow (continual is its native profile): total pull-spike
    # episodes across all consolidators -- does the erosion trigger exist?
    # Covers both homes of the mechanism: the bench-level list (synaptic/
    # symbiosis variants) and the in-optimizer dict (hybrid_synaptic).
    _syn = getattr(opt, "_synaptic", None)
    _cons = (list(synaptic) if synaptic is not None
             else list((_syn or {}).values()))
    if _cons:
        grief = sum(c.grief_events for c in _cons)
        print(f"  {variant}/s{seed} v7 shadow: GRIEF={grief}", flush=True)

    acc_final = [_accuracy(model, dl, device) for dl in test_loaders]
    acc_final_ti = [_accuracy_masked(model, dl, TASKS[i], device)
                    for i, dl in enumerate(test_loaders)]
    drops = [a - f for a, f in zip(acc_after[:-1], acc_final[:-1])]
    drops_ti = [a - f for a, f in zip(acc_after_ti[:-1], acc_final_ti[:-1])]
    return {
        "acc_after": acc_after,
        "acc_final": acc_final,
        "forgetting": float(np.mean(drops)),
        "mean_final_acc": float(np.mean(acc_final)),
        # honest task-IL metric (single-head bias removed)
        "acc_after_ti": acc_after_ti,
        "acc_final_ti": acc_final_ti,
        "forgetting_ti": float(np.mean(drops_ti)),
        "mean_final_acc_ti": float(np.mean(acc_final_ti)),
    }


def _append(path, header, row):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(header)
        w.writerow(row)
        # force the row through Drive's FUSE buffer -- a dying Colab
        # runtime must never cost a finished run
        f.flush()
        os.fsync(f.fileno())


def _csv_suffix(dataset: str) -> str:
    # cifar100 rows go to separate files so they can't collide with the
    # pre---dataset-flag cifar10 CSVs (which lack the dataset column)
    return "" if dataset == "cifar10" else f"_{dataset}"


# Пути и ресурсы: на РЕЗУЛЬТАТ не влияют, в ключ не идут.
# ВСЁ остальное идёт в ключ автоматически. Это «заплата из другого
# материала» (Кирилл, 2026-08-16): ручное перечисление полей уже один раз
# дало дыру — я перечислял и забыл model и epochs_per_task. Пока список
# ведётся руками, он будет отставать от кода. Автовывод не забывает,
# включая параметры, которых ещё нет.
_TAG_IGNORE = {"variants", "seeds", "results_dir", "data_dir",
               "num_workers", "smoke"}

# Какие аргументы к какому варианту вообще относятся: чужой флаг не должен
# менять наш ключ. Всё, чего нет в этой карте, относится ко всем.
_TAG_SCOPE = {
    "der_buffer": ("derpp", "er_ace"),
    "der_alpha": ("derpp",),
    "der_beta": ("derpp",),
    "der_sample_batch": ("derpp", "er_ace"),
    "reg_lambda": ("si", "mas"),
    "adam_lr": ("adam", "derpp", "er_ace", "si", "mas", "meta"),
    # шкалы доезжают до ВСЕХ вариантов на движке DAEG, включая флагманские
    "state_scale": tuple(ABLATION) + ("daeg_scaled", "hybrid",
                                      "hybrid_synaptic", "hybrid_synaptic_restart"),
    "rubber_scale": tuple(ABLATION) + ("daeg_scaled", "hybrid",
                                       "hybrid_synaptic", "hybrid_synaptic_restart"),
    "continuum_scale": tuple(ABLATION) + ("daeg_scaled", "hybrid",
                                          "hybrid_synaptic", "hybrid_synaptic_restart"),
    "ewc_lambda": ("daeg_fisher", "arbiter", "arbiter_pw", "breath", "omnis"),
    "replay_capacity": ("synaptic_replay", "symbiosis2"),
    "replay_batches": ("synaptic_replay", "symbiosis2"),
}


def _config_tag(variant, args, defaults=None) -> str:
    """Имя варианта + ВСЕ недефолтные параметры, влияющие на результат.

    Зачем ключ вообще: возобновление помнит прогон по (датасет, вариант,
    сид) и без тега молча ПРОПУСТИТ свип с другими гиперпараметрами,
    выдав старые числа за новые. Это не падение, а подмена — опаснее.

    Почему автовывод, а не список руками: список отстаёт от кода. Проверено
    на себе — перечислял поля и забыл model с epochs_per_task, из-за чего
    прогон на ResNet-18 был бы пропущен целиком.

    Дефолты не тегируются, поэтому ранее собранные CSV остаются валидными.
    """
    d = defaults if defaults is not None else _DEFAULTS
    bits = []
    for name in sorted(vars(args)):
        if name in _TAG_IGNORE or name not in d:
            continue
        val = getattr(args, name)
        if val == d[name]:
            continue
        scope = _TAG_SCOPE.get(name)
        if scope is not None and variant not in scope:
            continue          # чужой флаг в наш ключ не течёт
        # ИМЯ ЦЕЛИКОМ, а не первый токен. Обрезка до первого токена давала
        # КОЛЛИЗИЮ: meta_lambda и meta_rho оба сжимались в "meta", и два
        # разных конфига получали ОДИН ключ -- прямое нарушение
        # инъективности (И2), из-за которой свип молча пропускается.
        short = name.replace("_", "")
        if isinstance(val, bool):
            bits.append(short)                      # no_task_signal -> notasksignal
        elif name == "model":
            bits.append(f"{val}")                   # модель говорит сама за себя
        else:
            bits.append(f"{short}{val:g}" if isinstance(val, float)
                        else f"{short}{val}")
    return variant + ("_" + "_".join(bits) if bits else "")


def _already_done(results_dir, dataset, variant, seed) -> bool:
    path = os.path.join(
        results_dir, f"continual_summary{_csv_suffix(dataset)}.csv")
    if not os.path.exists(path):
        return False
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            # rows written before the --dataset flag existed are cifar10
            if (r.get("dataset", "cifar10") == dataset
                    and r["variant"] == variant and int(r["seed"]) == seed):
                return True
    return False


_DEFAULTS = {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+",
                    default=["adam", "daeg_full", "continuum_only"])
    ap.add_argument("--seeds", nargs="+", type=int,
                    default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs-per-task", type=int, default=5)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--num-workers", type=int, default=0,
                    help="DataLoader workers. 0 = crash-safe (default). On a "
                         "fast GPU (A100) use 4; then don't interrupt mid-run.")
    ap.add_argument("--dataset", choices=["cifar10", "cifar100"],
                    default="cifar10",
                    help="cifar10 = 5 tasks x 2 classes; cifar100 = "
                         "10 tasks x 10 classes (harder, standard in the "
                         "continual-learning literature)")
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--results-dir", default="./results")
    ap.add_argument("--model", choices=["tinycnn", "resnet18"],
                    default="tinycnn",
                    help="backbone: tinycnn (fast, default) or resnet18 "
                         "(real backbone -- prove retention holds off a toy net)")
    ap.add_argument("--replay-capacity", type=int, default=64,
                    help="replay buffer size (synaptic_replay/symbiosis2). "
                         "Default 64 was starved for 90 classes -- sweep "
                         "256/512/2000 to give replay a fair budget.")
    ap.add_argument("--replay-batches", type=int, default=8,
                    help="sleep-phase replay steps per task boundary (default 8).")
    ap.add_argument("--dwell", type=int, default=None,
                    help="state-rhythm experiment: min steps a state holds "
                         "before it may change. Default (unset)=2; try 0/1 for "
                         "machine-speed state flow. Separate --results-dir per value.")
    ap.add_argument("--ewc-lambda", type=float, default=1.0,
                    help="lambda_r_base for FisherMemory variants (EWC's main "
                         "hyperparameter; 1.0 = old behavior, sweep it or the "
                         "EWC baseline is a strawman)")
    ap.add_argument("--no-task-signal", action="store_true",
                    help="skip notify_new_task() at task boundaries -- the "
                         "oracle test: does retention survive when nobody "
                         "tells the optimizer a new task started?")
    ap.add_argument("--state-scale", type=float, default=1.0,
                    help="доля фактора СОСТОЯНИЙ в гейте, 0..1. Было "
                         "тумблером (0 или 1) -- вопрос 'нужны ли состояния' "
                         "нельзя было задать иначе как да/нет. Теперь "
                         "измеряется промежуток.")
    ap.add_argument("--rubber-scale", type=float, default=1.0,
                    help="доля фактора РЕЗИНОВОСТИ в гейте, 0..1")
    ap.add_argument("--continuum-scale", type=float, default=1.0,
                    help="доля фактора CONTINUUM в гейте, 0..1")
    ap.add_argument("--rescue", action="store_true",
                    help="булево плато: заметить застревание и перебрать "
                         "средства. Молчит, пока обучение идёт.")
    ap.add_argument("--rescue-window", type=int, default=30)
    ap.add_argument("--rescue-margin", type=float, default=0.05)
    ap.add_argument("--rescue-patience", type=int, default=2)
    ap.add_argument("--rescue-warmup", type=int, default=60,
                    help="шагов на задаче без детектора: необученная сеть "
                         "закономерно сидит на случайной потере, это старт, "
                         "а не застревание. Слишком большой прогрев глушит "
                         "механизм насмерть (прогон 2026-08-16).")
    ap.add_argument("--meta-lambda", type=float, default=0.0,
                    help="сила метапластичности повесово. 0 = выключено. "
                         "Отличие от SI/MAS: у них аддитивный штраф к "
                         "потере, здесь мультипликативный гейт на смещении "
                         "веса. Применяется ПОСЛЕ шага: умножение градиента "
                         "под Adam сокращается и даёт мёртвый кноб.")
    ap.add_argument("--meta-rho", type=float, default=0.99,
                    help="инерция памяти вклада веса")
    ap.add_argument("--meta-floor", type=float, default=0.05,
                    help="нижняя граница пластичности: вес не замерзает")
    ap.add_argument("--adam-lr", type=float, default=1e-3,
                    help="learning rate НАШЕГО baseline Adam. Свипать так же "
                         "честно, как гиперпараметры соперников: при 1e-3 он "
                         "местами вообще не учит задачу, и все множители "
                         "xAdam из-за этого завышены.")
    ap.add_argument("--reg-lambda", type=float, default=1.0,
                    help="сила штрафа у БЕЗБУФЕРНЫХ соперников SI и MAS. "
                         "Свипать так же честно, как lambda у EWC: "
                         "ненастроенный соперник обесценивает нашу победу.")
    ap.add_argument("--der-buffer", type=int, default=500,
                    help="размер буфера памяти для derpp/er_ace. ЧЕСТНОСТЬ: "
                         "у них буфер есть, у нашего synaptic -- НЕТ. Свипать "
                         "как свипали lambda у EWC (200/500/2000)")
    ap.add_argument("--der-alpha", type=float, default=0.5,
                    help="DER++: вес MSE по сохранённым логитам")
    ap.add_argument("--der-beta", type=float, default=0.5,
                    help="DER++: вес CE по сохранённым меткам")
    ap.add_argument("--der-sample-batch", type=int, default=32,
                    help="сколько примеров тянуть из буфера за шаг")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    global _DEFAULTS
    _DEFAULTS = {a.dest: a.default for a in ap._actions if a.dest != 'help'}

    global TASKS
    TASKS = make_tasks(args.dataset)

    if args.smoke:
        args.seeds = args.seeds[:1]
        args.epochs_per_task = 2
        args.batch = min(args.batch, 32)  # task subsets are tiny in smoke

    os.makedirs(args.results_dir, exist_ok=True)
    os.makedirs(args.data_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device}  results={os.path.abspath(args.results_dir)}",
          flush=True)

    sfx = _csv_suffix(args.dataset)
    detail_csv = os.path.join(args.results_dir, f"continual_tasks{sfx}.csv")
    summary_csv = os.path.join(args.results_dir, f"continual_summary{sfx}.csv")

    for variant in args.variants:
        for seed in args.seeds:
            tag = _config_tag(variant, args)
            if _already_done(args.results_dir, args.dataset, tag, seed):
                print(f"skip (done): {args.dataset}/{tag}/s{seed}", flush=True)
                continue
            print(f"run: {args.dataset}/{args.model}/{tag}/s{seed}",
                  flush=True)
            t0 = time.time()
            r = run_one(variant, seed, args.epochs_per_task, args.batch,
                        args.data_dir, device, args.smoke,
                        dataset=args.dataset, num_workers=args.num_workers,
                        model_kind=args.model, replay_capacity=args.replay_capacity,
                        replay_batches=args.replay_batches, dwell=args.dwell,
                        task_signal=not args.no_task_signal,
                        ewc_lambda=args.ewc_lambda,
                        der_buffer=args.der_buffer, der_alpha=args.der_alpha,
                        der_beta=args.der_beta,
                        der_sample_batch=args.der_sample_batch,
                        reg_lambda=args.reg_lambda,
                        adam_lr=args.adam_lr,
                        rescue=args.rescue,
                        rescue_window=args.rescue_window,
                        rescue_margin=args.rescue_margin,
                        rescue_patience=args.rescue_patience,
                        rescue_warmup=args.rescue_warmup,
                        meta_lambda=args.meta_lambda,
                        meta_rho=args.meta_rho,
                        meta_floor=args.meta_floor,
                        scales={"state": args.state_scale,
                                "rubber": args.rubber_scale,
                                "continuum": args.continuum_scale})
            for i in range(len(TASKS)):
                _append(detail_csv,
                        ["dataset", "variant", "seed", "task", "acc_after",
                         "acc_final", "acc_after_ti", "acc_final_ti"],
                        [args.dataset, tag, seed, i,
                         f"{r['acc_after'][i]:.5f}", f"{r['acc_final'][i]:.5f}",
                         f"{r['acc_after_ti'][i]:.5f}",
                         f"{r['acc_final_ti'][i]:.5f}"])
            _append(summary_csv,
                    ["dataset", "variant", "seed", "forgetting",
                     "mean_final_acc", "forgetting_ti", "mean_final_acc_ti",
                     "total_sec"],
                    [args.dataset, tag, seed, f"{r['forgetting']:.5f}",
                     f"{r['mean_final_acc']:.5f}", f"{r['forgetting_ti']:.5f}",
                     f"{r['mean_final_acc_ti']:.5f}", f"{time.time() - t0:.0f}"])
            print(f"  -> [class-IL] forget={r['forgetting']:+.4f} "
                  f"final={r['mean_final_acc']:.4f}   "
                  f"[task-IL] forget={r['forgetting_ti']:+.4f} "
                  f"final={r['mean_final_acc_ti']:.4f}", flush=True)

    # Aggregate table if everything requested is present
    print("\n=== summary (mean +/- std over seeds) ===", flush=True)
    if os.path.exists(summary_csv):
        rows = list(csv.DictReader(open(summary_csv, newline="")))
        for variant in args.variants:
            vrows = [r for r in rows if r["variant"] == variant]
            f = [float(r["forgetting"]) for r in vrows]
            a = [float(r["mean_final_acc"]) for r in vrows]
            # task-IL columns exist only on rows written by the honest metric
            ati = [float(r["mean_final_acc_ti"]) for r in vrows
                   if r.get("mean_final_acc_ti")]
            fti = [float(r["forgetting_ti"]) for r in vrows
                   if r.get("forgetting_ti")]
            if f:
                line = (f"{variant:16s} [class-IL] final {np.mean(a):.4f} "
                        f"+/-{np.std(a):.4f}")
                if ati:
                    line += (f"   [task-IL] final {np.mean(ati):.4f} "
                             f"+/-{np.std(ati):.4f} forget {np.mean(fti):+.4f}")
                print(line, flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
