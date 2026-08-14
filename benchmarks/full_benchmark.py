"""
DAEG full benchmark — canonical, git-versioned replacement for the old
Kaggle-notebook script (which lived only inside the notebook and was lost).

Datasets:   CIFAR-10, CIFAR-100 (torchvision), covtype tabular (sklearn)
Optimizers: adam, adamw, daeg_hybrid (use_meta_tuner=False), daeg_pure
Seeds:      42, 123, 456 (default)

Incremental & resumable: per-epoch rows stream into epochs.csv, one line
per finished run goes to finals.csv. A (dataset, optimizer, seed) triple
already present in finals.csv is skipped, so an interrupted session
continues where it stopped — point --results-dir at persistent storage
(Google Drive on Colab).

Colab quickstart (3 cells):
    from google.colab import drive, userdata
    drive.mount('/content/drive')
    tok = userdata.get('GH_TOKEN')
    !pip -q install git+https://{tok}@github.com/itorusat-jpg/daeg.git@v2.1.1
    !git clone https://{tok}@github.com/itorusat-jpg/daeg-studio.git
    !python daeg-studio/benchmarks/full_benchmark.py \
        --results-dir /content/drive/MyDrive/daeg_results

Smoke test (CPU, ~1 min, synthetic data):
    python benchmarks/full_benchmark.py --smoke
"""
import argparse
import copy
import csv
import os
import sys
import time

# make the repo root importable when running from a checkout
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# ── Models ────────────────────────────────────────────────────────────────────


class SmallCNN(nn.Module):
    """3-block ConvNet for CIFAR-scale images."""

    def __init__(self, n_classes: int):
        super().__init__()
        def block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout),
                nn.ReLU(), nn.Conv2d(cout, cout, 3, padding=1),
                nn.BatchNorm2d(cout), nn.ReLU(), nn.MaxPool2d(2),
            )
        self.features = nn.Sequential(block(3, 64), block(64, 128), block(128, 256))
        self.head = nn.Sequential(
            nn.Flatten(), nn.Linear(256 * 4 * 4, 512), nn.ReLU(),
            nn.Dropout(0.3), nn.Linear(512, n_classes),
        )

    def forward(self, x):
        return self.head(self.features(x))


class TabularMLP(nn.Module):
    def __init__(self, n_in: int, n_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, 256), nn.ReLU(), nn.BatchNorm1d(256),
            nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, n_classes),
        )

    def forward(self, x):
        return self.net(x)


def make_resnet18(n_classes: int) -> nn.Module:
    """Standard torchvision ResNet-18 with the usual CIFAR-style stem
    (3x3 stride-1 conv, no initial maxpool) so 32-64px inputs aren't
    downsampled into nothing. This is the conventional 'CIFAR ResNet-18'
    every optimizer paper uses, so results are directly comparable."""
    import torchvision
    m = torchvision.models.resnet18(weights=None, num_classes=n_classes)
    m.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    m.maxpool = nn.Identity()
    return m


# ── Datasets ──────────────────────────────────────────────────────────────────


class _HFImageDataset(torch.utils.data.Dataset):
    """Image classification datasets via HuggingFace hub mirrors.
    Images arrive as PIL, so the exact same torchvision transform
    pipelines apply unchanged."""

    def __init__(self, repo: str, split: str, img_key: str, label_key: str,
                 transform):
        from datasets import load_dataset as hf_load  # pip install datasets
        self.ds = hf_load(repo, split=split)
        self.img_key = img_key
        self.label_key = label_key
        self.transform = transform
        # mutable label list -- lets corrupt_labels() flip labels on HF
        # datasets exactly like it does on torchvision ones (.targets)
        self.targets = list(self.ds[label_key])

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        ex = self.ds[i]
        img = ex[self.img_key]
        if img.mode != "RGB":  # tiny-imagenet has some grayscale images
            img = img.convert("RGB")
        return self.transform(img), self.targets[i]


def _HFCifar(name: str, split: str, transform):
    label_key = "label" if name == "cifar10" else "fine_label"
    return _HFImageDataset(f"uoft-cs/{name}", split, "img", label_key,
                           transform)


def load_dataset(name: str, data_dir: str, smoke: bool, model: str = "smallcnn"):
    model_fn_for = (make_resnet18 if model == "resnet18" else SmallCNN)

    if smoke:
        g = torch.Generator().manual_seed(0)
        x = torch.randn(512, 3, 32, 32, generator=g)
        y = torch.randint(0, 10, (512,), generator=g)
        xt = torch.randn(128, 3, 32, 32, generator=g)
        yt = torch.randint(0, 10, (128,), generator=g)
        return (TensorDataset(x, y), TensorDataset(xt, yt),
                lambda: model_fn_for(10))

    if name == "tinyimagenet":
        # 200 classes, 64x64 -- the standard 'small ImageNet'. No official
        # torchvision loader, so HF is the primary source, not a fallback.
        # SmallCNN's head is hard-wired for 32px inputs, so this dataset
        # always uses the ResNet-18 regardless of --model.
        import torchvision.transforms as T
        norm = T.Normalize((0.5, 0.5, 0.5), (0.25, 0.25, 0.25))
        train_tf = T.Compose([T.RandomCrop(64, padding=4),
                              T.RandomHorizontalFlip(), T.ToTensor(), norm])
        test_tf = T.Compose([T.ToTensor(), norm])
        train = _HFImageDataset("zh-plus/tiny-imagenet", "train",
                                "image", "label", train_tf)
        test = _HFImageDataset("zh-plus/tiny-imagenet", "valid",
                               "image", "label", test_tf)
        return train, test, lambda: make_resnet18(200)

    if name in ("cifar10", "cifar100"):
        import torchvision
        import torchvision.transforms as T
        norm = T.Normalize((0.5, 0.5, 0.5), (0.25, 0.25, 0.25))
        train_tf = T.Compose([T.RandomCrop(32, padding=4),
                              T.RandomHorizontalFlip(), T.ToTensor(), norm])
        test_tf = T.Compose([T.ToTensor(), norm])
        cls = (torchvision.datasets.CIFAR10 if name == "cifar10"
               else torchvision.datasets.CIFAR100)
        n = 10 if name == "cifar10" else 100
        # bulletproof 3-tier load (never hard-crash on data):
        #   1. local torchvision copy (instant)   2. HuggingFace CDN (fast)
        #   3. torchvision download from source   (reliable last resort)
        try:
            train = cls(data_dir, train=True, download=False, transform=train_tf)
            test = cls(data_dir, train=False, download=False, transform=test_tf)
        except RuntimeError:
            try:
                print(f"no local {name}; loading from HuggingFace uoft-cs/{name}", flush=True)
                train = _HFCifar(name, "train", train_tf)
                test = _HFCifar(name, "test", test_tf)
            except Exception as e:
                print(f"HuggingFace load failed ({type(e).__name__}: {e}); "
                      f"falling back to torchvision download", flush=True)
                train = cls(data_dir, train=True, download=True, transform=train_tf)
                test = cls(data_dir, train=False, download=True, transform=test_tf)
        return train, test, lambda: model_fn_for(n)

    if name == "covtype":
        from sklearn.datasets import fetch_covtype
        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing import StandardScaler
        d = fetch_covtype(data_home=data_dir)
        x_tr, x_te, y_tr, y_te = train_test_split(
            d.data, d.target - 1, test_size=0.2, random_state=0,
            stratify=d.target)
        sc = StandardScaler().fit(x_tr)
        to_t = lambda a: torch.tensor(a, dtype=torch.float32)
        train = TensorDataset(to_t(sc.transform(x_tr)),
                              torch.tensor(y_tr, dtype=torch.long))
        test = TensorDataset(to_t(sc.transform(x_te)),
                             torch.tensor(y_te, dtype=torch.long))
        return train, test, lambda: TabularMLP(d.data.shape[1], 7)

    raise ValueError(f"unknown dataset {name!r}")


# ── Optimizers ────────────────────────────────────────────────────────────────

# Modern baselines (Lion, Muon, Newton-Schulz) live in benchmarks/baselines.py
# so the continual bench imports them from there too (not from this script).
from baselines import (Lion, Muon, SAM, muon_param_groups,  # noqa: F401,E402
                       _zeropower_via_newtonschulz5)


PHI_INV = 1.0 / 1.61803398875

# Alchemy stage -> lr scaling (ported from split_cifar_continual.py; the
# corpus table: Нигредо lr_max, Цитринитас lr_mid, Рубедо lr_min). Its
# native profile is LONG trainings where the stages have time to live --
# the split-CIFAR scout (5 epochs/task) barely engaged them.
ALCHEMY_LR = {
    "INIT": 1.0, "LEARN": 1.0, "CONF": 1.0, "CURIOUS": 1.0,
    "UNCERT": 1.0, "BALANCE": 1.0,
    "FOOL": 10.0, "SURPRISE": 10.0,
    "PRIDE": 0.1, "OVER": 0.1,
}


def _goldbal_wrap(continuum):
    """Corpus law (Интеграции с Continuum §6.7): balance = alpha/beta = phi.
    After each raw update alpha is pulled phi^-2-gently toward phi^-1.
    Native profile: run-to-run reproducibility on long trainings."""
    raw_update = continuum.update

    def update(A, I):
        raw_update(A=A, I=I)
        continuum.alpha += PHI_INV ** 2 * (PHI_INV - continuum.alpha)
        continuum.beta = 1.0 - continuum.alpha
        return continuum.alpha, continuum.beta

    continuum.update = update


def make_optimizer(name: str, model: nn.Module, total_steps: int, lr_mult=1.0,
                   bored_after=None, sam_rho=0.05):
    """Returns (torch_optimizer, daeg_pure_modulator_or_None). lr_mult scales
    each optimizer's default LR (for a fair --lr-mult sweep around the native
    values of Lion/Muon/etc, so a competitor is never under-served)."""
    params = model.parameters()
    m = lr_mult
    if name == "adam":
        return torch.optim.Adam(params, lr=1e-3 * m), None
    if name == "sgd":
        # База, которую спрашивают всегда: «а сколько даёт простой SGD?».
        # lr=0.1 + momentum 0.9 -- каноническая связка для CIFAR/ResNet.
        return torch.optim.SGD(params, lr=0.1 * m, momentum=0.9), None
    if name == "sam":
        # Соперник по ОБОБЩЕНИЮ (плоские минимумы). Честная оговорка:
        # стоит ~2x времени (два прохода на шаг) -- это учитывается в
        # колонке sec и должно называться вслух при сравнении.
        # --sam-rho: радиус шара, единственный критичный гиперпараметр SAM.
        # Был зашит (0.05) -> соперника нельзя было настроить. Тот же дефект
        # справедливости, что и с lambda у EWC: непонастроенный соперник
        # обесценивает любую нашу победу над ним. Свипать 0.05/0.1/0.2.
        return SAM(params, base_optimizer=torch.optim.SGD, rho=sam_rho,
                   lr=0.1 * m, momentum=0.9), None
    if name == "neuroplastic":
        # v4 optional addition: Adam + full neuroplastic gradient shaping
        # (self-inhibition + surround-suppression + top-down + plasticity).
        # The isolated risk-test of the bio grad terms on single-task accuracy;
        # the NeuroplasticModulator is attached in run_one.
        return torch.optim.Adam(params, lr=1e-3 * m), None
    if name == "daeg_alchemy":
        # scheduler attached in run_one (needs the optimizer instance)
        from daeg import AdamWithDAEGModulation
        return AdamWithDAEGModulation(params, lr=1e-3 * m,
                                      use_meta_tuner=False), None
    if name == "daeg_goldbal":
        from daeg import AdamWithDAEGModulation
        opt = AdamWithDAEGModulation(params, lr=1e-3 * m, use_meta_tuner=False)
        _goldbal_wrap(opt.continuum)
        return opt, None
    if name == "adamw":
        return torch.optim.AdamW(params, lr=1e-3 * m, weight_decay=1e-2), None
    if name == "lion":
        return Lion(params, lr=1e-4 * m, weight_decay=1e-2), None
    if name == "muon":
        return Muon(params, muon_lr=0.02 * m), None
    if name == "muon_canon":
        # canonical recipe: hidden matrices -> Muon; first layer + head + all
        # 1D -> AdamW. THIS is the fair opponent; plain 'muon' is kept only so
        # old numbers stay comparable (they were non-canonical).
        return Muon(muon_param_groups(model), muon_lr=0.02 * m), None
    if name in ("daeg_adamw", "daeg_lion", "daeg_muon"):
        # DAEG modulation LAYER wrapped around a modern optimizer -- does the
        # gate improve Lion/Muon/AdamW too, not only Adam? (Kirill 2026-07-11)
        from daeg.modulated import DAEGModulated
        if name == "daeg_adamw":
            base = torch.optim.AdamW(params, lr=1e-3 * m, weight_decay=1e-2)
        elif name == "daeg_lion":
            base = Lion(params, lr=1e-4 * m, weight_decay=1e-2)
        else:
            base = Muon(params, muon_lr=0.02 * m)
        return DAEGModulated(base), None
    if name == "daeg_hybrid":
        from daeg import AdamWithDAEGModulation
        return AdamWithDAEGModulation(params, lr=1e-3 * m,
                                      use_meta_tuner=False), None
    if name in ("daeg_hybrid_neuro", "daeg_hybrid_synaptic",
                "daeg_hybrid_modes"):
        # ring 1: HYBRID with the folded-in, state-aware modes. Measure ДО/ПОСЛЕ
        # vs plain daeg_hybrid, each on its NATIVE profile:
        #   neuro    -> noisy/weak-signal data (run with --label-noise)
        #   synaptic -> continual retention (see split_cifar_continual, Task-IL)
        from daeg import AdamWithDAEGModulation
        return AdamWithDAEGModulation(
            params, lr=1e-3 * m, use_meta_tuner=False,
            neuroplastic=name in ("daeg_hybrid_neuro", "daeg_hybrid_modes"),
            synaptic=name in ("daeg_hybrid_synaptic", "daeg_hybrid_modes"),
        ), None
    if name == "daeg_restart_si":
        # composition check F: the two proven single modes together --
        # restart (accuracy, +1.55pp clean) + si (noise, +0.72pp). Candidate
        # for a future "all-round" profile; measured before it ships.
        # RhythmScheduler is attached in run_one (needs total_steps).
        from daeg import AdamWithDAEGModulation
        return AdamWithDAEGModulation(
            params, lr=1e-3 * m, use_meta_tuner=False,
            neuroplastic=dict(self_inhibition=True,
                              surround_suppression=False),
        ), None
    if name in ("daeg_hybrid_neuro_si", "daeg_hybrid_neuro_sur"):
        # Per-TERM split of the neuro mode. Measured 2026-07-16: the combined
        # mode (self_inhibition + surround) gained NOTHING on its native noise
        # profile (0.5824 vs 0.5830 plain hybrid). Hypothesis from the mechanism,
        # not from fishing: the two terms OPPOSE each other -- self_inhibition
        # DAMPS the gradient, surround AMPLIFIES it -- so they may be cancelling.
        # Alone, one may win. This closes the psilocybin question either way.
        from daeg import AdamWithDAEGModulation
        return AdamWithDAEGModulation(
            params, lr=1e-3 * m, use_meta_tuner=False,
            neuroplastic=dict(
                self_inhibition=name == "daeg_hybrid_neuro_si",
                surround_suppression=name == "daeg_hybrid_neuro_sur"),
        ), None
    if name == "daeg_bored":
        # v7 (opt-in): the macro layer of the layered rollback -- warm restart
        # fired by the BORED state (earned plateau) instead of the phi timer.
        # BoredScheduler is attached in run_one (needs total_steps + opt).
        from daeg import AdamWithDAEGModulation
        opt = AdamWithDAEGModulation(params, lr=1e-3 * m, use_meta_tuner=False)
        opt.state_manager.bored = True
        # --bored-after: КАЛИБРОВКА порога скуки. До 2026-08-14 значение было
        # зашито (200) и недостижимо из CLI -- то есть свип "калибровки" дал бы
        # пять одинаковых прогонов. Ровно тот мёртвый кноб, который мы ловим
        # у чужих оптимизаторов. Теперь порог реально доезжает до формулы.
        if bored_after is not None:
            opt.state_manager.bored_after = int(bored_after)
        return opt, None
    if name == "daeg_suspicion":
        # v6 (opt-in): SUSPICION added ALONGSIDE fool (nothing displaced).
        # Low resonance without an actual collapse -> verify in motion instead
        # of deflating; FOOL keeps only the earned fall (detachment/reassembly).
        from daeg import AdamWithDAEGModulation
        opt = AdamWithDAEGModulation(params, lr=1e-3 * m, use_meta_tuner=False)
        opt.state_manager.suspicion = True
        return opt, None
    if name in ("daeg_balance_flow", "daeg_fool_reset"):
        # v5 (opt-in) on the HYBRID engine, tested on their NATIVE profile:
        # long single-task training (BALANCE-dominant, plateaus where a warm
        # restart matters). generative BALANCE = rest that reaches;
        # fool_reset = FOOL as a short warm-restart with instant rebound.
        from daeg import AdamWithDAEGModulation
        opt = AdamWithDAEGModulation(params, lr=1e-3 * m, use_meta_tuner=False)
        if name == "daeg_balance_flow":
            opt.state_manager.generative_balance = True
        else:
            opt.state_manager.fool_reset = True
        return opt, None
    if name in ("daeg_soft", "daeg_reflect", "daeg_rhythm", "daeg_restart",
                "daeg_symbiosis"):
        # v6 composable opt-in mechanisms (each isolated + symbiosis = all on).
        # rhythm attaches a RhythmScheduler in run_one; the rest are state flags.
        from daeg import AdamWithDAEGModulation
        opt = AdamWithDAEGModulation(params, lr=1e-3 * m, use_meta_tuner=False)
        if name in ("daeg_soft", "daeg_symbiosis"):
            opt.state_manager.soft_transitions = True
        if name in ("daeg_reflect", "daeg_symbiosis"):
            opt.state_manager.context_reflect = True
        if name == "daeg_symbiosis":
            opt.state_manager.generative_balance = True
            opt.state_manager.fool_reset = True
        return opt, None
    if name == "daeg_hybrid_tuner":
        # meta-tuner ON: its designed scenario is noisy data — benchmark it
        # there (--label-noise), not as a default
        from daeg import AdamWithDAEGModulation
        return AdamWithDAEGModulation(params, lr=1e-3 * m,
                                      use_meta_tuner=True), None
    if name in ("daeg_pure", "daeg_pure_balance_flow"):
        from daeg import DAEGOptimizer, CONFIG_DEFAULT
        cfg = copy.deepcopy(CONFIG_DEFAULT)
        cfg["training"]["total_steps"] = total_steps
        modulator = DAEGOptimizer(cfg)
        if name == "daeg_pure_balance_flow":
            # v5 on PURE -- pure is the most BALANCE-dominant engine (~46% vs
            # hybrid ~25%), so generative BALANCE (rest that reaches) has its
            # strongest surface here.
            modulator.state_manager.generative_balance = True
        sgd = torch.optim.SGD(params, lr=cfg["model_params"]["base_lr"] * m,
                              momentum=cfg["model_params"]["mu"])
        return sgd, modulator
    raise ValueError(f"unknown optimizer {name!r}")


# ── Training ──────────────────────────────────────────────────────────────────


def corrupt_labels(train, fraction: float, n_classes: int, seed: int):
    """Flip `fraction` of train labels to a random OTHER class.
    Deterministic per seed. Supports torchvision datasets (.targets list)
    and TensorDataset (tensors[-1] = labels)."""
    if fraction <= 0:
        return train
    rng = np.random.default_rng(10_000 + seed)
    if hasattr(train, "targets"):
        y = np.asarray(train.targets)
        idx = rng.choice(len(y), size=int(fraction * len(y)), replace=False)
        shift = rng.integers(1, n_classes, size=len(idx))
        y[idx] = (y[idx] + shift) % n_classes
        train.targets = y.tolist()
        return train
    if isinstance(train, TensorDataset):
        xs, y = train.tensors[0], train.tensors[-1].clone()
        idx = rng.choice(len(y), size=int(fraction * len(y)), replace=False)
        shift = torch.from_numpy(
            rng.integers(1, n_classes, size=len(idx))).to(y.dtype)
        y[idx] = (y[idx] + shift) % n_classes
        return TensorDataset(xs, y)
    raise TypeError(f"cannot corrupt labels of {type(train)!r}")


def _n_classes(dataset: str, smoke: bool) -> int:
    if smoke:
        return 10
    return {"cifar10": 10, "cifar100": 100, "covtype": 7}[dataset]


def run_one(dataset, optimizer_name, seed, epochs, batch, data_dir,
            results_dir, device, smoke, label_noise=0.0, dataset_tag=None,
            model="smallcnn", num_workers=0, lr_mult=1.0, data_frac=1.0,
            dwell=None, bored_after=None, sam_rho=0.05):
    torch.manual_seed(seed)
    np.random.seed(seed)
    # determinism: uncontrolled cudnn nondeterminism inflates seed-variance,
    # which is exactly HYBRID's low-variance selling point -- pin the backend
    # so measured spread reflects the optimizer, not the GPU.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)

    train, test, model_fn = load_dataset(dataset, data_dir, smoke, model)
    if label_noise > 0:
        train = corrupt_labels(train, label_noise,
                               _n_classes(dataset, smoke), seed)
    dataset_tag = dataset_tag or dataset
    if data_frac < 1.0:
        # low-data regime: keep a seeded random fraction of the train set
        from torch.utils.data import Subset
        n = len(train)
        k = min(n, max(batch * 2, int(round(n * data_frac))))
        idx = np.random.RandomState(seed).choice(n, size=k, replace=False)
        train = Subset(train, idx.tolist())
        dataset_tag = f"{dataset_tag}_f{data_frac}"   # distinct CSV key
    model = model_fn().to(device)
    # num_workers default 0: multiprocessing workers loading Arrow-backed HF
    # datasets can crash unattended Colab runs (worker dies, DataLoader hangs
    # on queue.get() until a force-restart). Single-process never crashes.
    # On a fast GPU (A100) 0 bottlenecks -- pass --num-workers 4 to feed it,
    # but then avoid manual interrupts mid-run.
    train_dl = DataLoader(train, batch_size=batch, shuffle=True,
                          num_workers=num_workers, drop_last=True)
    test_dl = DataLoader(test, batch_size=512, num_workers=num_workers)
    total_steps = epochs * len(train_dl)
    opt, pure = make_optimizer(optimizer_name, model, total_steps, lr_mult=lr_mult,
                               bored_after=bored_after, sam_rho=sam_rho)
    # machine-native state rhythm experiment (Kirill): override the state
    # dwell-time. None = default (dwell=2, unchanged). 0/1 = let states flow
    # faster (a machine has no chemical latency). Applies to whichever engine
    # carries the psyche (HYBRID/DAEGModulated via .state_manager, PURE via pure).
    if dwell is not None:
        for _eng in (opt, pure):
            _sm = getattr(_eng, "state_manager", None)
            if _sm is not None:
                _sm._dwell_min = dwell
    criterion = nn.CrossEntropyLoss()
    sched = None
    stage_counter = None
    if optimizer_name == "daeg_alchemy":
        from daeg.hybrid import HybridLRScheduler
        sched = HybridLRScheduler(opt, multipliers=ALCHEMY_LR)
    elif optimizer_name in ("daeg_rhythm", "daeg_symbiosis"):
        # v6 rhythm layer: breathe the LR on a Fibonacci-scaled Pi-wave
        from daeg.rhythm import RhythmScheduler
        sched = RhythmScheduler(opt, total_steps)
    elif optimizer_name in ("daeg_restart", "daeg_restart_si"):
        # Kirill's rollback conception, measured for real: SGDR-style warm
        # restarts on a phi cadence (daeg_rhythm's +/-10% wobble is NOT it).
        # daeg_restart_si = the same scheduler over the si noise mode
        # (composition check F).
        from daeg.rhythm import RhythmRestart, RhythmScheduler
        sched = RhythmScheduler(opt, total_steps,
                                rhythm=RhythmRestart(total_steps))
    elif optimizer_name == "daeg_bored":
        # v7: same rollback, but the PSYCHE pulls the trigger (BORED state)
        # instead of the phi timer. daeg_restart 0.6747 is the bar to beat.
        from daeg.rhythm import BoredScheduler
        sched = BoredScheduler(opt, total_steps, opt.state_manager)
    neuro = None
    if optimizer_name == "neuroplastic":
        from daeg.neuroplastic import NeuroplasticModulator
        neuro = NeuroplasticModulator(self_inhibition=True,
                                      surround_suppression=True,
                                      top_down=True, plasticity=True)
    # v3: state telemetry for EVERY daeg optimizer -- the live check of the
    # detector recalibration (v2.3 sat in INIT 41% of long runs)
    if hasattr(opt, "current_state") or pure is not None:
        from collections import Counter
        stage_counter = Counter()

    # Д4: peak GPU memory per run -- the buyer's question "what does your
    # optimizer cost in memory vs Muon" (Muon advertises -33% optimizer state;
    # PURE carries prev_grads per param). Includes model+activations, but those
    # are identical across optimizers on the same profile, so the DELTA between
    # rows is the optimizer-state cost.
    _cuda = torch.device(device).type == "cuda"   # device arrives as a str
    if _cuda:
        torch.cuda.reset_peak_memory_stats(device)

    epochs_csv = os.path.join(results_dir, "epochs.csv")
    step = 0
    best_acc = 0.0
    for epoch in range(1, epochs + 1):
        model.train()
        t0 = time.time()
        losses = []
        # per-epoch psyche telemetry: reveals phase transitions (e.g. a sudden
        # loss drop the epoch the psyche consolidates into BALANCE/trust-flow)
        epoch_states = Counter() if stage_counter is not None else None
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            step += 1
            opt.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            if pure is not None:
                probs = torch.softmax(logits.detach(), dim=1).mean(0)
                rhythm = step / total_steps
                for p in model.parameters():
                    if p.grad is not None:
                        p.grad = pure.modulate_gradient(
                            p.grad, probs, float(loss), rhythm, id(p))
            if neuro is not None:
                _params = list(model.parameters())
                _grads = [p.grad for p in _params]
                for p, g in zip(_params, neuro.modulate(_params, _grads,
                                                         loss.item())):
                    if g is not None:
                        p.grad = g
            if isinstance(opt, SAM):
                # SAM: подъём на гребень -> ВТОРОЙ forward/backward -> шаг вниз.
                opt.first_step(zero_grad=True)
                criterion(model(x), y).backward()
                opt.second_step(zero_grad=True)
            else:
                opt.step()
            if sched is not None:
                sched.step()
            if stage_counter is not None:
                state = (opt.current_state if hasattr(opt, "current_state")
                         else pure.state_manager.current_state)
                stage_counter[state] += 1
                epoch_states[state] += 1
            losses.append(float(loss.detach()))

        model.eval()
        correct = total = 0
        with torch.no_grad():
            for x, y in test_dl:
                x, y = x.to(device), y.to(device)
                correct += int((model(x).argmax(1) == y).sum())
                total += len(y)
        acc = correct / total
        best_acc = max(best_acc, acc)
        if epoch_states:
            dom_state = epoch_states.most_common(1)[0][0]
            balance_frac = epoch_states.get("BALANCE", 0) / max(
                sum(epoch_states.values()), 1)
        else:
            dom_state, balance_frac = "", 0.0
        _append(epochs_csv,
                ["dataset", "optimizer", "seed", "epoch", "train_loss",
                 "test_acc", "sec", "dom_state", "balance_frac"],
                [dataset_tag, optimizer_name, seed, epoch,
                 f"{np.mean(losses):.5f}", f"{acc:.5f}",
                 f"{time.time() - t0:.1f}", dom_state, f"{balance_frac:.3f}"])
        print(f"  {dataset_tag}/{optimizer_name}/s{seed} "
              f"epoch {epoch}/{epochs}: loss={np.mean(losses):.4f} "
              f"acc={acc:.4f}", flush=True)

    if stage_counter is not None:
        # did the stages actually live? (the scout's blind spot)
        counts = ", ".join(f"{s}={n}" for s, n in stage_counter.most_common())
        print(f"  {dataset_tag}/{optimizer_name}/s{seed} "
              f"stage counts: {counts}", flush=True)
        # v4: print LAZY (pride's shadow) and the curiosity<->surprise spiral
        # count EXPLICITLY, even when zero, so we can see if they engaged.
        sm = getattr(opt, "state_manager", None) or getattr(pure, "state_manager", None)
        lazy = stage_counter.get("LAZY", 0)
        refine = getattr(sm, "refine_cycles", 0) if sm is not None else 0
        print(f"  {dataset_tag}/{optimizer_name}/s{seed} "
              f"v4: LAZY={lazy} refine_cycles={refine}", flush=True)
        # v7 shadow telemetry: do the PROPOSED states' triggers exist on this
        # profile? (probe first, spend credits only where something fires)
        shadow = getattr(sm, "shadow", None) if sm is not None else None
        if shadow:
            counts = ", ".join(f"{k}={v}" for k, v in shadow.items())
            print(f"  {dataset_tag}/{optimizer_name}/s{seed} "
                  f"v7 shadow: {counts}", flush=True)

    peak_mb = (torch.cuda.max_memory_allocated(device) / 2**20
               if _cuda else 0.0)
    return {"final_acc": acc, "best_acc": best_acc, "peak_mem_mb": peak_mb}


# ── Incremental CSV / skip logic ──────────────────────────────────────────────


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


def _already_done(results_dir, dataset, optimizer, seed) -> bool:
    path = os.path.join(results_dir, "finals.csv")
    if not os.path.exists(path):
        return False
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if (r["dataset"] == dataset and r["optimizer"] == optimizer
                    and int(r["seed"]) == seed):
                return True
    return False


# ── Main ──────────────────────────────────────────────────────────────────────


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+",
                    default=["cifar10", "cifar100", "covtype"])
    ap.add_argument("--optimizers", nargs="+",
                    default=["adam", "adamw", "daeg_hybrid", "daeg_pure"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456])
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--num-workers", type=int, default=0,
                    help="DataLoader workers. 0 = crash-safe (default). On a "
                         "fast GPU (A100) use 4 to feed it, but don't manually "
                         "interrupt mid-run.")
    ap.add_argument("--data-frac", type=float, default=1.0,
                    help="Low-data regime: fraction of the train set to keep "
                         "(e.g. 0.1 = 10%). Tagged in results as <dataset>_f<frac>.")
    ap.add_argument("--lr-mult", type=float, default=1.0,
                    help="Multiply each optimizer's default LR (fair LR sweep: "
                         "run with e.g. 0.3 / 1.0 / 3.0). NOTE: use a SEPARATE "
                         "--results-dir per value, else rows collide by "
                         "(dataset,optimizer,seed) and resume skips them.")
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--results-dir", default="./results")
    ap.add_argument("--label-noise", type=float, default=0.0,
                    help="fraction of train labels to corrupt (e.g. 0.2); "
                         "rows are tagged <dataset>_ln<pct> so clean and "
                         "noisy results coexist in the same CSVs")
    ap.add_argument("--model", choices=["smallcnn", "resnet18"],
                    default="smallcnn",
                    help="architecture for cifar10/100; rows are tagged "
                         "<dataset>_r18 for resnet18 so both coexist in "
                         "the same CSVs (tinyimagenet always uses resnet18)")
    ap.add_argument("--sam-rho", type=float, default=0.05,
                    help="SAM neighbourhood radius -- its ONE critical "
                         "hyperparameter. Sweep 0.05/0.1/0.2 before claiming "
                         "any win over SAM: an untuned opponent makes the "
                         "win worthless (same rule as EWC's lambda).")
    ap.add_argument("--bored-after", type=int, default=None,
                    help="BOREDOM threshold: ticks without improvement before "
                         "the earned plateau fires a psyche restart. Default "
                         "in code is 200 (strict -- on seed 123 it never "
                         "fired). This is the v1.1 calibration lever: sweep it "
                         "to try to beat the phi timer (0.6747).")
    ap.add_argument("--dwell", type=int, default=None,
                    help="state-rhythm experiment: min steps a state must hold "
                         "before it may change. Default (unset) = 2. Try 0/1 to "
                         "let the psyche traverse states at machine speed (no "
                         "human chemical latency); measures if faster keeps "
                         "accuracy. Use a SEPARATE --results-dir per value.")
    ap.add_argument("--smoke", action="store_true",
                    help="synthetic data, 2 epochs, CPU-friendly plumbing test")
    args = ap.parse_args()

    if args.smoke:
        args.datasets, args.epochs = ["smoke"], 2
        args.seeds = args.seeds[:2]

    os.makedirs(args.results_dir, exist_ok=True)
    os.makedirs(args.data_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device}  results={os.path.abspath(args.results_dir)}",
          flush=True)

    for dataset in args.datasets:
        tag = (f"{dataset}_ln{int(args.label_noise * 100)}"
               if args.label_noise > 0 else dataset)
        if args.model == "resnet18" and dataset.startswith("cifar"):
            tag += "_r18"
        for opt_name in args.optimizers:
            for seed in args.seeds:
                if _already_done(args.results_dir, tag, opt_name, seed):
                    print(f"skip (done): {tag}/{opt_name}/s{seed}",
                          flush=True)
                    continue
                print(f"run: {tag}/{opt_name}/s{seed}", flush=True)
                t0 = time.time()
                res = run_one(dataset, opt_name, seed, args.epochs,
                              args.batch, args.data_dir, args.results_dir,
                              device, args.smoke,
                              label_noise=args.label_noise, dataset_tag=tag,
                              model=args.model, num_workers=args.num_workers,
                              lr_mult=args.lr_mult, data_frac=args.data_frac,
                              dwell=args.dwell, bored_after=args.bored_after,
                              sam_rho=args.sam_rho)
                _append(os.path.join(args.results_dir, "finals.csv"),
                        ["dataset", "optimizer", "seed", "final_acc",
                         "best_acc", "total_sec", "peak_mem_mb"],
                        [tag, opt_name, seed,
                         f"{res['final_acc']:.5f}", f"{res['best_acc']:.5f}",
                         f"{time.time() - t0:.0f}",
                         f"{res['peak_mem_mb']:.0f}"])
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
