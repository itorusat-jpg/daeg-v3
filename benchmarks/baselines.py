"""
benchmarks/baselines.py -- shared modern-optimizer baselines (Lion, Muon).

Extracted from full_benchmark.py so BOTH benches (full_benchmark.py and
split_cifar_continual.py) import them from one place instead of the continual
bench importing from the heavy full_benchmark script.

Inline implementations to avoid extra dependencies. Reference:
  Lion  -- Chen et al., 2023 ("Symbolic Discovery of Optimization Algorithms")
  Muon  -- Keller Jordan, 2024 (Newton-Schulz orthogonalized momentum)
"""
import torch


class Lion(torch.optim.Optimizer):
    """Lion -- sign-of-interpolated-momentum update. Hyperparameters follow
    the paper: lr ~3-10x smaller than Adam's, weight decay ~3-10x larger."""

    def __init__(self, params, lr=1e-4, betas=(0.9, 0.99), weight_decay=1e-2):
        defaults = dict(lr=lr, betas=betas, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, (b1, b2), wd = group["lr"], group["betas"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if "m" not in state:
                    state["m"] = torch.zeros_like(p)
                m = state["m"]
                update = (m * b1 + p.grad * (1 - b1)).sign_()
                if wd != 0:
                    update = update.add(p, alpha=wd)
                p.add_(update, alpha=-lr)
                m.mul_(b2).add_(p.grad, alpha=1 - b2)
        return loss


def _zeropower_via_newtonschulz5(G, steps=5, eps=1e-7):
    """Orthogonalize a 2D matrix G via 5 quintic Newton-Schulz iterations
    (Keller Jordan, 2024). Returns an (approximately) orthogonal matrix with
    the same shape/orientation as G."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.float()
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() + eps)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


def muon_param_groups(model):
    """Canonical Muon split (Keller Jordan's recipe): HIDDEN matrix params go
    through Muon; the FIRST layer, the LAST layer (head) and every 1D param
    (biases, norm scales) go through AdamW.

    First/last are identified by parameter order, which matches layer order in
    our sequential CNNs. Returns param_groups ready for Muon(...)."""
    mats = [p for p in model.parameters() if p.ndim >= 2]
    if len(mats) < 3:
        raise ValueError("canonical Muon needs at least one hidden matrix "
                         f"layer, model has only {len(mats)} matrix params")
    first, last = mats[0], mats[-1]
    muon = [p for p in mats if p is not first and p is not last]
    adamw = [p for p in model.parameters()
             if p is first or p is last or p.ndim < 2]
    return [{"params": muon, "use_muon": True},
            {"params": adamw, "use_muon": False}]


class Muon(torch.optim.Optimizer):
    """Muon -- momentum orthogonalized by Newton-Schulz for matrix params
    (ndim>=2; conv weights flattened to (out, -1)), AdamW fallback for 1D
    params (biases, norm scales/shifts).

    NOTE (honest): Muon is LR-sensitive. These defaults are reasonable but NOT
    per-task tuned -- a fully fair comparison should sweep muon_lr, else Muon
    is under-served (as unfair to it as comparing only to a weak Adam).

    Routing: if a param group carries an explicit "use_muon" flag, it wins
    (canonical recipe -- see muon_param_groups). Without the flag, the legacy
    heuristic applies: every ndim>=2 param goes through Muon, INCLUDING the
    first layer and the head, which the author's recipe assigns to AdamW.
    Old 'muon' numbers were measured in that non-canonical configuration."""

    def __init__(self, params, muon_lr=0.02, momentum=0.95, adam_lr=3e-4,
                 betas=(0.9, 0.95), weight_decay=1e-2, ns_steps=5):
        defaults = dict(muon_lr=muon_lr, momentum=momentum, adam_lr=adam_lr,
                        betas=betas, weight_decay=weight_decay, ns_steps=ns_steps)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            wd = group["weight_decay"]
            mom = group["momentum"]
            use_muon = group.get("use_muon")   # None = legacy ndim heuristic
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                takes_muon = (use_muon if use_muon is not None
                              else p.ndim >= 2)
                if takes_muon and p.ndim >= 2:
                    # Muon path: Nesterov momentum, then orthogonalize
                    if "m" not in state:
                        state["m"] = torch.zeros_like(g)
                    buf = state["m"]
                    buf.mul_(mom).add_(g)
                    g = g.add(buf, alpha=mom)                 # nesterov
                    g2d = g.reshape(g.size(0), -1)
                    g2d = _zeropower_via_newtonschulz5(g2d, group["ns_steps"])
                    rows, cols = g2d.shape
                    upd = g2d.reshape(p.shape)
                    scale = max(1.0, rows / cols) ** 0.5      # RMS match
                    if wd != 0:
                        p.mul_(1 - group["muon_lr"] * wd)
                    p.add_(upd, alpha=-group["muon_lr"] * scale)
                else:
                    # AdamW fallback for 1D params
                    if "step" not in state:
                        state["step"] = 0
                        state["ea"] = torch.zeros_like(g)
                        state["eas"] = torch.zeros_like(g)
                    state["step"] += 1
                    b1, b2 = group["betas"]
                    ea, eas = state["ea"], state["eas"]
                    ea.mul_(b1).add_(g, alpha=1 - b1)
                    eas.mul_(b2).addcmul_(g, g, value=1 - b2)
                    bc1 = 1 - b1 ** state["step"]
                    bc2 = 1 - b2 ** state["step"]
                    denom = (eas.sqrt() / (bc2 ** 0.5)).add_(1e-8)
                    if wd != 0:
                        p.mul_(1 - group["adam_lr"] * wd)
                    p.addcdiv_(ea / bc1, denom, value=-group["adam_lr"])
        return loss


class SAM(torch.optim.Optimizer):
    """Sharpness-Aware Minimization (Foret et al., ICLR 2021).

    Ищет ПЛОСКИЙ минимум: сначала шаг «в гору» внутри шара радиуса rho
    (туда, где на локальном участке хуже всего), потом обычный шаг вниз
    ИЗ ЭТОЙ точки. Отсюда честная цена: ДВА forward/backward на шаг,
    то есть примерно 2x времени. Указывать это обязательно — иначе
    сравнение по wall-time будет нечестным в нашу пользу.

    Использование требует двухфазного цикла:
        loss.backward(); opt.first_step(zero_grad=True)
        criterion(model(x), y).backward(); opt.second_step(zero_grad=True)
    """

    def __init__(self, params, base_optimizer=torch.optim.SGD, rho=0.05,
                 **kwargs):
        if rho < 0.0:
            raise ValueError(f"Invalid rho: {rho}")
        defaults = dict(rho=rho, **kwargs)
        super().__init__(params, defaults)
        self.base_optimizer = base_optimizer(self.param_groups, **kwargs)
        self.param_groups = self.base_optimizer.param_groups
        self.defaults.update(self.base_optimizer.defaults)

    def _grad_norm(self):
        dev = self.param_groups[0]["params"][0].device
        return torch.norm(torch.stack([
            p.grad.norm(p=2).to(dev)
            for group in self.param_groups for p in group["params"]
            if p.grad is not None]), p=2)

    @torch.no_grad()
    def first_step(self, zero_grad=False):
        grad_norm = self._grad_norm()
        for group in self.param_groups:
            scale = group.get("rho", 0.05) / (grad_norm + 1e-12)
            for p in group["params"]:
                if p.grad is None:
                    continue
                e_w = p.grad * scale.to(p)
                p.add_(e_w)                     # поднялись на гребень
                self.state[p]["e_w"] = e_w
        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def second_step(self, zero_grad=False):
        for group in self.param_groups:
            for p in group["params"]:
                e_w = self.state[p].get("e_w") if p in self.state else None
                if e_w is not None:
                    p.sub_(e_w)                 # вернулись обратно
        self.base_optimizer.step()              # и сделали настоящий шаг
        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def step(self, closure=None):
        raise RuntimeError(
            "SAM требует двухфазного цикла: first_step() затем second_step(). "
            "Смотри run_one в benchmarks/full_benchmark.py")
