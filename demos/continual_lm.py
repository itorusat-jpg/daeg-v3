"""
Continual-learning language-model demo — a small char-level GPT trained
from scratch, then re-trained on a stylistically different corpus, to
show in *generated text* (not just benchmark numbers) how much of the
first corpus survives.

Protocol:
    Phase A: train on Shakespeare (tiny-shakespeare, ~1 MB).
    Phase B: continue training the SAME model on Python source code.
    After each phase: val loss (bits/char) on both corpora + a text
    sample from each style prompt.

    retention_delta = loss_on_A_after_B - loss_on_A_after_A
    (lower = less forgotten; the whole point is DAEG's delta < Adam's)

Variants:
    adam          torch.optim.Adam baseline
    daeg          AdamWithDAEGModulation, stock settings
    daeg_arbiter  daeg + directional gentle-touch arbiter in phase B: a
                  Fisher pass after phase A maps what matters for corpus
                  A, then the colliding part of each phase-B gradient is
                  softened (never zeroed) while the snapshot drifts
                  gently toward the present -- the arbiter on its NATIVE
                  profile (LM fine-tune onto a new domain)
    daeg_breath   arbiter whose yield proportions breathe with the
                  optimizer's live Continuum alpha/beta

Incremental & resumable like the other benchmarks: one row per finished
(variant, seed, phase, eval corpus) in lm_continual.csv; a (variant,
seed) whose rows are all present is skipped. Generated text goes to
lm_samples_<variant>_<seed>.txt in the same folder.

Colab (T4, ~40-50 min for both variants at default steps):
    !python daeg/demos/continual_lm.py \
        --results-dir /content/drive/MyDrive/daeg_results \
        --data-dir /content/drive/MyDrive/daeg_data

Smoke test (CPU, synthetic corpora, <1 min):
    python demos/continual_lm.py --smoke
"""
import argparse
import csv
import math
import os
import sys
import time
import urllib.request

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from daeg import AdamWithDAEGModulation  # noqa: E402
from daeg.fisher import FisherMemory  # noqa: E402

PHI_INV = 1.0 / 1.61803398875
_YIELD_NEW = 1.0 - PHI_INV ** 2   # max share of a collision softened away
_YIELD_OLD = PHI_INV ** 2 * 1e-3  # snapshot drift toward the present

CORPUS_A_URL = ("https://raw.githubusercontent.com/karpathy/char-rnn/"
                "master/data/tinyshakespeare/input.txt")
# a few stdlib modules: plain ASCII, strongly code-flavoured, public
CORPUS_B_URLS = [
    f"https://raw.githubusercontent.com/python/cpython/3.11/Lib/{m}.py"
    for m in ("argparse", "json/encoder", "json/decoder", "pathlib",
              "textwrap", "difflib", "csv", "configparser")
]

PROMPT_A = "ROMEO:"
PROMPT_B = "def "


# --------------------------------------------------------------------------
# model: a deliberately ordinary mini-GPT so nobody can attribute the
# result to an exotic architecture -- the only variable is the optimizer
# --------------------------------------------------------------------------
class Block(nn.Module):
    def __init__(self, n_embd: int, n_head: int, block_size: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = nn.MultiheadAttention(n_embd, n_head, batch_first=True)
        self.ln2 = nn.LayerNorm(n_embd)
        self.mlp = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd), nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
        )
        mask = torch.triu(torch.ones(block_size, block_size, dtype=torch.bool), 1)
        self.register_buffer("causal_mask", mask)

    def forward(self, x):
        t = x.shape[1]
        h = self.ln1(x)
        a, _ = self.attn(h, h, h, attn_mask=self.causal_mask[:t, :t],
                         need_weights=False)
        x = x + a
        x = x + self.mlp(self.ln2(x))
        return x


class CharGPT(nn.Module):
    def __init__(self, vocab: int, n_layer: int, n_head: int, n_embd: int,
                 block_size: int):
        super().__init__()
        self.block_size = block_size
        self.tok = nn.Embedding(vocab, n_embd)
        self.pos = nn.Embedding(block_size, n_embd)
        self.blocks = nn.ModuleList(
            Block(n_embd, n_head, block_size) for _ in range(n_layer))
        self.ln_f = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab, bias=False)

    def forward(self, idx):
        t = idx.shape[1]
        x = self.tok(idx) + self.pos(torch.arange(t, device=idx.device))
        for b in self.blocks:
            x = b(x)
        return self.head(self.ln_f(x))

    @torch.no_grad()
    def generate(self, idx, n_new: int, temperature: float = 0.8):
        self.eval()
        for _ in range(n_new):
            logits = self(idx[:, -self.block_size:])[:, -1] / temperature
            idx = torch.cat(
                [idx, torch.multinomial(F.softmax(logits, -1), 1)], dim=1)
        self.train()
        return idx


# --------------------------------------------------------------------------
def fetch_corpus(urls, cache_path: str) -> str:
    """Download once into --data-dir (Drive on Colab) so a session restart
    doesn't re-download -- repeated downloads were the thing that kept
    stalling the benchmark queue."""
    if os.path.exists(cache_path):
        with open(cache_path, encoding="utf-8") as f:
            return f.read()
    parts = []
    for u in ([urls] if isinstance(urls, str) else urls):
        with urllib.request.urlopen(u, timeout=60) as r:
            parts.append(r.read().decode("utf-8", errors="replace"))
    text = "\n\n".join(parts)
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    with open(cache_path, "w", encoding="utf-8") as f:
        f.write(text)
    return text


def make_batches(data: torch.Tensor, block: int, batch: int, device):
    ix = torch.randint(len(data) - block - 1, (batch,))
    x = torch.stack([data[i:i + block] for i in ix]).to(device)
    y = torch.stack([data[i + 1:i + block + 1] for i in ix]).to(device)
    return x, y


@torch.no_grad()
def val_loss_bpc(model, data, block, batch, device, iters=20):
    model.eval()
    losses = []
    for _ in range(iters):
        x, y = make_batches(data, block, batch, device)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        losses.append(loss.item())
    model.train()
    return float(np.mean(losses)) / math.log(2)  # nats -> bits per char


def _fisher_pass(fisher, model, data, block, batch, device, n_batches=20):
    """End-of-phase Fisher pass: map which tensors matter for this corpus
    and snapshot the weights (exactly the split-CIFAR protocol)."""
    fisher.reset_accumulation()
    model.train()
    for _ in range(n_batches):
        x, y = make_batches(data, block, batch, device)
        model.zero_grad()
        logits = model(x)
        F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                        y.reshape(-1)).backward()
        fisher.accumulate({f"p{i}": p.grad.detach().cpu().numpy()
                           for i, p in enumerate(model.parameters())
                           if p.grad is not None})
    model.zero_grad()
    fisher.finalise()
    fisher.snapshot_weights({f"p{i}": p.detach().cpu().numpy()
                             for i, p in enumerate(model.parameters())})


def _arbiter_touch_pw(fisher, model):
    """v3 granular touch -- per-weight importance map (see split benchmark)."""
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
        collide = (p.grad * w) < 0
        damp = f * _YIELD_NEW
        p.grad = torch.where(collide, p.grad * (1.0 - damp), p.grad)
        fisher.theta_A[key] += _YIELD_OLD * (
            p.detach().cpu().numpy() - fisher.theta_A[key])


def _arbiter_touch(fisher, model, alpha=None, beta=None):
    """Directional gentle touch (ported from split_cifar_continual.py):
    soften -- never zero -- the gradient component that collides with the
    phase-A snapshot; the snapshot drifts gently toward the present."""
    protect = _YIELD_NEW if beta is None else min(_YIELD_NEW * 2.0 * beta, 0.9)
    drift = _YIELD_OLD if alpha is None else _YIELD_OLD * 2.0 * alpha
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
        proj = torch.sum(p.grad * w_hat)
        if proj < 0:
            p.grad.sub_(f * protect * proj * w_hat)
        fisher.theta_A[key] += drift * (
            p.detach().cpu().numpy() - fisher.theta_A[key])


def train_phase(model, opt, data, steps, block, batch, device, tag,
                touch_fn=None):
    t0 = time.time()
    for step in range(steps):
        x, y = make_batches(data, block, batch, device)
        opt.zero_grad()
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        loss.backward()
        if touch_fn is not None:
            touch_fn()
        opt.step()
        if step % max(1, steps // 10) == 0:
            print(f"    [{tag}] step {step}/{steps} loss {loss.item():.3f} "
                  f"({time.time()-t0:.0f}s)", flush=True)
    return time.time() - t0


def sample_text(model, stoi, itos, prompt, device, n_chars=400):
    idx = torch.tensor([[stoi.get(c, 0) for c in prompt]], device=device)
    out = model.generate(idx, n_chars)
    return "".join(itos[int(i)] for i in out[0])


# --------------------------------------------------------------------------
def run(variant, seed, args, text_a, text_b, device):
    torch.manual_seed(seed)
    np.random.seed(seed)

    # one shared vocab across both corpora -- the model must be able to
    # express both styles from the start, exactly like a real continual
    # deployment where the output space doesn't change between updates
    chars = sorted(set(text_a) | set(text_b))
    stoi = {c: i for i, c in enumerate(chars)}
    itos = {i: c for i, c in enumerate(chars)}

    def encode(t):
        return torch.tensor([stoi[c] for c in t], dtype=torch.long)

    def split(t):
        d = encode(t)
        n = int(len(d) * 0.9)
        return d[:n], d[n:]

    train_a, val_a = split(text_a)
    train_b, val_b = split(text_b)

    model = CharGPT(len(chars), args.n_layer, args.n_head, args.n_embd,
                    args.block_size).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  {variant} seed {seed}: {n_params/1e6:.1f}M params, "
          f"vocab {len(chars)}", flush=True)

    if variant == "adam":
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    elif variant in ("daeg", "daeg_arbiter", "daeg_breath",
                     "daeg_arbiter_pw"):
        opt = AdamWithDAEGModulation(model.parameters(), lr=args.lr)
    else:
        raise ValueError(variant)
    fisher = FisherMemory() if variant in ("daeg_arbiter", "daeg_breath") \
        else None

    rows, samples = [], []
    common = dict(block=args.block_size, batch=args.batch, device=device)

    sec_a = train_phase(model, opt, train_a, args.steps, args.block_size,
                        args.batch, device, f"{variant}/A")
    loss_a_after_a = val_loss_bpc(model, val_a, **common)
    loss_b_after_a = val_loss_bpc(model, val_b, **common)
    rows += [
        dict(variant=variant, seed=seed, phase="after_A", eval_on="A",
             val_bpc=round(loss_a_after_a, 4), sec=int(sec_a)),
        dict(variant=variant, seed=seed, phase="after_A", eval_on="B",
             val_bpc=round(loss_b_after_a, 4), sec=int(sec_a)),
    ]
    samples.append(("after phase A, Shakespeare prompt",
                    sample_text(model, stoi, itos, PROMPT_A, device)))

    touch_fn = None
    if fisher is not None:
        print(f"  {variant}: fisher pass over corpus A "
              f"(mapping what matters)", flush=True)
        _fisher_pass(fisher, model, train_a, args.block_size, args.batch,
                     device)
        if variant == "daeg_breath":
            touch_fn = lambda: _arbiter_touch(  # noqa: E731
                fisher, model, alpha=opt.alpha, beta=opt.beta)
        elif variant == "daeg_arbiter_pw":
            touch_fn = lambda: _arbiter_touch_pw(fisher, model)  # noqa: E731
        else:
            touch_fn = lambda: _arbiter_touch(fisher, model)  # noqa: E731

    sec_b = train_phase(model, opt, train_b, args.steps, args.block_size,
                        args.batch, device, f"{variant}/B",
                        touch_fn=touch_fn)
    loss_a_after_b = val_loss_bpc(model, val_a, **common)
    loss_b_after_b = val_loss_bpc(model, val_b, **common)
    rows += [
        dict(variant=variant, seed=seed, phase="after_B", eval_on="A",
             val_bpc=round(loss_a_after_b, 4), sec=int(sec_b)),
        dict(variant=variant, seed=seed, phase="after_B", eval_on="B",
             val_bpc=round(loss_b_after_b, 4), sec=int(sec_b)),
    ]
    samples.append(("after phase B, Shakespeare prompt (retention test)",
                    sample_text(model, stoi, itos, PROMPT_A, device)))
    samples.append(("after phase B, code prompt",
                    sample_text(model, stoi, itos, PROMPT_B, device)))

    delta = loss_a_after_b - loss_a_after_a
    print(f"  {variant} seed {seed}: A-loss {loss_a_after_a:.3f} -> "
          f"{loss_a_after_b:.3f} bpc (forgot {delta:+.3f})", flush=True)

    path = os.path.join(args.results_dir, f"lm_samples_{variant}_{seed}.txt")
    with open(path, "w", encoding="utf-8") as f:
        for title, text in samples:
            f.write(f"=== {title} ===\n{text}\n\n")
    return rows


FIELDS = ["variant", "seed", "phase", "eval_on", "val_bpc", "sec"]


def load_done(csv_path):
    done = set()
    if os.path.exists(csv_path):
        with open(csv_path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                done.add((r["variant"], int(r["seed"])))
    return done


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variants", default="adam,daeg")
    p.add_argument("--seeds", default="42")
    p.add_argument("--steps", type=int, default=2500)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--n-layer", type=int, default=4)
    p.add_argument("--n-head", type=int, default=4)
    p.add_argument("--n-embd", type=int, default=256)
    p.add_argument("--block-size", type=int, default=256)
    p.add_argument("--batch", type=int, default=48)
    p.add_argument("--results-dir", default="lm_results")
    p.add_argument("--data-dir", default="lm_data")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    if args.smoke:
        args.steps, args.n_layer, args.n_embd, args.block_size, args.batch = \
            20, 2, 64, 64, 8

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}", flush=True)
    os.makedirs(args.results_dir, exist_ok=True)

    if args.smoke:
        rng = np.random.default_rng(0)
        text_a = "".join(rng.choice(list("abcdefgh \n"), 20000))
        text_b = "".join(rng.choice(list("01234567 \n"), 20000))
    else:
        text_a = fetch_corpus(CORPUS_A_URL,
                              os.path.join(args.data_dir, "shakespeare.txt"))
        text_b = fetch_corpus(CORPUS_B_URLS,
                              os.path.join(args.data_dir, "python_code.txt"))
        print(f"corpus A {len(text_a)/1e6:.1f}M chars, "
              f"corpus B {len(text_b)/1e6:.1f}M chars", flush=True)

    csv_path = os.path.join(args.results_dir, "lm_continual.csv")
    done = load_done(csv_path)
    write_header = not os.path.exists(csv_path)

    for variant in args.variants.split(","):
        for seed in (int(s) for s in args.seeds.split(",")):
            if (variant, seed) in done:
                print(f"skip {variant}/{seed} (already in csv)", flush=True)
                continue
            rows = run(variant, seed, args, text_a, text_b, device)
            with open(csv_path, "a", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=FIELDS)
                if write_header:
                    w.writeheader()
                    write_header = False
                w.writerows(rows)
                f.flush()
                os.fsync(f.fileno())
            print(f"saved {variant}/{seed} -> {csv_path}", flush=True)


if __name__ == "__main__":
    main()
