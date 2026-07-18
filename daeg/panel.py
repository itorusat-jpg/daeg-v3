"""DAEG Control Panel — local demo UI (Tkinter, stdlib only, zero network).

Run:  python -m daeg.panel

What it shows, live, on synthetic data generated on the spot:
  - product choice (PURE / HYBRID) and HYBRID profile toggles;
  - the measured law right in the UI: accuracy/noisy cannot combine with
    stream (the warm restart breaks retention anchors — measured 3/3 seeds),
    so the choice is a radio group, not independent checkboxes;
  - a live side-by-side race vs Adam on the same batches (two loss curves);
  - the psyche state of the DAEG optimizer at every step, plus the restart
    counter — proof the states are real, not a label;
  - a copy-paste code snippet for the chosen configuration.

Everything below the UI layer is importable headless (no Tk needed) so the
logic is unit-tested; tkinter is imported only inside run_panel().
"""
from __future__ import annotations

import queue
import threading

import torch
import torch.nn as nn

# ── Catalog (numbers from docs/BENCHMARK_REPORT_v1.md) ───────────────────────

PRODUCTS = ("HYBRID", "PURE")
HYBRID_PROFILES = (None, "accuracy", "noisy", "stream")

PROFILE_INFO = {
    ("HYBRID", None): "Adam + психика: 0.6592 vs Adam 0.6464 (CIFAR-100)",
    ("HYBRID", "accuracy"): "тёплые рестарты: 0.6767 (5 сидов), выше "
                            "настроенного Muon каждым сидом, цена Adam+7%",
    ("HYBRID", "noisy"): "рестарты + шумоподавление: 0.5942 при 20% грязных "
                         "меток — лучший наш результат на шуме",
    ("HYBRID", "stream"): "учиться не забывая: 1.63× EWC, 2.25× Adam на "
                          "ResNet-18, без буфера и границ задач",
    ("PURE", None): "максимум точности: 0.6773 (CIFAR-100), +24% времени",
}

LAW_NOTE = ("Закон (измерено, 3/3 сида): accuracy/noisy НЕЛЬЗЯ совмещать со "
            "stream — рестарт ломает якоря памяти (0.2445 против 0.3041). "
            "Поэтому профиль выбирается переключателем, а не галочками.")


def snippet(product: str, profile: str | None) -> str:
    """The copy-paste code for the chosen configuration."""
    if product == "PURE":
        return (
            "from daeg import Pure\n\n"
            "opt = Pure(model.parameters(),\n"
            "           total_steps=epochs * len(train_loader))\n"
            "# в цикле обучения:\n"
            "logits = model(x); loss = criterion(logits, y); loss.backward()\n"
            "opt.step(logits=logits, loss=loss)"
        )
    prof = f"profile={profile!r},\n             " if profile else ""
    steps = ("total_steps=epochs * len(train_loader)"
             if profile in ("accuracy", "noisy") else "").strip()
    args = f"{prof}{steps}".rstrip().rstrip(",")
    tail = f",\n             {args}" if args else ""
    return (
        "from daeg import Hybrid\n\n"
        f"opt = Hybrid(model.parameters(), lr=1e-3{tail})\n"
        "# остальной цикл обучения не меняется"
    )


# ── Headless demo engine (unit-testable) ─────────────────────────────────────

def _make_model():
    torch.manual_seed(7)
    return nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 4))


def _make_opt(product: str, profile: str | None, model, total_steps: int):
    from daeg import Hybrid, Pure
    if product == "PURE":
        return Pure(model.parameters(), total_steps=total_steps)
    return Hybrid(model.parameters(), profile=profile,
                  total_steps=total_steps)


class DemoRace:
    """Adam vs the chosen DAEG config on identical synthetic batches.
    step() returns a dict per tick; drives both the tests and the UI."""

    def __init__(self, product: str, profile: str | None,
                 total_steps: int = 400):
        torch.manual_seed(7)
        self.adam_model = _make_model()
        self.daeg_model = _make_model()
        self.daeg_model.load_state_dict(self.adam_model.state_dict())
        self.adam = torch.optim.Adam(self.adam_model.parameters(), lr=1e-3)
        self.daeg = _make_opt(product, profile, self.daeg_model, total_steps)
        self.product, self.profile = product, profile
        self._w = torch.randn(16, 4)
        self._crit = nn.CrossEntropyLoss()

    def _batch(self):
        x = torch.randn(32, 16)
        y = (x @ self._w + 0.5 * torch.randn(32, 4)).argmax(1)
        return x, y

    def step(self) -> dict:
        x, y = self._batch()
        self.adam.zero_grad()
        la = self._crit(self.adam_model(x), y)
        la.backward()
        self.adam.step()

        self.daeg.zero_grad()
        logits = self.daeg_model(x)
        ld = self._crit(logits, y)
        ld.backward()
        if self.product == "PURE":
            self.daeg.step(logits=logits, loss=ld)
        else:
            self.daeg.step()

        sched = getattr(self.daeg, "_daeg_sched", None)
        restarts = (sched.rhythm.restarts_fired
                    if sched is not None else 0)
        state = getattr(self.daeg, "current_state", "—")
        return {"adam": float(la.detach()), "daeg": float(ld.detach()),
                "state": str(state), "restarts": int(restarts)}


# ── UI (imported only when actually run) ─────────────────────────────────────

def run_panel() -> None:                              # pragma: no cover
    import tkinter as tk
    from tkinter import ttk

    root = tk.Tk()
    root.title("DAEG v1.0 — панель управления (локально, без сети)")
    root.geometry("860x640")

    product = tk.StringVar(value="HYBRID")
    profile = tk.StringVar(value="accuracy")
    running = {"on": False}
    hist: dict = {"adam": [], "daeg": []}
    q: queue.Queue = queue.Queue()

    top = ttk.Frame(root, padding=8)
    top.pack(fill="x")
    ttk.Label(top, text="Продукт:").grid(row=0, column=0, sticky="w")
    for i, p in enumerate(PRODUCTS):
        ttk.Radiobutton(top, text=p, value=p, variable=product,
                        command=lambda: _refresh()).grid(row=0, column=1 + i)
    prof_frame = ttk.LabelFrame(root, text="Профиль HYBRID", padding=8)
    prof_frame.pack(fill="x", padx=8)
    prof_buttons = []
    for i, pr in enumerate(HYBRID_PROFILES):
        b = ttk.Radiobutton(prof_frame, text=str(pr or "базовый"),
                            value=str(pr), variable=profile,
                            command=lambda: _refresh())
        b.grid(row=0, column=i, padx=6)
        prof_buttons.append(b)
    law = ttk.Label(prof_frame, text=LAW_NOTE, wraplength=800,
                    foreground="#8a5a00")
    law.grid(row=1, column=0, columnspan=4, sticky="w", pady=(6, 0))

    info = ttk.Label(root, text="", wraplength=820, padding=8)
    info.pack(fill="x")

    canvas = tk.Canvas(root, height=260, bg="white",
                       highlightthickness=1, highlightbackground="#ccc")
    canvas.pack(fill="both", expand=True, padx=8)

    status = ttk.Label(root, text="состояние психики: —   рестартов: 0",
                       padding=6, font=("Consolas", 11))
    status.pack(fill="x")

    code_box = tk.Text(root, height=7, font=("Consolas", 10))
    code_box.pack(fill="x", padx=8)

    btns = ttk.Frame(root, padding=8)
    btns.pack(fill="x")

    def _sel_profile():
        return (None if product.get() == "PURE"
                else (None if profile.get() == "None" else profile.get()))

    def _refresh():
        for b in prof_buttons:
            b.state(["!disabled"] if product.get() == "HYBRID"
                    else ["disabled"])
        key = (product.get(), _sel_profile())
        info.config(text=PROFILE_INFO.get(key, ""))
        code_box.delete("1.0", "end")
        code_box.insert("1.0", snippet(product.get(), _sel_profile()))

    def _copy():
        root.clipboard_clear()
        root.clipboard_append(code_box.get("1.0", "end").strip())

    def _worker(race: DemoRace, n: int):
        for _ in range(n):
            if not running["on"]:
                return
            q.put(race.step())
        running["on"] = False

    def _start():
        if running["on"]:
            return
        hist["adam"], hist["daeg"] = [], []
        running["on"] = True
        race = DemoRace(product.get(), _sel_profile())
        threading.Thread(target=_worker, args=(race, 400),
                         daemon=True).start()
        _poll()

    def _stop():
        running["on"] = False

    def _poll():
        drew = False
        while not q.empty():
            tick = q.get()
            hist["adam"].append(tick["adam"])
            hist["daeg"].append(tick["daeg"])
            status.config(text=f"состояние психики: {tick['state']:10s} "
                               f"рестартов: {tick['restarts']}")
            drew = True
        if drew:
            _draw()
        if running["on"]:
            root.after(40, _poll)

    def _draw():
        canvas.delete("all")
        w = max(canvas.winfo_width(), 50)
        h = max(canvas.winfo_height(), 50)
        series = [(hist["adam"], "#999999"), (hist["daeg"], "#0a7d32")]
        allv = hist["adam"] + hist["daeg"]
        if len(hist["adam"]) < 2:
            return
        lo, hi = min(allv), max(allv)
        span = (hi - lo) or 1.0
        for vals, color in series:
            pts = []
            for i, v in enumerate(vals):
                pts += [4 + i * (w - 8) / max(1, len(vals) - 1),
                        h - 4 - (v - lo) * (h - 8) / span]
            canvas.create_line(*pts, fill=color, width=2)
        canvas.create_text(60, 12, text="Adam (серый) vs DAEG (зелёный)",
                           anchor="w", fill="#555")

    ttk.Button(btns, text="▶ Запустить демо", command=_start).pack(
        side="left", padx=4)
    ttk.Button(btns, text="■ Стоп", command=_stop).pack(side="left", padx=4)
    ttk.Button(btns, text="Копировать код", command=_copy).pack(
        side="left", padx=4)

    _refresh()
    root.mainloop()


if __name__ == "__main__":                            # pragma: no cover
    run_panel()
