"""Generalization analysis from ALREADY-PAID epochs.csv — costs nothing to run.

The question a reviewer asks first: do we win because we GENERALIZE better, or
because we merely FIT harder? If it is the latter, "add weight decay to Adam and
it catches up" is a fair rebuttal and our margins are soft.

Two readouts per dataset:
  1. FINAL — fit (train_loss) vs generalization (test_acc), mean over seeds.
  2. MATCHED FIT — test_acc at the SAME train_loss for everyone. This is the
     honest comparison: same amount of fitting, who turns more of it into test
     accuracy. (Muon, for instance, finishes at a much higher train_loss than
     Adam yet a higher test_acc -- i.e. it regularizes.)

Usage (one line in Colab -- never paste multi-line code, the editor mangles it):
    python benchmarks/analyze_gap.py /content/drive/MyDrive/daeg_v4_VERDICT/epochs.csv ...
With no args it tries the standard Drive locations.
"""
import os
import sys

import pandas as pd

_DEFAULT = [
    "/content/drive/MyDrive/daeg_v4_VERDICT/epochs.csv",
    "/content/drive/MyDrive/daeg_s2/epochs.csv",
    "/content/drive/MyDrive/daeg_s4/noise_field/epochs.csv",
]


def _matched_fit(d: pd.DataFrame, k: int = 3):
    """test_acc at a train_loss level EVERY optimizer actually reached.

    ref = max over optimizers of (their best train_loss) -- the easiest level
    that is still inside everyone's range, so nobody is extrapolated.

    CAVEAT (found 2026-07-16): the reference is set by the WORST learner. If a
    dead variant is in the frame (neuroplastic never got below train_loss 1.73)
    it drags the comparison into the first ~10 epochs, where the readout is
    early-training SPEED, not generalization. Exclude dead variants with
    --exclude, or the table answers a different question than you think.
    """
    ref = d.groupby("optimizer").train_loss.min().max()
    out = []
    for opt in d.optimizer.unique():
        o = d[d.optimizer == opt]
        near = o.iloc[(o.train_loss - ref).abs().argsort()[:k]]
        out.append((opt, float(near.test_acc.mean()), float(near.epoch.mean())))
    return ref, sorted(out, key=lambda r: -r[1])


def report(path: str, exclude: set[str] | None = None) -> None:
    if not os.path.exists(path):
        print(f"\n[skip] {path} — not found")
        return
    df = pd.read_csv(path)
    need = {"dataset", "optimizer", "seed", "epoch", "train_loss", "test_acc"}
    if not need.issubset(df.columns):
        print(f"\n[skip] {path} — columns {sorted(df.columns)}")
        return
    if exclude:
        dropped = sorted(set(df.optimizer) & exclude)
        df = df[~df.optimizer.isin(exclude)]
        if dropped:
            print(f"\n[excluded from the frame: {', '.join(dropped)}]")
    print(f"\n{'=' * 66}\n{path}")
    for ds in df.dataset.unique():
        d = df[df.dataset == ds]
        fin = d.sort_values("epoch").groupby(["optimizer", "seed"]).tail(1)
        agg = (fin.groupby("optimizer")
               .agg(train_loss=("train_loss", "mean"),
                    test_acc=("test_acc", "mean"),
                    seeds=("seed", "count"))
               .sort_values("test_acc", ascending=False))
        print(f"\n-- {ds} | FINAL (mean over seeds) --")
        print(agg.round(4).to_string())

        ref, rows = _matched_fit(d)
        print(f"\n-- {ds} | MATCHED FIT: test_acc at train_loss ~= {ref:.3f} --")
        print("   (same fitting for everyone -> who generalizes better)")
        for opt, acc, ep in rows:
            print(f"   {opt:24s} acc={acc:.4f}   (around epoch {ep:.0f})")


def main() -> None:
    args = sys.argv[1:]
    exclude = set()
    if "--exclude" in args:
        i = args.index("--exclude")
        exclude = {s for s in args[i + 1].split(",") if s}
        args = args[:i] + args[i + 2:]
    for p in args or _DEFAULT:
        report(p, exclude)
    print("\n=== GEN-GAP ANALYSIS DONE ===")


if __name__ == "__main__":
    main()
