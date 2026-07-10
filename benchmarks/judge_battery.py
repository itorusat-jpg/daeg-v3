"""
Judge for the philosophy-battery scout run: reads continual_summary CSVs
and prints a pass/fail verdict per variant against the daeg_full control.

Rule (agreed before the run, so nobody bends it afterwards):
    PASS = mean forgetting at least 5pp below daeg_full's
           AND mean final accuracy no more than 0.5pp below daeg_full's.
    ACC-WIN = final accuracy at least 0.5pp ABOVE daeg_full at
           forgetting no worse than daeg_full's (alchemy may win this way).

Usage:
    python benchmarks/judge_battery.py --results-dir <dir> [--dataset cifar10]
"""
import argparse
import csv
import os
from collections import defaultdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="./results")
    ap.add_argument("--dataset", default="cifar10")
    ap.add_argument("--control", default="daeg_full")
    args = ap.parse_args()

    sfx = "" if args.dataset == "cifar10" else f"_{args.dataset}"
    path = os.path.join(args.results_dir, f"continual_summary{sfx}.csv")
    if not os.path.exists(path):
        print(f"no file: {path}")
        return

    rows = defaultdict(list)
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r.get("dataset", "cifar10") != args.dataset:
                continue
            rows[r["variant"]].append(
                (float(r["forgetting"]), float(r["mean_final_acc"])))

    if args.control not in rows:
        print(f"control '{args.control}' not found in {path}")
        return

    def mean(xs):
        return sum(xs) / len(xs)

    ctl_f = mean([f for f, _ in rows[args.control]])
    ctl_a = mean([a for _, a in rows[args.control]])

    print(f"\n=== VERDICTS vs {args.control} "
          f"(forgetting {ctl_f:.4f}, final_acc {ctl_a:.4f}) ===")
    print(f"{'variant':<12} {'n':>2} {'forgetting':>11} {'final_acc':>10} "
          f"{'verdict':<10}")
    for v, data in sorted(rows.items()):
        n = len(data)
        mf = mean([f for f, _ in data])
        ma = mean([a for _, a in data])
        if v == args.control:
            verdict = "CONTROL"
        elif mf <= ctl_f - 0.05 and ma >= ctl_a - 0.005:
            verdict = "PASS"
        elif ma >= ctl_a + 0.005 and mf <= ctl_f + 0.005:
            verdict = "ACC-WIN"
        else:
            verdict = "no"
        print(f"{v:<12} {n:>2} {mf:>11.4f} {ma:>10.4f} {verdict:<10}")
    print("\nPASS/ACC-WIN variants go to the confirmation run "
          "(split-CIFAR-100, 5 seeds); the rest are archived as "
          "'tested, no effect at this scale'.")


if __name__ == "__main__":
    main()
