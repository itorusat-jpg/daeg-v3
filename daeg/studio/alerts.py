"""
daeg/studio/alerts.py — instability alert rules over telemetry rows (Pro tier).

Three rules, each derived from a real failure mode observed in DAEG
benchmark runs:

  loss_spike   — loss jumps more than `ratio`x between consecutive steps
                 after a warmup window. (The CIFAR-10 regression with the
                 unfixed MetaAutoTuner showed exactly this signature.)
  lr_jump      — learning rate changes by more than `ratio`x in one step;
                 legitimate schedules move smoothly, multiplicative jumps
                 mid-training usually mean a tuner/schedule bug.
  state_thrash — more than `max_transitions` cognitive-state changes within
                 a sliding window; a healthy run settles, a thrashing state
                 machine means the optimizer is reacting to noise.

All thresholds default to φ-harmonic values consistent with the daeg
package (φ² ≈ 2.618 for spikes; φ ≈ 1.618 for lr jumps).
"""
from dataclasses import dataclass

PHI = 1.61803398875
PHI_SQ = PHI * PHI


@dataclass
class Alert:
    step: int
    kind: str
    message: str


def detect_loss_spikes(rows: list[dict], ratio: float = PHI_SQ,
                       warmup: int = 10) -> list[Alert]:
    out = []
    for prev, cur in zip(rows, rows[1:]):
        if cur["step"] <= warmup:
            continue
        if prev["loss"] > 1e-12 and cur["loss"] / prev["loss"] > ratio:
            out.append(Alert(
                cur["step"], "loss_spike",
                f"loss jumped {cur['loss'] / prev['loss']:.2f}x "
                f"({prev['loss']:.4f} -> {cur['loss']:.4f})",
            ))
    return out


def detect_lr_jumps(rows: list[dict], ratio: float = PHI) -> list[Alert]:
    out = []
    for prev, cur in zip(rows, rows[1:]):
        lo, hi = sorted((prev["lr"], cur["lr"]))
        if lo > 1e-12 and hi / lo >= ratio:
            out.append(Alert(
                cur["step"], "lr_jump",
                f"lr changed {hi / lo:.2f}x ({prev['lr']:.2e} -> {cur['lr']:.2e})",
            ))
    return out


def detect_state_thrash(rows: list[dict], window: int = 20,
                        max_transitions: int = 8) -> list[Alert]:
    steps_with_change = []
    prev = None
    for r in rows:
        cur = r.get("current_state")
        if cur is None:
            return []  # non-DAEG optimizer: no states, no thrash
        if prev is not None and cur != prev:
            steps_with_change.append(r["step"])
        prev = cur

    out = []
    for i, step in enumerate(steps_with_change):
        in_window = [s for s in steps_with_change if step - window < s <= step]
        if len(in_window) > max_transitions:
            out.append(Alert(
                step, "state_thrash",
                f"{len(in_window)} state transitions in last {window} steps",
            ))
            break  # one alert is enough; avoid flooding
    return out


def run_all(rows: list[dict]) -> list[Alert]:
    """All rules, sorted by step."""
    alerts = (detect_loss_spikes(rows)
              + detect_lr_jumps(rows)
              + detect_state_thrash(rows))
    return sorted(alerts, key=lambda a: a.step)
