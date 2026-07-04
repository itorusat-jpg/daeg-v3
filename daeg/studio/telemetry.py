"""
daeg/studio/telemetry.py — per-step training telemetry recorder (Pro tier).

Works with ANY torch optimizer: loss and lr are always recorded.
When the optimizer is from the daeg package (AdamWithDAEGModulation,
ResonantDAEG, ...), the DAEG-specific live attributes — cognitive state,
g_daeg damping factor, gradient std, confidence, meta-tuner params — are
picked up automatically; with a plain Adam they are simply absent.

Usage:
    recorder = TelemetryRecorder(optimizer, tier="pro")
    for step in training_loop:
        ...
        loss.backward()
        optimizer.step()
        recorder.record(float(loss))
    rows = recorder.rows
"""
from daeg.studio.tiers import resolve_tier, require

# DAEG live attributes mirrored into each telemetry row when present.
_DAEG_ATTRS = ("current_state", "g_daeg", "grad_std", "confidence", "alpha", "beta")


class TelemetryRecorder:
    def __init__(self, optimizer, tier: str | None = None):
        self.tier = resolve_tier(tier)
        require("Telemetry recording", "pro", self.tier)
        self.optimizer = optimizer
        self.rows: list[dict] = []
        self._step = 0

    def record(self, loss: float) -> dict:
        """Record one training step. Call after optimizer.step()."""
        self._step += 1
        row = {
            "step": self._step,
            "loss": float(loss),
            "lr": float(self.optimizer.param_groups[0]["lr"]),
        }
        for attr in _DAEG_ATTRS:
            if hasattr(self.optimizer, attr):
                val = getattr(self.optimizer, attr)
                row[attr] = val if isinstance(val, str) else float(val)
        info = getattr(self.optimizer, "meta_tuner_info", None)
        if info:  # daeg >= 2.1: {} when tuner disabled, params dict when enabled
            row["meta_tuner"] = dict(info)
        self.rows.append(row)
        return row

    # ── Convenience accessors ────────────────────────────────────────────────
    def series(self, key: str) -> list:
        """Column across all rows; None where the key is absent."""
        return [r.get(key) for r in self.rows]

    @property
    def has_daeg_telemetry(self) -> bool:
        return bool(self.rows) and "current_state" in self.rows[0]

    def state_transitions(self) -> list[tuple[int, str, str]]:
        """(step, from_state, to_state) for every cognitive state change."""
        out = []
        prev = None
        for r in self.rows:
            cur = r.get("current_state")
            if cur is None:
                continue
            if prev is not None and cur != prev:
                out.append((r["step"], prev, cur))
            prev = cur
        return out
