"""Studio telemetry -- one smoke: DAEG records its rich per-step telemetry."""
import torch
import torch.nn as nn

from daeg.studio.telemetry import TelemetryRecorder


def _train(opt_factory, steps=30, seed=0):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 4))
    opt = opt_factory(model.parameters())
    rec = TelemetryRecorder(opt, tier="pro")
    criterion = nn.CrossEntropyLoss()
    for _ in range(steps):
        x = torch.randn(8, 16)
        opt.zero_grad()
        loss = criterion(model(x), torch.randint(0, 4, (8,)))
        loss.backward()
        opt.step()
        rec.record(loss.item())
    return rec


def test_daeg_optimizer_records_rich_telemetry():
    from daeg import AdamWithDAEGModulation
    rec = _train(lambda p: AdamWithDAEGModulation(p, lr=1e-3))
    assert rec.has_daeg_telemetry
    row = rec.rows[-1]
    for key in ("current_state", "g_daeg", "grad_std", "confidence"):
        assert key in row, f"missing {key}"
    assert 0 < row["g_daeg"] <= 1.0
