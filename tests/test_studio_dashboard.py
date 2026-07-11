"""Studio dashboard -- one smoke: a full DAEG dashboard renders standalone."""
import torch
import torch.nn as nn

from daeg.studio.telemetry import TelemetryRecorder
from daeg.studio.dashboard import render_dashboard


def _daeg_rows(steps=40):
    from daeg import AdamWithDAEGModulation
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 4))
    opt = AdamWithDAEGModulation(model.parameters(), lr=1e-3)
    rec = TelemetryRecorder(opt, tier="pro")
    criterion = nn.CrossEntropyLoss()
    for _ in range(steps):
        x = torch.randn(8, 16)
        opt.zero_grad()
        loss = criterion(model(x), torch.randint(0, 4, (8,)))
        loss.backward()
        opt.step()
        rec.record(loss.item())
    return rec.rows


def test_render_full_daeg_dashboard_standalone():
    doc = render_dashboard(_daeg_rows(), title="Test Run", tier="pro")
    assert doc.startswith("<!doctype html>") and "Test Run" in doc
    assert "g_daeg damping factor" in doc and "Cognitive state timeline" in doc
    assert "<svg" in doc
    # standalone: no external resources, no scripts
    assert "http://" not in doc and "https://" not in doc and "<script" not in doc
