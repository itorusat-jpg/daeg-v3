import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import torch, torch.nn as nn
from daeg.hybrid import AdamWithDAEGModulation

def test_import():
    from daeg import AdamWithDAEGModulation
    assert AdamWithDAEGModulation is not None

def test_step():
    model = nn.Linear(8, 4)
    opt = AdamWithDAEGModulation(model.parameters(), lr=1e-3)
    x = torch.randn(4, 8)
    opt.zero_grad()
    nn.CrossEntropyLoss()(model(x), torch.randint(0, 4, (4,))).backward()
    opt.step()
    assert hasattr(opt, 'g_daeg')
    assert 0 < opt.g_daeg <= 1.0

def test_loss_decreases():
    torch.manual_seed(42)
    model = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 4))
    opt = AdamWithDAEGModulation(model.parameters(), lr=3e-3)
    losses = []
    for _ in range(50):
        x = torch.randn(16, 16)
        opt.zero_grad()
        loss = nn.CrossEntropyLoss()(model(x), torch.randint(0, 4, (16,)))
        loss.backward()
        opt.step()
        losses.append(float(loss))
    assert sum(losses[-5:]) / 5 < sum(losses[:5]) / 5
