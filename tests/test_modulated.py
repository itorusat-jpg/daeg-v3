"""DAEGModulated -- DAEG gate wrapped around ANY base optimizer."""
import torch
import torch.nn as nn

from daeg.modulated import DAEGModulated


def test_wraps_any_optimizer_and_trains():
    torch.manual_seed(0)
    model = nn.Linear(8, 2)
    opt = DAEGModulated(torch.optim.SGD(model.parameters(), lr=0.2))
    x, y = torch.randn(64, 8), torch.randint(0, 2, (64,))
    crit = nn.CrossEntropyLoss()
    l0 = crit(model(x), y).item()
    for _ in range(80):
        opt.zero_grad()
        crit(model(x), y).backward()
        opt.step()
    assert crit(model(x), y).item() < l0        # the wrapped optimizer trains
    assert hasattr(opt, "current_state")        # telemetry proxied through
    assert 0.0 < opt.g_daeg <= 1.0              # gate is a damping factor


def test_gate_scales_the_base_delta():
    # a small forced gate must shrink the step vs a gate of 1.0
    def one_step(gate):
        torch.manual_seed(0)
        model = nn.Linear(4, 2)
        opt = DAEGModulated(torch.optim.SGD(model.parameters(), lr=1.0))
        opt._gate._force_g_daeg = gate
        x, y = torch.randn(16, 4), torch.randint(0, 2, (16,))
        before = model.weight.detach().clone()
        opt.zero_grad()
        nn.CrossEntropyLoss()(model(x), y).backward()
        opt.step()
        return (model.weight.detach() - before).norm().item()
    assert one_step(0.1) < 0.2 * one_step(1.0)  # ~10x smaller step at gate 0.1
