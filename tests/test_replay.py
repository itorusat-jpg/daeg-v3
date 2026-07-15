"""DAEG v4 sleep-phase replay consolidation (daeg/replay.py).

Locks the flagship claim: rehearsing old data during a "sleep" between tasks
recovers old-task accuracy that a new task would otherwise erase. Small,
deterministic, CPU.
"""
import torch
import torch.nn as nn

from daeg.replay import ReplayBuffer, sleep_consolidate
from daeg.synaptic import SynapticConsolidator


def _task_data(feature, n=256):
    torch.manual_seed(feature + 1)
    X = torch.randn(n, 16)
    y = (X[:, feature] > 0).long()
    return X, y


def _mlp():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 2))


def _acc(model, X, y):
    with torch.no_grad():
        return float((model(X).argmax(1) == y).float().mean())


def test_buffer_reservoir_caps_and_samples():
    buf = ReplayBuffer(capacity=4, seed=0)
    for i in range(50):
        buf.add_batch(torch.randn(8, 16), torch.zeros(8, dtype=torch.long))
    assert len(buf) == 4                      # never exceeds capacity
    assert len(buf.sample(10)) == 4           # sample clamps to size
    assert buf.sample(2) and len(buf.sample(2)) == 2


def test_empty_buffer_is_noop():
    model, buf = _mlp(), ReplayBuffer()
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    assert sleep_consolidate(model, nn.CrossEntropyLoss(), opt, buf) is None


def test_sleep_recovers_old_task_vs_no_sleep():
    # Learn task A, bank it, then learn task B. WITH a sleep phase (replay of A)
    # interleaved, task A survives better than with no sleep at all.
    Xa, ya = _task_data(0)
    Xb, yb = _task_data(5)
    crit = nn.CrossEntropyLoss()

    def run(use_sleep):
        model = _mlp()
        opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
        buf = ReplayBuffer(capacity=16, seed=0)
        # task A
        for _ in range(60):
            opt.zero_grad(); crit(model(Xa), ya).backward(); opt.step()
        for i in range(0, 256, 64):           # bank task A
            buf.add_batch(Xa[i:i + 64], ya[i:i + 64])
        acc_a_learned = _acc(model, Xa, ya)
        # task B, optionally sleeping on A every few steps
        for step in range(60):
            opt.zero_grad(); crit(model(Xb), yb).backward(); opt.step()
            if use_sleep and step % 10 == 0:
                sleep_consolidate(model, crit, opt, buf, n_batches=4)
        return acc_a_learned, _acc(model, Xa, ya)

    learned, retained_sleep = run(use_sleep=True)
    _, retained_none = run(use_sleep=False)
    assert learned > 0.8                       # task A was actually learned
    assert retained_sleep > retained_none      # sleep-replay retains more of A


def test_sleep_strengthens_synaptic_tags():
    # During sleep, replay gradients also feed synaptic observe/capture, so the
    # consolidators keep (or grow) their tags rather than letting them fade.
    Xa, ya = _task_data(0)
    crit = nn.CrossEntropyLoss()
    model = _mlp()
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    cons = [SynapticConsolidator(p.shape, device=p.device)
            for p in model.parameters()]
    buf = ReplayBuffer(capacity=16, seed=0)
    for _ in range(40):
        opt.zero_grad(); crit(model(Xa), ya).backward()
        for c, p in zip(cons, model.parameters()):
            if p.grad is not None:
                c.observe(p.grad)
        opt.step()
    for i in range(0, 256, 64):
        buf.add_batch(Xa[i:i + 64], ya[i:i + 64])
    before = sum(int(c.consolidated.sum()) for c in cons)
    for _ in range(5):
        sleep_consolidate(model, crit, opt, buf, n_batches=4, consolidators=cons)
    after = sum(int(c.consolidated.sum()) for c in cons)
    assert after >= before                     # tags never fade during sleep
