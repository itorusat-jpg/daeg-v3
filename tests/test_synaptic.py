"""Synaptic tag-and-capture consolidation (R&D) -- locks Kirill's image:
the swelling node FILTERS (tags only what repeats), HOLDS memory by
redundancy, and NEVER fully blocks the flow (membrane law). Numbers mirror
the module's own smoke demo."""
import torch

from daeg.synaptic import SynapticConsolidator


def _phase1(cons, p, steps=200):
    # nodes 0,1 get a steady important signal; 2,3 get only noise
    for _ in range(steps):
        g = torch.randn(4) * 0.01
        g[0] += 0.5
        g[1] += 0.5
        p = p + 0.05 * torch.tanh(g)
        cons.observe(g)
        cons.capture(p)
    return p


def test_filter_tags_only_important_repeated_nodes():
    torch.manual_seed(0)
    p = torch.zeros(4)
    cons = SynapticConsolidator(p.shape, k_anchors=3, tau0=5.0, theta_tag=1.2)
    _phase1(cons, p)
    tagged = cons.consolidated.tolist()
    assert tagged[0] and tagged[1]           # repeated important signal -> tagged
    assert not tagged[2] and not tagged[3]   # noise -> never tagged (the filter)


def test_memory_holds_but_flow_still_passes():
    torch.manual_seed(0)
    p = torch.zeros(4)
    cons = SynapticConsolidator(p.shape, k_anchors=3, tau0=5.0, theta_tag=1.2)
    p = _phase1(cons, p)
    old = p.clone()
    for _ in range(100):                     # a new task pulls everything down
        g = -torch.ones(4) * 0.3
        p = p + 0.05 * torch.tanh(g)
        p = p + cons.pull(p)
        cons.capture(p)
    drift = (p - old).abs()
    # tagged nodes drift less than untagged (redundant memory holds) ...
    assert drift[0] < drift[2] and drift[1] < drift[3]
    # ... but the drift is not zero: never a wall, the flow passes
    assert drift[0] > 0.05


def test_untagged_node_has_zero_pull():
    torch.manual_seed(0)
    cons = SynapticConsolidator(torch.Size([4]))
    # before any consolidation there is no restoring force anywhere (free flow)
    assert int(torch.count_nonzero(cons.pull(torch.zeros(4)))) == 0


def test_v6_shadow_speeds_reconsolidation_of_returning_node():
    # v6 opt-in shadow: a node that was important, faded, then returns should
    # re-consolidate at least as fast WITH shadow as without (shadow keeps a
    # head-start). Node 0 gets an early burst, a long quiet gap, then returns.
    def run(shadow):
        torch.manual_seed(0)
        cons = SynapticConsolidator(torch.Size([4]), theta_tag=1.3, shadow=shadow)
        first = None
        for t in range(120):
            g = torch.randn(4) * 0.01
            if t < 20 or t >= 100:          # burst early, gap, burst late
                g[0] += 0.6
            cons.observe(g)
            if first is None and bool(cons.consolidated[0]):
                first = t
        return first, bool(cons.consolidated[0])
    t_shadow, done_shadow = run(True)
    t_plain, done_plain = run(False)
    assert done_shadow                       # shadow consolidates node 0
    assert t_shadow <= t_plain                # and no later than plain
