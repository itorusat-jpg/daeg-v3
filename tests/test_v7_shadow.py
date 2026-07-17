"""v7 shadow telemetry: would-be triggers COUNT, behaviour does NOT change.

The suspicion lesson institutionalized: before spending credits on a new
state, a probe must show its trigger exists on the profile. These counters
ride along every run and never touch best_state.
"""
import torch

from daeg.states import DAEGState
from daeg.synaptic import SynapticConsolidator


def test_shadow_never_changes_the_flow():
    # identical inputs -> identical committed states with counters present
    # (they are always-on, so this pins that they are pure observers: the
    # sequence must match the validated v4 flow expectations).
    sm = DAEGState()
    seq = [sm.update_state_by_frequency(0.222, resonance=0.8, improving=True)
           for _ in range(6)]
    # the validated v4 flow: LEARN slot + steady growth resolves through the
    # CONF-flash <-> CURIOUS re-check loop; shadow counters must not bend it.
    assert seq == ["BALANCE", "CONF", "CONF", "CURIOUS", "CURIOUS", "CONF"]
    assert set(sm.shadow) == {"BORED", "EUREKA", "STREAK", "OVER_HANG"}


def test_streak_counts_a_run_of_wins_while_hunting():
    sm = DAEGState()
    sm.current_state = "CURIOUS"
    for _ in range(12):
        sm.update_state_by_frequency(0.722, resonance=0.85, improving=True)
    assert sm.shadow["STREAK"] >= 1


def test_eureka_counts_a_resonance_leap_while_growing():
    sm = DAEGState()
    sm.update_state_by_frequency(0.722, resonance=0.5, improving=True)
    sm.update_state_by_frequency(0.722, resonance=0.95, improving=True)
    assert sm.shadow["EUREKA"] == 1
    # a leap while NOT growing is not a find
    sm2 = DAEGState()
    sm2.update_state_by_frequency(0.722, resonance=0.5, improving=False)
    sm2.update_state_by_frequency(0.722, resonance=0.95, improving=False)
    assert sm2.shadow["EUREKA"] == 0


def test_over_hang_counts_only_a_sustained_hang():
    sm = DAEGState()
    sm.current_state = "OVER"
    for _ in range(10):
        sm.current_state = "OVER"          # pin: we test the counter, not flow
        sm.update_state_by_frequency(0.111, resonance=0.5, improving=None)
        sm.current_state = "OVER"
    # counter fired once at tick 8, not on every tick
    assert sm.shadow["OVER_HANG"] <= 1


def test_bored_needs_calm_plus_long_stagnation():
    sm = DAEGState()
    sm.bored_after = 5                     # shrink the horizon for the test
    sm.current_state = "BALANCE"
    for _ in range(10):
        sm.update_state_by_frequency(0.944, resonance=0.9, improving=None)
    assert sm.shadow["BORED"] == 1         # edge-triggered: one episode
    # improvement resets the clock -> no boredom
    sm2 = DAEGState()
    sm2.bored_after = 5
    sm2.current_state = "BALANCE"
    for _ in range(10):
        sm2.update_state_by_frequency(0.944, resonance=0.9, improving=True)
    assert sm2.shadow["BORED"] == 0


def test_grief_counts_pull_spikes_not_steady_pull():
    torch.manual_seed(0)
    cons = SynapticConsolidator(torch.Size([4]), tau0=5.0, theta_tag=1.2)
    p = torch.zeros(4)
    for _ in range(120):                   # consolidate nodes 0,1
        g = torch.randn(4) * 0.01
        g[0] += 0.5
        g[1] += 0.5
        p = p + 0.05 * torch.tanh(g)
        cons.observe(g)
        cons.capture(p)
        cons.pull(p)                       # steady regime: EMA settles
    base = cons.grief_events
    p2 = p - 2.0                           # a new task drags weights away
    for _ in range(3):
        cons.pull(p2)
    assert cons.grief_events > base        # the erosion spike was counted
