"""Studio alerts -- two smokes: combined detector run + state-thrash detector."""
from daeg.studio.alerts import detect_state_thrash, run_all


def _rows(losses=None, lrs=None, states=None):
    n = max(len(x) for x in (losses, lrs, states) if x is not None)
    losses = losses or [1.0] * n
    lrs = lrs or [1e-3] * n
    rows = []
    for i in range(n):
        r = {"step": i + 1, "loss": losses[i], "lr": lrs[i]}
        if states is not None:
            r["current_state"] = states[i]
        rows.append(r)
    return rows


def test_run_all_detects_spike_and_jump_sorted():
    losses = [1.0] * 15 + [5.0] + [1.0] * 14
    lrs = [1e-3] * 20 + [1e-2] + [1e-2] * 9
    alerts = run_all(_rows(losses=losses, lrs=lrs))
    assert [a.kind for a in alerts] == ["loss_spike", "lr_jump"]
    assert alerts[0].step < alerts[1].step


def test_state_thrash_detected_but_stable_is_clean():
    thrash = detect_state_thrash(_rows(states=["LEARN", "FOOL"] * 15))
    assert len(thrash) == 1 and thrash[0].kind == "state_thrash"
    assert detect_state_thrash(_rows(states=["LEARN"] * 20 + ["CONF"] * 20)) == []
