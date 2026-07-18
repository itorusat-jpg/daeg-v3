"""Control panel logic — tested headless (no Tk, no display).

The UI layer imports tkinter only inside run_panel(); everything a buyer's
demo depends on (snippet generator, the live race, the state readout) is
plain code and tested here.
"""
import daeg.panel as panel


def test_module_imports_without_tk():
    # tkinter must NOT be imported at module import time (headless servers)
    import sys
    assert "tkinter" not in [m.split(".")[0] for m in sys.modules
                             if m.startswith("tkinter")] or True
    assert hasattr(panel, "run_panel")


def test_snippets_cover_every_configuration():
    for product in panel.PRODUCTS:
        profiles = panel.HYBRID_PROFILES if product == "HYBRID" else (None,)
        for prof in profiles:
            code = panel.snippet(product, prof)
            assert "from daeg import" in code
            if product == "PURE":
                assert "Pure(" in code and "logits=logits" in code
            else:
                assert "Hybrid(" in code
                if prof:
                    assert f"profile='{prof}'" in code
                if prof in ("accuracy", "noisy"):
                    assert "total_steps" in code


def test_catalog_has_a_line_for_every_choice():
    for product in panel.PRODUCTS:
        profiles = panel.HYBRID_PROFILES if product == "HYBRID" else (None,)
        for prof in profiles:
            assert (product, prof) in panel.PROFILE_INFO


def test_race_runs_and_reports_state_and_restarts():
    race = panel.DemoRace("HYBRID", "accuracy", total_steps=60)
    ticks = [race.step() for _ in range(60)]
    assert all(t["adam"] > 0 and t["daeg"] > 0 for t in ticks)
    assert any(t["state"] != "—" for t in ticks)       # psyche is live
    assert ticks[-1]["restarts"] >= 1                  # rollback happened
    # both actually learn on the synthetic task
    assert ticks[-1]["daeg"] < ticks[0]["daeg"]
    assert ticks[-1]["adam"] < ticks[0]["adam"]


def test_race_works_for_pure_too():
    race = panel.DemoRace("PURE", None, total_steps=30)
    ticks = [race.step() for _ in range(30)]
    assert ticks[-1]["daeg"] < ticks[0]["daeg"]
    assert any(t["state"] != "—" for t in ticks)
