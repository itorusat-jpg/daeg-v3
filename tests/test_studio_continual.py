"""Studio continual harness -- one smoke covering structure, cross-repo DAEG
import, and the forgetting metric."""
from daeg.studio.continual import compare


def test_compare_includes_daeg_and_measures_forgetting():
    res = compare(n_tasks=2, steps_per_task=60, seed=0, tier="enterprise")
    # sibling daeg repo is on sys.path via conftest -> DAEG must be present
    assert "Adam" in res and "DAEG_HYBRID" in res
    for r in res.values():
        assert isinstance(r, dict) and "forgetting" in r
