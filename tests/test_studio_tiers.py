"""Studio licensing tiers -- one smoke per guarantee (lean suite v4)."""
import pytest
import torch
import torch.nn as nn

from daeg.studio.tiers import TierError, resolve_tier, require
from daeg.studio.telemetry import TelemetryRecorder


def test_tier_resolution_precedence(monkeypatch):
    monkeypatch.setenv("DAEG_STUDIO_TIER", "enterprise")
    assert resolve_tier("pro") == "pro"      # explicit wins over env
    assert resolve_tier() == "enterprise"    # env fallback
    monkeypatch.delenv("DAEG_STUDIO_TIER", raising=False)
    assert resolve_tier() == "free"          # default


def test_tier_gating_blocks_lower_tier():
    require("x", "pro", "enterprise")            # allowed combination
    with pytest.raises(TierError):
        require("x", "enterprise", "pro")        # blocked combination
    # a paid feature refuses the free tier at the door (revenue gate)
    opt = torch.optim.Adam(nn.Linear(4, 2).parameters())
    with pytest.raises(TierError):
        TelemetryRecorder(opt, tier="free")
