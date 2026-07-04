"""
daeg/studio/tiers.py — subscription tier gating.

Three tiers, by usage complexity:
    free       — bring your own optimizer; no studio features.
    pro        — telemetry recording, instability alerts, HTML dashboard.
    enterprise — everything in pro + continual-learning benchmark suite.

This is an honest local stub: the tier is chosen by the caller (or the
DAEG_STUDIO_TIER environment variable). There is no license server, no
key validation — billing/licensing is a business-side integration that
plugs in here later by replacing `resolve_tier`.
"""
import os

TIER_ORDER = {"free": 0, "pro": 1, "enterprise": 2}


class TierError(RuntimeError):
    """Raised when a feature above the current tier is used."""


def resolve_tier(explicit: str | None = None) -> str:
    """Explicit argument wins; else DAEG_STUDIO_TIER env var; else 'free'."""
    tier = explicit if explicit is not None else os.environ.get("DAEG_STUDIO_TIER", "free")
    tier = tier.strip().lower()
    if tier not in TIER_ORDER:
        raise ValueError(f"Unknown tier {tier!r}; expected one of {sorted(TIER_ORDER)}")
    return tier


def require(feature: str, needed: str, current: str) -> None:
    """Raise TierError if `current` tier is below `needed`."""
    if TIER_ORDER[current] < TIER_ORDER[needed]:
        raise TierError(
            f"{feature} requires the {needed!r} tier "
            f"(current tier: {current!r}). "
            f"Set tier={needed!r} or DAEG_STUDIO_TIER={needed}."
        )
