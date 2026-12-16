"""Aggregate-only observer for the fixed 0.5 consensus profile."""

from collections import Counter

LOWER = 0.35


def band_decision(decision, scores):
    """Only reconsider completed automatic passes, including masked ones."""
    if decision not in ("allow", "mask"):
        return decision
    pair = scores["horizon"], scores["wolf_small"]
    if any(type(s) not in (float, int) or not 0 <= s < 0.5 for s in pair):
        raise ValueError("invalid consensus pass")
    return "review" if max(pair) >= LOWER else decision


class BandShadow:
    """One bounded comparison per request on the single-threaded HTTP server."""

    def __init__(self):
        self.counts = Counter()

    def observe(self, decision, scores):
        if decision == "error":
            self.counts["skipped"] += 1
            return
        try:
            candidate = band_decision(decision, scores)
        except Exception:
            self.counts["errors"] += 1
            return
        self.counts[f"{decision}->{candidate}"] += 1
