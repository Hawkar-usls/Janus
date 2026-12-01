"""Local Git-CAS shadow reservation bridge; no Rowan or remote network calls."""
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from datetime import datetime, timezone
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "r11"))
from financial_immunity import apply, candidate, git, head, publish, state, REF
from free_credit_homeostasis import Snapshot, amount, screen


def propose(repo, expected_head, snapshot, now, identity, units):
    """Prepare and attempt one local fixture CAS, never retry automatically."""
    if type(units) is not int or not 0 < units <= 10**9:
        return "HOLD_INPUT"
    if head(repo) != expected_head:
        return "HOLD_CAS_CONFLICT"
    s = state(repo, expected_head)
    outcome, updated = apply(s, identity, units)
    if outcome != "SIMULATED_RESERVE":
        return outcome
    try:
        # 100 integer fixture units per credit. No rounding or conversion of
        # ambiguous provider credit values into spend authorization.
        if amount(snapshot.weekly) * 100 != s["weekly_units"]:
            return "HOLD_LEDGER_BALANCE_MISMATCH"
        result = screen(snapshot, now, s["epoch"],
                        Decimal(sum(s["reservations"].values())) / 100,
                        Decimal(units) / 100,
                        Decimal(s["floor_units"]) / 100)
    except (ValueError, AttributeError, TypeError):
        return "HOLD_INVALID"
    if result != "SHADOW_ELIGIBLE_PROVIDER_HOLD":
        return result
    new = candidate(repo, expected_head, updated)
    return "SHADOW_RESERVED_PROVIDER_HOLD" if publish(repo, expected_head, new) else "HOLD_CAS_CONFLICT"


class BridgeExam(unittest.TestCase):
    def test_parallel_and_fail_closed(self):
        with tempfile.TemporaryDirectory() as d:
            repo = Path(d)
            git(repo, "init", "--bare", "-q")
            git(repo, "config", "user.name", "Research fixture")
            git(repo, "config", "user.email", "fixture@example.invalid")
            s = dict(fixture=True, epoch="SYNTHETIC-W1", version=0,
                     weekly_units=5000, floor_units=3000, reservations={},
                     frozen=False, production=False, live_submission_authority=False)
            old = candidate(repo, None, s)
            git(repo, "update-ref", REF, old)
            now = datetime(2026, 12, 2, tzinfo=timezone.utc)
            snap = Snapshot(50, 0, now, True, True, s["epoch"])
            paid = Snapshot(50, 1, now, True, True, s["epoch"])
            mismatch = Snapshot(51, 0, now, True, True, s["epoch"])
            self.assertEqual(propose(repo, old, paid, now, "PAID", 1100),
                             "HOLD_PURCHASED_CREDITS")
            self.assertEqual(propose(repo, old, mismatch, now, "MISMATCH", 1100),
                             "HOLD_LEDGER_BALANCE_MISMATCH")
            self.assertEqual(head(repo), old)
            with ThreadPoolExecutor(max_workers=2) as pool:
                outcomes = list(pool.map(lambda key: propose(repo, old, snap, now, key, 1100),
                                         ["AURA", "ROWAN"]))
            self.assertCountEqual(outcomes, ["SHADOW_RESERVED_PROVIDER_HOLD", "HOLD_CAS_CONFLICT"])
            winner = head(repo)
            persisted = state(repo, winner)
            self.assertEqual(sum(persisted["reservations"].values()), 1100)
            self.assertFalse(persisted["live_submission_authority"])
            self.assertEqual(propose(repo, winner, snap, now, "OTHER", 1100), "HOLD_BUDGET")
            self.assertEqual(propose(repo, winner, snap, now, next(iter(persisted["reservations"])), 1),
                             "HOLD_DUPLICATE")
            self.assertEqual(head(repo), winner)


if __name__ == "__main__":
    unittest.main()
