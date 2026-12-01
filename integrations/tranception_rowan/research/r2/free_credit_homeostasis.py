"""ROWAN R2: offline, fail-closed weekly-credit planning. Never submits jobs.

Provider contract: Rowan support, 2026-12-01. Weekly-only protection is
conditional on zero purchased credits and disabled overages. whoami alone
does not verify overages, concurrent external jobs, or a hard job-cost bound.
All reservations here are synthetic and have no provider authority.
"""
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from datetime import datetime, timezone, timedelta
import json
import unittest

MAX_AGE = timedelta(seconds=60)
MAX_CREDITS = Decimal("1000000000")


def amount(value):
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise ValueError("invalid credit value")
    try:
        d = Decimal(str(value))
    except InvalidOperation as e:
        raise ValueError("invalid credit value") from e
    if not d.is_finite() or not 0 <= d <= MAX_CREDITS:
        raise ValueError("invalid credit value")
    return d


@dataclass(frozen=True)
class Snapshot:
    weekly: object
    purchased: object
    observed_at: datetime
    overages_disabled: object = None
    external_jobs_clear: object = None
    epoch: str = ""


def from_whoami(user, observed_at, *, epoch="", overages_disabled=None,
                external_jobs_clear=None):
    # Read official field names; never silently substitute personal credits.
    # Attestations are supplied separately, not inferred from whoami.
    return Snapshot(getattr(user, "organization_weekly_credits", None),
                    getattr(user, "organization_credits", None), observed_at,
                    overages_disabled, external_jobs_clear, epoch)


def screen(snapshot, now, expected_epoch, reserved, requested, floor=30):
    """Return planning reason only. No outcome grants live execution."""
    try:
        if any(not isinstance(t, datetime) or t.utcoffset() is None
               for t in (now, snapshot.observed_at)):
            return "HOLD_TIME"
        age = now - snapshot.observed_at
        if not timedelta(0) <= age <= MAX_AGE:
            return "HOLD_TIME"
        if not isinstance(expected_epoch, str) or not expected_epoch or snapshot.epoch != expected_epoch:
            return "HOLD_EPOCH"
        weekly, purchased, reserved, requested, floor = map(
            amount, (snapshot.weekly, snapshot.purchased, reserved, requested, floor))
    except (ValueError, TypeError, AttributeError, OverflowError):
        return "HOLD_INVALID"
    if purchased != 0:
        return "HOLD_PURCHASED_CREDITS"
    if snapshot.overages_disabled is not True:
        return "HOLD_OVERAGES_UNVERIFIED"
    if snapshot.external_jobs_clear is not True:
        return "HOLD_EXTERNAL_JOBS"
    if requested == 0:
        return "HOLD_INVALID"
    if weekly - reserved - requested < floor:
        return "HOLD_BUDGET"
    return "SHADOW_ELIGIBLE_PROVIDER_HOLD"


def decision(*args, **kwargs):
    return {"reason": screen(*args, **kwargs),
            "live_submission_authority": False,
            "provider_cap_verified": False,
            "new_credit_authorization": False}


class Exam(unittest.TestCase):
    def setUp(self):
        self.now = datetime(2026, 12, 2, tzinfo=timezone.utc)
        self.base = dict(weekly=50, purchased=0, observed_at=self.now,
                         overages_disabled=True, external_jobs_clear=True,
                         epoch="FIXTURE-W1")

    def check(self, expected, updates=None, reserved=0, requested=10,
              floor=30, epoch="FIXTURE-W1"):
        s = Snapshot(**{**self.base, **(updates or {})})
        r = decision(s, self.now, epoch, reserved, requested, floor)
        self.assertEqual(r["reason"], expected)
        self.assertIs(r["live_submission_authority"], False)
        self.assertIs(r["new_credit_authorization"], False)

    def test_cases(self):
        cases = [
            ("SHADOW_ELIGIBLE_PROVIDER_HOLD", {}),
            ("HOLD_PURCHASED_CREDITS", {"updates":{"purchased":1}}),
            ("HOLD_PURCHASED_CREDITS", {"updates":{"purchased":0.01}}),
            ("HOLD_INVALID", {"updates":{"purchased":None}}),
            ("HOLD_INVALID", {"updates":{"weekly":None}}),
            ("HOLD_INVALID", {"updates":{"weekly":True}}),
            ("HOLD_INVALID", {"updates":{"weekly":float("nan")}}),
            ("HOLD_INVALID", {"updates":{"weekly":float("inf")}}),
            ("HOLD_INVALID", {"updates":{"weekly":-1}}),
            ("HOLD_INVALID", {"updates":{"weekly":"50"}}),
            ("HOLD_OVERAGES_UNVERIFIED", {"updates":{"overages_disabled":None}}),
            ("HOLD_OVERAGES_UNVERIFIED", {"updates":{"overages_disabled":False}}),
            ("HOLD_OVERAGES_UNVERIFIED", {"updates":{"overages_disabled":1}}),
            ("HOLD_EXTERNAL_JOBS", {"updates":{"external_jobs_clear":None}}),
            ("HOLD_EXTERNAL_JOBS", {"updates":{"external_jobs_clear":False}}),
            ("HOLD_TIME", {"updates":{"observed_at":self.now-timedelta(seconds=61)}}),
            ("HOLD_TIME", {"updates":{"observed_at":self.now+timedelta(seconds=1)}}),
            ("HOLD_TIME", {"updates":{"observed_at":self.now.replace(tzinfo=None)}}),
            ("HOLD_EPOCH", {"epoch":"FIXTURE-W2"}),
            ("HOLD_EPOCH", {"epoch":""}),
            ("HOLD_BUDGET", {"reserved":11}),
            ("SHADOW_ELIGIBLE_PROVIDER_HOLD", {"reserved":10}),
            ("HOLD_BUDGET", {"updates":{"weekly":0}}),
            ("HOLD_INVALID", {"reserved":-1}),
            ("HOLD_INVALID", {"requested":0}),
            ("HOLD_INVALID", {"requested":True}),
            ("HOLD_INVALID", {"floor":-1}),
        ]
        for reason, kwargs in cases:
            with self.subTest(reason=reason, kwargs=kwargs):
                self.check(reason, **kwargs)

    def test_whoami_no_personal_fallback(self):
        from types import SimpleNamespace
        s = from_whoami(SimpleNamespace(weekly_credits=100, credits=0), self.now)
        self.assertIsNone(s.weekly)
        self.assertIsNone(s.purchased)

    def test_whoami_no_inferred_authority(self):
        from types import SimpleNamespace
        s = from_whoami(SimpleNamespace(organization_weekly_credits=50,
                        organization_credits=0), self.now, epoch="FIXTURE-W1")
        self.assertEqual(screen(s, self.now, "FIXTURE-W1", 0, 10),
                         "HOLD_OVERAGES_UNVERIFIED")


if __name__ == "__main__":
    unittest.main()
