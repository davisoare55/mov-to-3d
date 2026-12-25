import datetime as dt
import runpy
from pathlib import Path

import pytest

check = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/audit_policy.py"))["check"]
ghsa = "GHSA-rr9w-vmjp-9cg9"
expiry = dt.date(2027, 3, 31)
policy = {"IgnoredVulns": [{"id": ghsa, "ignoreUntil": expiry}]}


def test_only_unfixed_known_issue_before_deadline():
    issue = {"id": "CVE-example", "aliases": [ghsa], "fix_versions": []}
    package = {"name": "Pillow", "vulns": [issue]}
    report = {"dependencies": [package]}
    before = expiry - dt.timedelta(days=1)
    assert not check(report, policy, before)
    assert check(report, policy, expiry)
    assert check(report, {"IgnoredVulns": []}, before)
    package["name"] = "other"
    assert check(report, policy, before)
    package["name"] = "Pillow"
    issue["fix_versions"] = ["example"]
    assert check(report, policy, before)
    issue.update(fix_versions=[], aliases=[])
    assert check(report, policy, before)


@pytest.mark.parametrize("rows", [[], [{"skip_reason": "timeout"}]])
def test_incomplete_audit_fails(rows):
    with pytest.raises(ValueError):
        check({"dependencies": rows}, policy, expiry)
