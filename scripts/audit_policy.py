"""Review pip-audit output. Fail closed on missing data and expired exceptions."""
import datetime as dt
import json
import sys
import tomllib
from pathlib import Path


def check(report, policy, today):
    dependencies = report["dependencies"]
    if not dependencies:
        raise ValueError("No packages audited")
    rules = {row["id"]: row["ignoreUntil"] for row in policy["IgnoredVulns"]}
    blocked = []
    for dep in dependencies:
        if "skip_reason" in dep:
            raise ValueError("Unaudited dependency")
        for issue in dep["vulns"]:
            advisory = "GHSA-rr9w-vmjp-9cg9"
            if (dep["name"].lower() == "pillow"
                    and advisory in [issue["id"], *issue.get("aliases", [])]
                    and not issue["fix_versions"]
                    and today < rules.get(advisory, dt.date.min)):
                print(f"Known Pillow alert {advisory}, review by {rules[advisory]}")
                continue
            blocked.append((dep["name"], issue["id"], issue["fix_versions"]))
    return blocked


if __name__ == "__main__":
    result = json.loads(Path(sys.argv[1]).read_text())
    policy = tomllib.loads(Path("osv-scanner.toml").read_text())
    findings = check(result, policy, dt.datetime.now(dt.timezone.utc).date())
    if findings:
        sys.exit(str(findings))
    print(f"Checked {len(result['dependencies'])} dependencies")
