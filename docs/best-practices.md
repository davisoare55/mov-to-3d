# OpenSSF Best Practices evidence checklist

Use this worksheet with the [official passing criteria](https://www.bestpractices.dev/en/criteria/0). It records evidence for a maintainer to review. It does not certify the project or predict a score. The [OpenSSF Scorecard workflow](../.github/workflows/scorecard.yml) runs a separate automated assessment.

## Evidence in the repository

| Area | Evidence | What to verify before submitting |
| --- | --- | --- |
| Basics | [Purpose and installation](../README.md), [licence](../LICENSE), [third-party terms](../THIRD_PARTY.md), [CLI](cli.md), [MCP](agents.md), [result format](format.md) | Check a clean installation and distinguish the software licence from each optional model licence. |
| Change control | [Commit history](https://github.com/davisoare55/mov-to-3d/commits/main/), [changelog](../CHANGELOG.md), [releases](https://github.com/davisoare55/mov-to-3d/releases) | Match every shipped version to a unique tag and human-readable notes. Include identifiers for publicly known product vulnerabilities fixed in each release. |
| Reporting | [Issues](https://github.com/davisoare55/mov-to-3d/issues), [contributing](../CONTRIBUTING.md), [private reporting policy](../SECURITY.md) | Check actual responses to bugs and proposals over the applicable period. Review private response times without disclosing reports. A target is not response history. |
| Quality | [Environment setup](../scripts/setup.sh), [Mac build](../app/build.sh), [tests](../tests/), [CI](../.github/workflows/ci.yml) | Inspect recent feature changes for matching tests. Check build warnings and skipped tests. The Mac app requires Apple’s SDK. Do not claim an entirely FLOSS build or measured coverage without evidence. |
| Security | [Model verification](../src/mov_to_3d/models.py), [model manifest](../src/mov_to_3d/models.json), [job controls](../src/mov_to_3d/jobs.py), [dependency updates](../.github/dependabot.yml) | Check download origins and integrity, secret scanning, open advisories, affected versions and remediation dates. Review each cryptography criterion against actual use. |
| Analysis | [CodeQL](../.github/workflows/codeql.yml), [agent tests](../tests/test_agent_jobs.py), [accuracy tests](../tests/test_demo_accuracy.py) | Check results for the exact release commit. CodeQL here covers Python and Actions. Record Swift analysis separately and document dynamic analysis runs and fixes. |

## Maintainer review

- [ ] Attach public evidence links for the release under review. Use commit permalinks where the exact version matters.
- [ ] Confirm a primary developer can explain secure design, common mistakes and mitigations. The existence of tests alone cannot establish this.
- [ ] Check each known medium or higher severity issue against the 60-day criterion. A scanner exception is not a fix.
- [ ] Confirm that reports received in the last six months met the 14-day initial response requirement, or document why the criterion does not apply.
- [ ] Review every criterion in the official form. Explain any non-applicable answers and leave unverified claims pending. Display a badge only after the project earns it.
