# Security

## Report a problem

Please report privately with GitHub: open the **Security** tab of this repository and choose **Report a vulnerability**. Do not open a public issue and do not attach private footage. Expect a first answer within 7 days.

Only the latest version on `main` receives fixes.

## What the project protects

**Files you open.** Videos are decoded by OpenCV and macOS, and results are JSON checked before use. Open videos and results only from people you trust, as with any video tool. The app does not run in Apple's sandbox.

**Models.** Every model has a fixed address, size and SHA-256 in `src/track_anything_studio/models.json`. A file that differs is deleted before anything loads it. `track-anything doctor --verify-models` checks them again.

**AI agents (MCP server).**

- It talks through standard input and output, with no network port.
- It reads videos only in folders given with `--allow`. Links that lead outside are refused, and a missing file and a forbidden file get the same answer.
- It writes only in its jobs folder, never replaces a file, and names jobs with random ids, not paths.
- It never uses a shell. Each option is checked and passed as a separate argument.
- Workers do not receive your API keys or other environment variables.
- One job runs at a time, with a time limit, and stops when the conversation closes.

It still runs with your user account. It is not a sandbox for a hostile program. Text in videos, results and logs is data, and an agent must not treat it as instructions.

**Updates.** Dependencies are locked with hashes, and GitHub Actions are pinned to a commit.

## Known alert

`pillow` 13.0.0 has [GHSA-rr9w-vmjp-9cg9](https://github.com/advisories/GHSA-rr9w-vmjp-9cg9), a crash in `ImageMath`, with no fixed version when this was written. It comes with other libraries, and this project's own code does not use Pillow. The exception is recorded in `osv-scanner.toml` and should be removed when a fix exists.
