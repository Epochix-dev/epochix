# Contributing to Epochix

Thanks for taking the time to contribute. Epochix lives by clear narratives,
honest metrics, and reproducible builds — your patches should match. Everyone
taking part follows the [Code of Conduct](CODE_OF_CONDUCT.md).

## Quick start

```bash
git clone https://github.com/epochix-dev/epochix
cd epochix
uv run --extra dev pytest tests/unit tests/integration
```

Use `uv run`, exactly as CI does. A bare `pytest` on a machine that also has
epochix installed resolves the package from site-packages, and your edits
appear to do nothing. [AGENTS.md](AGENTS.md) collects the other traps this
repository has taught — read it before a non-trivial change.

For the frontend or the VS Code extension, one command per line — Windows
PowerShell 5.1 rejects `&&`:

```bash
cd frontend
npm ci
npm test
cd ../epochix-vscode
npm ci
npm test   # launches a real VS Code host
```

## Branching + commits

- Branch off `main` (`feat/<slug>`, `fix/<slug>`, `docs/<slug>`).
- Conventional-Commit style for the subject line, lowercase scope:
  `fix(viz): keep zone labels visible on narrow canvases`.
- Reference the issue in the body if there is one.

## Coding standards

| Layer         | Run                                                      |
|---------------|----------------------------------------------------------|
| Python lint   | `uv run --extra dev ruff check src tests`                |
| Python format | `uv run --extra dev ruff format --check src tests`       |
| Python safety | `uv run --extra dev bandit -r src/epochix -q -ll`        |
| Python type   | `uv run --extra dev mypy --strict src/epochix`           |
| Python tests  | `uv run --extra dev pytest tests/unit tests/integration` |
| Frontend      | `npm test` in `frontend/` (`npm run coverage` holds the  |
|               | coverage floor, as CI does)                              |
| VS Code       | `npm test` in `epochix-vscode/` (`npm run coverage`      |
|               | measures it, as CI does)                                 |

Run them separately. Chained with `&&`, an early failure silently skips the
rest — and Windows PowerShell 5.1 does not accept `&&` at all.

CI runs all of the above on Linux and Windows × Python 3.11–3.13 for every
PR. macOS runs off the PR path (`.github/workflows/macos.yml`: the Python
tests, the dashboard in WebKit and the VS Code extension): after a change
lands on `main`, weekly, on demand, and on a PR labelled `macos`. Add the label
when a change may behave differently on a Mac (paths, sockets, terminals,
browsers). The workflows use Node 24. A patch is mergeable when every check passes locally and in CI.

## Pull-request checklist

- [ ] Tests for the new behaviour (and a regression test if you fixed a bug)
- [ ] `CHANGELOG.md` updated under `## [Unreleased]`
- [ ] Docs updated if you changed CLI flags, env vars, or the SDK
- [ ] No new warnings from `ruff` / `mypy --strict`
- [ ] No vendored binaries (`*.png`, `*.whl`, `*.vsix`) added without a reason

## Help wanted: hardware we don't have

Some things we cannot check ourselves, because we have no Mac, no AMD GPU and
develop on Windows. Each has an issue labelled
[help wanted](https://github.com/Epochix-dev/epochix/issues?q=is%3Aissue+is%3Aopen+label%3A%22help+wanted%22)
that gives the commands to run, what to send back, and what closes it. None
needs a pull request.

A training log has to be the console output of a real run, unedited, and
recorded from a neutral folder such as `/tmp/epochix_demos`: the libraries
print the paths they use, and the log is published. Never write one by hand.

## Reporting issues

Please open an issue at <https://github.com/epochix-dev/epochix/issues>. For
security-relevant problems, follow [SECURITY.md](SECURITY.md) instead — don't
open a public issue.

## License

By contributing you agree your work is licensed under the Apache License 2.0
(see [LICENSE](LICENSE)).
