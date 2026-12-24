# q4asm

For planning, implementation, verification and review in this directory, read the project
workflow guide: [docs/agent-engineering.md](docs/agent-engineering.md).

For development tasks, use the installed agent-engineering skill matching the requested
outcome. Use `deliver-change` for full implementation; use the relevant phase skill for
narrower requests. Explicit task limits and project authorities govern. Report a missing
skill; do not treat this reference as permission to install or publish.

Commit every step that passes `make check` (decided 2026-12-08). The repository
is on GitHub since that day ([D23](docs/decisions.md#d23)): push such a commit without
asking (decided the same day). There is one branch, `main`, since the branches of the
machines were merged into it on 2026-12-24 ([D87](docs/decisions.md#d87)).
Attribution of AI work says "Claude Code" only, in commit trailers
(`Co-Authored-By: Claude Code <noreply@anthropic.com>`) and in documents; no model names.
The repository is in English.

With every step that is adopted, bring the reader's documents up to date in the same
commit (decided 2026-12-08): the numbers in `README.md`, `docs/performance.md`
and `docs/plan.md`, the charts (`tools/figures.py`, then `python3 tools/figures.py`), and
what `docs/hardware.md`, `docs/architecture.md` and the record of the machine it was
measured on (`docs/machines/`) say about the changed part.
