# UX self-improvement pipeline

Parallel to the adaptive tutor learning loop. Full plan + flowchart live in the
Project store: `docs/ux-self-improvement-plan.md`.

## Cadence

**Once per week** (Monday 06:00 UTC via GitHub Actions; optional local cron).

- Workflow: `.github/workflows/ux-improve-weekly.yml`
- CLI: `python -m scripts.run_ux_improve --weekly`
- Local crontab example: `scripts/cron_ux_improve.example`

## Quick run

```bash
python -m scripts.run_ux_improve --weekly
python -m scripts.run_ux_improve --dry-run --seed --force
python -m scripts.run_ux_improve --aggregate-only --seed
# live (needs OPENAI_API_KEY):
python -m scripts.run_ux_improve --force
```

## Pieces

- `backend/ux_metrics.py` — events → `data/ux_metrics/`
- `backend/ux_improve.py` — Decisions-only: health → attribute → lever → proposal fields (LangGraph optional)
- `backend/ux_pr_gate.py` — branch/PR suggestion + Decisions approve record (**no silent merges**)
- HTTP: `/ux/events`, `/ux/metrics`, `/ux/improve`, `/ux/pr-gate/check`
- Frontend: `track()` in `frontend/app.js` + optional session rating

**Hard preference:** UX loop uses Decisions (`gpt-6-luna`) only — no Chat in this
pipeline. Stable `UX_IMPROVE_PROTOCOL` prefix on every Decisions call.

**Root cause ≠ click preference.** Attribute why the learner can’t learn / keeps
repeating failures; skip shallow button/CTA cosmetics. Tutor coaching root-cause
is owned by the tutor loop.
