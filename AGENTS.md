# AGENTS.md — Agents-Decision-Maker

Single source of truth for every AI coding agent working in this repo (Antigravity, Gemini CLI,
Claude Code, Codex, ...). `GEMINI.md` and `CLAUDE.md` only import this file: edit HERE, never there.

## 1. Project in one paragraph
Research + production system that turns market data (OHLCV, funding, open interest) and
timestamped text (news/social) into trading DECISIONS (target position w in [-1, 1] with
uncertainty) for crypto USDT perpetual futures (CFD later). Success = positive out-of-sample
PnL AFTER costs, not forecast accuracy. Two-person team. Phase plan, gates and rationale:
`docs/report/bao_cao_ke_hoach_ban_dau.md`. Current phase: **GĐ0 (foundation)**: skeleton
only, no data, models or live code yet.

## 2. Hard rules (never violate; ask the humans instead)
1. NEVER place, modify or cancel real orders, and never run anything under `src/live/`
   against a real (non-testnet) account. Live actions are human-only.
2. NEVER read, print, log or commit secrets (`.env*`, API keys, tokens). `.env.example`
   holds key NAMES only. Exchange keys must be trade-only, withdrawals disabled.
3. NEVER change `docs/RISK_POLICY.md`, `configs/live/` or limits in `src/risk/` without an
   explicit human request naming the change.
4. NEVER look at or evaluate on the locked holdout period (`configs/data/splits.yaml`, key
   `holdout`) unless a human explicitly says "open holdout".
5. NO look-ahead: features at time t may only use data with timestamp < t. For text use
   `ingested_at`, never `published_at`. Labels are built only in `src/labels/`.
6. NO result without costs: every backtest includes fees, slippage, funding and >= 1 bar
   execution delay (defaults in `configs/backtest/costs.yaml`).
7. LLM experiments must state the model's knowledge cutoff; test periods must be after it.
8. Never weaken/skip tests, hardcode expected outputs, or silence errors to get green CI.
9. `data/raw/` is immutable: never edit or delete raw files; derive into `data/interim/`
   or `data/processed/` with code.

## 3. Repository map
- `src/data` download/clean/store, news ingestion | `src/features` shared by backtest AND live
- `src/labels` targets (forward return, triple-barrier, meta-label)
- `src/models/{baselines,tsfm,text,decision,rl}` research branches 0, A, B, C, D
- `src/backtest` engines + cost model | `src/evaluation` metrics, purged walk-forward, DSR, PBO
- `src/risk` hard risk rules (not learned) | `src/live` production loop (human-run only)
- `configs/{data,model,backtest,live}` YAML configs | `scripts/` CLI entry points
- `research/{literature,hypotheses,experiments}` notes and cards (`_TEMPLATE.md` in each)
- `reports/` phase deliverables | `docs/` charter, policies, runbook | `docs/decisions/` ADRs
- `docs/report/` planning reports | `data/` gitignored | `notebooks/` exploration only

Each folder under `src/` installs as its own top-level package (`pip install -e .`), so import
as `from evaluation import ...`, not `from src.evaluation import ...`.

## 4. Commands
- Install: `pip install -e ".[dev]"` (Python version: `pyproject.toml`; final choice in ADR-003)
- Tests: `pytest -q` (must pass before any PR)
- Lint/format: `ruff check .` and `ruff format --check .`
- Planned, NOT implemented yet (create them in GĐ1–GĐ3, then update this list):
  `python -m scripts.download_data --config configs/data/<name>.yaml`,
  `python -m scripts.run_backtest --config configs/backtest/<name>.yaml`,
  `python -m scripts.train --config configs/model/<name>.yaml`

## 5. Experiment protocol
- Every experiment has an ID `EXP-YYYYMMDD-NN`, a card in `research/experiments/` (copy
  `_TEMPLATE.md`), and an MLflow run with config + git commit hash + seed.
- Every idea starts as a hypothesis card in `research/hypotheses/` with rejection criteria
  written BEFORE running anything.
- Log failed experiments too (needed for the Deflated Sharpe Ratio trial count).
- Always compare against the current best baseline in `reports/baseline_scoreboard.md`.
- Report: IC/RankIC, net Sharpe, Sortino, MaxDD, turnover, DSR; plus the cost x2 stress result.
- Notebooks are for exploration only; reusable code goes to `src/` with tests.

## 6. Coding conventions
- Python, type hints, small pure functions; config via YAML, no magic numbers in code.
- All timestamps UTC with explicit tz. Prices as float64; order sizes respect exchange
  lot/tick rules.
- Same feature code path for research and live; no duplicated feature logic.
- Tests required for changes in `data/`, `features/`, `labels/`, `backtest/`, `evaluation/`,
  `risk/`, `live/`. Use synthetic series with known answers for backtest tests.
- Keep diffs minimal; ask before adding dependencies or changing public interfaces/schemas.
- Architecture/ops decisions go into a new ADR in `docs/decisions/` (copy `ADR-000-template.md`).

## 7. When to stop and ask the humans
- Any hard rule above would be touched.
- A result looks "too good" (e.g. net Sharpe > 3, hit rate > 60% on 1h bars): suspect
  leakage, report it, do not celebrate.
- Data source license/terms unclear, or a paid API / GPU spend is needed.
- 3 failed attempts on the same bug.

## 8. Reporting format (end of every task)
What changed (files) | How verified (exact command + result) | Status: Verified /
Partially verified / Not verified | Risks and open questions.
Reply to the humans in Vietnamese; keep code, identifiers and commands unchanged.

## 9. Glossary
IC: correlation of signal and forward return | DSR: Deflated Sharpe Ratio |
PBO: Probability of Backtest Overfitting | Purging/embargo: removing overlapping samples
between train and test | TSFM: time-series foundation model | Holdout: final untouched test |
GĐ: giai đoạn (project phase) | Gate: pass/fail review at the end of a phase.
