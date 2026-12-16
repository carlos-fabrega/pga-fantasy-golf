# CLAUDE.md

Guidance for Claude Code when working in this repository.

## What this is

An ML pipeline that predicts PGA Tour player performance and optimizes weekly fantasy lineups for
[Buzz Fantasy Golf](https://buzzfantasygolf.com). It ranks a tournament field, projects each
player's share of the purse, then solves a salary-cap integer program for the best lineups.

## Setup

```bash
pip install -r requirements.txt
```

Requires `data/raw/historical/14-22 practice data.csv` (historical 2014–2022 results). It's
gitignored and not fetched by any script — it must already exist locally.

## Commands

One-time / whenever historical or scraped data changes:
```bash
python -m src.backfill        # fetch completed mid-2022+ events → data/raw/scraped/ (network; skips files already there)
python -m src.owgr            # world-ranking snapshots → data/raw/owgr/ (network; skips past seasons already there)
python -m src.pipeline        # ingest + feature-engineer → data/processed/feature_matrix.parquet
python -m src.model           # train XGBRanker on all seasons → models/model_base.pkl
python -m src.model --links   # train the links-course-tuned variant → models/model_links.pkl
python -m src.model --nocut   # train the no-cut variant (drops made_cut_rate_*) → models/model_nocut.pkl
python -m src.model --cv      # expanding-window temporal CV report only (no save)
```

Weekly, before a tournament:
```bash
python -m src.predict                        # auto-detect next event; no-cut model auto-selected
python -m src.predict --tournament R2026030  # score a specific event instead
python -m src.predict --links                # opt in to the links model (not auto-selected)
python -m src.predict --no-nocut             # force the base model on a no-cut event
python -m src.predict --latest               # re-score most recent saved features (no scrape)
python -m src.optimizer --csv data/processed/R2026030_john_deere_classic/salaries.csv \
                        --budget 1650000 --lineups 3
```

`predict` defaults to the next upcoming event (via the PGA API) and auto-selects the no-cut model
for limited-field no-cut events (TOUR Championship, BMW, Sentry, the old WGCs) — pass
`--tournament` or `--no-nocut`/`--nocut` to override. The links model is opt-in only (`--links`):
re-tested on the backfilled data it gains +0.012 ρ over base on the 10 links events with
out-of-fold scores (standard error 0.007), which is inside the noise.

Analyst-agent database (see `PGA_AGENT_PLAN.md`) — rebuild after each new weekly run or retrain:
```bash
python -m agent.db --fetch   # cache scored events' leaderboards + schedule (network), then build
python -m agent.db           # rebuild data/processed/agent.sqlite from local files only
```
Ask the agent a question (needs `ANTHROPIC_API_KEY`; every run is logged to `traces/YYYY-MM-DD.jsonl`):
```bash
python -m agent.cli                                    # conversation: /new starts over, /quit exits
python -m agent.cli "Why is Scheffler ranked below Si Woo Kim this week?"   # one question
python -m agent.cli --model claude-haiku-5-5           # cheaper model for smoke tests
```
Lineups the agent proposes are only saved if you answer `y` at the CLI's approval prompt, as
`lineups_approved_{proposal_id}.csv` in that week's `data/processed/{tid}_{slug}/` folder. The agent
has no save tool; keep it that way.

Agent evals (`evals/`, see `PGA_AGENT_PLAN.md` §9). Regenerate the cases after rebuilding the agent DB,
since expected answers come from the current data. A run calls the API once per case, so it costs money:
```bash
python -m evals.generate                                  # evals/questions.jsonl from agent.sqlite
python -m evals.run_evals --model claude-haiku-5-5        # all 44 cases → evals/results/{stamp}_{model}.md/.json
python -m evals.run_evals --ids expl-01,lu-02             # or --category lineup
python -m evals.run_evals --rescore evals/results/<run>.json   # re-grade a saved run from its traces (no API)
python -m evals.compare --before <runs>.json --after <runs>.json   # mean metrics + per-case pass counts
```

`agent/db.py` links the two player-ID spaces (training CSV vs PGA API, e.g. Scheffler 9478 vs
46046) by name; unlinked near-misses land in `data/processed/player_crosswalk_review.csv`.

`python -m pytest tests/` covers the agent DB, tools, loop, CLI, guardrails and eval graders only (no API calls: the loop tests use a fake client). For the model, verify changes by re-running
`python -m src.model --cv` and checking the mean Spearman rank correlation (0.311 over 9 folds is the current baseline), or
by running predict → optimizer end-to-end against a known tournament ID and eyeballing the output.

## File layout

```
src/                 # one module per pipeline stage (see below)
  paths.py           # SINGLE source of truth for all filesystem paths
agent/               # analyst agent; db.py builds the read-only SQLite DB, tools.py the agent's tools,
                     # prompts.py the system prompt, agent.py the loop, cli.py the CLI,
                     # guardrails.py the numeric-claim checker + lineup validator
evals/               # generate.py builds questions.jsonl, grade.py the graders, run_evals.py the runner;
                     # results/ holds one report per run
models/              # trained pickles: model_base.pkl, model_links.pkl, model_nocut.pkl (gitignored)
data/
  raw/
    historical/      # 14-22 practice data.csv (the 2014–2022 training source)
    scraped/         # R{year}{id}.csv, one per completed event, from src.backfill
    results/         # cached live leaderboards + schedule.csv (agent.db --fetch)
    owgr/            # world-ranking snapshots: {season}.csv from src.owgr, week_{date}.csv from predict
  processed/
    feature_matrix.parquet
    agent.sqlite, player_crosswalk_review.csv
    {tournament_id}_{slug}/   # per-week artifacts, all together:
        weekly_features.parquet, projections.csv, lineups*.csv, salaries.csv,
        lineups_approved_*.csv (agent CLI)
```

Each week's inputs and outputs — salaries, features, projections, lineups — live together under
`data/processed/{tournament_id}_{slug}/` so past results stay browsable without regenerating.

**All paths are defined in `src/paths.py`** and anchored to the repo root, so scripts run from any
working directory. When adding a file location, add it there — do not hardcode path strings in the
stage modules.

## Architecture

Data flows through a fixed pipeline, one module per stage under `src/`:

1. **`backfill.py`** + **`ingest.py`** — two sources, one schema. `load_historical()` reads the
   2014–2022 CSV (finish position, purse, DK/FD points, SG as per-round averages).
   `backfill.py` writes one `data/raw/scraped/R{year}{id}.csv` per completed event from the PGA
   API (whole field with finish and cut; SG for made-cut players only, none at the majors), and
   `load_scraped()` reads them. `combine()` puts both on one player id via `src/crosswalk.py`
   (API id where linked, else `"H"` + historical id; the original is kept in `hist_player_id`),
   drops scraped events the CSV already covers, and adds `course_key`, which maps the two
   sources' different names for a course onto one key. The API's past-results `year` argument is
   a season code (`20240`; `20231` for the fall-2023 playing), not a calendar year — see
   `backfill.season_code`.

2. **`features.py`** — every rolling/history feature is computed with `shift(1)` *before* the
   window, so tournament T's features only ever see T-1 and earlier. **This leakage-safety
   invariant is what the whole model's validity depends on — preserve it in any new feature.**
   Windows are 8/16/24 tournament starts (not calendar weeks). `prize_pct_roll*` is the rolling
   mean of the target itself over prior starts: results-based form that exists for every start,
   where SG is missing for missed cuts and majors (CV +0.006 to +0.008 ρ, better in all 9 folds). `owgr_rank`/`owgr_points` (`add_owgr`) are
   the player's world ranking in the latest `src.owgr` snapshot dated before the event; never take
   OWGR from a past event's field listing, which the API fills with the post-event ranking
   (CV +0.014 ρ). `is_links_tournament()` flags The
   Open, Scottish Open, Dunhill Links, and Irish Open for the separate links feature set;
   `is_nocut_tournament()` flags limited-field no-cut events for the nocut feature set.

3. **`pipeline.py`** — orchestrates ingest → features → `data/processed/feature_matrix.parquet`.

4. **`model.py`** — `XGBRanker` with a `rank:ndcg` objective, **not regression**: `prize_pct` is
   bucketed into 0–5 relevance grades (`_to_grade`) because LambdaRank needs discrete relevance
   rather than a continuous target. Trained variants: base (`FEATURE_COLS`), links
   (`FEATURE_COLS_LINKS`, adds `links_sg_hist`/`links_starts`), and nocut (`FEATURE_COLS_NOCUT`,
   base minus `made_cut_rate_*` — at a no-cut event every starter is paid, so made-cut rate encodes
   a risk that doesn't exist; CV shows dropping it costs nothing on full-field events, ρ 0.275 vs
   0.278, well inside fold noise). Evaluated by per-tournament Spearman
   rank correlation, not RMSE, since ranking — not absolute score — is what lineup selection needs.
   The ranker has 100 trees: at 800 it overfit and lost to sorting by world ranking alone
   (out-of-fold ρ 0.281 → 0.297 on the same features).
   Training a final model also stamps `prize_calibration_` on it: an isotonic map from a player's
   within-field z-score to expected prize share, fitted on out-of-fold scores
   (`fit_prize_calibration`; nocut on no-cut events, base/links on events with a cut).
   `temporal_cv()` always trains on seasons < N and tests on season N; **never switch this to a
   random split** — the rolling features would leak future data across the season boundary.

5. **`scrape.py`** — hits the PGA Tour GraphQL API directly (`orchestrator.pgatour.com/graphql`);
   the old stats-download CSV endpoint stopped working mid-2025. `build_weekly_features()` builds
   the live weekly feature matrix that `predict.py` scores: it takes only the field and schedule
   from the API, appends the field to the local history (historical CSV + backfilled events) and
   runs `features.build_features` on it, so live and training features come from the same code.
   `predict` first runs the backfill for the current year, so last week's event is in that history,
   and saves the current world ranking (`owgr.fetch_latest`).

6. **`predict.py`** — scores a weekly field with the saved model, writing
   `projections.csv` (base) or `projections_{variant}.csv` (e.g. `projections_nocut.csv`)
   into the tournament folder.

7. **`buzz.py`** + **`optimizer.py`** — `buzz.py` fetches/parses Buzz Fantasy Golf salaries (cookie-
   authenticated API, or a manual CSV) and normalizes player names (strips accents/punctuation,
   converts "Last, First" → "first last") so they join against projections by fuzzy name match.
   `optimizer.py` is a PuLP integer program maximizing `expected_prize_pct` (the calibrated score;
   `projected_prize_pct` in the projections CSV is the raw ranker score) under a salary cap,
   supporting locked/excluded players and generating N alternative lineups (each differing from
   every prior one by at least 1 player). Lineup files land in the same tournament folder; distinct
   model-variant and lock/exclude runs get encoded filenames so they don't overwrite each other.

## Conventions

- Add new paths to `src/paths.py`, never as inline string literals.
- `models/` is gitignored, so a stale pickle can silently outlive the feature matrix it was
  trained on. Retrain every variant after regenerating `feature_matrix.parquet`.
- Preserve the `shift(1)`-before-window leakage guard in `features.py`.
- Keep temporal (not random) splits anywhere the model touches season boundaries.
- The model targets `prize_pct` (share of purse), bucketed to relevance grades — not raw
  DraftKings points and not regression.
