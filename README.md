# Agent Orchestrator

> **Pick the right model for each task in your app — and *prove* it stays right.**
> A per-application bake-off → tiered routing → audit → self-improvement loop, with
> integrity gates that refuse to lie to you about whether it's working.

[![CI](https://github.com/anirudhkrishnan/agent-orchestrator/actions/workflows/ci.yml/badge.svg)](https://github.com/anirudhkrishnan/agent-orchestrator/actions/workflows/ci.yml)
&nbsp;Python 3.11+ &nbsp;·&nbsp; MIT &nbsp;·&nbsp; zero required cloud deps (runs against local models out of the box)

---

## Status (December 2026)

Most of what this project set out to do now exists in maintained products. Look at these first:

- **Testing cheaper models on your own tasks:** [Optima](https://artificialanalysis.ai/optima)
  runs your tasks on the models you choose and can re-run them on each new one.
  [LiteLLM Lens](https://docs.litellm.ai/docs/proxy/lens/model-optimizations) (beta) and
  [rightmodeler](https://github.com/rightmodeler/rightmodeler) try other models on your app's own
  calls and recommend a switch only if quality holds. For Claude models only, Claude Code has a
  [`/claude-api hillclimb`](https://github.com/anthropics/skills/blob/main/skills/claude-api/shared/evals/cost-hillclimb.md)
  command.
- **Checking quality after a switch:**
  [LaunchDarkly](https://launchdarkly.com/docs/home/agentcontrol/online-evaluations) scores live
  answers and, on some plans, can roll a change back.
- **Most of it in one place:**
  [Microsoft Foundry](https://devblogs.microsoft.com/foundry/whats-new-in-microsoft-foundry-ignite-2026/)
  routes requests between models by itself, scores live traffic, and has a preview that looks for a
  cheaper setup that still meets your quality bar. You decide whether to use what the preview finds.

This repo stays open for changes. It is a small offline kit that you can read end to end and run
on local models. Its distinctive part is the integrity gate: `finalize` refuses to report a run
where the judge skipped an answer, where scores look copied, or where an empty answer got credit.
The kit writes the routing table but does not route live calls. Your app has to read the table, call
the model, and log its own calls so that the audit can check them.

## What is this?

Most apps that call an LLM use **one big model for everything** — and overpay, because
many individual tasks (extract these fields, classify this, triage that) don't need a
frontier model. The hard part isn't *knowing* that; it's **deciding which cheaper model
is safe for which task, and noticing when that stops being true.**

Agent Orchestrator does exactly that, per application:

1. **Bake-off** — run your app's real tasks against a pool of candidate models, scored
   by a strong "judge" model *held outside the candidate pool* (no candidate grades its
   own outputs).
2. **Route** — write the winner per task into a routing table. Tiered: prefer the
   cheapest model that clears your quality bar (local OSS → mid frontier → top frontier).
3. **Audit** — sample real production calls, re-judge them, and alarm when a model drifts
   below your line. The audit **refuses to report "healthy" when it can't actually tell.**
4. **Self-improve** — three optional loops feed production failures, new models, and new
   research back into the bake-off, as proposals you review, so the system can't quietly fool
   itself.

## Why is it different?

The individual pieces aren't new, and maintained products now combine them too. This is what the kit
puts first:

- **Your eval set is your app's real task distribution**, not a generic benchmark or a
  learned classifier. The routing decision generalizes because it was measured on the
  thing you actually do.
- **Integrity is a first-class feature.** The framework has gates that *fail the build*
  when results look fabricated, when scope is incomplete, or when a metric would mislead.
  See [Safety](#safety-the-framework-distrusts-itself).
- **Personal / subscription / local-first.** Built for an individual or small team running
  local models, with Claude Sonnet and Haiku as optional hosted candidates — not a platform
  serving millions. No pay-per-token API is required.
- **It learns.** Optional self-improvement loops keep the routing current as your traffic,
  the model landscape, and best practices evolve.

**What it can compare:** the bundled runner calls local [Ollama](https://ollama.com) models only.
To compare a hosted model too, collect its answers yourself, have the judge score them, and pass
that run to `orchestrator-tiered` as the second folder. `examples/example-run-frontier` shows the
format: `judge-batch.json` holds the answers, each with its own `item_id`, `candidate` (the model),
`task_id`, `scenario_id` and `candidate_output` (the answer); `judge-scores.json` holds one score per
`item_id`. The bundled judge also needs `quality_dimensions`, `task_description` and `scenario_input`
with each answer. The tiered step uses only Claude Sonnet and Haiku; it leaves out any other hosted
model and names it. The judge can be any model behind an OpenAI-compatible endpoint.

## Table of contents

- [Status (December 2026)](#status-december-2026)
- [Quickstart](#quickstart)
- [The pipeline](#the-pipeline)
- [Tiered routing + cost-weighted savings](#tiered-routing--cost-weighted-savings)
- [What the output looks like](#what-the-output-looks-like)
- [Why N=5 sampling](#why-n5-sampling)
- [Bring your own judge](#bring-your-own-judge)
- [Models we developed against](#models-we-developed-against)
- [Results from internal use](#results-from-internal-use)
- [Safety: the framework distrusts itself](#safety-the-framework-distrusts-itself)
- [Telemetry & privacy](#telemetry--privacy)
- [Self-improving loops + the hard rule](#self-improving-loops--the-hard-rule)
- [Repository layout](#repository-layout)
- [For agents](#for-agents)
- [A note on terms of service](#a-note-on-terms-of-service)
- [License](#license)

## Quickstart

```bash
# 0. Get the code
git clone https://github.com/anirudhkrishnan/agent-orchestrator.git
cd agent-orchestrator

# 1. Install (httpx, pydantic and pyyaml; [dev] adds the test tools)
pip install -e ".[dev]"

# 2. Run the test suite (no models or network needed — everything is unit-tested)
pytest -q

# 3. See the whole thing work on shipped example data (no models needed):
orchestrator-tiered dry-run examples/example-run-oss examples/example-run-frontier \
  --workflow ingest_pipeline
```

To run a real bake-off you'll want [Ollama](https://ollama.com) with a couple of models
pulled (e.g. `ollama pull qwen3:8b`). The four-phase flow:

```bash
# Phase 1 — run candidates against your tasks (N=5 samples per cell by default)
orchestrator-eval run --tasks data/evaluation/tasks-example.yaml \
  --candidates ollama/qwen3:8b ollama/gemma3:4b \
  --out-dir data/evaluation/runs --samples-per-cell 5

# Phase 2 — the judge writes gold baselines, then scores candidates.
#            Use the bundled reference judge (see "Bring your own judge"), or your own.
orchestrator-eval init-baselines  <run-dir>
#   → edit <run-dir>/baselines.json: fill in every gold answer (prepare-batch stops if one is empty)
orchestrator-eval prepare-batch   <run-dir> --judge <judge-model>
python -m orchestrator.judge_adapter <run-dir> --model <judge-model>   # or bring your own

# Phase 3 — finalize: REPORT.md + a routing block to paste into data/routing.json.
#            Runs the score-integrity gate; REFUSES a run with skipped answers, copied scores
#            or points for an empty answer.
orchestrator-eval finalize <run-dir>

# Tiered routing table, behind the same gate (`dry-run`, above, prints the savings):
orchestrator-tiered build-table <run-dir-oss> <run-dir-frontier> --out data/routing-tiered.json

# Audit a deployment later (`finalize` exits non-zero when a task needs a re-bake or can't be verified):
orchestrator-audit run --app example-app --config data/audit.example.yaml
#   → your judge reads judge-batch.json in the printed folder and writes judge-scores.json there
#     (the bundled judge_adapter does not score audit batches)
orchestrator-audit finalize --app example-app --config data/audit.example.yaml
```

## The pipeline

```
   your real tasks                  judge model (OUTSIDE the candidate pool)
        │                                       │
        ▼                                       ▼
   ┌──────────┐  N=5    ┌──────────┐  gold + scores   ┌────────────┐
   │ BAKE-OFF │ ───────▶│  JUDGE   │ ────────────────▶│  ROUTING   │
   └──────────┘         └──────────┘                  │   TABLE    │
                                                       └─────┬──────┘
   ┌──────────┐  re-judge sampled calls                     │ runtime picks a model per task
   │  AUDIT   │◀──────────────────────────────────────  production
   └────┬─────┘  alarms on drift / silent failure / incomplete scope
        │
        ▼  feeds failures, new models, new research back in (as proposals)
   ┌────────────────────┐
   │ SELF-IMPROVE A/B/C  │
   └────────────────────┘
```

## Tiered routing + cost-weighted savings

The router doesn't just pick "best" or "cheapest." It picks the **cheapest tier that still
clears your quality bar**, per task:

```
                                relative cost  when it's used
  ┌─────────────────────────────────────────────────────────────────────────────────────┐
  │ Tier 0  top frontier        1.0×           tasks nothing cheaper does safely        │
  │ Tier 1  mid / low frontier  0.6× / 0.2×    tasks a smaller hosted model does safely │
  │ Tier 2  local OSS           0×             mechanical / well-scoped tasks           │
  └─────────────────────────────────────────────────────────────────────────────────────┘
   gate: a task drops to a cheaper tier ONLY if its WORST-scenario quality
         still clears your threshold (downside-risk, not the flattering average)
```

`orchestrator-tiered dry-run` compares three modes on your workflow's exact call sequence —
**tiered** (balance), **frontier-only** (max quality), **oss-only** (max savings) — and
reports cost-weighted savings + delegated-call quality + worst-slot quality for each. It uses the
routing table's own picks, one model per task, so it never counts a saving the table would not make.

The result is still an estimate. It uses list prices from May 2026 and one guessed call size per
task, the same for every model, and it knows only two example workflows. Replace all three with your
own in `tiered/dry_run.py`: `TIER_PRICES_USD_PER_1M`, `TOKENS_PER_TASK` and `EXAMPLE_WORKFLOWS`.
If you change the prices, change `pricing` in your audit config too, and expect the tests that check
the shipped prices to fail until you update them.

## What the output looks like

**`finalize` delegation matrix** (per-task winner vs the judge) — illustrative, without its Combined
Score column:

```
| Task                     | Recommended Model | % of Judge Quality | Action                |
|--------------------------|-------------------|-------------------:|-----------------------|
| entity_extraction        | ollama/qwen3:8b   |                97% | Delegate freely       |
| schema_extraction        | ollama/gemma3:4b  |                94% | Delegate freely       |
| document_qa              | ollama/qwen3:8b   |                91% | Delegate freely       |
| sentiment_classification | ollama/gemma3:4b  |                85% | Delegate freely       |
| summary_synthesis        | ollama/qwen3:8b   |                71% | Delegate with monitor |
```

(80% or more: delegate freely. 60% to 80%: delegate with monitor. Below 60%: keep on judge. The
tiered step below is stricter: by default a task needs 95 on its worst scenario.)

**`orchestrator-tiered dry-run`** headline — the numbers the quickstart command above prints on the
shipped example data (shortened: the full report has one more column and a line for every call):

```
ingest_pipeline (11 calls):
| Mode                        | Cost-weighted savings | Delegated quality | Worst slot | Tiers 0/1/2 |
|-----------------------------|----------------------:|------------------:|-----------:|-------------|
| Tiered (quality + cost)     |                 64.5% |     96.9% (n=8)   |    96.0%   |   3 / 3 / 5 |
| Frontier-only (max quality) |                 55.4% |     97.5% (n=8)   |    96.0%   |   3 / 8 / 0 |
| OSS-only (max savings)      |                 45.8% |     97.2% (n=5)   |    96.0%   |   6 / 0 / 5 |
```

The example scores are made up to show the format, so these savings are not a result. For measured
figures, see [Results from internal use](#results-from-internal-use).

Note the **mix** in tiered mode (`3 / 3 / 5`): 5 calls drop to free local models, 3 to a small
hosted model, and the 3 calls of one harder task (`relevance_triage`) *stay* on the top frontier —
the tool picks a tier per task rather than forcing everything cheap.

**Audit verdict** — the machine-readable signal automation reads:

```
[audit] VERDICT: pass                              → exit 0
[audit] INCOMPLETE SCOPE — refusing to run         → exit 3   (a slot was never measured)
[audit] VERDICT: correctness FAILED                → exit 3   (no calls, wrong model, many errors)
[audit] RE-BAKE recommended for: document_qa       → exit 4   (fell below your re-bake line)
[audit] VERDICT: unverified slots                  → exit 5   (no samples, no baseline or a missing score)
```

(Exit `2` means setup is incomplete — e.g. the judge step hasn't produced its scores
yet, or the `--app` name doesn't match the config — with a message saying what to fix.)

## Why N=5 sampling

Local models aren't deterministic. Score a task **once** and a tier-boundary decision can
be a tail-sample artifact, not a real difference. So every (model, task, scenario) **cell
runs N times** and we route on the **median** (with std-dev surfaced as a stability signal —
the leaderboard carries a Stdev column and flags ⚡ any cell with stdev > 10).

We default to **N=5** as a rule of thumb. The field hasn't converged on a magic number, but
repeated-sampling configs in common eval tooling typically sit in the 3–10 range. With
LLM-judge score noise on the order of σ≈8–12 on a 0–100 scale, the standard-error math
lands roughly like this:

| N | ~95% CI on the mean | verdict |
|---|---|---|
| 1 | no variance signal | a single sample; tier-boundary calls unreliable |
| 3 | ≈ ±12 | spread visible, mean still noisy |
| **5** | **≈ ±9** | **distinguishes most boundary cases — the default** |
| 10 | ≈ ±6 | tighter, ~2× the cost |

These figures are a back-of-envelope guide, not a published result. It's a flag:
`--samples-per-cell N`. Raise it for high-stakes slots, drop to 1 for a quick smoke test.

## Bring your own judge

The "judge" is a strong model, kept **out of the candidate pool**, that writes gold-standard
answers and scores candidates. Two options:

1. **Reference adapter (bundled):** `python -m orchestrator.judge_adapter <run-dir> --model <id>`
   talks to any **OpenAI-compatible** chat endpoint — set `OPENAI_BASE_URL` + `OPENAI_API_KEY`.
   That covers OpenAI, many hosted providers, *and* a local Ollama model as judge
   (`OPENAI_BASE_URL=http://localhost:11434/v1`). No extra install needed — it uses the
   bundled `httpx` dependency.
2. **Your own / an agent:** the protocol is just files. After `prepare-batch`, a judge reads
   `judge-batch.json` and writes `judge-scores.json` (one score object per item, with its `item_id`
   copied unchanged). Any agent or script that follows that contract works; the
   `instructions_for_judge` field in `judge-batch.json` gives the exact shape.

Either way, `finalize` runs the **score-integrity gate** on the result, so a lazy or broken
judge can't slip skipped answers or stamped/empty scores through.

One honest limitation: the judge sits outside the *candidate* pool, but the gold baselines
are judge-authored **and** judge-scored — they are the denominator of `% of judge`. Every
percentage is therefore anchored to the judge's own idea of a good answer: a weak or biased
judge shifts the whole scale rather than one candidate. Use the strongest judge you can,
and re-run the bake-off when you upgrade it.

## Models we developed against

During development we ran bake-offs across:

- **Local (zero marginal cost):** `qwen3:8b`, `qwen3.5:9b`, `gemma`-class models via Ollama
- **Frontier tiers:** a top model (judge + Tier-0 reference) and mid/low frontier models as
  Tier-1 candidates

**None of these is required.** Any local model that Ollama serves can be a candidate; hosted
models have the limits described under [Why is it different?](#why-is-it-different)

Re-run the bake-off when you change the judge or add a model, because the results move. When a
newer judge wrote fresh reference answers and scored the same 665 distinct local-model answers from
our own runs, 24 of the 165 medians (15%) landed on the other side of the 95 bar. (Each median
covers five tries; identical answers are scored once.)

## Results from internal use

Measured on **two real internal workflows** (kept anonymous; 19 model calls each per run), scored
in May 2026 with a quality bar of 95. This is what the routing table would have saved:

| Workflow | Calls moved to a cheaper model | Quality of those calls | Cost-weighted savings |
|---|---|---|---|
| A — high-frequency ingest/triage | 11 of 19 | ~98% (worst 95%) | **~33%** |
| B — multi-step analysis/report | 5 of 19 | ~96% (worst 96%) | **~19%** |

"Cost-weighted savings" = the fraction of the frontier-model token cost avoided by routing
cheaper where it's safe (cost-weighted because a binary "displaced or not" hides the
difference between a mid-tier and a free local model). These are estimates: list prices
(Opus 4.7, Sonnet 4.6, Haiku 4.5), typical call sizes, and the same token count for every model.
**Most of A's calls could move to a cheaper model and most of B's could not.** Finding out which
is the point of the bake-off.

> **Correction, December 2026.** This page used to say ~74% and ~69%. Both figures were wrong.
> The report chose the best model for each test example after seeing its score, which a live app
> can't do, and it priced the top model at three times its real rate. The dry run now uses the
> routing table's own picks and the correct prices, and a test checks that the two agree.

Your numbers will differ — they depend entirely on your tasks and your quality bar. That's
the point: you measure it, you don't guess.

## Safety: the framework distrusts itself

A model-selection system that's quietly wrong is worse than none — it routes real work to an
unfit model behind a green checkmark. So the framework is designed to **distrust its own
outputs**, and was hardened by an adversarial self-review against one failure class in
particular: **silent wrongness at the seams.** What's built in:

- **Score-integrity gate** — `finalize` *refuses* to produce a report if an answer has no score of
  its own, if distinct candidate outputs receive suspiciously identical scores (the signature of
  recycled/"stamped" judging), if every gold answer only repeats the score of the answer next to it,
  or if an empty model output was scored as real quality. It looks for recycled scores in the whole
  run and in each model on its own, once there are five scenarios with answers that differ from try
  to try; with fewer it says that it can't. `gate-check` and both `orchestrator-tiered` commands run
  the same check. The audit counts a task as unverified if the judge skipped one of its live answers,
  but doesn't look for recycled scores. `finalize` and the tiered commands have a flag
  `--skip-integrity` that turns the check off and says so on screen; no other setting lets a missing
  score through.
- **Completeness gate** — an audit/verdict cannot pass while any in-scope task is unmeasured.
  No "100% on the subset we happened to measure."
- **Honest exit codes** — the audit returns non-zero on quality below your re-bake line,
  incomplete scope, *or* "couldn't actually verify"; the bake-off runner reports per-sample error
  counts and exits non-zero when every call failed; the reference judge retries, tallies its
  failures, and exits non-zero if it could not score an answer — so automation can't read a silent
  pass.
- **Sample-weighted median, not a mislabeled mean**; **worst-case** quality reported next to
  the average so a single bad slot can't hide; unknown/unpriced models flagged rather than
  silently counted as savings.
- **Fail-closed**: a missing file, a missing score or an unmeasured task never counts as a pass,
  and an unpriced model never counts as a saving.

The design rationale behind these gates is written up in
[`docs/DESIGN-PRINCIPLES.md`](docs/DESIGN-PRINCIPLES.md).

## Telemetry & privacy

Calls that your app logs through `orchestrator.telemetry` go to a **local** SQLite DB — default
`~/.agent-orchestrator/telemetry.sqlite`, overridable — so the audit can sample real
production calls. It stores **full prompt and response content**. Nothing leaves your
machine, but treat the file as sensitive data: it contains whatever your app sent to its
models. Don't commit it or sync it anywhere you wouldn't put the underlying data.

## Self-improving loops + the hard rule

Three optional loops keep the routing from going stale (in `orchestrator.improve`):

- **Loop A — learn from mistakes:** harvest thumbs-down / below-threshold production calls,
  stage them as *review-gated* new scenarios (carrying the real call as provenance), and
  queue the slot for re-bake. Active-learning for your eval set.
- **Loop B — learn from new models:** detect models that are available but never baked →
  propose a re-bake including them (routing changes stay human-confirmed).
- **Loop C — learn from research:** a web-search radar over eval/judging/routing best
  practices that emits an **advisory** — it never changes your methodology automatically.

> **The hard rule (non-negotiable):** no loop may *commit* a change derived from eval data
> that hasn't passed the integrity gate. Self-improvement without verification is just
> *scaled* self-deception. The shipped loops only write proposals. Before you apply one, run
> `orchestrator-improve gate-check --run-dir <run-dir>`, which fails closed; if you automate that
> step, wrap it in `require_integrity` / `@gated` from `improve/guard.py`.

## Repository layout

```
src/orchestrator/
  evaluation/   bake-off runner, judge-batch prep, scoring, report, integrity gate
  tiered/       3-mode dry-run + routing-tiered table generator (cost-weighted savings)
  audit/        correctness + effects + quality drift, completeness gate, honest exit codes
  improve/      self-improving loops A/B/C + the integrity guard (the hard rule)
  onboarding/   template + scanner to onboard a new app's tasks
  telemetry/    local SQLite for routing decisions + sampled calls
  judge_adapter.py   optional reference judge (OpenAI-compatible endpoints)
data/
  evaluation/tasks-example.yaml   generic example task set (replace with yours)
  routing.json                    example routing table (a bake-off's output)
  audit.example.yaml              example audit config
examples/                         a runnable illustrative bake-off run (no models needed)
schemas/routing.schema.json       the routing-table contract
tests/                            full unit suite (run with `pytest -q`)
```

## For agents

Most humans will hand this README to an agent and say "set this up for my app." There is a
dedicated, extensive agent guide: **[`AGENTS.md`](AGENTS.md)** — it explains, in operational
detail, what the framework is for, when to reach for it, and the exact end-to-end procedure
(including the safety rules an agent must honor). If you are an AI agent reading this: open
`AGENTS.md` and follow it.

## A note on terms of service

The kit itself makes two kinds of model call: candidates through your local Ollama, and the judge
through the OpenAI-compatible endpoint you configure. You collect any hosted candidate's answers
yourself. Use only models *you* are licensed to call, through the provider's legitimate API or your
own authenticated session. The kit does **not** circumvent any provider's terms, scrape, or share
credentials. Keep it that way.

## License

[MIT](LICENSE) © anirudhkrishnan.
