# Example Run Data

> **ILLUSTRATIVE DATA ONLY** — these are synthetic judge scores, not results
> from a real bake-off. Numbers are hand-crafted to demonstrate the tooling.
> Do not draw conclusions about real model quality from this data.

## Structure

```
examples/
  example-run-oss/
    judge-batch.json   # JudgeBatch shape — 6 tasks × 3 scenarios × 5 samples (N=5)
    judge-scores.json  # Synthetic judge scores for ollama/qwen3:8b
  example-run-frontier/
    judge-batch.json   # The same tasks and samples for two hosted models
    judge-scores.json  # Synthetic scores for claude-sonnet-4-6 + claude-haiku-4-5
```

## Running the CLI against this data

```bash
# Dry-run comparison for ingest_pipeline
PYTHONPATH=src python -m orchestrator.tiered dry-run \
    examples/example-run-oss examples/example-run-frontier \
    --workflow ingest_pipeline

# Dry-run for all example workflows
PYTHONPATH=src python -m orchestrator.tiered dry-run \
    examples/example-run-oss examples/example-run-frontier

# Build routing-tiered.json
PYTHONPATH=src python -m orchestrator.tiered build-table \
    examples/example-run-oss examples/example-run-frontier \
    --out /tmp/routing-tiered.json
```

## Replacing with real data

1. Run your own OSS bake-off with `python -m orchestrator.evaluation run ...`
2. Run `python -m orchestrator.evaluation prepare-batch <run-dir>` → `judge-batch.json`, then
   have the judge score it → `judge-scores.json`
3. Collect the frontier models' answers in a second run directory of the same shape
   (`judge-batch.json`) and have them scored too → `judge-scores.json` (the bundled runner only
   calls Ollama models)
4. Point the CLI at your run directories instead of `examples/`
