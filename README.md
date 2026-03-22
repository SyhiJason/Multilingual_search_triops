# MultiLingual Search DataOps

Automated data synthesis pipeline for Indonesian-English mixed search triplets.

- Orchestration: `LangGraph`
- LLM: `Kimi K2` (Moonshot OpenAI-compatible API)
- Storage: `MongoDB Atlas`
- Quality control: `Critic-Selector` with fluency + NLI routing

## Overview

This project turns seed news articles into high-quality triplets:

1. `context_positive` (original article excerpt)
2. `query` (Jakarta-style code-mixed search query)
3. `context_hard_negative` (subtly manipulated but wrong context)

Pipeline graph:

`Generator -> Adversarial -> Critic -> Export`

Critic routes back for retries when quality fails:

- `fluency < 0.8` -> regenerate query
- `nli_pass == false` -> regenerate hard negative
- retries exceeded -> write to `failed_queue`

## Repository Structure

- `run_pipeline.py`: batch runner entrypoint
- `pipeline.py`: LangGraph nodes and routing logic
- `seed_ingest.py`: RSS seed ingestion
- `db.py`: MongoDB collections/indexes/export/statistics
- `llm_client.py`: Moonshot/Kimi client wrapper
- `prompts.py`: node prompts and feedback injection
- `dedup.py`: MinHash duplicate detection
- `models.py`: state and seed schemas
- `config.yaml`: runtime config

## Quick Start

### 1) Install

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
cp .env.example .env
```

### 2) Configure `.env`

```env
MOONSHOT_API_KEY=your_moonshot_key
MONGODB_URI=your_mongodb_uri
```

Notes:

- Use a real Atlas URI from `Connect -> Drivers`.
- Do not commit `.env` (already ignored by `.gitignore`).

### 3) Ingest Seeds

```bash
python3 seed_ingest.py
```

Default RSS sources:

- Detik (detikinet, detiklife)
- The Jakarta Post
- Kompas Teknologi

### 4) Run Pipeline

Dry-run style smoke test (still reads seeds from DB):

```bash
python3 run_pipeline.py --batch-size 1 --dry-run
```

Production run:

```bash
python3 run_pipeline.py --batch-size 10
```

Single seed:

```bash
python3 run_pipeline.py --seed-id <seed_id>
```

## Data Collections

- `seeds`: ingested raw articles + processed flag
- `triplets`: passed samples with metrics
- `failed_queue`: records that hit retry limits or dedup rejection

## Operational Commands

```bash
python3 -c "from db import init_indexes; init_indexes()"
python3 -c "from db import print_stats; print_stats()"
python3 -c "from db import failure_analysis; failure_analysis()"
python3 -c "from db import export_jsonl; export_jsonl()"
```

## Config Highlights

From `config.yaml`:

- `pipeline.max_generator_retries`: default `5`
- `pipeline.max_adversarial_retries`: default `5`
- `pipeline.fluency_threshold`: default `0.8`
- `deduplication.minhash_threshold`: default `0.8`

## Troubleshooting

### MongoDB SRV DNS failure (`REFUSED` / `NoNameservers`)

If your environment blocks SRV DNS resolution, `mongodb+srv://` may fail.
Use Atlas `Standard connection string` (`mongodb://...`) instead.

### Kimi authentication error (401)

- Recreate API key in Moonshot console
- Ensure `.env` uses plain key value (no extra wrapping text)

## Security

- Rotate any leaked API keys/passwords immediately.
- Never paste plaintext credentials into GitHub issues/README.
