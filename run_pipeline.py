from __future__ import annotations

import argparse
import os
from typing import Any, Mapping

from dotenv import load_dotenv

from config_loader import load_config
from db import get_store
from dedup import MinHashDeduplicator
from llm_client import KimiClient
from pipeline import TripletPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run multilingual search triplet pipeline")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config file")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size")
    parser.add_argument("--seed-id", type=str, default=None, help="Run pipeline for one seed id")
    parser.add_argument("--dry-run", action="store_true", help="Run without writing triplet/failed docs")
    return parser.parse_args()


def _build_store(config: Mapping[str, Any]):
    storage_cfg = config.get("storage", {})
    return get_store(
        uri=storage_cfg.get("mongodb_uri"),
        db_name=storage_cfg.get("db_name", "multilingual_search"),
        collections=storage_cfg.get("collections"),
    )


def _build_deduper(config: Mapping[str, Any], store) -> MinHashDeduplicator | None:
    dedup_cfg = config.get("deduplication", {})
    enabled = bool(dedup_cfg.get("enabled", True))
    if not enabled:
        return None

    deduper = MinHashDeduplicator(
        threshold=float(dedup_cfg.get("minhash_threshold", 0.8)),
        num_perm=int(dedup_cfg.get("num_perm", 128)),
    )
    loaded = deduper.warmup(store.iter_existing_triplets())
    print(f"Dedup index loaded with {loaded} existing triplets")
    return deduper


def main() -> None:
    args = parse_args()
    load_dotenv()
    config = load_config(args.config)

    api_key = os.getenv("MOONSHOT_API_KEY", "")
    model_cfg = config.get("models", {})
    llm = KimiClient(
        api_key=api_key,
        base_url=model_cfg.get("base_url", "https://api.moonshot.cn/v1"),
        model=model_cfg.get("model", "kimi-k2-0905-preview"),
    )

    store = _build_store(config)
    store.init_indexes()
    deduper = _build_deduper(config, store)

    pipeline = TripletPipeline(
        config=config,
        llm=llm,
        store=store,
        deduper=deduper,
        dry_run=args.dry_run,
    )

    batch_size = args.batch_size or int(config.get("pipeline", {}).get("batch_size", 10))
    if args.seed_id:
        seed = store.get_seed_by_id(args.seed_id)
        seeds = [seed] if seed else []
    else:
        seeds = store.get_unprocessed_seeds(batch_size=batch_size)

    if not seeds:
        print("No seeds found to process")
        return

    passed = 0
    failed = 0
    for idx, seed in enumerate(seeds, start=1):
        seed_id = seed.get("id")
        print(f"[{idx}/{len(seeds)}] Processing seed={seed_id}")
        try:
            result = pipeline.run_seed(seed)
        except Exception as exc:
            failed += 1
            print(f"  status=failed error={exc}")
            continue

        status = result.get("status")
        if status == "passed":
            passed += 1
            print(
                "  status=passed "
                f"fluency={result.get('critic_fluency_score')} "
                f"gen_retry={result.get('generator_retries')} "
                f"adv_retry={result.get('adversarial_retries')}"
            )
        else:
            failed += 1
            print(
                "  status=failed "
                f"stage={result.get('fail_stage')} "
                f"reason={result.get('critic_nli_fail_reason')}"
            )

    print(f"Run finished: passed={passed}, failed={failed}, total={len(seeds)}")
    if not args.dry_run:
        store.print_stats()


if __name__ == "__main__":
    main()
