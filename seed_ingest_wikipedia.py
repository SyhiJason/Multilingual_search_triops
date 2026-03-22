from __future__ import annotations

import argparse
import hashlib
import time
from typing import Any, Dict, Iterable, List, Tuple
from urllib.parse import quote

import requests
from dotenv import load_dotenv

from config_loader import load_config
from db import get_store
from models import SeedDocument

WIKI_ENDPOINTS = {
    "id": "https://id.wikipedia.org/w/api.php",
    "en": "https://en.wikipedia.org/w/api.php",
}

HEADERS = {
    "User-Agent": "MultilingualSearchDataOps/1.0 (seed ingestion; contact: local-user)"
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest high-quality Wikipedia seeds")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config file")
    parser.add_argument("--id-count", type=int, default=50, help="Target Indonesian seed count")
    parser.add_argument("--en-count", type=int, default=50, help="Target English seed count")
    parser.add_argument(
        "--max-rounds",
        type=int,
        default=20,
        help="Max fetch rounds per language to avoid infinite loops",
    )
    parser.add_argument(
        "--batch-per-request",
        type=int,
        default=20,
        help="Random pages requested each API call (max 50)",
    )
    return parser.parse_args()


def _word_count(text: str) -> int:
    return len(text.split())


def fetch_random_pages(lang: str, limit: int = 20) -> Iterable[Dict[str, Any]]:
    endpoint = WIKI_ENDPOINTS[lang]
    params = {
        "action": "query",
        "format": "json",
        "generator": "random",
        "grnnamespace": 0,
        "grnlimit": min(max(limit, 1), 50),
        "prop": "extracts|info",
        "explaintext": 1,
        "exsectionformat": "plain",
        "inprop": "url",
    }
    response = requests.get(endpoint, params=params, timeout=25, headers=HEADERS)
    response.raise_for_status()

    data = response.json()
    pages = (data.get("query") or {}).get("pages") or {}
    for _, page in pages.items():
        yield page


def _page_to_seed(page: Dict[str, Any], lang: str) -> SeedDocument | None:
    title = str(page.get("title") or "").strip()
    extract = str(page.get("extract") or "").strip()
    if not title or not extract:
        return None

    words = _word_count(extract)
    if words < 80 or words > 1200:
        return None

    pageid = str(page.get("pageid") or "")
    if pageid:
        seed_id = hashlib.md5(f"{lang}:{pageid}".encode("utf-8")).hexdigest()[:12]
    else:
        seed_id = hashlib.md5(f"{lang}:{title}".encode("utf-8")).hexdigest()[:12]

    source_url = page.get("fullurl")
    if not source_url:
        subdomain = "id" if lang == "id" else "en"
        source_url = f"https://{subdomain}.wikipedia.org/wiki/{quote(title.replace(' ', '_'))}"

    try:
        return SeedDocument(id=seed_id, text=extract, source_url=source_url, language=lang)  # type: ignore[arg-type]
    except Exception:
        return None


def ingest_language(
    store,
    lang: str,
    target_count: int,
    max_rounds: int,
    batch_per_request: int,
) -> int:
    inserted = 0
    seen_ids = set()

    for round_idx in range(1, max_rounds + 1):
        if inserted >= target_count:
            break
        try:
            pages = list(fetch_random_pages(lang=lang, limit=batch_per_request))
        except Exception as exc:
            print(f"[{lang}] round={round_idx} fetch_failed error={exc}")
            time.sleep(1.0)
            continue

        accepted_this_round = 0
        for page in pages:
            if inserted >= target_count:
                break

            seed = _page_to_seed(page, lang=lang)
            if seed is None:
                continue
            if seed.id in seen_ids:
                continue
            seen_ids.add(seed.id)

            store.upsert_seed(seed.model_dump())
            inserted += 1
            accepted_this_round += 1
            print(f"[{lang}] +1 ({inserted}/{target_count}) title={str(page.get('title', ''))[:80]}")

        print(f"[{lang}] round={round_idx} accepted={accepted_this_round} total={inserted}/{target_count}")
        time.sleep(0.4)

    return inserted


def run_ingestion(config_path: str, id_count: int, en_count: int, max_rounds: int, batch_per_request: int) -> None:
    load_dotenv()
    config = load_config(config_path)
    storage_cfg = config.get("storage", {})
    store = get_store(
        uri=storage_cfg.get("mongodb_uri"),
        db_name=storage_cfg.get("db_name", "multilingual_search"),
        collections=storage_cfg.get("collections"),
    )
    store.init_indexes()

    print("Ingesting Indonesian seeds from Wikipedia ...")
    id_inserted = ingest_language(
        store=store,
        lang="id",
        target_count=id_count,
        max_rounds=max_rounds,
        batch_per_request=batch_per_request,
    )

    print("Ingesting English seeds from Wikipedia ...")
    en_inserted = ingest_language(
        store=store,
        lang="en",
        target_count=en_count,
        max_rounds=max_rounds,
        batch_per_request=batch_per_request,
    )

    total = id_inserted + en_inserted
    print(f"Done. inserted_id={id_inserted}, inserted_en={en_inserted}, total_inserted={total}")


if __name__ == "__main__":
    args = parse_args()
    run_ingestion(
        config_path=args.config,
        id_count=args.id_count,
        en_count=args.en_count,
        max_rounds=args.max_rounds,
        batch_per_request=args.batch_per_request,
    )
