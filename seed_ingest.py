from __future__ import annotations

import argparse
import hashlib
from typing import Iterable, Tuple

import feedparser
import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv

from config_loader import load_config
from db import get_store
from models import SeedDocument

RSS_SOURCES: list[Tuple[str, str, int]] = [
    ("https://rss.detik.com/index.php/detikinet", "id", 25),
    ("https://rss.detik.com/index.php/detiklife", "id", 25),
    ("https://www.thejakartapost.com/feed", "en", 30),
    ("https://rss.kompas.com/rss/tag/teknologi", "id", 20),
]

HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; dataops-bot/1.0)"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest RSS seed documents to MongoDB")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config file")
    return parser.parse_args()


def fetch_body(url: str) -> str:
    try:
        response = requests.get(url, timeout=15, headers=HEADERS)
        response.raise_for_status()
    except Exception as exc:
        print(f"  fetch failed: {url} error={exc}")
        return ""

    soup = BeautifulSoup(response.text, "html.parser")
    selectors = ["div.detail__body p", "div.read__content p", "article p"]
    for selector in selectors:
        paragraphs = soup.select(selector)
        if paragraphs:
            return " ".join(p.get_text(" ", strip=True) for p in paragraphs)
    paragraphs = soup.find_all("p")
    return " ".join(p.get_text(" ", strip=True) for p in paragraphs)


def _iter_feed_entries(rss_url: str) -> Iterable[feedparser.FeedParserDict]:
    try:
        feed = feedparser.parse(rss_url)
    except Exception as exc:
        print(f"  rss parse failed: {rss_url} error={exc}")
        return []
    return getattr(feed, "entries", [])


def run_ingestion(config_path: str = "config.yaml") -> None:
    load_dotenv()
    config = load_config(config_path)
    storage_cfg = config.get("storage", {})
    store = get_store(
        uri=storage_cfg.get("mongodb_uri"),
        db_name=storage_cfg.get("db_name", "multilingual_search"),
        collections=storage_cfg.get("collections"),
    )
    store.init_indexes()

    total_ingested = 0
    for rss_url, lang, count in RSS_SOURCES:
        ingested = 0
        for entry in _iter_feed_entries(rss_url):
            if ingested >= count:
                break

            link = getattr(entry, "link", "")
            title = getattr(entry, "title", "").strip() or link
            if not link:
                continue

            body = fetch_body(link)
            if not body:
                continue

            seed_id = hashlib.md5(link.encode("utf-8")).hexdigest()[:12]
            try:
                seed = SeedDocument(id=seed_id, text=body, source_url=link, language=lang)  # type: ignore[arg-type]
            except Exception as exc:
                print(f"  skip invalid article title={title[:60]} reason={exc}")
                continue

            store.upsert_seed(seed.model_dump())
            ingested += 1
            total_ingested += 1
            print(f"  ok [{lang}] {title[:60]}")

        host = rss_url.split("/")[2] if "://" in rss_url else rss_url
        print(f"source={host} ingested={ingested}")

    print(f"ingestion completed, total={total_ingested}")


if __name__ == "__main__":
    args = parse_args()
    run_ingestion(config_path=args.config)
