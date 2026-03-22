from __future__ import annotations

import json
import os
import uuid
from datetime import datetime, timezone
from typing import Any, Iterable, Mapping, Optional

from dotenv import load_dotenv
from pymongo import ASCENDING, MongoClient


class MongoStore:
    def __init__(
        self,
        uri: str,
        db_name: str = "multilingual_search",
        collections: Optional[Mapping[str, str]] = None,
    ) -> None:
        if not uri:
            raise ValueError("MONGODB_URI is required")

        self.client = MongoClient(uri)
        self.db = self.client[db_name]

        names = {"triplets": "triplets", "failed": "failed_queue", "seeds": "seeds"}
        if collections:
            names.update(dict(collections))

        self.triplets_col = self.db[names["triplets"]]
        self.failed_col = self.db[names["failed"]]
        self.seeds_col = self.db[names["seeds"]]

    def init_indexes(self) -> None:
        self.seeds_col.create_index([("id", ASCENDING)], unique=True)
        self.seeds_col.create_index([("processed", ASCENDING)])
        self.triplets_col.create_index([("id", ASCENDING)], unique=True)
        self.triplets_col.create_index([("metrics.critic_fluency_score", ASCENDING)])
        self.triplets_col.create_index([("status", ASCENDING)])
        self.failed_col.create_index([("id", ASCENDING)], unique=True)
        self.failed_col.create_index([("fail_stage", ASCENDING)])

    def upsert_seed(self, article: Mapping[str, Any]) -> None:
        article = dict(article)
        self.seeds_col.update_one(
            {"id": article["id"]},
            {"$setOnInsert": {**article, "processed": False}},
            upsert=True,
        )

    def get_unprocessed_seeds(self, batch_size: int = 10) -> list[dict[str, Any]]:
        return list(self.seeds_col.find({"processed": False}, {"_id": 0}).limit(batch_size))

    def get_seed_by_id(self, seed_id: str) -> Optional[dict[str, Any]]:
        return self.seeds_col.find_one({"id": seed_id}, {"_id": 0})

    def mark_seed_processed(self, seed_id: str) -> None:
        self.seeds_col.update_one({"id": seed_id}, {"$set": {"processed": True}})

    def export_triplet(self, state: Mapping[str, Any], language_profile: str = "id-en-codemix") -> dict[str, Any]:
        now = datetime.now(timezone.utc)
        doc = {
            "id": f"triplet_{uuid.uuid4().hex[:8]}",
            "created_at": now,
            "seed_id": state["seed_id"],
            "language_profile": language_profile,
            "query": state["query"],
            "context_positive": state["context_positive"],
            "context_hard_negative": state["context_hard_negative"],
            "metrics": {
                "critic_fluency_score": state["critic_fluency_score"],
                "critic_nli_pass": state["critic_nli_pass"],
                "generator_retries": state["generator_retries"],
                "adversarial_retries": state["adversarial_retries"],
            },
            "status": "passed",
        }
        self.triplets_col.insert_one(doc)
        self.mark_seed_processed(str(state["seed_id"]))
        return doc

    def export_failed(self, state: Mapping[str, Any], fail_stage: str) -> dict[str, Any]:
        doc = {
            "id": f"failed_{uuid.uuid4().hex[:8]}",
            "seed_id": state["seed_id"],
            "fail_stage": fail_stage,
            "last_query": state.get("query"),
            "last_fail_reason": state.get("critic_nli_fail_reason"),
            "created_at": datetime.now(timezone.utc),
        }
        self.failed_col.insert_one(doc)
        self.mark_seed_processed(str(state["seed_id"]))
        return doc

    def iter_existing_triplets(self) -> Iterable[dict[str, Any]]:
        return self.triplets_col.find({"status": "passed"}, {"_id": 0, "id": 1, "query": 1})

    def print_stats(self) -> None:
        passed = self.triplets_col.count_documents({"status": "passed"})
        failed = self.failed_col.count_documents({})
        done = self.seeds_col.count_documents({"processed": True})
        total = self.seeds_col.count_documents({})
        rate = passed / (passed + failed) * 100 if (passed + failed) else 0.0
        print(
            f"Seeds: {done}/{total} | Triplets passed: {passed} | Failed: {failed} | "
            f"Pass rate: {rate:.1f}%"
        )

    def failure_analysis(self) -> None:
        pipeline = [
            {"$group": {"_id": "$fail_stage", "count": {"$sum": 1}}},
            {"$sort": {"count": -1}},
        ]
        for row in self.failed_col.aggregate(pipeline):
            print(f"{row['_id']}: {row['count']}")

    def export_jsonl(self, path: str = "triplets_v1.jsonl") -> None:
        with open(path, "w", encoding="utf-8") as f:
            for doc in self.triplets_col.find({"status": "passed"}, {"_id": 0}):
                created_at = doc.get("created_at")
                if isinstance(created_at, datetime):
                    doc["created_at"] = created_at.isoformat()
                f.write(json.dumps(doc, ensure_ascii=False) + "\n")
        print(f"Exported to {path}")


_DEFAULT_STORE: Optional[MongoStore] = None
_DEFAULT_STORE_KEY: Optional[tuple[str, str, tuple[tuple[str, str], ...]]] = None


def get_store(
    uri: Optional[str] = None,
    db_name: str = "multilingual_search",
    collections: Optional[Mapping[str, str]] = None,
) -> MongoStore:
    global _DEFAULT_STORE, _DEFAULT_STORE_KEY

    load_dotenv()
    uri = uri or os.getenv("MONGODB_URI", "")
    collection_pairs = tuple(sorted((collections or {}).items()))
    store_key = (uri, db_name, collection_pairs)

    if _DEFAULT_STORE is None or _DEFAULT_STORE_KEY != store_key:
        _DEFAULT_STORE = MongoStore(uri=uri, db_name=db_name, collections=collections)
        _DEFAULT_STORE_KEY = store_key
    return _DEFAULT_STORE


def init_indexes() -> None:
    get_store().init_indexes()


def upsert_seed(article: Mapping[str, Any]) -> None:
    get_store().upsert_seed(article)


def get_unprocessed_seeds(batch_size: int = 10) -> list[dict[str, Any]]:
    return get_store().get_unprocessed_seeds(batch_size=batch_size)


def export_triplet(state: Mapping[str, Any]) -> dict[str, Any]:
    return get_store().export_triplet(state)


def export_failed(state: Mapping[str, Any], fail_stage: str) -> dict[str, Any]:
    return get_store().export_failed(state, fail_stage=fail_stage)


def print_stats() -> None:
    get_store().print_stats()


def failure_analysis() -> None:
    get_store().failure_analysis()


def export_jsonl(path: str = "triplets_v1.jsonl") -> None:
    get_store().export_jsonl(path=path)
