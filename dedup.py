from __future__ import annotations

from typing import Iterable, Mapping

from datasketch import MinHash, MinHashLSH


class MinHashDeduplicator:
    def __init__(self, threshold: float = 0.8, num_perm: int = 128) -> None:
        self.threshold = threshold
        self.num_perm = num_perm
        self.index = MinHashLSH(threshold=threshold, num_perm=num_perm)

    def _tokens(self, text: str) -> list[str]:
        tokens = text.lower().split()
        return tokens or [""]

    def _to_minhash(self, text: str) -> MinHash:
        m = MinHash(num_perm=self.num_perm)
        for token in self._tokens(text):
            m.update(token.encode("utf-8"))
        return m

    def is_duplicate(self, query: str) -> bool:
        m = self._to_minhash(query)
        return len(self.index.query(m)) > 0

    def add_to_index(self, triplet_id: str, query: str) -> None:
        m = self._to_minhash(query)
        self.index.insert(triplet_id, m)

    def warmup(self, docs: Iterable[Mapping[str, object]]) -> int:
        loaded = 0
        for doc in docs:
            doc_id = str(doc.get("id", ""))
            query = str(doc.get("query", "")).strip()
            if not doc_id or not query:
                continue
            self.add_to_index(doc_id, query)
            loaded += 1
        return loaded
