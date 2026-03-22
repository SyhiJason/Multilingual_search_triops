from __future__ import annotations

import json
import re
from typing import Any, Mapping, Optional

from langdetect import LangDetectException, detect
from langgraph.graph import END, START, StateGraph

from db import MongoStore
from dedup import MinHashDeduplicator
from llm_client import KimiClient
from models import TripletState
from prompts import (
    ADVERSARIAL_SYSTEM,
    ADVERSARIAL_USER_TEMPLATE,
    CRITIC_SYSTEM,
    CRITIC_USER_TEMPLATE,
    GENERATOR_SYSTEM,
    GENERATOR_USER_TEMPLATE,
    build_feedback_block,
)


def validate_query(query: str) -> bool:
    words = query.split()
    if not (5 <= len(words) <= 20):
        return False
    try:
        if detect(query) == "en":
            return False
    except LangDetectException:
        return False
    return True


def _normalize_text(text: str) -> str:
    text = text.strip().replace("\n", " ")
    if text.startswith('"') and text.endswith('"'):
        text = text[1:-1]
    return re.sub(r"\s+", " ", text).strip()


class TripletPipeline:
    def __init__(
        self,
        config: Mapping[str, Any],
        llm: KimiClient,
        store: Optional[MongoStore] = None,
        deduper: Optional[MinHashDeduplicator] = None,
        dry_run: bool = False,
    ) -> None:
        self.config = config
        self.llm = llm
        self.store = store
        self.deduper = deduper
        self.dry_run = dry_run

        pipeline_cfg = config.get("pipeline", {})
        model_cfg = config.get("models", {})

        self.max_generator_retries = int(pipeline_cfg.get("max_generator_retries", 5))
        self.max_adversarial_retries = int(pipeline_cfg.get("max_adversarial_retries", 5))
        self.fluency_threshold = float(pipeline_cfg.get("fluency_threshold", 0.8))

        self.generator_temperature = float(model_cfg.get("generator_temperature", 0.8))
        self.adversarial_temperature = float(model_cfg.get("adversarial_temperature", 0.5))
        self.critic_temperature = float(model_cfg.get("critic_temperature", 0.0))

        self.graph = self._build_graph()

    def _build_graph(self):
        graph = StateGraph(TripletState)
        graph.add_node("generator", self._node_generator)
        graph.add_node("adversarial", self._node_adversarial)
        graph.add_node("critic", self._node_critic)
        graph.add_node("export", self._node_export)
        graph.add_node("fail_generator", self._node_fail_generator)
        graph.add_node("fail_adversarial", self._node_fail_adversarial)

        graph.add_edge(START, "generator")
        graph.add_conditional_edges(
            "generator",
            self._route_after_generator,
            {
                "retry_generator": "generator",
                "to_adversarial": "adversarial",
                "fail_generator": "fail_generator",
            },
        )
        graph.add_conditional_edges(
            "adversarial",
            self._route_after_adversarial,
            {
                "retry_adversarial": "adversarial",
                "to_critic": "critic",
                "fail_adversarial": "fail_adversarial",
            },
        )
        graph.add_conditional_edges(
            "critic",
            self._route_after_critic,
            {
                "regenerate_query": "generator",
                "regenerate_negative": "adversarial",
                "export": "export",
                "fail_generator": "fail_generator",
                "fail_adversarial": "fail_adversarial",
            },
        )
        graph.add_edge("export", END)
        graph.add_edge("fail_generator", END)
        graph.add_edge("fail_adversarial", END)
        return graph.compile()

    def _node_generator(self, state: TripletState) -> TripletState:
        state = dict(state)
        state["query"] = None

        user_prompt = GENERATOR_USER_TEMPLATE.format(
            context_positive=state["context_positive"],
        )
        try:
            raw = self.llm.chat(
                system_prompt=GENERATOR_SYSTEM,
                user_prompt=user_prompt,
                temperature=self.generator_temperature,
            )
            query = _normalize_text(raw)
        except Exception as exc:  # pragma: no cover - network/runtime path
            state["generator_retries"] += 1
            state["error_message"] = f"generator_error: {exc}"
            return state

        if validate_query(query):
            state["query"] = query
            state["error_message"] = None
            return state

        state["generator_retries"] += 1
        state["error_message"] = "generator_validation_failed"
        return state

    def _route_after_generator(self, state: TripletState) -> str:
        if state.get("query"):
            return "to_adversarial"
        if state["generator_retries"] >= self.max_generator_retries:
            return "fail_generator"
        return "retry_generator"

    def _node_adversarial(self, state: TripletState) -> TripletState:
        state = dict(state)
        state["context_hard_negative"] = None

        feedback_block = build_feedback_block(state)
        user_prompt = ADVERSARIAL_USER_TEMPLATE.format(
            query=state["query"],
            context_positive=state["context_positive"],
            feedback_block=feedback_block,
        )
        try:
            raw = self.llm.chat(
                system_prompt=ADVERSARIAL_SYSTEM,
                user_prompt=user_prompt,
                temperature=self.adversarial_temperature,
            )
            hard_negative = _normalize_text(raw)
        except Exception as exc:  # pragma: no cover - network/runtime path
            state["adversarial_retries"] += 1
            state["error_message"] = f"adversarial_error: {exc}"
            return state

        if hard_negative:
            state["context_hard_negative"] = hard_negative
            state["error_message"] = None
            return state

        state["adversarial_retries"] += 1
        state["error_message"] = "adversarial_generation_empty"
        return state

    def _route_after_adversarial(self, state: TripletState) -> str:
        if state.get("context_hard_negative"):
            return "to_critic"
        if state["adversarial_retries"] >= self.max_adversarial_retries:
            return "fail_adversarial"
        return "retry_adversarial"

    def _node_critic(self, state: TripletState) -> TripletState:
        state = dict(state)
        user_prompt = CRITIC_USER_TEMPLATE.format(
            query=state["query"],
            context_positive=state["context_positive"],
            context_hard_negative=state["context_hard_negative"],
        )
        try:
            raw = self.llm.chat(
                system_prompt=CRITIC_SYSTEM,
                user_prompt=user_prompt,
                temperature=self.critic_temperature,
                as_json=True,
            )
            score, nli_pass, fail_reason = self._parse_critic_response(raw)
            state["critic_fluency_score"] = score
            state["critic_nli_pass"] = nli_pass
            state["critic_nli_fail_reason"] = fail_reason
            state["error_message"] = None
        except Exception as exc:  # pragma: no cover - network/runtime path
            state["critic_fluency_score"] = 0.0
            state["critic_nli_pass"] = False
            state["critic_nli_fail_reason"] = f"critic_parse_or_call_error: {exc}"
            state["adversarial_retries"] += 1
            state["error_message"] = state["critic_nli_fail_reason"]
            return state

        if state["critic_fluency_score"] < self.fluency_threshold:
            state["generator_retries"] += 1
        elif not state["critic_nli_pass"]:
            state["adversarial_retries"] += 1
        return state

    def _route_after_critic(self, state: TripletState) -> str:
        score = float(state.get("critic_fluency_score") or 0.0)
        nli_pass = bool(state.get("critic_nli_pass"))

        if score < self.fluency_threshold:
            if state["generator_retries"] >= self.max_generator_retries:
                return "fail_generator"
            return "regenerate_query"
        if not nli_pass:
            if state["adversarial_retries"] >= self.max_adversarial_retries:
                return "fail_adversarial"
            return "regenerate_negative"
        return "export"

    def _node_export(self, state: TripletState) -> TripletState:
        state = dict(state)

        query = state.get("query")
        if not query:
            return self._finalize_failed(state, "missing_query_in_export")

        if self.deduper and self.deduper.is_duplicate(query):
            return self._finalize_failed(state, "duplicate_query")

        state["status"] = "passed"
        state["fail_stage"] = None
        if not self.dry_run and self.store:
            doc = self.store.export_triplet(state)
            if self.deduper:
                self.deduper.add_to_index(doc["id"], query)
        return state

    def _node_fail_generator(self, state: TripletState) -> TripletState:
        return self._finalize_failed(dict(state), "generator_max_retries")

    def _node_fail_adversarial(self, state: TripletState) -> TripletState:
        return self._finalize_failed(dict(state), "adversarial_max_retries")

    def _finalize_failed(self, state: TripletState, fail_stage: str) -> TripletState:
        state["status"] = "failed"
        state["fail_stage"] = fail_stage
        if not self.dry_run and self.store:
            self.store.export_failed(state, fail_stage=fail_stage)
        return state

    @staticmethod
    def _parse_critic_response(raw: str) -> tuple[float, bool, Optional[str]]:
        text = raw.strip()
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", text, flags=re.S)
            if not match:
                raise
            parsed = json.loads(match.group(0))

        score = float(parsed["dimension_a_fluency"]["score"])
        score = max(0.0, min(1.0, score))

        dimension_b = parsed["dimension_b_nli"]
        nli_pass = bool(dimension_b["nli_pass"])
        fail_reason = dimension_b.get("fail_reason")
        if fail_reason is not None:
            fail_reason = str(fail_reason).strip() or None
        return score, nli_pass, fail_reason

    @staticmethod
    def _map_source_language(seed_language: str) -> str:
        if seed_language in {"id", "en"}:
            return seed_language
        return "id-en-mix"

    def build_initial_state(self, seed: Mapping[str, Any]) -> TripletState:
        text = str(seed.get("text", "")).strip()
        if not text:
            raise ValueError(f"seed {seed.get('id')} has empty text")

        source_language = self._map_source_language(str(seed.get("language", "mixed")))
        return {
            "seed_id": str(seed["id"]),
            "context_positive": text,
            "source_language": source_language,
            "query": None,
            "context_hard_negative": None,
            "critic_fluency_score": None,
            "critic_nli_pass": None,
            "critic_nli_fail_reason": None,
            "generator_retries": 0,
            "adversarial_retries": 0,
            "status": "in_progress",
            "fail_stage": None,
            "error_message": None,
        }

    def run_seed(self, seed: Mapping[str, Any]) -> TripletState:
        state = self.build_initial_state(seed)
        final_state = self.graph.invoke(state)
        return final_state
