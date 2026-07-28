from __future__ import annotations

import re

from research_agent.agent.llm import LLMClient, NoopLLMClient
from research_agent.models import ObserveResult, PlanResult, SearchAttempt, SearchQuery
from research_agent.sources.pubmed import build_pubmed_query


SOURCE_NAMES = {"pubmed", "pmc", "semantic_scholar", "europe_pmc", "unpaywall"}
SEARCH_SOURCE_NAMES = {"pubmed", "semantic_scholar", "europe_pmc"}
MAX_PLANNED_QUERIES = 3


class Planner:
    def __init__(self, llm: LLMClient | None = None) -> None:
        self.llm = llm or NoopLLMClient()

    def plan(
        self,
        *,
        question: str,
        iteration: int,
        previous_observation: ObserveResult | None = None,
        history: list[SearchAttempt] | None = None,
    ) -> PlanResult:
        history = history or []
        previous_observation = history[-1].observation if history else previous_observation
        payload = self.llm.complete_json(
            system=(
                "You are the search-strategy planner in an iterative scholarly research agent. "
                "Plan live literature searches and choose only from "
                "semantic_scholar, pubmed, europe_pmc, pmc, unpaywall. Prefer Semantic Scholar "
                "for broad academic coverage and PubMed/PMC/Europe PMC for biomedical or life-science questions. "
                "Prefer queries likely to retrieve citable primary articles, reviews, or guidelines. "
                "On retries, inspect every prior plan, retrieval count, and diagnostic. Explain what failed, "
                "change the search strategy in response, and do not repeat the same query/source combination. "
                "Use at most three focused queries; each query must test a distinct correction or evidence gap."
            ),
            user={
                "question": question,
                "iteration": iteration,
                "previous_observation": previous_observation.to_dict() if previous_observation else None,
                "attempt_history": [attempt.to_dict() for attempt in history],
                "output_schema": {
                    "strategy": "initial_search | broaden | narrow | source_shift | quality_seek | coverage_split",
                    "adaptations": ["specific change made because of prior retrieval feedback"],
                    "queries": [{"query": "string", "sources": ["pubmed"], "filters": {}, "reasoning": "string"}],
                    "reasoning": "string",
                },
            },
        )
        if payload:
            parsed = self._parse_llm_payload(payload, iteration)
            if parsed.queries and not self._repeats_failed_plan(parsed, history):
                return parsed
        return self._fallback_plan(question, iteration, previous_observation, history)

    def _parse_llm_payload(self, payload: dict, iteration: int) -> PlanResult:
        queries: list[SearchQuery] = []
        raw_queries = payload.get("queries")
        if not isinstance(raw_queries, list):
            raw_queries = []
        for raw in raw_queries[:MAX_PLANNED_QUERIES]:
            if not isinstance(raw, dict):
                continue
            query = str(raw.get("query") or "").strip()
            raw_sources = raw.get("sources") if isinstance(raw.get("sources"), list) else []
            sources = list(dict.fromkeys(source for source in raw_sources if source in SOURCE_NAMES))
            if query and any(source in SEARCH_SOURCE_NAMES for source in sources):
                queries.append(
                    SearchQuery(
                        query=query,
                        sources=sources,
                        filters=raw.get("filters") if isinstance(raw.get("filters"), dict) else {},
                        reasoning=str(raw.get("reasoning") or ""),
                    )
                )
        adaptations = payload.get("adaptations")
        if not isinstance(adaptations, list):
            adaptations = []
        return PlanResult(
            iteration=iteration,
            queries=queries,
            reasoning=str(payload.get("reasoning") or "llm plan"),
            strategy=str(payload.get("strategy") or ("initial_search" if iteration == 1 else "adaptive_retry")),
            adaptations=[str(item) for item in adaptations if str(item).strip()],
        )

    def _fallback_plan(
        self,
        question: str,
        iteration: int,
        previous_observation: ObserveResult | None,
        history: list[SearchAttempt],
    ) -> PlanResult:
        if iteration == 1 or previous_observation is None:
            return PlanResult(
                iteration=iteration,
                queries=[
                    SearchQuery(
                        query=build_pubmed_query(question),
                        sources=["semantic_scholar", "pubmed"],
                        filters={"english_only": True},
                        reasoning="Start with broad scholarly and biomedical coverage.",
                    )
                ],
                reasoning="Initial deterministic broad-coverage plan.",
                strategy="initial_search",
            )

        failure_modes = set(previous_observation.failure_modes)
        core_terms = build_pubmed_query(question).split()
        sources = ["semantic_scholar", "pubmed"]
        requested_sources = [source for source in previous_observation.source_adjustments if source in SOURCE_NAMES]
        for source in requested_sources:
            if source not in sources:
                sources.append(source)
        if iteration >= 2 and "europe_pmc" not in sources:
            sources.append("europe_pmc")
        if "missing_full_text" in failure_modes and "pmc" not in sources:
            sources.append("pmc")

        strategy = "narrow"
        adaptations: list[str] = []
        query_specs: list[tuple[str, str]] = []

        if "no_results" in failure_modes:
            strategy = "broaden"
            term_limit = max(3, 9 - (iteration * 2))
            broad_query = " ".join(core_terms[:term_limit]) or question
            query_specs.append((broad_query, "Remove restrictive wording and search only the core concepts."))
            adaptations.append("Broadened the query after the previous plan returned no usable articles.")
        elif "low_relevance" in failure_modes:
            strategy = "narrow"
            refined = previous_observation.suggested_refined_query or self._query_with_missing_evidence(
                question, previous_observation.missing_evidence
            )
            query_specs.append((refined, "Add the missing concepts identified by the retrieval diagnosis."))
            adaptations.append("Narrowed the search toward concepts missing from the irrelevant result set.")
        elif "conflicting_evidence" in failure_modes:
            strategy = "quality_seek"
            query_specs.append(
                (
                    f"{' '.join(core_terms[:8])} systematic review meta-analysis".strip(),
                    "Seek evidence syntheses that assess conflicting findings.",
                )
            )
            query_specs.append(
                (
                    f"{' '.join(core_terms[:8])} comparative study".strip(),
                    "Seek primary comparative evidence to explain the disagreement.",
                )
            )
            adaptations.append("Split the retry into synthesis and primary-study searches to resolve conflict.")
        elif "low_quality" in failure_modes:
            strategy = "quality_seek"
            quality_query = f"{' '.join(core_terms[:8])} systematic review meta-analysis guideline".strip()
            query_specs.append((quality_query, "Target evidence syntheses and guidelines instead of adding more weak matches."))
            adaptations.append("Added explicit high-quality evidence-type terms.")
        elif previous_observation.missing_evidence:
            strategy = "coverage_split"
            for gap in previous_observation.missing_evidence[:MAX_PLANNED_QUERIES]:
                query_specs.append(
                    (
                        self._query_with_missing_evidence(question, [gap]),
                        f"Target the unresolved evidence gap: {gap}",
                    )
                )
            adaptations.append("Split unresolved evidence gaps into focused searches.")
        else:
            refined = previous_observation.suggested_refined_query or f"{' '.join(core_terms[:8])} review evidence"
            query_specs.append((refined, "Refine the prior broad search toward directly citable evidence."))
            adaptations.append("Refined the prior search using the observer's corrective query.")

        queries = [
            SearchQuery(
                query=query,
                sources=sources,
                filters={"english_only": True},
                reasoning=reason,
            )
            for query, reason in query_specs
            if query.strip()
        ]
        queries = self._make_queries_distinct(queries, history, core_terms, iteration)
        return PlanResult(
            iteration=iteration,
            queries=queries,
            reasoning=f"Adaptive deterministic retry for: {previous_observation.reason}",
            strategy=strategy,
            adaptations=adaptations,
        )

    @staticmethod
    def _query_with_missing_evidence(question: str, missing_evidence: list[str]) -> str:
        core = build_pubmed_query(question).split()[:8]
        gap_terms: list[str] = []
        for gap in missing_evidence:
            gap_terms.extend(re.findall(r"[A-Za-z0-9][A-Za-z0-9/-]*", gap))
        combined = list(dict.fromkeys([*core, *gap_terms[:6]]))
        return " ".join(combined) or question

    @classmethod
    def _repeats_failed_plan(cls, plan: PlanResult, history: list[SearchAttempt]) -> bool:
        if not history:
            return False
        current = {cls._query_signature(query) for query in plan.queries}
        failed_queries = {
            cls._query_signature(query)
            for attempt in history
            if not attempt.observation.sufficient
            for query in attempt.plan.queries
        }
        return bool(current & failed_queries)

    @classmethod
    def _make_queries_distinct(
        cls,
        queries: list[SearchQuery],
        history: list[SearchAttempt],
        core_terms: list[str],
        iteration: int,
    ) -> list[SearchQuery]:
        previous = {
            cls._query_signature(query)
            for attempt in history
            for query in attempt.plan.queries
            if not attempt.observation.sufficient
        }
        distinct: list[SearchQuery] = []
        for query in queries:
            candidate = query
            if cls._query_signature(candidate) in previous:
                unused_terms = [term for term in core_terms if term.lower() not in candidate.query.lower().split()]
                candidate_terms = candidate.query.split()
                if unused_terms:
                    changed_query = f"{candidate.query} {unused_terms[0]}"
                elif len(candidate_terms) > 1:
                    changed_query = " ".join(candidate_terms[:-1])
                else:
                    changed_query = f"{candidate.query} review" if iteration == 2 else f"{candidate.query} primary study"
                candidate = SearchQuery(
                    query=changed_query.strip(),
                    sources=candidate.sources,
                    filters=candidate.filters,
                    reasoning=f"{candidate.reasoning} Changed to avoid repeating a failed search.",
                )
            if cls._query_signature(candidate) not in {cls._query_signature(item) for item in distinct}:
                distinct.append(candidate)
        return distinct

    @staticmethod
    def _query_signature(query: SearchQuery) -> tuple[str, tuple[str, ...]]:
        normalized_query = " ".join(re.findall(r"[a-z0-9]+", query.query.lower()))
        search_sources = {source for source in query.sources if source in SEARCH_SOURCE_NAMES}
        return normalized_query, tuple(sorted(search_sources))
