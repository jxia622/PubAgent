from __future__ import annotations

import re

from research_agent.agent.llm import LLMClient, NoopLLMClient
from research_agent.models import Article, ObserveResult, PlanResult


HIGH_QUALITY_TERMS = {
    "meta-analysis",
    "systematic review",
    "randomized controlled trial",
    "clinical trial",
    "practice guideline",
    "guideline",
    "review",
    "cohort",
    "case-control",
    "consensus",
}
FAILURE_MODES = {
    "no_results",
    "low_relevance",
    "insufficient_coverage",
    "low_quality",
    "conflicting_evidence",
    "missing_full_text",
}


def _tokens(text: str) -> set[str]:
    stopwords = {
        "a",
        "an",
        "and",
        "are",
        "article",
        "articles",
        "be",
        "can",
        "does",
        "evidence",
        "for",
        "from",
        "how",
        "in",
        "is",
        "of",
        "or",
        "paper",
        "papers",
        "research",
        "show",
        "study",
        "studies",
        "the",
        "to",
        "what",
        "whether",
        "why",
        "with",
    }
    return {token for token in re.findall(r"[a-zA-Z0-9]+", text.lower()) if token not in stopwords and len(token) > 1}


class Observer:
    def __init__(self, llm: LLMClient | None = None) -> None:
        self.llm = llm or NoopLLMClient()

    def observe(
        self,
        *,
        question: str,
        articles: list[Article],
        new_articles: list[Article] | None = None,
        plan: PlanResult | None = None,
        retrieval_stats: dict[str, int] | None = None,
    ) -> ObserveResult:
        retrieval_stats = retrieval_stats or {}
        payload = self.llm.complete_json(
            system=(
                "Diagnose the outcome of one scholarly retrieval attempt. Judge whether the cumulative "
                "articles directly answer the research question. "
                "Do not rely on result count alone. Consider topical relevance, quotable evidence, "
                "source quality, and conflict. If evidence is insufficient, identify concrete failure modes, "
                "missing evidence, query corrections, and source changes that a search planner can act on. "
                "Use only these failure modes: no_results, low_relevance, insufficient_coverage, low_quality, "
                "conflicting_evidence, missing_full_text. Source adjustments must use only semantic_scholar, "
                "pubmed, europe_pmc, pmc, or unpaywall."
            ),
            user={
                "question": question,
                "executed_plan": plan.to_dict() if plan else None,
                "retrieval_stats": retrieval_stats,
                "current_attempt_articles": [
                    self._article_brief(article) for article in (new_articles or [])[:10]
                ],
                "cumulative_articles": [self._article_brief(article) for article in articles[:20]],
                "output_schema": {
                    "sufficient": "boolean",
                    "reason": "string",
                    "relevant_count": "integer",
                    "higher_quality_evidence": ["string"],
                    "conflicts": ["string"],
                    "suggested_refined_query": "string or null",
                    "relevant_article_keys": ["string"],
                    "failure_modes": ["allowed failure-mode identifier"],
                    "missing_evidence": ["specific unanswered concept, population, outcome, or evidence type"],
                    "query_adjustments": ["specific instruction for the next query"],
                    "source_adjustments": ["allowed source identifier"],
                },
            },
        )
        if payload and "sufficient" in payload:
            failure_modes = self._string_list(payload.get("failure_modes"))
            conflicts = self._string_list(payload.get("conflicts"))
            if conflicts and "conflicting_evidence" not in failure_modes:
                failure_modes.append("conflicting_evidence")
            failure_modes = [mode for mode in failure_modes if mode in FAILURE_MODES]
            sufficient = self._safe_bool(payload.get("sufficient"))
            if not sufficient and not failure_modes:
                failure_modes = self._infer_failure_modes(articles, retrieval_stats)
            return ObserveResult(
                sufficient=sufficient,
                reason=str(payload.get("reason") or ""),
                relevant_count=self._safe_int(payload.get("relevant_count")),
                higher_quality_evidence=self._string_list(payload.get("higher_quality_evidence")),
                conflicts=conflicts,
                suggested_refined_query=str(payload.get("suggested_refined_query") or "").strip() or None,
                relevant_article_keys=self._string_list(payload.get("relevant_article_keys")),
                failure_modes=[] if sufficient else failure_modes,
                missing_evidence=self._string_list(payload.get("missing_evidence")),
                query_adjustments=self._string_list(payload.get("query_adjustments")),
                source_adjustments=[
                    source
                    for source in self._string_list(payload.get("source_adjustments"))
                    if source in {"semantic_scholar", "pubmed", "europe_pmc", "pmc", "unpaywall"}
                ],
            )
        return self._fallback_observe(question, articles, plan=plan, retrieval_stats=retrieval_stats)

    def _fallback_observe(
        self,
        question: str,
        articles: list[Article],
        *,
        plan: PlanResult | None = None,
        retrieval_stats: dict[str, int] | None = None,
    ) -> ObserveResult:
        retrieval_stats = retrieval_stats or {}
        query_terms = _tokens(question)
        relevant: list[Article] = []
        high_quality: list[str] = []
        for article in articles:
            text = article.evidence_text().lower()
            overlap = len(query_terms & _tokens(text)) / max(len(query_terms), 1)
            direct = self._directly_addresses_question(question, text)
            has_quotable_text = len(_tokens(article.abstract or article.full_text or article.tldr or "")) >= 8
            if overlap >= 0.22 and direct and has_quotable_text:
                relevant.append(article)
                publication_text = " ".join(article.publication_types).lower()
                if any(term in publication_text or term in text[:800] for term in HIGH_QUALITY_TERMS):
                    high_quality.append(article.key)

        sufficient = len(relevant) >= 2
        if not articles:
            reason = "The search returned no articles after filtering, so the query or source coverage was too restrictive."
            failure_modes = ["no_results"]
            missing_evidence = ["Any article directly addressing the question's core concepts."]
            query_adjustments = ["Broaden the query to the fewest distinctive core concepts."]
            source_adjustments = self._untried_search_sources(plan)
        elif not relevant:
            reason = "No retrieved articles directly addressed the key terms in the question."
            failure_modes = ["low_relevance"]
            missing_terms = sorted(query_terms - _tokens(" ".join(article.evidence_text() for article in articles)))
            missing_evidence = [f"Direct evidence covering: {', '.join(missing_terms[:5]) or 'the full research question'}."]
            query_adjustments = ["Add the missing concepts and remove ambiguous terms that attracted off-topic results."]
            source_adjustments = self._untried_search_sources(plan)
        elif not sufficient:
            reason = "Some relevant evidence was retrieved, but it is too sparse for a confident researcher-facing synthesis."
            failure_modes = ["insufficient_coverage"]
            if not high_quality:
                failure_modes.append("low_quality")
            missing_evidence = ["Additional independent studies or an evidence synthesis supporting the relevant finding."]
            query_adjustments = ["Search separately for reviews or primary studies that cover the remaining evidence gap."]
            source_adjustments = self._untried_search_sources(plan)
        else:
            reason = "Retrieved evidence contains multiple relevant articles with quotable abstracts or full text."
            failure_modes = []
            missing_evidence = []
            query_adjustments = []
            source_adjustments = []

        refined = None
        if not sufficient:
            refined = self._refine_query(question, broaden="no_results" in failure_modes)
        return ObserveResult(
            sufficient=sufficient,
            reason=reason,
            relevant_count=len(relevant),
            higher_quality_evidence=high_quality,
            conflicts=[],
            suggested_refined_query=refined,
            relevant_article_keys=[article.key for article in relevant],
            failure_modes=failure_modes,
            missing_evidence=missing_evidence,
            query_adjustments=query_adjustments,
            source_adjustments=source_adjustments,
        )

    @staticmethod
    def _refine_query(question: str, *, broaden: bool = False) -> str:
        terms = [term for term in re.findall(r"[a-zA-Z0-9][a-zA-Z0-9/-]*", question) if term.lower() in _tokens(question)]
        core = " ".join(terms[:6] if broaden else terms[:10]) or question
        if broaden:
            return core
        return f"{core} review evidence"

    @staticmethod
    def _untried_search_sources(plan: PlanResult | None) -> list[str]:
        used = {source for query in plan.queries for source in query.sources} if plan else set()
        return [source for source in ["europe_pmc", "pubmed", "semantic_scholar"] if source not in used]

    @staticmethod
    def _infer_failure_modes(articles: list[Article], retrieval_stats: dict[str, int]) -> list[str]:
        if not articles or retrieval_stats.get("cumulative_count", len(articles)) == 0:
            return ["no_results"]
        return ["low_relevance"]

    @staticmethod
    def _string_list(value: object) -> list[str]:
        if not isinstance(value, list):
            return []
        return [str(item).strip() for item in value if str(item).strip()]

    @staticmethod
    def _safe_int(value: object) -> int:
        try:
            return max(0, int(value or 0))
        except (TypeError, ValueError):
            return 0

    @staticmethod
    def _safe_bool(value: object) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.strip().lower() in {"true", "yes", "1"}
        return bool(value)

    @staticmethod
    def _directly_addresses_question(question: str, text: str) -> bool:
        question_terms = _tokens(question)
        if not question_terms:
            return False
        matched = question_terms & _tokens(text)
        coverage = len(matched) / max(len(question_terms), 1)
        distinctive_terms = {term for term in question_terms if len(term) >= 6}
        distinctive_match = bool(distinctive_terms & matched)
        return coverage >= 0.34 or (coverage >= 0.24 and distinctive_match)

    @staticmethod
    def _article_brief(article: Article) -> dict:
        return {
            "key": article.key,
            "title": article.title,
            "abstract": article.abstract[:1200],
            "publication_types": article.publication_types,
            "year": article.year,
            "pmid": article.pmid,
            "doi": article.doi,
            "citation_count": article.citation_count,
            "tldr": article.tldr,
        }
