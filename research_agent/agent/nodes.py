from __future__ import annotations

from dataclasses import dataclass, field, replace

from research_agent.agent.act import RetrievalActor
from research_agent.agent.llm import NoopLLMClient
from research_agent.agent.observe import Observer
from research_agent.agent.plan import Planner
from research_agent.agent.quote_extraction import (
    ParallelLLMQuoteExtractor,
    QuoteExtractionResult,
    QuoteExtractor,
)
from research_agent.agent.ranking import (
    ArticleRanker,
    DeterministicArticleRanker,
    RankingResult,
    rank_articles,
)
from research_agent.agent.synthesize import Synthesizer
from research_agent.agent.text_cleanup import trim_reference_section
from research_agent.agent.verify import Verifier
from research_agent.models import (
    Article,
    EvidenceQuote,
    LoopTraceEntry,
    ObserveResult,
    PlanResult,
    ResearchAnswer,
    SearchAttempt,
    SearchQuery,
    SearchSettings,
    VerifyResult,
)


@dataclass
class ResearchState:
    question: str
    per_source_limit: int
    settings: SearchSettings
    max_iterations: int
    iteration: int = 0
    plan: PlanResult | None = None
    new_articles: list[Article] = field(default_factory=list)
    articles: list[Article] = field(default_factory=list)
    previous_article_keys: set[str] = field(default_factory=set)
    retrieval_stats: dict[str, int] = field(default_factory=dict)
    attempts: list[SearchAttempt] = field(default_factory=list)
    observation: ObserveResult | None = None
    decision: str = ""
    ranking_result: RankingResult | None = None
    ranked_articles: list[Article] = field(default_factory=list)
    synthesis_articles: list[Article] = field(default_factory=list)
    quote_extraction_result: QuoteExtractionResult | None = None
    evidence_quotes: list[EvidenceQuote] = field(default_factory=list)
    summary: str = ""
    verification: VerifyResult | None = None
    answer: ResearchAnswer | None = None
    trace: list[LoopTraceEntry] = field(default_factory=list)


def apply_settings_to_plan(plan: PlanResult, settings: SearchSettings) -> PlanResult:
    queries: list[SearchQuery] = []
    for query in plan.queries:
        sources = list(query.sources)
        if settings.text_mode == "full-text" and "pmc" not in sources:
            sources.append("pmc")
        filters = {
            **query.filters,
            **{key: value for key, value in settings.to_dict().items() if value is not None},
        }
        queries.append(replace(query, sources=sources, filters=filters))
    return replace(plan, queries=queries)


def dedupe_articles(articles: list[Article]) -> list[Article]:
    merged: dict[str, Article] = {}
    for article in articles:
        merged.setdefault(article.key, article)
    return list(merged.values())


def article_year(article: Article) -> int | None:
    if not article.year:
        return None
    raw_year = str(article.year).strip()[:4]
    return int(raw_year) if raw_year.isdigit() else None


def filter_articles(articles: list[Article], settings: SearchSettings) -> list[Article]:
    filtered: list[Article] = []
    for article in articles:
        year = article_year(article)
        if settings.year_start is not None and (year is None or year < settings.year_start):
            continue
        if settings.year_end is not None and (year is None or year > settings.year_end):
            continue
        if settings.text_mode == "abstract" and not article.abstract:
            continue
        if settings.text_mode == "full-text" and not article.full_text:
            continue
        filtered.append(article)
    return filtered


def evidence_quality_note(observation: ObserveResult) -> str:
    if observation.higher_quality_evidence:
        return (
            f"Moderate confidence: {observation.relevant_count} relevant articles found, "
            "including higher-quality evidence signals."
        )
    return (
        f"Limited confidence: {observation.relevant_count} relevant articles found, "
        "with limited evidence-quality signals."
    )


class PlanNode:
    def __init__(self, planner: Planner) -> None:
        self.planner = planner

    def __call__(self, state: ResearchState) -> ResearchState:
        state.iteration += 1
        state.plan = self.planner.plan(
            question=state.question,
            iteration=state.iteration,
            previous_observation=state.observation,
            history=state.attempts,
        )
        state.plan = apply_settings_to_plan(state.plan, state.settings)
        state.trace.append(
            LoopTraceEntry(
                step="plan",
                iteration=state.iteration,
                status="ok",
                details=state.plan.to_dict(),
            )
        )
        return state


class RetrieveNode:
    def __init__(self, actor: RetrievalActor) -> None:
        self.actor = actor

    def __call__(self, state: ResearchState) -> ResearchState:
        if state.plan is None:
            raise RuntimeError("RetrieveNode requires a plan.")
        state.previous_article_keys = {article.key for article in state.articles}
        state.new_articles = self.actor.act(state.plan, per_source_limit=state.per_source_limit)
        state.retrieval_stats = {"retrieved_count": len(state.new_articles)}
        state.trace.append(
            LoopTraceEntry(
                step="retrieve",
                iteration=state.iteration,
                status="ok",
                details={"retrieved_count": len(state.new_articles)},
            )
        )
        return state


class NormalizeNode:
    def __call__(self, state: ResearchState) -> ResearchState:
        trimmed_article_count = 0
        removed_reference_characters = 0
        normalized_new_articles: list[Article] = []
        for article in state.new_articles:
            trim_result = trim_reference_section(article.full_text or "")
            if trim_result.removed:
                trimmed_article_count += 1
                removed_reference_characters += trim_result.removed_character_count
                article = replace(article, full_text=trim_result.text)
            normalized_new_articles.append(article)
        state.new_articles = normalized_new_articles

        state.articles = dedupe_articles([*state.articles, *state.new_articles])
        state.articles = filter_articles(state.articles, state.settings)
        state.retrieval_stats.update(
            {
                "new_unique_count": len(
                    {article.key for article in state.articles} - state.previous_article_keys
                ),
                "cumulative_count": len(state.articles),
                "reference_sections_removed": trimmed_article_count,
                "reference_characters_removed": removed_reference_characters,
            }
        )
        state.trace.append(
            LoopTraceEntry(
                step="act",
                iteration=state.iteration,
                status="ok",
                details={
                    **state.retrieval_stats,
                    "new_articles": len(state.new_articles),
                    "filtered_total": len(state.articles),
                    "settings": state.settings.to_dict(),
                },
            )
        )
        return state


class ObserveNode:
    def __init__(self, observer: Observer) -> None:
        self.observer = observer

    def __call__(self, state: ResearchState) -> ResearchState:
        if state.plan is None:
            raise RuntimeError("ObserveNode requires an executed plan.")
        state.observation = self.observer.observe(
            question=state.question,
            articles=state.articles,
            new_articles=state.new_articles,
            plan=state.plan,
            retrieval_stats=state.retrieval_stats,
        )
        state.attempts.append(
            SearchAttempt(
                iteration=state.iteration,
                plan=state.plan,
                observation=state.observation,
                retrieved_count=state.retrieval_stats["retrieved_count"],
                new_unique_count=state.retrieval_stats["new_unique_count"],
                cumulative_count=state.retrieval_stats["cumulative_count"],
                retrieved_article_titles=[article.title for article in state.new_articles[:10]],
            )
        )
        state.trace.append(
            LoopTraceEntry(
                step="observe",
                iteration=state.iteration,
                status="sufficient" if state.observation.sufficient else "insufficient",
                details=state.observation.to_dict(),
            )
        )
        return state


class DecideNode:
    def __call__(self, state: ResearchState) -> ResearchState:
        if state.observation is None:
            raise RuntimeError("DecideNode requires an observation.")
        if state.observation.sufficient:
            state.decision = "finish"
            status = "stop"
            next_step = "Continue to ranking and grounded synthesis."
        elif state.iteration < state.max_iterations:
            state.decision = "replan"
            status = "refine"
            next_step = "Replan from structured retrieval feedback."
        else:
            state.decision = "finish"
            status = "cap_reached"
            next_step = "Continue with limited evidence because the iteration cap was reached."
        state.trace.append(
            LoopTraceEntry(
                step="decide",
                iteration=state.iteration,
                status=status,
                details={
                    "reason": state.observation.reason,
                    "failure_modes": state.observation.failure_modes,
                    "next_step": next_step,
                },
            )
        )
        return state


def route_after_decision(state: ResearchState) -> str:
    return state.decision


class RankNode:
    def __init__(self, ranker: ArticleRanker | None = None) -> None:
        self.ranker = ranker or DeterministicArticleRanker()

    def __call__(self, state: ResearchState) -> ResearchState:
        if state.observation is None:
            raise RuntimeError("RankNode requires an observation.")
        state.ranking_result = self.ranker.rank(
            question=state.question,
            articles=state.articles,
        )
        state.ranked_articles = state.ranking_result.articles
        if state.observation.sufficient:
            state.synthesis_articles = state.ranked_articles
        else:
            relevant_keys = set(state.observation.relevant_article_keys)
            state.synthesis_articles = [
                article for article in state.ranked_articles if article.key in relevant_keys
            ]
        state.trace.append(
            LoopTraceEntry(
                step="rank",
                iteration=state.iteration,
                status="fallback"
                if state.ranking_result.method == "deterministic_fallback"
                else "ok",
                details={
                    "ranked_count": len(state.ranked_articles),
                    "synthesis_count": len(state.synthesis_articles),
                    **state.ranking_result.trace_details(),
                },
            )
        )
        return state


class SelectEvidenceNode:
    def __init__(self, extractor: QuoteExtractor | None = None) -> None:
        self.extractor = extractor or ParallelLLMQuoteExtractor(
            llm_factory=NoopLLMClient
        )

    def __call__(self, state: ResearchState) -> ResearchState:
        state.quote_extraction_result = self.extractor.extract(
            question=state.question,
            articles=state.synthesis_articles,
            max_quotes=state.settings.quote_count,
            text_mode=state.settings.text_mode,
        )
        state.evidence_quotes = state.quote_extraction_result.quotes
        if state.ranking_result is not None:
            state.evidence_quotes = [
                replace(
                    evidence,
                    weighted_rank=state.ranking_result.weighted_ranks.get(evidence.article.key),
                    ranking_method=state.ranking_result.method,
                    component_ranks={
                        label: ranks[evidence.article.key]
                        for label, ranks in state.ranking_result.component_ranks.items()
                        if evidence.article.key in ranks
                    },
                )
                for evidence in state.evidence_quotes
            ]
        state.trace.append(
            LoopTraceEntry(
                step="select_evidence",
                iteration=state.iteration,
                status=(
                    "fallback"
                    if state.quote_extraction_result.fallback_reasons
                    else "ok"
                ),
                details={
                    "requested_article_count": state.settings.quote_count,
                    "quote_count": len(state.evidence_quotes),
                    **state.quote_extraction_result.trace_details(),
                },
            )
        )
        return state


class SynthesizeNode:
    def __init__(self, synthesizer: Synthesizer) -> None:
        self.synthesizer = synthesizer

    def __call__(self, state: ResearchState) -> ResearchState:
        if state.observation is None:
            raise RuntimeError("SynthesizeNode requires an observation.")
        state.summary = self.synthesizer.synthesize(
            question=state.question,
            articles=state.synthesis_articles,
            observation=state.observation,
            evidence_quotes=state.evidence_quotes,
        )
        state.trace.append(
            LoopTraceEntry(
                step="synthesize",
                iteration=state.iteration,
                status="ok",
                details={
                    "article_count": len(state.synthesis_articles),
                    "quote_count": len(state.evidence_quotes),
                    "settings": state.settings.to_dict(),
                },
            )
        )
        return state


class VerifyNode:
    def __init__(self, verifier: Verifier) -> None:
        self.verifier = verifier

    def __call__(self, state: ResearchState) -> ResearchState:
        state.verification = self.verifier.verify(
            answer=state.summary,
            articles=state.synthesis_articles,
            evidence_quotes=state.evidence_quotes,
        )
        state.trace.append(
            LoopTraceEntry(
                step="verify",
                iteration=state.iteration,
                status="passed" if state.verification.passed else "issues_found",
                details=state.verification.to_dict(),
            )
        )
        return state


class FinalizeNode:
    def __call__(self, state: ResearchState) -> ResearchState:
        if state.observation is None or state.verification is None:
            raise RuntimeError("FinalizeNode requires observation and verification results.")
        note = evidence_quality_note(state.observation)
        if not state.observation.sufficient:
            note = (
                "Low confidence: iteration cap reached or evidence remained insufficient. "
                f"{state.observation.reason}"
            )
        state.answer = ResearchAnswer(
            summary=state.summary,
            ranked_evidence=state.evidence_quotes,
            citations=state.synthesis_articles[:10],
            evidence_quality_note=note,
            sufficient=state.observation.sufficient,
            iterations=state.iteration,
            trace=state.trace,
            verification=state.verification,
        )
        return state
