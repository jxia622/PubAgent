from __future__ import annotations

from research_agent.agent.act import RetrievalActor
from research_agent.agent.llm import default_llm_client
from research_agent.agent.nodes import (
    ResearchState,
    apply_settings_to_plan,
    article_year,
    dedupe_articles,
    evidence_quality_note,
    filter_articles,
    rank_articles,
)
from research_agent.agent.observe import Observer
from research_agent.agent.plan import Planner
from research_agent.agent.quote_extraction import ParallelLLMQuoteExtractor, QuoteExtractor
from research_agent.agent.ranking import ArticleRanker, ParallelLLMArticleRanker
from research_agent.agent.synthesize import Synthesizer
from research_agent.agent.verify import Verifier
from research_agent.agent.workflow import NodeCallable, build_research_graph
from research_agent.models import Article, ObserveResult, PlanResult, ResearchAnswer, SearchSettings


class ResearchAgent:
    """Public facade over the compiled research workflow graph."""

    def __init__(
        self,
        *,
        planner: Planner | None = None,
        actor: RetrievalActor | None = None,
        observer: Observer | None = None,
        ranker: ArticleRanker | None = None,
        quote_extractor: QuoteExtractor | None = None,
        synthesizer: Synthesizer | None = None,
        verifier: Verifier | None = None,
        max_iterations: int = 3,
        node_overrides: dict[str, NodeCallable] | None = None,
    ) -> None:
        if max_iterations < 1:
            raise ValueError("max_iterations must be at least 1.")
        self.planner = planner or Planner()
        self.actor = actor or RetrievalActor()
        self.observer = observer or Observer()
        self.ranker = ranker or ParallelLLMArticleRanker.from_client(self.planner.llm)
        self.quote_extractor = quote_extractor or ParallelLLMQuoteExtractor(
            llm_factory=default_llm_client
        )
        self.synthesizer = synthesizer or Synthesizer()
        self.verifier = verifier or Verifier()
        self.max_iterations = max_iterations
        self.graph = build_research_graph(
            planner=self.planner,
            actor=self.actor,
            observer=self.observer,
            ranker=self.ranker,
            quote_extractor=self.quote_extractor,
            synthesizer=self.synthesizer,
            verifier=self.verifier,
            node_overrides=node_overrides,
        )

    def run(
        self,
        question: str,
        *,
        per_source_limit: int = 20,
        settings: SearchSettings | None = None,
    ) -> ResearchAnswer:
        if per_source_limit < 1:
            raise ValueError("per_source_limit must be at least 1.")
        initial_state = ResearchState(
            question=question,
            per_source_limit=per_source_limit,
            settings=settings or SearchSettings(),
            max_iterations=self.max_iterations,
        )
        final_state = self.graph.invoke(
            initial_state,
            max_steps=(self.max_iterations * 5) + 10,
        )
        if final_state.answer is None:
            raise RuntimeError("Research graph reached END without producing an answer.")
        return final_state.answer

    @staticmethod
    def _dedupe(articles: list[Article]) -> list[Article]:
        return dedupe_articles(articles)

    @staticmethod
    def _apply_settings_to_plan(plan: PlanResult, settings: SearchSettings) -> PlanResult:
        return apply_settings_to_plan(plan, settings)

    @staticmethod
    def _filter_articles(articles: list[Article], settings: SearchSettings) -> list[Article]:
        return filter_articles(articles, settings)

    @staticmethod
    def _article_year(article: Article) -> int | None:
        return article_year(article)

    @staticmethod
    def _rank(question: str, articles: list[Article]) -> list[Article]:
        return rank_articles(question, articles)

    @staticmethod
    def _evidence_quality_note(observation: ObserveResult) -> str:
        return evidence_quality_note(observation)


LiteratureSearchAgent = ResearchAgent
