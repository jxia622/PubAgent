from __future__ import annotations

import threading
import unittest

from research_agent.agent.nodes import RankNode, ResearchState, SelectEvidenceNode
from research_agent.agent.ranking import (
    COMPONENT_WEIGHTS,
    ParallelLLMArticleRanker,
    rank_articles,
)
from research_agent.models import Article, ObserveResult, SearchSettings


def ranking_articles() -> list[Article]:
    return [
        Article(
            title="Article A",
            source="fixture",
            url="https://example.org/a",
            abstract="Alpha beta gamma intervention directly improves the measured patient outcome.",
            doi="10.1000/a",
            publication_types=["Journal Article"],
            year="2022",
        ),
        Article(
            title="Article B",
            source="fixture",
            url="https://example.org/b",
            abstract="Alpha beta intervention evidence discusses the measured patient outcome.",
            doi="10.1000/b",
            publication_types=["Systematic Review"],
            year="2023",
        ),
        Article(
            title="Article C",
            source="fixture",
            url="https://example.org/c",
            abstract="Alpha intervention evidence reports a patient outcome with methodological detail.",
            doi="10.1000/c",
            publication_types=["Meta-Analysis"],
            year="2024",
        ),
    ]


class BarrierRankingLLM:
    def __init__(
        self,
        *,
        ranking: list[str],
        barrier: threading.Barrier,
        recorded_calls: list[dict],
        lock: threading.Lock,
    ) -> None:
        self.ranking = ranking
        self.barrier = barrier
        self.recorded_calls = recorded_calls
        self.lock = lock

    def complete_json(self, *, system: str, user: dict) -> dict:
        with self.lock:
            self.recorded_calls.append(
                {
                    "criterion": user["criterion"],
                    "input_order": [article["article_id"] for article in user["articles"]],
                    "article_fields": set(user["articles"][0]),
                    "thread_id": threading.get_ident(),
                }
            )
        self.barrier.wait(timeout=2)
        return {"ranked_article_ids": self.ranking}


class StaticRankingLLM:
    def __init__(self, ranking: list[str] | None) -> None:
        self.ranking = ranking

    def complete_json(self, *, system: str, user: dict) -> dict | None:
        if self.ranking is None:
            return None
        return {"ranked_article_ids": self.ranking}


class ParallelRankingTests(unittest.TestCase):
    def test_four_rankers_run_concurrently_shuffle_inputs_and_apply_weights(self) -> None:
        articles = ranking_articles()
        keys = [article.key for article in articles]
        relevance_order = keys
        quality_order = list(reversed(keys))
        barrier = threading.Barrier(4)
        calls: list[dict] = []
        lock = threading.Lock()
        clients = [
            BarrierRankingLLM(
                ranking=ranking,
                barrier=barrier,
                recorded_calls=calls,
                lock=lock,
            )
            for ranking in [relevance_order, relevance_order, quality_order, quality_order]
        ]
        ranker = ParallelLLMArticleRanker(
            relevance_llms=(clients[0], clients[1]),
            quality_llms=(clients[2], clients[3]),
            shuffle_seed=7,
        )

        result = ranker.rank(question="alpha beta gamma patient outcome", articles=articles)

        self.assertEqual(result.method, "parallel_llm_ensemble")
        self.assertEqual([article.key for article in result.articles], keys)
        self.assertEqual(len(calls), 4)
        self.assertEqual({call["criterion"] for call in calls}, {"relevance", "quality"})
        self.assertEqual(len({call["thread_id"] for call in calls}), 4)
        self.assertTrue(all(set(call["input_order"]) == set(keys) for call in calls))
        self.assertGreaterEqual(len({tuple(call["input_order"]) for call in calls}), 2)
        relevance_calls = [call for call in calls if call["criterion"] == "relevance"]
        quality_calls = [call for call in calls if call["criterion"] == "quality"]
        self.assertTrue(all("publication_types" not in call["article_fields"] for call in relevance_calls))
        self.assertTrue(all("publication_types" in call["article_fields"] for call in quality_calls))

        self.assertEqual(
            COMPONENT_WEIGHTS,
            {
                "relevance_1": 0.35,
                "relevance_2": 0.35,
                "quality_1": 0.15,
                "quality_2": 0.15,
            },
        )
        self.assertAlmostEqual(result.weighted_ranks[keys[0]], 1.6)
        self.assertAlmostEqual(result.weighted_ranks[keys[1]], 2.0)
        self.assertAlmostEqual(result.weighted_ranks[keys[2]], 2.4)

        state = ResearchState(
            question="alpha beta gamma patient outcome",
            per_source_limit=5,
            settings=SearchSettings(),
            max_iterations=1,
            iteration=1,
            articles=articles,
            observation=ObserveResult(
                sufficient=True,
                reason="Enough evidence.",
                relevant_count=3,
            ),
        )
        RankNode(ranker)(state)
        SelectEvidenceNode()(state)
        self.assertEqual(
            [quote.article.key for quote in state.evidence_quotes],
            [article.key for article in state.ranked_articles],
        )
        self.assertEqual(state.evidence_quotes[0].weighted_rank, 1.6)
        self.assertEqual(state.evidence_quotes[0].ranking_method, "parallel_llm_ensemble")
        self.assertEqual(set(state.evidence_quotes[0].component_ranks), set(COMPONENT_WEIGHTS))

    def test_any_missing_llm_ranking_uses_deterministic_fallback(self) -> None:
        articles = ranking_articles()
        keys = [article.key for article in articles]
        ranker = ParallelLLMArticleRanker(
            relevance_llms=(
                StaticRankingLLM(keys),
                StaticRankingLLM(keys),
            ),
            quality_llms=(
                StaticRankingLLM(list(reversed(keys))),
                StaticRankingLLM(None),
            ),
            shuffle_seed=3,
        )

        result = ranker.rank(question="alpha beta gamma patient outcome", articles=articles)

        self.assertEqual(result.method, "deterministic_fallback")
        self.assertIn("quality_2", result.fallback_reason or "")
        self.assertEqual(
            [article.key for article in result.articles],
            [article.key for article in rank_articles("alpha beta gamma patient outcome", articles)],
        )
        self.assertEqual(result.component_ranks, {})


if __name__ == "__main__":
    unittest.main()
