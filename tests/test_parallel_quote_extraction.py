from __future__ import annotations

import threading
import unittest

from research_agent.agent.quote_extraction import (
    ParallelLLMQuoteExtractor,
    index_article_sentences,
)
from research_agent.models import Article


def extraction_articles() -> list[Article]:
    return [
        Article(
            title="Article A",
            source="fixture",
            url="https://example.org/a",
            abstract=(
                "The trial enrolled adults with persistent pain. "
                "Alpha treatment reduced pain scores compared with placebo."
            ),
            doi="10.1000/a",
        ),
        Article(
            title="Article B",
            source="fixture",
            url="https://example.org/b",
            abstract=(
                "Beta therapy improved mobility at twelve weeks. "
                "No serious adverse events were reported."
            ),
            doi="10.1000/b",
        ),
        Article(
            title="Article C",
            source="fixture",
            url="https://example.org/c",
            abstract="Gamma treatment did not change the primary outcome.",
            doi="10.1000/c",
        ),
    ]


class BarrierQuoteLLM:
    def __init__(
        self,
        *,
        barrier: threading.Barrier,
        calls: list[dict],
        lock: threading.Lock,
    ) -> None:
        self.barrier = barrier
        self.calls = calls
        self.lock = lock

    def complete_json(self, *, system: str, user: dict) -> dict:
        article = user["article"]
        with self.lock:
            self.calls.append(
                {
                    "client_id": id(self),
                    "article_id": article["article_id"],
                    "article_title": article["title"],
                    "sentences": article["sentences"],
                    "thread_id": threading.get_ident(),
                    "system": system,
                }
            )
        self.barrier.wait(timeout=2)
        selected_index = 2 if article["title"] == "Article A" else 1
        return {"sentence_index": selected_index}


class SelectiveQuoteLLM:
    def complete_json(self, *, system: str, user: dict) -> dict:
        if user["article"]["title"] == "Article B":
            return {"sentence_index": 999}
        return {"sentence_index": 2}


class ParallelQuoteExtractionTests(unittest.TestCase):
    def test_pysbd_assigns_stable_one_based_sentence_indexes(self) -> None:
        article = Article(
            title="Dose response",
            source="fixture",
            url="https://example.org/dose",
            abstract="Dr. Smith administered 3.5 mg. The measured response improved.",
        )

        sentences = index_article_sentences(article, text_mode="abstract")

        self.assertEqual([sentence.index for sentence in sentences], [1, 2])
        self.assertEqual(sentences[0].text, "Dr. Smith administered 3.5 mg.")
        self.assertEqual(sentences[1].text, "The measured response improved.")
        self.assertTrue(all(sentence.source_section == "abstract" for sentence in sentences))

    def test_top_k_articles_use_independent_llms_in_parallel(self) -> None:
        articles = extraction_articles()
        barrier = threading.Barrier(2)
        calls: list[dict] = []
        lock = threading.Lock()
        extractor = ParallelLLMQuoteExtractor(
            llm_factory=lambda: BarrierQuoteLLM(
                barrier=barrier,
                calls=calls,
                lock=lock,
            )
        )

        result = extractor.extract(
            question="Which treatments improved pain or mobility?",
            articles=articles,
            max_quotes=2,
            text_mode="abstract",
        )

        self.assertEqual(result.method, "parallel_llm_sentence_selection")
        self.assertEqual(result.input_article_keys, [articles[0].key, articles[1].key])
        self.assertEqual(len(calls), 2)
        self.assertEqual(len({call["client_id"] for call in calls}), 2)
        self.assertEqual(len({call["thread_id"] for call in calls}), 2)
        self.assertEqual({call["article_title"] for call in calls}, {"Article A", "Article B"})
        self.assertTrue(all(call["sentences"][0]["index"] == 1 for call in calls))
        self.assertTrue(all("Return only its index" in call["system"] for call in calls))
        self.assertEqual(
            [quote.article.key for quote in result.quotes],
            [articles[0].key, articles[1].key],
        )
        self.assertEqual(
            [quote.quote for quote in result.quotes],
            [
                "Alpha treatment reduced pain scores compared with placebo.",
                "Beta therapy improved mobility at twelve weeks.",
            ],
        )
        self.assertEqual([quote.sentence_index for quote in result.quotes], [2, 1])
        self.assertTrue(
            all(quote.extraction_method == "llm_sentence_index" for quote in result.quotes)
        )

    def test_invalid_index_falls_back_for_only_that_article(self) -> None:
        articles = extraction_articles()[:2]
        extractor = ParallelLLMQuoteExtractor(llm_factory=SelectiveQuoteLLM)

        result = extractor.extract(
            question="Which therapy improved mobility?",
            articles=articles,
            max_quotes=2,
            text_mode="abstract",
        )

        self.assertEqual(result.method, "parallel_llm_with_deterministic_fallback")
        self.assertEqual(set(result.fallback_reasons), {articles[1].key})
        self.assertEqual(result.quotes[0].extraction_method, "llm_sentence_index")
        self.assertEqual(result.quotes[1].extraction_method, "deterministic_fallback")
        self.assertIn("outside 1-2", result.quotes[1].extraction_fallback_reason or "")
        self.assertEqual(
            result.quotes[1].quote,
            "Beta therapy improved mobility at twelve weeks.",
        )


if __name__ == "__main__":
    unittest.main()
