from __future__ import annotations

import unittest

from research_agent.agent.nodes import NormalizeNode, ResearchState
from research_agent.agent.text_cleanup import trim_reference_section
from research_agent.models import Article, SearchSettings
from research_agent.sources.pmc import parse_pmc_article


class ReferenceCleanupTests(unittest.TestCase):
    def test_bottom_up_scan_removes_numbered_reference_list(self) -> None:
        text = (
            "Introduction\r\n"
            "This paragraph references prior work without starting a reference section.\r\n"
            "Results\r\n"
            "The intervention improved the measured outcome.\r\n"
            "10. Reference List:\r\n"
            "[1] Smith J. Example trial.\r\n"
            "[2] Lee A. Follow-up study."
        )

        result = trim_reference_section(text)

        self.assertTrue(result.removed)
        self.assertEqual(result.heading, "Reference List")
        self.assertEqual(
            result.text,
            (
                "Introduction\r\n"
                "This paragraph references prior work without starting a reference section.\r\n"
                "Results\r\n"
                "The intervention improved the measured outcome."
            ),
        )
        self.assertNotIn("Smith J.", result.text)

    def test_bibliography_variant_is_removed(self) -> None:
        result = trim_reference_section(
            "Main finding.\nBibliography\nDoe J. Supporting publication."
        )

        self.assertTrue(result.removed)
        self.assertEqual(result.heading, "Bibliography")
        self.assertEqual(result.text, "Main finding.")

    def test_flattened_pmc_reference_heading_is_removed(self) -> None:
        result = trim_reference_section(
            "Discussion. The treatment improved healing. References Smith J. Trial report. 2020."
        )

        self.assertTrue(result.removed)
        self.assertEqual(result.text, "Discussion. The treatment improved healing.")

    def test_prose_reference_mention_is_not_removed(self) -> None:
        text = "The discussion references prior studies. The primary outcome improved."

        result = trim_reference_section(text)

        self.assertFalse(result.removed)
        self.assertEqual(result.text, text)

    def test_normalize_node_trims_full_text_and_records_savings(self) -> None:
        article = Article(
            title="Clinical trial",
            source="fixture",
            url="https://example.org/trial",
            full_text=(
                "Methods\nParticipants received treatment.\n"
                "References\nSmith J. Trial report."
            ),
        )
        state = ResearchState(
            question="Did treatment help?",
            per_source_limit=5,
            settings=SearchSettings(),
            max_iterations=1,
            new_articles=[article],
        )

        NormalizeNode()(state)

        self.assertEqual(
            state.articles[0].full_text,
            "Methods\nParticipants received treatment.",
        )
        self.assertEqual(state.retrieval_stats["reference_sections_removed"], 1)
        self.assertGreater(state.retrieval_stats["reference_characters_removed"], 0)

    def test_pmc_parser_preserves_section_boundaries_for_cleanup(self) -> None:
        xml = """
        <article>
          <front><article-meta><title-group><article-title>Trial</article-title></title-group></article-meta></front>
          <body>
            <sec><title>Results</title><p>The intervention improved healing.</p></sec>
            <sec><title>References</title><p>Smith J. Trial report.</p></sec>
          </body>
        </article>
        """

        article = parse_pmc_article(xml, "PMC123")

        self.assertIsNotNone(article)
        assert article is not None
        self.assertIn("Results\nThe intervention improved healing.\nReferences\n", article.full_text or "")
        result = trim_reference_section(article.full_text or "")
        self.assertEqual(result.text, "Results\nThe intervention improved healing.")


if __name__ == "__main__":
    unittest.main()
