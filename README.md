# PubAgent - grounded literature retrieval, zero fabricated citations

PubAgent is a standalone, live literature-search assistant for researchers who need citable evidence. It runs an agent loop:

```text
PLAN -> ACT -> OBSERVE -> DECIDE -> SYNTHESIZE -> VERIFY -> ANSWER
```

It is not a persistent local RAG system and does not build a vector database. It searches public scholarly APIs, ranks retrieved articles, extracts short exact quotations, and returns a concise summary plus quote-backed sources.

## Demo

![PubAgent CLI demo](docs/pubagent_demo.gif)

## System Design

![PubAgent system architecture](docs/pubagent_architecture.svg)

PubAgent uses a feedback-driven retrieval loop. The planner creates an initial search strategy, deterministic source clients execute it, and the observer returns a structured diagnosis containing retrieval counts, failure modes, missing evidence, and recommended query/source changes. If the evidence is insufficient, the next planner call receives the full attempt history and must produce a changed plan; an unchanged failed plan is rejected by a deterministic guard.

```text
START -> PLAN -> RETRIEVE -> NORMALIZE -> OBSERVE -> DECIDE
           ^                                      |
           |------------ replan ------------------|
                                                  |
                                                finish
                                                  |
                                                  v
END <- FINALIZE <- VERIFY <- SYNTHESIZE <- SELECT EVIDENCE <- RANK
```

Planning and diagnosis can use an optional LLM, with deterministic adaptive fallbacks when no model is configured. API retrieval, reference-list removal, caching, filtering, deduplication, retry control, PySBD sentence indexing, weighted rank aggregation, and the non-repeat guard are deterministic. Article ranking uses the parallel LLM ensemble described below. Quote selection uses one parallel LLM call per top-K article. Ranking and quote selection both retain deterministic fallbacks. Summary synthesis and semantic verification can also use the configured LLM, but remain constrained to retrieved evidence and have deterministic fallbacks.

The workflow is implemented as a compiled typed state graph, not as a sequential loop inside `ResearchAgent.run()`. Every node receives and returns `ResearchState`. The graph validates its topology during construction, routes `decide -> plan` when more evidence is needed, and has a maximum execution-step guard for cyclic workflows.

Current node contracts:

| Node | Primary state output |
| --- | --- |
| `plan` | `plan`, incremented `iteration` |
| `retrieve` | `new_articles`, raw retrieval count |
| `normalize` | reference-trimmed, filtered, deduplicated `articles` and retrieval statistics |
| `observe` | `observation`, appended `attempts` history |
| `decide` | `decision` route: `replan` or `finish` |
| `rank` | `ranking_result`, `ranked_articles`, `synthesis_articles` |
| `select_evidence` | `quote_extraction_result`, `evidence_quotes` |
| `synthesize` | `summary` |
| `verify` | `verification` |
| `finalize` | final `answer` |

The graph can be inspected with `agent.graph.topology()`. A node can be replaced without changing the workflow:

```python
agent = ResearchAgent(
    node_overrides={
        "rank": llm_rank_node,
    }
)
```

The replacement must accept a `ResearchState` and return the updated state. This remains the extension point for changing ranking, evidence selection, or other stages without changing graph routing.

## Parallel LLM Ranking

The production `rank` node runs four independent ranking calls concurrently:

- two relevance rankings
- two evidence-quality rankings

Each call receives the same articles in an independently shuffled order to reduce preference for documents appearing earlier in the context. Each model must return every article ID exactly once. The final weighted rank is calculated deterministically:

```text
weighted rank =
    0.35 * relevance rank 1
  + 0.35 * relevance rank 2
  + 0.15 * quality rank 1
  + 0.15 * quality rank 2
```

Lower weighted rank is better. Relevance therefore contributes 70% and evidence quality contributes 30%. Quote extraction preserves this article order, and JSON evidence records include the weighted rank, component ranks, and ranking method.

The ensemble is deliberately all-or-nothing: if any of the four calls is unavailable, malformed, incomplete, or duplicates an article ID, the node uses the original deterministic lexical/quality/citation/recency ranking for the complete result set.

## Parallel LLM Quote Extraction

The user’s quote count is the extraction `K`. The `select_evidence` node takes only the first `K` articles from the ranked result and processes them concurrently:

1. During normalization, deterministic code scans full text from bottom to top for reference-section headings and removes that heading and everything after it.
2. PySBD splits each trimmed article into sentences.
3. The node assigns stable, 1-based indexes to those sentences.
4. A fresh LLM client receives the question and indexed sentences for exactly one article.
5. The LLM returns one `sentence_index`, not generated quotation text.
6. Deterministic code validates the index and copies the selected sentence from the local article text.

All top-K article calls run in parallel. Results are restored to ranked article order after the calls complete. If one call is unavailable or returns an invalid index, only that article uses the deterministic lexical sentence selector; successful LLM selections for the other articles remain intact.

Reference detection recognizes common headings such as `References`, `Reference List`, `Bibliography`, `Works Cited`, and `Literature Cited`. The graph trace records how many sections and characters were removed. For `any` text mode, extraction uses full text when available, then falls back to the abstract, TLDR, or title. JSON evidence records include the extraction method, selected sentence index, sentence count, and any per-article fallback reason. Returned quote windows remain limited to 25 words.

The key idea is grounding. PubAgent does not answer from memory or from a private vector database. It returns a provenance trace with ranked quotes, source metadata, and verification status so users can see where each piece of evidence came from.


## What It Returns

- `summary`: a cautious answer synthesized only from retrieved evidence.
- `ranked_evidence`: ranked short exact excerpts from articles, each with article metadata and a full article or landing-page link.
- `citations`: source records with title, authors, journal, year, PMID/PMCID/DOI, and URL when available.
- `evidence_quality_note`: confidence and sufficiency note.
- `trace`: plan/act/observe/decide/synthesize/verify steps for debugging.
- `verification`: grounding checks, including whether selected quotes appear in retrieved source text.

Quotes are intentionally short excerpts so the output is useful for source triage without reproducing long copyrighted passages. Researchers should open and verify the full article before citing it in a manuscript.

The default terminal view shows a progress bar while retrieval is running. Ranked quoted evidence is quote-only for readability; source records are listed afterward as `[1]`, `[2]`, etc., matching the evidence rank numbers. Most modern terminals make the raw source URLs clickable. Named hidden hyperlinks are not consistently supported across Terminal, iTerm2, VS Code, and web consoles, so the CLI prints plain URLs for reliability.

## Sources

- Semantic Scholar for broad scholarly search and citation signals.
- PubMed/MEDLINE through NCBI E-utilities.
- Europe PMC as a biomedical/life-science fallback.
- PubMed Central full text when a PMCID is available.
- Unpaywall links when `UNPAYWALL_EMAIL` is configured and a DOI is available.

The current public-source mix is strongest for biomedical and life-science questions, with broader academic coverage coming from Semantic Scholar.

## Install

Requires Python 3.9 or newer.

```bash
git clone https://github.com/jxia622/PubAgent.git
cd PubAgent
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Optional editable install, which creates a `pubagent` command:

```bash
python -m pip install --upgrade pip
pip install -e .
```

## Run PubAgent

```bash
./PubAgent
```

If you installed it with `pip install -e .`, run:

```bash
pubagent
```

PubAgent opens an interactive session. Ask questions directly inside the app:

```text
research> What evidence supports AI for protein structure prediction?
```

Keep asking questions until you are done, then exit:

```text
research> /exit
```

## Save Results

Inside PubAgent:

```text
/save-last exports/protein_search.txt --format txt
/save-session exports/session.json
```

Friendly aliases also work:

```text
save current
save session
```

Interactive launch prints the PubAgent banner and asks whether you want to configure an AI provider. You can choose OpenAI, Claude, or skip and use deterministic fallback. Public literature API keys are optional at startup.

## Search Settings

In interactive mode, type:

```text
settings
```

That opens a small settings menu. The settings are saved to `storage/settings.json` and automatically apply to later searches, so you do not need to repeat them in every question.

Settings available:

- year range, such as `2009-2011`
- after-year filter, such as `2018 or later`
- text mode: `any`, `abstract`, or `full-text`
- number of top-ranked articles (`K`) to process for quote extraction

Year settings are validated against a practical publication range of 1800 through the next calendar year. Quote count is limited to 1-20 so terminal output stays readable.

API keys are also available from the settings menu:

```text
api keys
```

You can configure:

- OpenAI API key
- Claude API key
- NCBI email and optional NCBI API key
- Semantic Scholar API key
- Unpaywall email

Keys are saved locally in `storage/api_keys.json` and applied to future searches. PubMed, Semantic Scholar, and Unpaywall keys are optional; PubAgent runs without them.

Shortcut commands also work:

```text
/set years 2009 2011
/set after 2018
/set text abstract
/set text full-text
/set quotes 5
/reset-settings
```

For one-shot runs, the same settings can be passed as flags:

```bash
python3 -m research_agent.main "your question" --year-range 2009 2011 --text-mode abstract --quotes 5
python3 -m research_agent.main "your question" --after-year 2018 --text-mode full-text
```

The one-shot module form is mainly for scripting and JSON export. Normal use should stay inside PubAgent.

## Optional Keys

No paid keys are required for tests. Optional keys can improve live runs:

```bash
export NCBI_EMAIL="you@example.com"
export NCBI_API_KEY="optional_free_ncbi_key"
export SEMANTIC_SCHOLAR_API_KEY="optional_semantic_scholar_key"
export UNPAYWALL_EMAIL="you@example.com"
```

Optional LLM planner/observer/ranker/quote-selector/synthesizer/verifier:

```bash
export OPENAI_API_KEY="optional_openai_key"
export OPENAI_MODEL="gpt-4.1-mini"
```

or:

```bash
export ANTHROPIC_API_KEY="optional_anthropic_key"
export ANTHROPIC_MODEL="claude-3-5-sonnet-latest"
export RESEARCH_AGENT_LLM_PROVIDER="anthropic"
```

If no LLM key is configured, deterministic fallback logic is used.

## Test

```bash
python3 -m unittest discover -s tests
python3 -m compileall research_agent tests
```
