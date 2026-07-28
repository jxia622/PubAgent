from __future__ import annotations

from collections.abc import Callable

from research_agent.agent.act import RetrievalActor
from research_agent.agent.nodes import (
    DecideNode,
    FinalizeNode,
    NormalizeNode,
    ObserveNode,
    PlanNode,
    RankNode,
    ResearchState,
    RetrieveNode,
    SelectEvidenceNode,
    SynthesizeNode,
    VerifyNode,
    route_after_decision,
)
from research_agent.agent.observe import Observer
from research_agent.agent.plan import Planner
from research_agent.agent.quote_extraction import QuoteExtractor
from research_agent.agent.ranking import ArticleRanker
from research_agent.agent.synthesize import Synthesizer
from research_agent.agent.verify import Verifier
from research_agent.graph import END, CompiledGraph, StateGraph


NodeCallable = Callable[[ResearchState], ResearchState]

WORKFLOW_NODE_NAMES = (
    "plan",
    "retrieve",
    "normalize",
    "observe",
    "decide",
    "rank",
    "select_evidence",
    "synthesize",
    "verify",
    "finalize",
)


def build_research_graph(
    *,
    planner: Planner,
    actor: RetrievalActor,
    observer: Observer,
    synthesizer: Synthesizer,
    verifier: Verifier,
    quote_extractor: QuoteExtractor | None = None,
    ranker: ArticleRanker | None = None,
    node_overrides: dict[str, NodeCallable] | None = None,
) -> CompiledGraph[ResearchState]:
    nodes: dict[str, NodeCallable] = {
        "plan": PlanNode(planner),
        "retrieve": RetrieveNode(actor),
        "normalize": NormalizeNode(),
        "observe": ObserveNode(observer),
        "decide": DecideNode(),
        "rank": RankNode(ranker),
        "select_evidence": SelectEvidenceNode(quote_extractor),
        "synthesize": SynthesizeNode(synthesizer),
        "verify": VerifyNode(verifier),
        "finalize": FinalizeNode(),
    }
    overrides = node_overrides or {}
    unknown_overrides = set(overrides) - set(nodes)
    if unknown_overrides:
        names = ", ".join(sorted(unknown_overrides))
        raise ValueError(f"Unknown research graph node override(s): {names}")
    nodes.update(overrides)

    graph: StateGraph[ResearchState] = StateGraph()
    for name in WORKFLOW_NODE_NAMES:
        graph.add_node(name, nodes[name])

    graph.set_entry_point("plan")
    graph.add_edge("plan", "retrieve")
    graph.add_edge("retrieve", "normalize")
    graph.add_edge("normalize", "observe")
    graph.add_edge("observe", "decide")
    graph.add_conditional_edges(
        "decide",
        route_after_decision,
        {
            "replan": "plan",
            "finish": "rank",
        },
    )
    graph.add_edge("rank", "select_evidence")
    graph.add_edge("select_evidence", "synthesize")
    graph.add_edge("synthesize", "verify")
    graph.add_edge("verify", "finalize")
    graph.add_edge("finalize", END)
    return graph.compile()
