from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Generic, TypeVar


START = "__start__"
END = "__end__"

StateT = TypeVar("StateT")
Node = Callable[[StateT], StateT]
Router = Callable[[StateT], str]


class GraphDefinitionError(ValueError):
    pass


class GraphExecutionError(RuntimeError):
    def __init__(self, node_name: str, message: str) -> None:
        super().__init__(f"Graph node '{node_name}' failed: {message}")
        self.node_name = node_name


@dataclass(frozen=True)
class ConditionalEdges(Generic[StateT]):
    router: Router[StateT]
    paths: dict[str, str]


class StateGraph(Generic[StateT]):
    def __init__(self) -> None:
        self._nodes: dict[str, Node[StateT]] = {}
        self._edges: dict[str, str] = {}
        self._conditional_edges: dict[str, ConditionalEdges[StateT]] = {}
        self._entry_point: str | None = None

    def add_node(self, name: str, node: Node[StateT]) -> None:
        if not name or name in {START, END}:
            raise GraphDefinitionError(f"Invalid graph node name: {name!r}")
        if name in self._nodes:
            raise GraphDefinitionError(f"Graph node already exists: {name}")
        self._nodes[name] = node

    def set_entry_point(self, name: str) -> None:
        self._entry_point = name

    def add_edge(self, source: str, target: str) -> None:
        if source in self._edges or source in self._conditional_edges:
            raise GraphDefinitionError(f"Graph node already has outgoing edges: {source}")
        self._edges[source] = target

    def add_conditional_edges(self, source: str, router: Router[StateT], paths: dict[str, str]) -> None:
        if source in self._edges or source in self._conditional_edges:
            raise GraphDefinitionError(f"Graph node already has outgoing edges: {source}")
        if not paths:
            raise GraphDefinitionError("Conditional edges require at least one route.")
        self._conditional_edges[source] = ConditionalEdges(router=router, paths=dict(paths))

    def compile(self) -> CompiledGraph[StateT]:
        self._validate()
        assert self._entry_point is not None
        return CompiledGraph(
            nodes=dict(self._nodes),
            edges=dict(self._edges),
            conditional_edges=dict(self._conditional_edges),
            entry_point=self._entry_point,
        )

    def _validate(self) -> None:
        if self._entry_point not in self._nodes:
            raise GraphDefinitionError("Graph entry point must reference an existing node.")

        valid_targets = {*self._nodes, END}
        for source, target in self._edges.items():
            if source not in self._nodes:
                raise GraphDefinitionError(f"Unknown edge source: {source}")
            if target not in valid_targets:
                raise GraphDefinitionError(f"Unknown edge target: {target}")
        for source, conditional in self._conditional_edges.items():
            if source not in self._nodes:
                raise GraphDefinitionError(f"Unknown conditional edge source: {source}")
            for target in conditional.paths.values():
                if target not in valid_targets:
                    raise GraphDefinitionError(f"Unknown conditional edge target: {target}")

        for name in self._nodes:
            if name not in self._edges and name not in self._conditional_edges:
                raise GraphDefinitionError(f"Graph node has no outgoing edge: {name}")

        reachable: set[str] = set()
        pending = [self._entry_point]
        reaches_end = False
        while pending:
            current = pending.pop()
            if current == END:
                reaches_end = True
                continue
            if current in reachable:
                continue
            reachable.add(current)
            if current in self._edges:
                pending.append(self._edges[current])
            else:
                pending.extend(self._conditional_edges[current].paths.values())

        unreachable = set(self._nodes) - reachable
        if unreachable:
            raise GraphDefinitionError(f"Unreachable graph nodes: {', '.join(sorted(unreachable))}")
        if not reaches_end:
            raise GraphDefinitionError("Graph has no route to END.")


class CompiledGraph(Generic[StateT]):
    def __init__(
        self,
        *,
        nodes: dict[str, Node[StateT]],
        edges: dict[str, str],
        conditional_edges: dict[str, ConditionalEdges[StateT]],
        entry_point: str,
    ) -> None:
        self._nodes = nodes
        self._edges = edges
        self._conditional_edges = conditional_edges
        self._entry_point = entry_point

    def invoke(self, state: StateT, *, max_steps: int = 100) -> StateT:
        if max_steps < 1:
            raise ValueError("max_steps must be at least 1.")
        current = self._entry_point
        steps = 0
        while current != END:
            if steps >= max_steps:
                raise GraphExecutionError(current, f"maximum step count ({max_steps}) exceeded")
            try:
                state = self._nodes[current](state)
            except GraphExecutionError:
                raise
            except Exception as exc:
                raise GraphExecutionError(current, str(exc)) from exc
            steps += 1

            conditional = self._conditional_edges.get(current)
            if conditional is None:
                current = self._edges[current]
                continue
            route = conditional.router(state)
            if route not in conditional.paths:
                raise GraphExecutionError(current, f"router returned unknown path {route!r}")
            current = conditional.paths[route]
        return state

    def topology(self) -> dict:
        edges = [
            {"source": source, "target": target, "condition": None}
            for source, target in self._edges.items()
        ]
        for source, conditional in self._conditional_edges.items():
            edges.extend(
                {"source": source, "target": target, "condition": condition}
                for condition, target in conditional.paths.items()
            )
        return {
            "entry_point": self._entry_point,
            "nodes": list(self._nodes),
            "edges": edges,
        }
