"""Connect solution memories through cheapest greedy one-swap trajectories"""

from dataclasses     import dataclass
from collections     import defaultdict
from itertools       import combinations
from collections.abc import Callable, Iterator, Sequence

import networkx as nx


type Solution = tuple[int, ...]


@dataclass(frozen=True)
class SwapStep:
    source         : int
    target         : int
    removed        : int
    added          : int
    remaining_swaps: int


@dataclass(frozen=True)
class SwapCompletion:
    solutions      : tuple[Solution, ...]
    original_graph : nx.Graph
    completed_graph: nx.Graph
    steps          : tuple[SwapStep, ...]

    @property
    def original_count(self) -> int:
        return self.original_graph.number_of_nodes()


def build_solution_swap_graph(solutions: Sequence[Sequence[int]]) -> nx.Graph:
    """Join distinct p-median solutions that share p - 1 facilities"""

    ordered = [tuple(sorted(solution)) for solution in solutions]
    if not ordered:
        return nx.Graph()

    p = len(ordered[0])

    if not p or any(len(solution) != p or len(set(solution)) != p for solution in ordered):
        raise ValueError("Each solution must select the same positive number of distinct facilities.")

    if len(set(ordered)) != len(ordered):
        raise ValueError("The solution memory must contain distinct solutions.")

    graph             = nx.empty_graph(len(ordered))
    shared_facilities = defaultdict   (list)

    for index, solution in enumerate(ordered):
        for subset in combinations(solution, p - 1):
            graph.add_edges_from(
                (neighbor, index)
                for neighbor in shared_facilities[subset]
            )

            shared_facilities[subset].append(index)

    return graph


def _component_graph(graph: nx.Graph, solutions: Sequence[Solution]) -> nx.Graph:
    components = [sorted(component) for component in nx.connected_components(graph)]
    facilities = [set   (solution ) for solution  in solutions                     ]

    links = nx.empty_graph(len(components))

    for left, right in combinations(range(len(components)), 2):
        distance, source, target = min(
            (
                len(facilities[i] - facilities[j]), i, j
            )
            for i in components[left ]
            for j in components[right]
        )

        links.add_edge(
            left ,
            right,

            weight=distance,
            source=source  ,
            target=target  ,
        )

    return links


def _greedy_path(
    start : Solution,
    target: Solution,
    cost  : Callable[[Solution], float],
) -> Iterator[tuple[Solution, int, int, int]]:
    current, goal = set(start), set(target)

    for remaining in reversed(range(len(current - goal))):
        candidates = []

        for removed in current - goal:
            for added in goal - current:
                solution = tuple(sorted((current - {removed}) | {added}))

                candidates.append(
                    (cost(solution), removed, added, solution)
                )

        _, removed, added, solution = min(candidates)

        yield solution, removed, added, remaining

        current = set(solution)


def complete_swap_memory(
    solutions: Sequence[Sequence[int]    ],
    cost     : Callable[[Solution], float],

    *,

    pairwise: bool = False,
) -> SwapCompletion:
    """Link the closest solutions along an MST or between every pair of components"""

    original = tuple(
        tuple(
            sorted(solution)
        )
        for solution in solutions
    )

    original_graph = build_solution_swap_graph(original)

    if not original:
        raise ValueError("The solution memory is empty.")

    if nx.is_connected(original_graph):
        return SwapCompletion(original, original_graph, original_graph, ())

    completed = list(original)
    indices   = {
        solution : index
        for index, solution in enumerate(original)
    }

    links = _component_graph(original_graph, original)
    if not pairwise:
        links = nx.minimum_spanning_tree(links)

    steps = []
    for _, _, edge in links.edges(data=True):
        source, target = edge["source"], edge["target"]

        for solution, removed, added, remaining in _greedy_path(original[source], original[target], cost):
            if solution not in indices:
                indices[solution] = len(completed)

                completed.append(solution)

            next_index = indices[solution]

            steps.append(
                SwapStep(
                    source    ,
                    next_index,
                    removed   ,
                    added     ,
                    remaining ,
                )
            )

            source = next_index

    return SwapCompletion(
        tuple(completed),
        original_graph  ,

        build_solution_swap_graph(completed), tuple(steps),
    )
