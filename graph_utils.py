"""
graph_utils.py — Subgroup A: Core Graph & Pathfinding
======================================================
Implements:
  - build_graph(cities, edges)
  - dijkstra(graph, source, destination)
  - k_shortest_paths(graph, source, destination, k)
"""

import heapq
from typing import Dict, List, Optional, Tuple


def build_graph(
    cities: List[str],
    edges: List[Tuple[str, str, int]],
) -> Dict[str, Dict[str, int]]:
    """
    Construct a weighted directed adjacency dictionary.

    Args:
        cities: List of city names (nodes).
        edges:  List of (source, destination, weight) triples.

    Returns:
        A dict-of-dicts: graph[u][v] = weight.

    Example:
        >>> g = build_graph(["A","B","C"], [("A","B",4),("A","C",2)])
        >>> g == {"A": {"B": 4, "C": 2}, "B": {}, "C": {}}
        True
    """
    graph: Dict[str, Dict[str, int]] = {city: {} for city in cities}
    for src, dst, weight in edges:
        if src not in graph:
            graph[src] = {}
        if dst not in graph:
            graph[dst] = {}
        graph[src][dst] = weight
    return graph


def dijkstra(
    graph: Dict[str, Dict[str, int]],
    source: str,
    destination: str,
) -> Tuple[Optional[List[str]], float]:
    """
    Find the shortest path from *source* to *destination* using Dijkstra's
    algorithm on a weighted directed graph.

    Args:
        graph:       Weighted directed adjacency dict.
        source:      Starting node.
        destination: Target node.

    Returns:
        (path, cost) where path is a list of node names and cost is the total
        weight. Returns (None, float('inf')) when no path exists.

    Complexity: O((V + E) log V)
    """
    if source not in graph or destination not in graph:
        return None, float("inf")

    # Min-heap entries: (cumulative_cost, current_node, path_so_far)
    heap: List[Tuple[float, str, List[str]]] = [(0, source, [source])]
    visited: Dict[str, float] = {}

    while heap:
        cost, node, path = heapq.heappop(heap)

        if node in visited:
            continue
        visited[node] = cost

        if node == destination:
            return path, cost

        for neighbour, weight in graph.get(node, {}).items():
            if neighbour not in visited:
                heapq.heappush(heap, (cost + weight, neighbour, path + [neighbour]))

    return None, float("inf")


def k_shortest_paths(
    graph: Dict[str, Dict[str, int]],
    source: str,
    destination: str,
    k: int,
) -> List[Tuple[List[str], float]]:
    """
    Return up to *k* shortest simple paths from *source* to *destination*
    using a modified best-first search (Yen-like spur enumeration).

    Simple paths only — no node is visited twice in a single path.

    Args:
        graph:       Weighted directed adjacency dict.
        source:      Starting node.
        destination: Target node.
        k:           Maximum number of paths to return.

    Returns:
        List of (path, cost) tuples, sorted ascending by cost.
        May contain fewer than k entries if the graph has fewer valid paths.

    Complexity: O(k * V * (V + E) log V)
    """
    if source not in graph or destination not in graph:
        return []

    results: List[Tuple[List[str], float]] = []
    # Heap entries: (cost, path)
    heap: List[Tuple[float, List[str]]] = [(0, [source])]

    while heap and len(results) < k:
        cost, path = heapq.heappop(heap)
        node = path[-1]

        if node == destination:
            results.append((path, cost))
            continue

        for neighbour, weight in graph.get(node, {}).items():
            if neighbour not in path:          # enforce simple-path constraint
                heapq.heappush(heap, (cost + weight, path + [neighbour]))

    return results
