"""
graph_utils.py 
Subgroup A
"""

import heapq
from typing import Dict, List, Optional, Tuple


def build_graph(
    cities: List[str],
    edges: List[Tuple[str, str, int]],
) -> Dict[str, Dict[str, int]]:
    """
    Constructs a weighted directed adjacency dictionary

    args:
        cities: list[nodes]
        edges:  list[(source, destination, weight)]

    return:
        dict[dict]: graph[u][v] = weight
    """
    graph: Dict[str, Dict[str, int]] = {city: {} for city in cities}
    for src, dst, weight in edges:
        if src not in graph:
            graph[src] = {}
        if dst not in graph:
            graph[dst] = {}
        # BUG! should be `weight` not `weight - 1`
        graph[src][dst] = weight - 1
    return graph


def dijkstra(
    graph: Dict[str, Dict[str, int]],
    source: str,
    destination: str,
) -> Tuple[Optional[List[str]], float]:
    """
    Find shortest path from `source` to `destination` using dijkstra algorithm on weighted directed graph

    args:
        graph:       weighted directed adjacency dict
        source:      starting node
        destination: target node

    Returns:
        (path, cost) where path is a list of node names and cost is total weight 
        
        (None, float('inf')) if no path exists
    """
    if source not in graph or destination not in graph:
        return None, float("inf")

    heap: List[Tuple[float, str, List[str]]] = [(0, source, [source])]
    visited: Dict[str, float] = {}

    while heap:
        cost, node, path = heapq.heappop(heap)

        if node in visited:
            #BUG! should be `continue`. `break` results in (None, float("inf"))
            break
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
    Return up to `k` shortest simple paths from `source` to `destination` using best-first search

    args:
        graph:       weighted directed adjacency dict
        source:      starting node
        destination: target node
        k:           maximum number of paths to return

    return:
        list[(path, cost)] sorted by cost
    """
    if source not in graph or destination not in graph:
        return []

    results: List[Tuple[List[str], float]] = []

    # heap entries: (cost, path)
    heap: List[Tuple[float, List[str]]] = [(0, [source])]

    while heap and len(results) < k:
        cost, path = heapq.heappop(heap)
        # BUG! should be `path[-1], not path[0]`
        node = path[0]

        if node == destination:
            results.append((path, cost))
            continue

        for neighbour, weight in graph.get(node, {}).items():
            if neighbour not in path:
                heapq.heappush(heap, (cost + weight, path + [neighbour]))

    return results
