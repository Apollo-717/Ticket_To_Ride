"""
test_graph_utils.py — Subgroup B's tests for Subgroup A (graph_utils)
======================================================================
Tests: build_graph, dijkstra, k_shortest_paths
"""

import pytest
from graph_utils import build_graph, dijkstra, k_shortest_paths


# ---------------------------------------------------------------------------
# build_graph
# ---------------------------------------------------------------------------

class TestBuildGraph:
    def test_basic_construction(self):
        g = build_graph(["A", "B", "C"], [("A", "B", 4), ("A", "C", 2)])
        assert g == {"A": {"B": 4, "C": 2}, "B": {}, "C": {}}

    def test_all_cities_present_even_without_edges(self):
        g = build_graph(["X", "Y", "Z"], [])
        assert set(g.keys()) == {"X", "Y", "Z"}
        assert all(v == {} for v in g.values())

    def test_directed_edges_not_reversed(self):
        g = build_graph(["A", "B"], [("A", "B", 7)])
        assert g["A"]["B"] == 7
        assert "A" not in g["B"]

    def test_nodes_not_in_cities_list_are_auto_added(self):
        """Edges referencing unlisted cities should still be stored."""
        g = build_graph([], [("P", "Q", 3)])
        assert g["P"]["Q"] == 3

    def test_parallel_edges_last_weight_wins(self):
        g = build_graph(["A", "B"], [("A", "B", 1), ("A", "B", 9)])
        assert g["A"]["B"] == 9


# ---------------------------------------------------------------------------
# dijkstra
# ---------------------------------------------------------------------------

class TestDijkstra:
    GRAPH = {
        "A": {"B": 4, "C": 2},
        "B": {"C": 5, "D": 10},
        "C": {"D": 3},
        "D": {},
    }

    def test_shortest_path_direct(self):
        path, cost = dijkstra(self.GRAPH, "A", "C")
        assert path == ["A", "C"]
        assert cost == 2

    def test_shortest_path_multi_hop(self):
        path, cost = dijkstra(self.GRAPH, "A", "D")
        # A→C→D costs 5; A→B→D costs 14
        assert cost == 5
        assert path == ["A", "C", "D"]

    def test_source_equals_destination(self):
        path, cost = dijkstra(self.GRAPH, "A", "A")
        assert path == ["A"]
        assert cost == 0

    def test_unreachable_destination(self):
        path, cost = dijkstra(self.GRAPH, "D", "A")
        assert path is None
        assert cost == float("inf")

    def test_missing_source_node(self):
        path, cost = dijkstra(self.GRAPH, "Z", "A")
        assert path is None
        assert cost == float("inf")

    def test_missing_destination_node(self):
        path, cost = dijkstra(self.GRAPH, "A", "Z")
        assert path is None
        assert cost == float("inf")

    def test_single_node_graph(self):
        path, cost = dijkstra({"X": {}}, "X", "X")
        assert path == ["X"]
        assert cost == 0

    def test_disconnected_graph(self):
        g = {"A": {}, "B": {}}
        path, cost = dijkstra(g, "A", "B")
        assert path is None


# ---------------------------------------------------------------------------
# k_shortest_paths
# ---------------------------------------------------------------------------

class TestKShortestPaths:
    GRAPH = {
        "A": {"B": 1, "C": 4},
        "B": {"C": 2, "D": 5},
        "C": {"D": 1},
        "D": {},
    }

    def test_returns_at_most_k_paths(self):
        paths = k_shortest_paths(self.GRAPH, "A", "D", k=3)
        assert len(paths) <= 3

    def test_first_path_is_cheapest(self):
        paths = k_shortest_paths(self.GRAPH, "A", "D", k=5)
        assert len(paths) >= 1
        costs = [c for _, c in paths]
        assert costs == sorted(costs)

    def test_known_shortest_path(self):
        paths = k_shortest_paths(self.GRAPH, "A", "D", k=1)
        assert len(paths) == 1
        path, cost = paths[0]
        # A→B→C→D = 1+2+1 = 4
        assert cost == 4
        assert path == ["A", "B", "C", "D"]

    def test_no_path_returns_empty(self):
        paths = k_shortest_paths(self.GRAPH, "D", "A", k=5)
        assert paths == []

    def test_missing_source(self):
        paths = k_shortest_paths(self.GRAPH, "Z", "D", k=3)
        assert paths == []

    def test_missing_destination(self):
        paths = k_shortest_paths(self.GRAPH, "A", "Z", k=3)
        assert paths == []

    def test_paths_are_simple_no_repeated_nodes(self):
        paths = k_shortest_paths(self.GRAPH, "A", "D", k=10)
        for path, _ in paths:
            assert len(path) == len(set(path)), f"Path {path} has repeated nodes"

    def test_k_equals_zero_returns_empty(self):
        paths = k_shortest_paths(self.GRAPH, "A", "D", k=0)
        assert paths == []

    def test_disconnected_graph(self):
        g = {"A": {}, "B": {}}
        paths = k_shortest_paths(g, "A", "B", k=5)
        assert paths == []
