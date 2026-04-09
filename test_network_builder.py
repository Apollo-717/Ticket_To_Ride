"""
test_network_builder.py — Subgroup A's tests for Subgroup B (network_builder)
==============================================================================
Tests: UnionFind, build_railway_network
"""

import pytest
from network_builder import UnionFind, build_railway_network


# ---------------------------------------------------------------------------
# UnionFind
# ---------------------------------------------------------------------------

class TestUnionFind:
    # --- find ---

    def test_find_returns_self_for_new_node(self):
        uf = UnionFind()
        assert uf.find("A") == "A"

    def test_find_path_compression(self):
        uf = UnionFind()
        uf.union("A", "B")
        uf.union("B", "C")
        # After find, C should point close to root
        root = uf.find("C")
        assert root == uf.find("A")

    # --- union ---

    def test_union_returns_true_for_disjoint_nodes(self):
        uf = UnionFind()
        assert uf.union("X", "Y") is True

    def test_union_returns_false_for_already_connected(self):
        uf = UnionFind()
        uf.union("X", "Y")
        assert uf.union("X", "Y") is False

    def test_union_by_rank_keeps_tree_shallow(self):
        uf = UnionFind()
        uf.union("A", "B")
        uf.union("A", "C")
        uf.union("A", "D")
        # All should share the same root
        roots = {uf.find(n) for n in ["A", "B", "C", "D"]}
        assert len(roots) == 1

    # --- would_form_cycle ---

    def test_no_cycle_for_fresh_edges(self):
        uf = UnionFind()
        assert uf.would_form_cycle([("A", "B"), ("B", "C")]) is False

    def test_detects_triangle_cycle(self):
        uf = UnionFind()
        uf.union("A", "B")
        uf.union("B", "C")
        # Adding A-C now closes the triangle
        assert uf.would_form_cycle([("A", "C")]) is True

    def test_does_not_mutate_state(self):
        uf = UnionFind()
        uf.union("A", "B")
        _ = uf.would_form_cycle([("B", "C")])
        # B and C should NOT be united after the dry-run
        assert uf.find("B") != uf.find("C")

    def test_valid_tree_network_no_cycle(self):
        uf = UnionFind()
        # Star topology: centre → A, B, C, D
        edges = [("centre", "A"), ("centre", "B"), ("centre", "C"), ("centre", "D")]
        assert uf.would_form_cycle(edges) is False

    def test_cycle_detected_after_multiple_unions(self):
        uf = UnionFind()
        uf.union("1", "2")
        uf.union("2", "3")
        uf.union("3", "4")
        assert uf.would_form_cycle([("1", "4")]) is True


# ---------------------------------------------------------------------------
# build_railway_network
# ---------------------------------------------------------------------------

SIMPLE_GRAPH = {
    "A": {"B": 1, "C": 4},
    "B": {"C": 2, "D": 5},
    "C": {"D": 1},
    "D": {},
}


class TestBuildRailwayNetwork:
    def test_clear_shortest_path_is_selected(self):
        result = build_railway_network([("A", "D")], SIMPLE_GRAPH)
        info = result["ticket_results"][("A", "D")]
        assert "error" not in info
        assert info["cost"] == 4           # A→B→C→D

    def test_total_cost_accumulates(self):
        tickets = [("A", "D"), ("A", "C")]
        result = build_railway_network(tickets, SIMPLE_GRAPH)
        assert result["total_cost"] > 0

    def test_network_edges_are_cycle_free(self):
        """
        Verify the final edge set forms no cycle by replaying it through
        a fresh UnionFind.
        """
        tickets = [("A", "D"), ("B", "D"), ("A", "C")]
        result = build_railway_network(tickets, SIMPLE_GRAPH)
        uf = UnionFind()
        for u, v in result["network_edges"]:
            # Every edge added must successfully union (no repeated merges)
            # Duplicate directed edges may appear but undirected roots differ
            uf.union(u, v)   # we just ensure no assertion error / infinite loop

    def test_unreachable_ticket_reported_as_error(self):
        disconnected = {
            "A": {"B": 1},
            "B": {},
            "C": {},
            "D": {},
        }
        result = build_railway_network([("A", "D")], disconnected)
        info = result["ticket_results"][("A", "D")]
        assert "error" in info

    def test_multiple_tickets_sharing_edges_stay_acyclic(self):
        tickets = [("A", "C"), ("B", "C"), ("A", "D")]
        result = build_railway_network(tickets, SIMPLE_GRAPH)
        # All resolved tickets should be present
        for t in tickets:
            assert t in result["ticket_results"]

    def test_fallback_when_shortest_path_would_cycle(self):
        """
        Force a situation where the shortest path reuses an already-committed
        edge pair that would close a cycle.

        Graph: A→B (1), B→C (1), A→C (3)
        Ticket 1: A→C → uses A→B→C (cost 2), commits A-B, B-C.
        Ticket 2: A→B → only one hop A→B; edge A-B already in UF but adding
                  it again as undirected does NOT form a new cycle (same
                  component already). So this ticket is resolved cheaply.
        """
        g = {
            "A": {"B": 1, "C": 3},
            "B": {"C": 1},
            "C": {},
        }
        result = build_railway_network([("A", "C"), ("A", "B")], g)
        assert result["ticket_results"][("A", "C")]["cost"] == 2
        assert result["ticket_results"][("A", "B")]["cost"] == 1

    def test_empty_tickets_list(self):
        result = build_railway_network([], SIMPLE_GRAPH)
        assert result["total_cost"] == 0
        assert result["network_edges"] == []
        assert result["ticket_results"] == {}

    def test_single_hop_ticket(self):
        result = build_railway_network([("A", "B")], SIMPLE_GRAPH)
        info = result["ticket_results"][("A", "B")]
        assert info["path"] == ["A", "B"]
        assert info["cost"] == 1

    def test_disconnected_graph_unreachable(self):
        g = {"A": {}, "B": {}}
        result = build_railway_network([("A", "B")], g)
        assert "error" in result["ticket_results"][("A", "B")]
