"""
network_builder.py — Subgroup B: Cycle Detection & Network Builder
===================================================================
Implements:
  - UnionFind class  (find, union, would_form_cycle)
  - build_railway_network(tickets, graph)
"""

from typing import Dict, List, Optional, Set, Tuple

from graph_utils import k_shortest_paths


# ---------------------------------------------------------------------------
# Union-Find (Disjoint Set Union)
# ---------------------------------------------------------------------------

class UnionFind:
    """
    Union-Find data structure with path compression and union-by-rank.

    Tracks which nodes belong to the same connected component so that
    cycle detection on undirected edges is O(α(n)) ≈ O(1) per operation.
    """

    def __init__(self) -> None:
        self._parent: Dict[str, str] = {}
        self._rank: Dict[str, int] = {}

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _ensure(self, node: str) -> None:
        """Lazily initialise a node the first time it is seen."""
        if node not in self._parent:
            self._parent[node] = node
            self._rank[node] = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def find(self, node: str) -> str:
        """
        Return the representative (root) of *node*'s component.

        Uses *path compression* so that future lookups are faster.

        Args:
            node: The node whose root is requested.

        Returns:
            The root representative of the component.
        """
        self._ensure(node)
        if self._parent[node] != node:
            self._parent[node] = self.find(self._parent[node])   # path compress
        return self._parent[node]

    def union(self, node1: str, node2: str) -> bool:
        """
        Merge the components containing *node1* and *node2*.

        Uses *union-by-rank* to keep the tree shallow.

        Args:
            node1: First node.
            node2: Second node.

        Returns:
            True  if the nodes were in different components (merged successfully).
            False if they were already in the same component (cycle detected).
        """
        root1 = self.find(node1)
        root2 = self.find(node2)

        if root1 == root2:
            return False           # already connected → would form a cycle

        # Attach smaller tree under larger tree
        if self._rank[root1] < self._rank[root2]:
            root1, root2 = root2, root1

        self._parent[root2] = root1
        if self._rank[root1] == self._rank[root2]:
            self._rank[root1] += 1

        return True

    def would_form_cycle(self, edges: List[Tuple[str, str]]) -> bool:
        """
        Check whether adding *edges* to the current network would introduce
        a cycle — **without** mutating internal state.

        The check simulates the unions on a *copy* of the parent/rank tables.

        Args:
            edges: List of undirected (u, v) edge pairs to test.

        Returns:
            True  if at least one edge would close a cycle.
            False if all edges can be added safely.
        """
        # Snapshot current state
        parent_snapshot = dict(self._parent)
        rank_snapshot = dict(self._rank)

        # Helper: find on the snapshot (with path compression on the copy)
        def _find(n: str) -> str:
            if n not in parent_snapshot:
                parent_snapshot[n] = n
                rank_snapshot[n] = 0
            while parent_snapshot[n] != n:
                parent_snapshot[n] = parent_snapshot.get(parent_snapshot[n], parent_snapshot[n])
                n = parent_snapshot[n]
            return n

        for u, v in edges:
            root_u = _find(u)
            root_v = _find(v)
            if root_u == root_v:
                return True          # cycle detected in simulation
            # Merge in snapshot
            if rank_snapshot.get(root_u, 0) < rank_snapshot.get(root_v, 0):
                root_u, root_v = root_v, root_u
            parent_snapshot[root_v] = root_u
            if rank_snapshot.get(root_u, 0) == rank_snapshot.get(root_v, 0):
                rank_snapshot[root_u] = rank_snapshot.get(root_u, 0) + 1

        return False


# ---------------------------------------------------------------------------
# Result type alias
# ---------------------------------------------------------------------------

TicketResult = Dict[str, object]   # {"path": [...], "cost": float} | {"error": str}

NetworkResult = Dict[str, object]
# {
#   "ticket_results": {ticket: TicketResult},
#   "total_cost":     float,
#   "network_edges":  List[Tuple[str, str]],
# }


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------

def build_railway_network(
    tickets: List[Tuple[str, str]],
    graph: Dict[str, Dict[str, int]],
    k: int = 20,
) -> NetworkResult:
    """
    Build a cycle-free railway network that satisfies all tickets.

    Algorithm
    ---------
    For each ticket (src, dst) in order:
      1. Retrieve up to *k* shortest simple paths via ``k_shortest_paths``.
      2. Walk candidate paths from cheapest to most expensive.
      3. For each candidate, check whether its edges would create a cycle in
         the current network (``UnionFind.would_form_cycle``).
      4. Accept the first valid path: commit its edges to ``UnionFind`` and
         record the directed edges in ``network_edges``.
      5. If no candidate path is valid, mark the ticket as unresolvable.

    Args:
        tickets: List of (source, destination) pairs to satisfy.
        graph:   Weighted directed adjacency dict.
        k:       Maximum candidate paths per ticket to explore (default 20).

    Returns:
        A dict with keys:
          - ``"ticket_results"``  — per-ticket path & cost (or error string).
          - ``"total_cost"``      — sum of costs for all resolved tickets.
          - ``"network_edges"``   — list of directed (u, v) edges in the final
                                    cycle-free network.
    """
    uf = UnionFind()
    network_edges: List[Tuple[str, str]] = []
    network_edge_set: Set[Tuple[str, str]] = set()
    ticket_results: Dict[Tuple[str, str], TicketResult] = {}
    total_cost: float = 0.0

    for ticket in tickets:
        src, dst = ticket
        candidates = k_shortest_paths(graph, src, dst, k)

        chosen: Optional[Tuple[List[str], float]] = None

        for path, cost in candidates:
            # Build the list of undirected edge pairs for this path
            edges_to_add = [
                (path[i], path[i + 1])
                for i in range(len(path) - 1)
                if (path[i], path[i + 1]) not in network_edge_set
            ]

            # Only edges *not yet* in the network can introduce a cycle
            if not uf.would_form_cycle(edges_to_add):
                chosen = (path, cost)
                # Commit edges
                for u, v in edges_to_add:
                    uf.union(u, v)
                    network_edges.append((u, v))
                    network_edge_set.add((u, v))
                break

        if chosen is not None:
            chosen_path, chosen_cost = chosen
            ticket_results[ticket] = {"path": chosen_path, "cost": chosen_cost}
            total_cost += chosen_cost
        else:
            reason = (
                "no valid path exists"
                if not candidates
                else "all candidate paths would form a cycle"
            )
            ticket_results[ticket] = {"error": reason}

    return {
        "ticket_results": ticket_results,
        "total_cost": total_cost,
        "network_edges": network_edges,
    }
