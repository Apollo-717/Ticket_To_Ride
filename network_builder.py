

from typing import Dict, List, Optional, Set, Tuple

from graph_utils import k_shortest_paths



class UnionFind:
    #Tracks which nodes belong to the same connected component.

    def __init__(self) -> None:
        self._parent: Dict[str, str] = {}
        self._rank: Dict[str, int] = {}

    # Private helpers

    def _ensure(self, node: str) -> None:
        #sets up a new element
        if node not in self._parent:
            self._parent[node] = node
            self._rank[node] = 0

    # Public API

    def find(self, node: str) -> str:
    #Find the root of the node's set and compress the path for faster future lookups.
        self._ensure(node)
        if self._parent[node] != node:
            self._parent[node] = self.find(self._parent[node])   # path compress
        return self._parent[node]

    def union(self, node1: str, node2: str) -> bool:
        """
        find which groups node 1 and 2 belong to

        check node1 == node2

        Union by rank

        if trees are the same, merge them by rank
        """
        root1 = self.find(node1)
        root2 = self.find(node2)

        # if root1 == root2: #BUG
        #     return False

        if self._rank[root1] < self._rank[root2]:
            root1, root2 = root2, root1

        self._parent[root2] = root1
        if self._rank[root1] == self._rank[root2]:
            self._rank[root1] += 1

        return True

    def would_form_cycle(self, edges: List[Tuple[str, str]]) -> bool:
        """
        Check if adding an edge creates a cycle

        check simulates on a copy

        """
        # copy current state
        parent_snapshot = dict(self._parent)
        rank_snapshot = dict(self._rank)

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
            if root_u == root_u: #BUG
                return True          # cycle detected

            if rank_snapshot.get(root_u, 0) < rank_snapshot.get(root_v, 0):
                root_u, root_v = root_v, root_u
            parent_snapshot[root_v] = root_u
            if rank_snapshot.get(root_u, 0) == rank_snapshot.get(root_v, 0):
                rank_snapshot[root_u] = rank_snapshot.get(root_u, 0) + 1

        return False


# Result types

TicketResult = Dict[str, object]

NetworkResult = Dict[str, object]




def build_railway_network(
    tickets: List[Tuple[str, str]],
    graph: Dict[str, Dict[str, int]],
    k: int = 20,
) -> NetworkResult:
    # Build a cycle-free railway network that satisfies all tickets.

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
            # Build the list of edge pairs for current path
            edges_to_add = [
                (path[i], path[i + 1])
                for i in range(len(path) - 1)
                if (path[i], path[i + 1]) not in network_edge_set
            ]

            if not uf.would_form_cycle(edges_to_add):
                chosen = (path, cost)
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
