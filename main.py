"""
main.py — End-to-end driver for the Ticket to Ride path planning system
=======================================================================
Runs the example scenario from the specification and pretty-prints results.
"""

from graph_utils import dijkstra, k_shortest_paths
from network_builder import build_railway_network


# ---------------------------------------------------------------------------
# Example scenario (from spec)
# ---------------------------------------------------------------------------

tickets = [("A", "D"), ("B", "D"), ("A", "C")]

graph = {
    "A": {"B": 1, "C": 4},
    "B": {"C": 2, "D": 5},
    "C": {"D": 1},
    "D": {},
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _fmt_path(nodes: list) -> str:
    return " → ".join(nodes)


def _section(title: str) -> None:
    width = 60
    print(f"\n{'─' * width}")
    print(f"  {title}")
    print(f"{'─' * width}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("\n" + "═" * 60)
    print("   TICKET TO RIDE — Path Planning System")
    print("═" * 60)

    # --- 1. Show the graph ---
    _section("Input Graph (directed, weighted)")
    for src, neighbours in graph.items():
        for dst, w in neighbours.items():
            print(f"   {src} ──[{w}]──▶ {dst}")

    # --- 2. Show tickets ---
    _section("Tickets to fulfil")
    for src, dst in tickets:
        print(f"   {src}  →  {dst}")

    # --- 3. Demonstrate raw Dijkstra for first ticket ---
    _section("Dijkstra demo — shortest path for ticket ('A', 'D')")
    path, cost = dijkstra(graph, "A", "D")
    if path:
        print(f"   Path : {_fmt_path(path)}")
        print(f"   Cost : {cost}")
    else:
        print("   No path found.")

    # --- 4. Demonstrate k shortest paths ---
    _section("3 shortest paths from A to D")
    for i, (p, c) in enumerate(k_shortest_paths(graph, "A", "D", k=3), 1):
        print(f"   [{i}] {_fmt_path(p)}  (cost {c})")

    # --- 5. Build the railway network ---
    _section("Building cycle-free railway network …")
    result = build_railway_network(tickets, graph)

    # --- 6. Per-ticket results ---
    _section("Per-ticket results")
    for ticket, info in result["ticket_results"].items():
        src, dst = ticket
        if "error" in info:
            print(f"   {src} → {dst}  ✗  {info['error']}")
        else:
            print(
                f"   {src} → {dst}  ✓  "
                f"path={_fmt_path(info['path'])}  cost={info['cost']}"
            )

    # --- 7. Network summary ---
    _section("Final railway network edges (cycle-free)")
    for u, v in result["network_edges"]:
        w = graph.get(u, {}).get(v, "?")
        print(f"   {u} ──[{w}]──▶ {v}")

    _section("Total combined cost")
    print(f"   {result['total_cost']}")

    print("\n" + "═" * 60 + "\n")


if __name__ == "__main__":
    main()
