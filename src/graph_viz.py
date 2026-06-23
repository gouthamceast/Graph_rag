from typing import Dict, Optional
import networkx as nx

COLOR_PALETTE = [
    "lightblue",
    "lightgreen",
    "lightpink",
    "lightgoldenrodyellow",
    "lightgrey",
    "wheat",
    "lightsalmon",
    "lightcyan",
    "lavender",
    "khaki",
]


def graph_to_dot(
    graph: nx.Graph,
    communities: Optional[Dict[int, list]] = None,
    max_nodes: int = 80,
) -> str:
    if graph.number_of_nodes() == 0:
        return "graph G { }"

    if graph.number_of_nodes() > max_nodes:
        nodes = sorted(graph.nodes(), key=lambda node: graph.degree(node), reverse=True)[:max_nodes]
        graph = graph.subgraph(nodes).copy()

    dot_lines = ["graph G {", "  overlap=false", "  splines=true", "  rankdir=LR"]

    for node in graph.nodes():
        if communities is not None:
            comm_id = communities.get(node)
            if comm_id is not None:
                color = COLOR_PALETTE[comm_id % len(COLOR_PALETTE)]
            else:
                color = "lightgrey"
        else:
            color = "lightgrey"

        label = node.replace('"', '\\"')
        dot_lines.append(f'  "{label}" [style=filled, fillcolor={color}, shape=ellipse];')

    for source, target, data in graph.edges(data=True):
        weight = data.get("weight", 1)
        label = str(weight) if weight > 1 else ""
        penwidth = 1 + min(weight, 6) * 0.5
        dot_lines.append(
            f'  "{source}" -- "{target}" [label="{label}", penwidth={penwidth}, color=grey];'
        )

    dot_lines.append("}")
    return "\n".join(dot_lines)
