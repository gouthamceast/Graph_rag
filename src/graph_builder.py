import networkx as nx
import community as community_louvain
from typing import Dict, List
from .models import DocumentChunk

def build_entity_graph(chunks: List[DocumentChunk]):
    G = nx.Graph()
    
    for chunk in chunks:
        entities = [e.name for e in chunk.entities]
        # Create edges between entities appearing in the same chunk
        for i in range(len(entities)):
            for j in range(i + 1, len(entities)):
                u, v = entities[i], entities[j]
                if G.has_edge(u, v):
                    G[u][v]['weight'] += 1
                else:
                    G.add_edge(u, v, weight=1)
    
    if G.number_of_nodes() == 0:
        return G, {}

    # Community Detection
    partition = community_louvain.best_partition(G)
    communities: Dict[int, List[str]] = {}
    for node, comm_id in partition.items():
        communities.setdefault(comm_id, []).append(node)
        
    return G, communities
