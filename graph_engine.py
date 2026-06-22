import spacy
import networkx as nx
from community import community_louvain
from typing import List, Tuple, Dict
from models import Entity, Relationship, DocumentChunk
import re

# graph_rag/src/processor.py
class GraphProcessor:
    def __init__(self):
        try:
            self.nlp = spacy.load("en_core_web_sm")
        except:
            import os
            os.system("python -m spacy download en_core_web_sm")
            self.nlp = spacy.load("en_core_web_sm")
        
        self.graph = nx.Graph()
        self.communities = {}

    def extract_entities(self, text: str) -> List[Tuple[str, str]]:
        doc = self.nlp(text)
        # Extract entities and filter out common noise
        entities = [(ent.text.strip(), ent.label_) for ent in doc.ents 
                    if len(ent.text.strip()) > 1 and ent.label_ in ["PERSON", "ORG", "GPE", "PRODUCT", "EVENT"]]
        return entities

    def build_graph(self, chunks: List[DocumentChunk]):
        for chunk in chunks:
            entities = self.extract_entities(chunk.text)
            unique_entities = list(set([e[0] for e in entities]))
            
            # Add nodes
            for ent_name, ent_label in entities:
                if self.graph.has_node(ent_name):
                    self.graph.nodes[ent_name]['count'] += 1
                else:
                    self.graph.add_node(ent_name, label=ent_label, count=1)
            
            # Add edges (co-occurrence in same chunk)
            for i in range(len(unique_entities)):
                for j in range(i + 1, len(unique_entities)):
                    e1, e2 = unique_entities[i], unique_entities[j]
                    if self.graph.has_edge(e1, e2):
                        self.graph[e1][e2]['weight'] += 1
                        if chunk.text not in self.graph[e1][e2]['context']:
                            self.graph[e1][e2]['context'].append(chunk.text[:200])
                    else:
                        self.graph.add_edge(e1, e2, weight=1, context=[chunk.text[:200]])

        if len(self.graph.nodes) > 0:
            self.communities = community_louvain.best_partition(self.graph)
            nx.set_node_attributes(self.graph, self.communities, "community")

    def get_community_context(self, entity_name: str) -> List[str]:
        if entity_name not in self.graph:
            return []
        
        comm_id = self.communities.get(entity_name)
        community_nodes = [node for node, cid in self.communities.items() if cid == comm_id]
        
        context = []
        for node in community_nodes:
            if node != entity_name:
                context.append(f"{entity_name} is related to {node}")
        
        return context

