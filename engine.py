import spacy
import networkx as nx
import community as community_louvain
from rank_bm25 import BM25Okapi
import numpy as np
from typing import List, Dict, Any, Tuple
from models import Entity, Relationship, DocumentChunk, GraphData
import re
from collections import Counter
from sklearn.metrics.pairwise import cosine_similarity

class GraphRAGEngine:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        try:
            self.nlp = spacy.load("en_core_web_sm")
        except:
            # Fallback if download failed in terminal
            import os
            os.system("python -m spacy download en_core_web_sm")
            self.nlp = spacy.load("en_core_web_sm")
            
        from sentence_transformers import SentenceTransformer
        self.embedder = SentenceTransformer(model_name)
        self.graph = nx.Graph()
        self.chunks: List[DocumentChunk] = []
        self.bm25 = None
        self.chunk_embeddings = None
        self.communities = {} # community_id -> list of nodes
        self.node_to_community = {}
        
    def process_documents(self, texts: List[str]):
        """Process documents into chunks and extract entities/relationships."""
        self.chunks = []
        self.graph = nx.Graph()
        
        all_entities = []
        
        for i, text in enumerate(texts):
            # Simple chunking by paragraph or fixed length
            text_chunks = [t.strip() for t in re.split(r'\n\n+', text) if len(t.strip()) > 50]
            
            for j, chunk_text in enumerate(text_chunks):
                chunk_id = f"doc_{i}_chunk_{j}"
                chunk = DocumentChunk(id=chunk_id, text=chunk_text, metadata={"source": f"doc_{i}"})
                self.chunks.append(chunk)
                
                # Extract entities
                doc = self.nlp(chunk_text)
                current_chunk_entities = []
                for ent in doc.ents:
                    if ent.label_ in ["PERSON", "ORG", "GPE", "PRODUCT", "EVENT", "FAC"]:
                        name = ent.text.strip().lower()
                        all_entities.append((name, ent.label_))
                        current_chunk_entities.append(name)
                        
                        if self.graph.has_node(name):
                            self.graph.nodes[name]['occurences'] += 1
                        else:
                            self.graph.add_node(name, label=ent.label_, occurences=1)
                
                # Create relationships (co-occurrence within chunk)
                unique_entities = list(set(current_chunk_entities))
                for idx, src in enumerate(unique_entities):
                    for target in unique_entities[idx+1:]:
                        if self.graph.has_edge(src, target):
                            self.graph[src][target]['weight'] += 1
                            if chunk_text not in self.graph[src][target]['context']:
                                self.graph[src][target]['context'].append(chunk_text)
                        else:
                            self.graph.add_edge(src, target, weight=1, context=[chunk_text])

        # Initialize Retrieval
        self._init_retrieval()
        # Initialize Communities
        self._partition_communities()

    def _init_retrieval(self):
        if not self.chunks:
            return
        
        tokenized_corpus = [doc.text.lower().split() for doc in self.chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)
        
        texts = [chunk.text for chunk in self.chunks]
        self.chunk_embeddings = self.embedder.encode(texts)

    def _partition_communities(self):
        if len(self.graph.nodes) < 2:
            return
        
        # Louvain community detection
        partition = community_louvain.best_partition(self.graph)
        self.node_to_community = partition
        
        self.communities = {}
        for node, community_id in partition.items():
            if community_id not in self.communities:
                self.communities[community_id] = []
            self.communities[community_id].append(node)

    def get_hybrid_search_results(self, query: str, top_k: int = 5) -> List[DocumentChunk]:
        """BM25 + Semantic Search"""
        if not self.chunks:
            return []
            
        # BM25 scores
        query_tokens = query.lower().split()
        bm25_scores = self.bm25.get_scores(query_tokens)
        
        # Semantic scores
        query_embedding = self.embedder.encode([query])
        semantic_scores = cosine_similarity(query_embedding, self.chunk_embeddings)[0]
        
        # Combined score (normalized)
        bm25_norm = (bm25_scores - np.min(bm25_scores)) / (np.max(bm25_scores) - np.min(bm25_scores) + 1e-9)
        semantic_norm = (semantic_scores - np.min(semantic_scores)) / (np.max(semantic_scores) - np.min(semantic_scores) + 1e-9)
        
        combined_scores = 0.4 * bm25_norm + 0.6 * semantic_norm
        top_indices = np.argsort(combined_scores)[::-1][:top_k]
        
        return [self.chunks[i] for i in top_indices]

    def query_graph_communities(self, query: str, top_k_communities: int = 2) -> List[Dict[str, Any]]:
        """Semantic match against community descriptions/entities."""
        if not self.communities:
            return []
            
        community_summaries = []
        community_ids = list(self.communities.keys())
        
        for comm_id in community_ids:
            nodes = self.communities[comm_id]
            # Simple summary: list of top entities
            summary = f"Community {comm_id} includes entities: " + ", ".join(nodes[:10])
            community_summaries.append(summary)
            
        comm_embeddings = self.embedder.encode(community_summaries)
        query_embedding = self.embedder.encode([query])
        
        scores = cosine_similarity(query_embedding, comm_embeddings)[0]
        top_comm_indices = np.argsort(scores)[::-1][:top_k_communities]
        
        results = []
        for idx in top_comm_indices:
            comm_id = community_ids[idx]
            results.append({
                "community_id": comm_id,
                "entities": self.communities[comm_id],
                "score": float(scores[idx])
            })
        return results

    def get_graph_visual_data(self):
        nodes = []
        for node, data in self.graph.nodes(data=True):
            nodes.append({"id": node, "label": data.get('label', 'Entity'), "size": data.get('occurences', 1)})
            
        edges = []
        for u, v, data in self.graph.edges(data=True):
            edges.append({"source": u, "target": v, "weight": data.get('weight', 1)})
            
        return {"nodes": nodes, "links": edges}
