from rank_bm25 import BM25Okapi
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

class HybridRetriever:
    def __init__(self, chunks):
        self.chunks = chunks
        self.contents = [c.content for c in chunks]
        # BM25
        tokenized_corpus = [doc.split(" ") for doc in self.contents]
        self.bm25 = BM25Okapi(tokenized_corpus)
        # Dense
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.chunk_embeddings = self.model.encode(self.contents)

    def retrieve(self, query: str, top_k=3):
        # Hybrid logic (simplified)
        query_tokens = query.split(" ")
        bm25_scores = self.bm25.get_scores(query_tokens)
        
        query_embedding = self.model.encode([query])
        dense_scores = cosine_similarity(query_embedding, self.chunk_embeddings)[0]
        
        # Combine (Normalized scores recommended for production)
        combined_scores = bm25_scores + (dense_scores * 10) 
        indices = np.argsort(combined_scores)[-top_k:][::-1]
        return [self.chunks[i] for i in indices]

def semantic_community_match(query: str, communities, model):
    query_emb = model.encode([query])
    # Match query against representative words or full community text
    # ... logic to find best community ...
    return best_community_id