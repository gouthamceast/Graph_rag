import spacy
from typing import List
from .models import DocumentChunk, Entity

nlp = spacy.load("en_core_web_sm")

def process_text(text: str, chunk_size: int = 500) -> List[DocumentChunk]:
    # Simple chunking logic
    chunks = [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]
    processed_chunks = []
    
    for chunk in chunks:
        doc = nlp(chunk)
        entities = []
        # Filter for relevant entities (Person, Org, GPE, etc.)
        for ent in doc.ents:
            if ent.label_ in ["PERSON", "ORG", "GPE", "PRODUCT", "EVENT"]:
                entities.append(Entity(name=ent.text, label=ent.label_))
        
        processed_chunks.append(DocumentChunk(content=chunk, entities=entities))
    
    return processed_chunks