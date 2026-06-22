from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional

class Entity(BaseModel):
    name: str
    label: str
    occurences: int = 1

class Relationship(BaseModel):
    source: str
    target: str
    weight: int = 1
    context: List[str] = []

class DocumentChunk(BaseModel):
    id: str
    text: str
    metadata: Dict[str, Any] = {}

class GraphData(BaseModel):
    nodes: List[Entity]
    edges: List[Relationship]

class QueryResponse(BaseModel):
    answer: str
    sources: List[str]
    entities: List[str]
    graph_context: Optional[Dict[str, Any]] = None
