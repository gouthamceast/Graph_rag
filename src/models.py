from pydantic import BaseModel, Field
from typing import List, Dict, Optional

class Entity(BaseModel):
    name: str
    label: str
    count: int = 1

class DocumentChunk(BaseModel):
    content: str
    entities: List[Entity] = []
    metadata: Dict = {}

class GraphData(BaseModel):
    nodes: List[Dict]
    edges: List[Dict]
    communities: Dict[int, List[str]]