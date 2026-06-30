import logging
from typing import List, Dict, Any, Tuple
from .jd_parser import JDParsed
from .embeddings import EmbeddingEngine
from .vector_store import VectorStore

logger = logging.getLogger(__name__)

class Retriever:
    def __init__(self, embedder: EmbeddingEngine, vector_store: VectorStore):
        self.embedder = embedder
        self.vector_store = vector_store

    def retrieve(self, jd: JDParsed, top_k: int = 100) -> List[Tuple[str, float]]:
        query_text = f"{jd.summary} {' '.join(jd.required_skills)} {' '.join(jd.responsibilities)}"
        query_embedding = self.embedder.generate([query_text])
        return self.vector_store.search(query_embedding, top_k)
