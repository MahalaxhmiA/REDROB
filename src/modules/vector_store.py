import faiss
import numpy as np
import logging
from typing import List, Tuple

logger = logging.getLogger(__name__)

class VectorStore:
    def __init__(self, dimension: int):
        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)  # Inner Product for cosine similarity with normalized vectors
        self.ids = []

    def add(self, embeddings: np.ndarray, ids: List[str]):
        logger.info(f"Adding {len(ids)} embeddings to FAISS")
        # Normalize for cosine similarity
        faiss.normalize_L2(embeddings)
        self.index.add(embeddings)
        self.ids.extend(ids)

    def search(self, query_embedding: np.ndarray, top_k: int = 100) -> List[Tuple[str, float]]:
        faiss.normalize_L2(query_embedding)
        distances, indices = self.index.search(query_embedding, top_k)
        
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx != -1:
                results.append((self.ids[idx], float(dist)))
        return results
