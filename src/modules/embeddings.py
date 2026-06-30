import logging
from typing import List
import torch
import numpy as np
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

class EmbeddingEngine:
    def __init__(self, model_name: str = "BAAI/bge-large-en-v1.5"):
        logger.info(f"Initializing embedding model: {model_name}")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = SentenceTransformer(model_name, device=self.device)

    def generate(self, texts: List[str], batch_size: int = 128) -> torch.Tensor:
        logger.info(f"Generating embeddings for {len(texts)} texts in batches of {batch_size}")
        all_embeddings = []
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            batch_embeddings = self.model.encode(batch_texts, convert_to_tensor=True, show_progress_bar=False)
            all_embeddings.append(batch_embeddings.cpu().detach().numpy())
            # Free memory
            del batch_embeddings
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        
        return np.vstack(all_embeddings)
