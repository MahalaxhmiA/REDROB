import logging
from typing import List, Dict, Any, Tuple
import torch
from sentence_transformers import CrossEncoder

logger = logging.getLogger(__name__)

class Reranker:
    def __init__(self, model_name: str = "BAAI/bge-reranker-large"):
        logger.info(f"Initializing reranker model: {model_name}")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = CrossEncoder(model_name, device=self.device)

    def rerank(self, query: str, candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        logger.info(f"Reranking {len(candidates)} candidates")
        pairs = [[query, cand['semantic_text']] for cand in candidates]
        scores = self.model.predict(pairs, show_progress_bar=True)
        
        for cand, score in zip(candidates, scores):
            cand['rerank_score'] = float(score)
            
        # Normalize scores to 0-1 range
        if len(scores) > 0:
            min_s, max_s = min(scores), max(scores)
            if max_s > min_s:
                for cand in candidates:
                    cand['rerank_score_norm'] = (cand['rerank_score'] - min_s) / (max_s - min_s)
            else:
                for cand in candidates:
                    cand['rerank_score_norm'] = 1.0
                    
        return sorted(candidates, key=lambda x: x['rerank_score_norm'], reverse=True)
