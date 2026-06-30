import json
import logging
import pandas as pd
from typing import List, Dict, Any

logger = logging.getLogger(__name__)

class DataLoader:
    @staticmethod
    def load_candidates(file_path: str) -> List[Dict[str, Any]]:
        logger.info(f"Loading candidates from {file_path}")
        candidates = []
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    candidates.append(json.loads(line))
        return candidates

    @staticmethod
    def to_dataframe(candidates: List[Dict[str, Any]]) -> pd.DataFrame:
        return pd.DataFrame(candidates)
