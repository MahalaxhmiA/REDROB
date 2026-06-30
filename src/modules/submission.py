import csv
import logging
from typing import List, Dict, Any

logger = logging.getLogger(__name__)

class SubmissionGenerator:
    @staticmethod
    def generate(results: List[Dict[str, Any]], output_path: str):
        logger.info(f"Generating submission file at {output_path}")
        header = ["candidate_id", "rank", "score", "reasoning"]
        
        with open(output_path, 'w', encoding='utf-8', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(header)
            
            for i, res in enumerate(results):
                # Ensure rank is 1-indexed
                rank = i + 1
                # Reasoning should be a concise summary
                reasoning = res.get('explanation', {}).get('evidence', 'Semantic match based on skills and experience.')
                # Truncate reasoning if too long
                if len(reasoning) > 500:
                    reasoning = reasoning[:497] + "..."
                    
                writer.writerow([
                    res['candidate_id'],
                    rank,
                    res['final_score'],
                    reasoning
                ])
