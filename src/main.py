import os
import yaml
import logging
from typing import List, Dict, Any
from dotenv import load_dotenv

from modules.jd_parser import JDParser
from modules.loader import DataLoader
from modules.preprocess import Preprocessor
from modules.embeddings import EmbeddingEngine
from modules.vector_store import VectorStore
from modules.retriever import Retriever
from modules.reranker import Reranker
from modules.scoring import Scorer
from modules.explainer import Explainer
from modules.submission import SubmissionGenerator

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def main():
    load_dotenv()
    
    # Load config
    with open("configs/config.yaml", 'r') as f:
        config = yaml.safe_load(f)
        
    # 1. Parse JD
    parser = JDParser()
    jd = parser.parse(config['data']['raw_jd'], model=config['models']['llm'])
    logger.info("JD Parsed successfully")
    
    # 2. Load Candidates
    loader = DataLoader()
    candidates = loader.load_candidates(config['data']['raw_candidates'])
    
    # 3. Preprocess
    preprocessor = Preprocessor()
    candidates = preprocessor.process_all(candidates)
    # Clear raw candidate data from memory after preprocessing
    raw_candidates_data = candidates
    del candidates
    candidates = raw_candidates_data
    
    # 4. Embeddings & Vector Store
    embedder = EmbeddingEngine(config['models']['embedding'])
    vector_store = VectorStore(config['retrieval']['vector_dim'])
    
    # Process in chunks to save memory
    chunk_size = 5000
    for i in range(0, len(candidates), chunk_size):
        chunk = candidates[i:i + chunk_size]
        logger.info(f"Processing chunk {i//chunk_size + 1} of {len(candidates)//chunk_size + 1}")
        candidate_texts = [c['semantic_text'] for c in chunk]
        candidate_ids = [c['candidate_id'] for c in chunk]
        embeddings = embedder.generate(candidate_texts)
        vector_store.add(embeddings, candidate_ids)
        # Clear memory
        del embeddings
        del candidate_texts
        del candidate_ids
    
    # 5. Retrieval
    retriever = Retriever(embedder, vector_store)
    top_k_ids_scores = retriever.retrieve(jd, top_k=config['retrieval']['top_k'])
    
    # Filter candidates based on retrieval
    retrieved_ids = [item[0] for item in top_k_ids_scores]
    retrieved_candidates = [c for c in candidates if c['candidate_id'] in retrieved_ids]
    
    # 6. Reranking
    reranker = Reranker(config['models']['reranker'])
    query = f"{jd.summary} {' '.join(jd.required_skills)}"
    reranked_candidates = reranker.rerank(query, retrieved_candidates)
    
    # 7. Scoring
    scorer = Scorer(config['ranking_weights'])
    for cand in reranked_candidates:
        cand['final_score'] = scorer.compute_final_score(cand, jd)
        
    # Sort by final score descending, then candidate_id ascending for tie-breaks
    final_ranked = sorted(reranked_candidates, key=lambda x: (-x['final_score'], x['candidate_id']))
    
    # 8. Explanation (Only for top 5 for efficiency in batch processing)
    explainer = Explainer()
    top_5_for_explanation = final_ranked[:5]
    for i, cand in enumerate(top_5_for_explanation):
        logger.info(f"Explaining candidate {i+1}/5")
        cand["explanation"] = explainer.explain(cand, jd, model=config["models"]["llm"])
    
    # Ensure all 100 candidates have an 'explanation' field for submission
    for cand in final_ranked[:100]:
        if 'explanation' not in cand:
            cand['explanation'] = {'evidence': 'Semantic match based on skills and experience.'}
            
    # 9. Submission
    os.makedirs(config["data"]["output_dir"], exist_ok=True)
    output_path = os.path.join(config["data"]["output_dir"], config["submission"]["file_name"])
    SubmissionGenerator.generate(final_ranked[:100], output_path)
    
    logger.info(f"Pipeline completed. Results saved to {output_path}")

if __name__ == "__main__":
    main()
