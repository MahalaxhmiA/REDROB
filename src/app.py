import streamlit as st
import pandas as pd
import yaml
import os
import json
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

st.set_page_config(page_title="Redrob AI Recruiter", layout="wide")

st.title("🤖 Redrob AI Recruiter")
st.markdown("### Production-Ready Candidate Ranking System")

@st.cache_resource
def load_models():
    with open("configs/config.yaml", 'r') as f:
        config = yaml.safe_load(f)
    embedder = EmbeddingEngine(config['models']['embedding'])
    reranker = Reranker(config['models']['reranker'])
    return config, embedder, reranker

config, embedder, reranker = load_models()

st.sidebar.header("Configuration")
semantic_weight = st.sidebar.slider("Semantic Weight", 0.0, 1.0, 0.40)
exp_weight = st.sidebar.slider("Experience Weight", 0.0, 1.0, 0.20)
skills_weight = st.sidebar.slider("Skills Weight", 0.0, 1.0, 0.15)

uploaded_jd = st.file_uploader("Upload Job Description (.docx)", type="docx")

if uploaded_jd:
    st.success("JD Uploaded!")
    with open("temp_jd.docx", "wb") as f:
        f.write(uploaded_jd.getbuffer())
    
    if st.button("Rank Candidates"):
        with st.spinner("Processing..."):
            # 1. Parse JD
            parser = JDParser()
            jd = parser.parse("temp_jd.docx")
            
            st.subheader("Job Analysis")
            col1, col2 = st.columns(2)
            col1.write("**Required Skills:** " + ", ".join(jd.required_skills))
            col2.write("**Experience:** " + str(jd.experience_years) + " years")
            
            # 2. Load & Process
            loader = DataLoader()
            candidates = loader.load_candidates(config['data']['raw_candidates'])
            preprocessor = Preprocessor()
            candidates = preprocessor.process_all(candidates)
            
            # 3. Vector Search
            vector_store = VectorStore(config['retrieval']['vector_dim'])
            candidate_texts = [c['semantic_text'] for c in candidates]
            candidate_ids = [c['candidate_id'] for c in candidates]
            embeddings = embedder.generate(candidate_texts)
            vector_store.add(embeddings, candidate_ids)
            
            retriever = Retriever(embedder, vector_store)
            top_k_ids_scores = retriever.retrieve(jd, top_k=100)
            retrieved_ids = [item[0] for item in top_k_ids_scores]
            retrieved_candidates = [c for c in candidates if c['candidate_id'] in retrieved_ids]
            
            # 4. Rerank & Score
            query = f"{jd.summary} {' '.join(jd.required_skills)}"
            reranked = reranker.rerank(query, retrieved_candidates)
            
            weights = {
                'semantic': semantic_weight,
                'experience': exp_weight,
                'skills': skills_weight,
                'career_growth': 0.10,
                'behavioral': 0.10,
                'activity': 0.05
            }
            scorer = Scorer(weights)
            for cand in reranked:
                cand['final_score'] = scorer.compute_final_score(cand, jd)
            
            final_ranked = sorted(reranked, key=lambda x: (-x['final_score'], x['candidate_id']))
            
            st.subheader("Candidate Rankings")
            display_data = []
            for i, cand in enumerate(final_ranked[:20]):
                display_data.append({
                    "Rank": i + 1,
                    "ID": cand['candidate_id'],
                    "Score": cand['final_score'],
                    "Summary": cand.get('summary', '')[:100] + "..."
                })
            st.table(pd.DataFrame(display_data))
            
            # CSV Download
            output_df = pd.DataFrame([
                {"candidate_id": c['candidate_id'], "rank": i+1, "score": c['final_score']}
                for i, c in enumerate(final_ranked[:100])
            ])
            csv = output_df.to_csv(index=False).encode('utf-8')
            st.download_button("Download Full Ranking CSV", csv, "rankings.csv", "text/csv")
