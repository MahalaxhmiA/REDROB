# Redrob AI Recruiter: Intelligent Candidate Discovery & Ranking

## Table of Contents
1. [Introduction](#introduction)
2. [Objective](#objective)
3. [Features](#features)
4. [Architecture](#architecture)
5. [Setup and Installation](#setup-and-installation)
6. [Usage](#usage)
7. [Project Structure](#project-structure)
8. [Ranking Methodology](#ranking-methodology)
9. [Explainability](#explainability)
10. [Streamlit Web App](#streamlit-web-app)
11. [Future Scope](#future-scope)
12. [License](#license)

## 1. Introduction
This project delivers a production-ready AI Recruiter solution for the Redrob AI Hiring Challenge. It aims to semantically understand job descriptions and rank candidates, moving beyond traditional keyword matching to provide a more nuanced and effective recruitment process.

## 2. Objective
The primary objective is to build an AI recruiter that can semantically analyze job descriptions, extract key requirements, and rank candidates based on a hybrid scoring model, providing explainable results.

## 3. Features
- **Semantic Job Description Parsing**: Utilizes LLMs to extract detailed requirements from `.docx` job descriptions.
- **Candidate Profile Preprocessing**: Loads and preprocesses candidate data from `.jsonl` files based on a provided schema.
- **Hybrid Ranking Pipeline**: Combines embedding-based retrieval with cross-encoder re-ranking.
- **Configurable Weighted Scoring**: Allows adjustment of weights for semantic match, experience, skills, career growth, behavioral signals, and activity.
- **Explainable Rankings**: Generates match percentages, strengths, weaknesses, missing skills, confidence scores, and evidence-based reasoning.
- **Streamlit Web Application**: Provides an interactive interface for JD upload, candidate ranking, explanation viewing, and CSV download.
- **Professional GitHub Repository Structure**: Organized with clear modules, documentation, and configuration files.

## 4. Architecture
The system is designed with a modular architecture to ensure scalability, maintainability, and clear separation of concerns. The core components include JD parsing, candidate loading and preprocessing, embedding generation, vector storage, retrieval, re-ranking, scoring, and explanation generation.

![Architecture Diagram](./architecture/architecture.png)

## 5. Setup and Installation

### Prerequisites
- Python 3.11+
- `pip` or `uv` package manager

### Steps
1. Clone the repository:
   ```bash
   git clone https://github.com/manus-ai/redrob-ai-recruiter.git
   cd redrob-ai-recruiter
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Place your `job_description.docx`, `candidates.jsonl`, and other challenge files into the `data/raw/` directory.
4. Configure your OpenAI API key by creating a `.env` file in the root directory:
   ```
   OPENAI_API_KEY="your_openai_api_key_here"
   ```
   Alternatively, ensure `OPENAI_API_KEY` is set in your environment variables.

## 6. Usage

### Running the Ranking Pipeline
To run the full ranking pipeline and generate the submission CSV:
```bash
python src/main.py
```
The output CSV will be generated in the `output/` directory.

### Running the Streamlit Web App
To launch the interactive web application:
```bash
streamlit run src/app.py
```
Access the app in your web browser at the address provided by Streamlit (usually `http://localhost:8501`).

## 7. Project Structure
```
redrob-ai-recruiter/
├── configs/
│   └── config.yaml
├── data/
│   ├── processed/
│   └── raw/
│       ├── candidate_schema.json
│       ├── candidates.jsonl
│       ├── job_description.docx
│       ├── redrob_signals_doc.docx
│       ├── sample_candidates.json
│       ├── sample_submission.csv
│       ├── submission_metadata_template.yaml
│       ├── submission_spec.docx
│       └── validate_submission.py
├── docs/
├── architecture/
│   ├── architecture.mmd
│   ├── architecture.png
│   ├── workflow.mmd
│   └── workflow.png
├── output/
├── tests/
├── src/
│   ├── __init__.py
│   ├── main.py
│   └── modules/
│       ├── __init__.py
│       ├── jd_parser.py
│       ├── loader.py
│       ├── preprocess.py
│       ├── embeddings.py
│       ├── vector_store.py
│       ├── retriever.py
│       ├── reranker.py
│       ├── scoring.py
│       ├── explainer.py
│       ├── submission.py
│       └── app.py
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

## 8. Ranking Methodology

### Hybrid Ranking Pipeline
The system employs a hybrid ranking approach:
1.  **Embedding Generation**: Candidate profiles and job descriptions are converted into dense vector embeddings using `BAAI/bge-large-en-v1.5`.
2.  **Vector Storage & Retrieval**: Embeddings are stored in a FAISS index for efficient similarity search. A Top-K retrieval step identifies initial relevant candidates.
3.  **Cross-Encoder Re-ranking**: The retrieved candidates are then re-ranked using a `BAAI/bge-reranker-large` cross-encoder model, which provides a more granular relevance score by considering the interaction between the job description and candidate profile.

### Weighted Scoring
A configurable weighted scoring mechanism combines various factors to produce a final candidate score:
-   **Semantic Match**: 40% (derived from re-ranker score)
-   **Experience**: 20% (based on years of experience vs. JD requirements)
-   **Skills**: 15% (match against required skills)
-   **Career Growth**: 10% (placeholder, can be enhanced with historical data)
-   **Behavioral Signals**: 10% (e.g., interview completion rate, response rate)
-   **Activity**: 5% (e.g., profile completeness, GitHub activity)

## 9. Explainability
To ensure transparency and trust, the system generates explainable rankings. For each ranked candidate, it provides:
-   **Match %**: Overall percentage match.
-   **Strengths**: Key areas where the candidate excels relative to the JD.
-   **Weaknesses**: Areas where the candidate falls short.
-   **Missing Skills**: Specific skills required by the JD that the candidate lacks.
-   **Confidence**: An assessment of the ranking's reliability (High/Medium/Low).
-   **Evidence**: Direct textual evidence from the candidate's profile supporting the explanation.

This is achieved using an LLM (`gpt-4.1-mini`) that analyzes the JD and candidate profile to generate a structured explanation.

## 10. Streamlit Web App
The Streamlit application provides a user-friendly interface for recruiters to:
-   Upload new Job Descriptions (DOCX).
-   Initiate the candidate ranking process.
-   View the top-ranked candidates with their scores and summaries.
-   Download the full ranking results as a CSV file.

![Workflow Diagram](./architecture/workflow.png)

## 11. Future Scope
-   **Advanced Behavioral Signal Integration**: Incorporate more sophisticated analysis of `redrob_signals` for deeper behavioral insights.
-   **Dynamic Weight Adjustment**: Implement machine learning models to dynamically adjust ranking weights based on historical hiring success.
-   **Feedback Loop Integration**: Allow recruiters to provide feedback on rankings to continuously improve the model.
-   **Real-time Processing**: Optimize for real-time candidate matching as new JDs or candidate profiles become available.
-   **Multi-language Support**: Extend JD parsing and candidate matching to support multiple languages.
-   **Containerization**: Provide Dockerfiles for easy deployment and scaling.

## 12. License
This project is licensed under the MIT License - see the `LICENSE` file for details.
