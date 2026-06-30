import logging
from typing import Dict, Any, List
from datetime import datetime

logger = logging.getLogger(__name__)

class Scorer:
    def __init__(self, weights: Dict[str, float]):
        self.weights = weights

    def calculate_experience_score(self, candidate: Dict[str, Any], required_years: float) -> float:
        total_months = sum(exp.get('duration_months', 0) for exp in candidate.get('experience', []))
        total_years = total_months / 12.0
        if required_years == 0:
            return 1.0
        score = min(total_years / required_years, 1.5) / 1.5  # Cap at 1.5x requirement
        return float(score)

    def calculate_skills_score(self, candidate: Dict[str, Any], required_skills: List[str]) -> float:
        cand_skills = {s.get('name').lower() for s in candidate.get('skills', [])}
        if not required_skills:
            return 1.0
        matched = sum(1 for rs in required_skills if rs.lower() in cand_skills)
        return matched / len(required_skills)

    def calculate_activity_score(self, candidate: Dict[str, Any]) -> float:
        signals = candidate.get('redrob_signals', {})
        completeness = signals.get('profile_completeness_score', 0) / 100.0
        github = signals.get('github_activity_score', 0)
        github = max(0, github) / 100.0
        return (completeness * 0.6 + github * 0.4)

    def compute_final_score(self, candidate: Dict[str, Any], jd: Any) -> float:
        # Semantic Score (from Reranker)
        semantic = candidate.get('rerank_score_norm', 0)
        
        # Experience Score
        exp_score = self.calculate_experience_score(candidate, jd.experience_years)
        
        # Skills Score
        skills_score = self.calculate_skills_score(candidate, jd.required_skills)
        
        # Career Growth (Placeholder for more complex logic)
        career_growth = 0.8 # Default high for now
        
        # Behavioral Signals
        signals = candidate.get('redrob_signals', {})
        behavioral = signals.get('interview_completion_rate', 0.8)
        
        # Activity
        activity = self.calculate_activity_score(candidate)
        
        final_score = (
            semantic * self.weights['semantic'] +
            exp_score * self.weights['experience'] +
            skills_score * self.weights['skills'] +
            career_growth * self.weights['career_growth'] +
            behavioral * self.weights['behavioral'] +
            activity * self.weights['activity']
        )
        
        return round(final_score * 100, 2)
