import logging
import pandas as pd
from typing import List, Dict, Any

logger = logging.getLogger(__name__)

class Preprocessor:
    @staticmethod
    def preprocess_candidate(candidate: Dict[str, Any]) -> str:
        """Create a rich semantic representation of the candidate."""
        summary = candidate.get('summary', '')
        
        experiences = []
        for exp in candidate.get('experience', []):
            exp_str = f"{exp.get('title')} at {exp.get('company')} ({exp.get('duration_months', 0)} months): {exp.get('description')}"
            experiences.append(exp_str)
            
        skills = []
        for skill in candidate.get('skills', []):
            skills.append(f"{skill.get('name')} ({skill.get('proficiency')})")
            
        education = []
        for edu in candidate.get('education', []):
            education.append(f"{edu.get('degree')} in {edu.get('field')} from {edu.get('institution')}")
            
        full_text = f"Summary: {summary}\n"
        full_text += "Experience:\n" + "\n".join(experiences) + "\n"
        full_text += "Skills: " + ", ".join(skills) + "\n"
        full_text += "Education: " + ", ".join(education)
        
        return full_text

    def process_all(self, candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        logger.info("Preprocessing all candidates")
        for cand in candidates:
            cand['semantic_text'] = self.preprocess_candidate(cand)
        return candidates
