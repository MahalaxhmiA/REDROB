import logging
import json
from typing import Dict, Any
from openai import OpenAI

logger = logging.getLogger(__name__)

class Explainer:
    def __init__(self, client: OpenAI = None):
        self.client = client or OpenAI()

    def explain(self, candidate: Dict[str, Any], jd: Any, model: str = "gpt-4.1-mini") -> Dict[str, Any]:
        prompt = f"""
        Provide a professional recruitment explanation for why this candidate matches the job description.
        Only use evidence from the provided data. Do not hallucinate.
        
        Job Description:
        {jd.json()}
        
        Candidate Data:
        {json.dumps(candidate, indent=2, default=str)}
        
        Expected JSON format:
        {{
            "match_percentage": 0,
            "strengths": [],
            "weaknesses": [],
            "missing_skills": [],
            "confidence": "High/Medium/Low",
            "evidence": ""
        }}
        """
        
        response = self.client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You are a Senior AI Recruiter expert in providing explainable candidate rankings."},
                {"role": "user", "content": prompt}
            ],
            response_format={"type": "json_object"}
        )
        
        if not response.choices or not response.choices[0].message.content:
            logger.error(f"LLM response was empty or malformed: {response}")
            raise ValueError("LLM returned empty or malformed content for explanation.")
            
        return json.loads(response.choices[0].message.content)
