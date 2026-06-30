import docx
import json
import logging
from typing import Dict, Any
from openai import OpenAI
from pydantic import BaseModel

logger = logging.getLogger(__name__)

class JDParsed(BaseModel):
    required_skills: list[str]
    preferred_skills: list[str]
    experience_years: float
    responsibilities: list[str]
    seniority: str
    domain: str
    education: list[str]
    tools: list[str]
    behavioral_traits: list[str]
    hidden_requirements: list[str]
    summary: str

class JDParser:
    def __init__(self, client: OpenAI = None):
        self.client = client or OpenAI()

    def extract_text_from_docx(self, file_path: str) -> str:
        doc = docx.Document(file_path)
        return "\n".join([para.text for para in doc.paragraphs])

    def parse(self, file_path: str, model: str = "gpt-4.1-mini") -> JDParsed:
        logger.info(f"Parsing JD from {file_path}")
        text = self.extract_text_from_docx(file_path)
        
        prompt = f"""
        Analyze the following Job Description and extract key information in a structured JSON format.
        Focus on semantic understanding, not just keyword matching.
        
        JD Text:
        {text}
        
        Expected JSON Schema:
        {{
            "required_skills": [],
            "preferred_skills": [],
            "experience_years": 0.0,
            "responsibilities": [],
            "seniority": "",
            "domain": "",
            "education": [],
            "tools": [],
            "behavioral_traits": [],
            "hidden_requirements": [],
            "summary": ""
        }}
        """
        
        response = self.client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You are a Senior AI Recruiter expert in semantic job analysis."},
                {"role": "user", "content": prompt}
            ],
            response_format={"type": "json_object"}
        )
        
        if not response.choices or not response.choices[0].message.content:
            logger.error(f"LLM response was empty or malformed: {response}")
            raise ValueError("LLM returned empty or malformed content for JD parsing.")
            
        content = response.choices[0].message.content
        data = json.loads(content)
        return JDParsed(**data)
