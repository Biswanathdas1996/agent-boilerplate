"""AI service for GenAI interactions."""
import requests
import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env from the current directory
env_path = Path(__file__).parent / '.env'
load_dotenv(dotenv_path=env_path)


class AIService:
    """Service for AI/GenAI operations."""
    
    def __init__(self):
        # Support both PWC_GENAI_* and GEMINI_* variable names
        self.api_key = os.getenv("PWC_GENAI_API_KEY") or os.getenv("GEMINI_API_KEY")
        self.bearer_token = os.getenv("PWC_GENAI_BEARER_TOKEN")
        self.endpoint_url = os.getenv("PWC_GENAI_ENDPOINT_URL") or os.getenv(
            "GEMINI_API_ENDPOINT",
            "https://genai-sharedservice-americas.pwc.com/completions"
        )
        
    def call_genai(
        self, 
        prompt: str, 
        temperature: float = 0.7, 
        max_tokens: int = 4096
    ) -> str:
        """Call PwC GenAI API synchronously."""
        if not self.api_key:
            raise ValueError(
                "PwC GenAI API key not configured. Please provide "
                "PWC_GENAI_API_KEY or GEMINI_API_KEY in your .env file."
            )
        
        request_body = {
            "model": "vertex_ai.gemini-2.0-flash",
            "prompt": prompt,
            "temperature": temperature,
            "top_p": 1,
            "presence_penalty": 0,
            "stream": False,
            "stream_options": None,
            "seed": 25,
            "stop": None,
        }
        
        headers = {
            "accept": "application/json",
            "API-Key": self.api_key,
            "Content-Type": "application/json",
        }
        
        # Add bearer token if available
        if self.bearer_token:
            headers["Authorization"] = f"Bearer {self.bearer_token}"
        
        response = requests.post(
            self.endpoint_url,
            json=request_body,
            headers=headers,
            timeout=120
        )
        
        if response.status_code != 200:
            error_msg = f"PwC GenAI API Error: {response.status_code} - {response.text}"
            raise ValueError(error_msg)
        
        result = response.json()
        
        # Extract content from response
        if "choices" in result and len(result["choices"]) > 0:
            choice = result["choices"][0]
            if "message" in choice and "content" in choice["message"]:
                return choice["message"]["content"]
            if "text" in choice:
                return choice["text"]
        if "text" in result:
            return result["text"]
        if "content" in result:
            return result["content"]
        
        raise ValueError("Unexpected response format from PwC GenAI API")
    
    def build_prompt(self, system_message: str, user_message: str) -> str:
        """Build a formatted prompt."""
        return f"System: {system_message}\n\nUser: {user_message}"


# Global AI service instance
ai_service = AIService()
