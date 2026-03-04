from models.prompts import generate_questions_prompt
from typing import Optional, Dict, Any
from dotenv import load_dotenv
from openai import OpenAI
import json
import os

class DeepSeekModel:
    def __init__(self, model_name: str = "deepseek-reasoner"):
        # Load API key from env
        load_dotenv()
        api_key = os.getenv("DEEPSEEK_API_KEY")
        if not api_key:
            raise ValueError("No DEEPSEEK_API_KEY found in .env file")
        
        # Initialize OpenAI client for DeepSeek API
        self.client = OpenAI(
            api_key=api_key,
            base_url="https://api.deepseek.com"
        )
        self.model_name = model_name
        self.max_tokens = 4096  # Adjust based on model limits

    def invoke(self, prompt: str, system_message: Optional[str] = None, temperature: float = 0.1, json_mode: bool = False):
        messages = []
        
        if system_message:
            messages.append({"role": "system", "content": system_message})
        
        messages.append({"role": "user", "content": prompt})
        
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            temperature=temperature,
            max_tokens=self.max_tokens,
            response_format={"type": "json_object"} if json_mode else None,
            # extra_body={"thinking": {"type": "enabled"}}
        )
        
        return response.choices[0].message.content

    def generate_questions(self, structured_details: Dict[str, Any]):
        prompt = generate_questions_prompt(structured_details)
        return self.invoke(prompt)