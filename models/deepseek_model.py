import os
import json
from typing import Optional, Dict, Any
from dotenv import load_dotenv
from openai import OpenAI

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

    def eval(self, prompt: str, system_message: Optional[str] = None, temperature: float = 0.1, json_mode: bool = False):
        messages = []
        
        if system_message:
            messages.append({"role": "system", "content": system_message})
        
        messages.append({"role": "user", "content": prompt})
        
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            temperature=temperature,
            max_tokens=self.max_tokens,
            response_format={"type": "json_object"} if json_mode else None
        )
        
        return json.loads(response.choices[0].message.content)


    def generate_questions(self, structured_output: Dict[str, Any]):
        prompt = f"""
        You are an AI assistant aiding law enforcement analysts reviewing content.

        Your task:
        - Based on the provided structured details, generate a list of investigative questions.
        - Every question must be something a human could answer by examining the content.
        - The goal is to guide analysts toward visual clues, context, behavior, or environment details.

        Rules for your output:
        - Write a total of 4 meaningful questions that can extract the most visual information.
        - Do NOT repeat facts already stated.
        - Focus areas include: body language, environment, timeline, objects, threat indicators, interaction dynamics, or visual anomalies.
        - Use clear, concise, professional language.
        - Format the output as a numbered list.

        Structured information provided:
        {json.dumps(structured_output, indent=2)}
        """

        return self.invoke(prompt)