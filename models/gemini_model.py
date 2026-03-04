from models.prompts import generate_gt_prompt, generate_vlm_summary_prompt, generate_structured_details_prompt, generate_questions_prompt, generate_vqa_prompt, generate_qa_caption_prompt
from google import genai
from dotenv import load_dotenv
import os
import time
import json

class GeminiModel:
    def __init__(self, model_name: str = "gemini-2.5-flash"):
        # Load API key from env
        load_dotenv()
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("No GEMINI_API_KEY found in .env file")
        
        # Initialize variables
        self.client = genai.Client(api_key=api_key)
        self.model_name = model_name   

    def eval(self,prompt):      
        response = self.client.models.generate_content(
            model=self.model_name,
            contents=prompt,
            config={"response_mime_type": "application/json"}
        )
        return json.loads(response.text)
    
    def invoke(self, prompt):
        response = self.client.models.generate_content(
            model=self.model_name,
            contents=prompt
        )
        return response.text
    
    def vlm_invoke(self, video_path, prompt):

        # Upload file
        my_file = self.client.files.upload(file=video_path)
        file_name = my_file.name
        
        # Poll until file becomes ACTIVE (or error)
        start = time.time()
        while True:
            meta = self.client.files.get(name=file_name)
            state = None
            if isinstance(meta, dict):
                state = meta.get("state") or meta.get("status")
            else:
                state = getattr(meta, "state", None) or getattr(meta, "status", None)

            if state == "ACTIVE":
                break
            if state in ("FAILED", "ERROR"):
                raise RuntimeError(f"File upload failed or rejected: {meta}")
            if time.time() - start > 100:
                raise TimeoutError(f"Timed out waiting for file to become ACTIVE (last state: {state})")
            time.sleep(1)

        response = self.client.models.generate_content(
            model=self.model_name,
            contents=[my_file, prompt],
        )

        return response.text
    
    def generate_ground_truths(self, transcript, video_path):
        
        prompt = generate_gt_prompt(transcript)
        return self.vlm_invoke(video_path, prompt)


    def generate_vlm_summary(self, video_path, transcript):
        
        prompt = generate_vlm_summary_prompt(transcript)
        response = self.vlm_invoke(video_path, prompt)
        return response

    def generate_structured_details(self, vlm_summary):

        prompt = generate_structured_details_prompt(vlm_summary)
        response = self.client.models.generate_content(
            model=self.model_name,
            contents=prompt
        )
        return response.text
    
    def generate_questions(self, structured_details):
                
        prompt = generate_questions_prompt(structured_details)
        response = self.client.models.generate_content(
            model=self.model_name,
            contents=prompt
        )
        return response.text
    
    def answer_questions(self, video_path, generated_qs):
        
        prompt = generate_vqa_prompt(generated_qs)
        response = self.vlm_invoke(video_path, prompt)
        return response
    

    def generate_qa_caption(self, vlm_summary, vlm_answers):
        
        prompt = generate_qa_caption_prompt(vlm_summary, vlm_answers)
        response = self.client.models.generate_content(
            model=self.model_name,
            contents=prompt
        )
        return response.text