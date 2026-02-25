from time import time
from openai import OpenAI
from dotenv import load_dotenv
import os

class OpenAIModel:
    def __init__(self, model_name: str = "gpt-4.1-mini"):
        # Load API key from env
        load_dotenv()
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("No OPENAI_API_KEY found in .env file")
        
        # Initialize variables
        self.client = OpenAI(api_key=api_key)
        self.model = model_name
        
    def invoke(self, prompt):
        response = self.client.responses.create(
            model=self.model,
            input=prompt
        )

        return response.output[0].content[0].text

    def _upload_and_wait(self, file_path: str):
        uploaded = self.client.files.create(
            file=open(file_path, "rb"),
            purpose="vision",
        )

        start = time.time()

        while True:
            meta = self.client.files.retrieve(uploaded.id)

            if meta.status == "processed":
                return uploaded

            if meta.status == "error":
                raise RuntimeError(f"File upload failed: {meta}")

            if time.time() - start > 120:
                raise TimeoutError("Timed out waiting for file processing")

            time.sleep(1)

    def vlm_invoke(self, video_path: str, prompt: str):
        uploaded_file = self._upload_and_wait(video_path)

        response = self.client.responses.create(
            model=self.model,
            input=[
                {
                    "role": "user",
                    "content": [
                        {"type": "input_file", "file_id": uploaded_file.id},
                        {"type": "input_text", "text": prompt},
                    ],
                }
            ],
        )

        return response.output_text

    def generate_vlm_summary(self, video_path, transcript):
        prompt = f"""
        You are given a bodycam video transcript, and the video.
        Generate a caption that gives visual details about the video. 
        Include the following in caption: 

        - Describe the setting (Time of day, vehicles, buildings, etc.)
        - Objects in the frame (Weapons, items in hand, consumables, etc.)
        - Describe how items are being used (Is a weapon being fired, radio being held by officer, etc.)
        - Describe individuals (What are people wearing, color of vehicles, accessory items worn such as hats or glasses, etc.)
        - Actions each individual made (Officer stating instructions, civilians complying, etc.)

        Ensure captions are direct and formal.

        Write in active voice as much as possible.
        Be direct, concise, and concrete.
        Use direct quotes only when needed.
        Use a person's name if it is known.

        Transcipt:
        {transcript}
        """
        response = self.vlm_invoke(video_path, prompt)
        return response