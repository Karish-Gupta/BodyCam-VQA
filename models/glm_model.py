import os
from dotenv import load_dotenv
from transformers import AutoModelForImageTextToText, AutoProcessor
from transformers.video_utils import load_video

class GLMModel:
    def __init__(
        self,
        model_name: str = "zai-org/GLM-4.6V",
        max_new_tokens: int = 512,
        num_frames: int = 32,
    ):
        load_dotenv()
        self.model = model_name
        self.max_new_tokens = max_new_tokens
        self.num_frames = num_frames
        self.processor = AutoProcessor.from_pretrained(self.model)
        self.model_obj = AutoModelForImageTextToText.from_pretrained(
            self.model,
            dtype="auto",
            device_map="auto",
        )

    def _generate_from_messages(self, messages):
        inputs = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            num_frames=self.num_frames,
        )

        if inputs is None:
            raise RuntimeError("Processor returned no inputs for provided messages")

        inputs = inputs.to(self.model_obj.device)

        if "token_type_ids" in inputs:
            inputs.pop("token_type_ids")

        outputs = self.model_obj.generate(**inputs, max_new_tokens=self.max_new_tokens)
        if outputs is None:
            raise RuntimeError("Model generate returned no outputs")

        input_ids = inputs.get("input_ids")
        if input_ids is not None:
            prompt_len = input_ids.shape[-1]
            completion_tokens = outputs[0][prompt_len:]
            return self.processor.decode(completion_tokens, skip_special_tokens=True).strip()

        decoded = self.processor.batch_decode(outputs, skip_special_tokens=True)
        if not decoded:
            return ""
        return decoded[0].strip()

    def invoke(self, prompt):
        return self._generate_from_messages([
            {"role": "user", "content": [{"type": "text", "text": prompt}]}
        ])

    def _video_message(self, video_path: str, prompt: str):
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video file not found: {video_path}")

        abs_path = os.path.abspath(video_path)
        video_obj_tuple = load_video(abs_path)

        if video_obj_tuple is None or video_obj_tuple[0] is None:
            raise RuntimeError(
                f"Failed to load video: '{video_path}'. "
                "Check format, codec, or path."
            )

        video_obj, _ = video_obj_tuple

        return [
            {
                "role": "user",
                "content": [
                    {"type": "video", "video": video_obj},
                    {"type": "text", "text": prompt},
                ],
            }
        ]

    def vlm_invoke(self, video_path: str, prompt: str):
        try:
            messages = self._video_message(video_path, prompt)
            return self._generate_from_messages(messages)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to process video input format for GLM model: {exc}"
            ) from exc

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

Transcript:
{transcript}
"""
        # Keep response variable for clarity/debugging
        response = self.vlm_invoke(video_path, prompt)
        return response