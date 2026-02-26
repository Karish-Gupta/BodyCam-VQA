import os
os.environ["QWEN_VL_VIDEO_READER"] = "decord"
import torch
from transformers import AutoProcessor, AutoModelForVision2Seq, BitsAndBytesConfig
from qwen_vl_utils import process_vision_info


class Qwen3VL:

    def __init__(self, model_name: str = "Qwen/Qwen3-VL-4B-Instruct"):

        print("Loading processor...")
        self.processor = AutoProcessor.from_pretrained(
            model_name,
            trust_remote_code=True
        )

        print("Configuring 4-bit quantization...")
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )

        print("Loading model (this may take several minutes)...")
        self.model = AutoModelForVision2Seq.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            torch_dtype="auto",
            device_map="auto",
            trust_remote_code=True,
        )

        self.model.eval()

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Model loaded successfully on {self.device}.")


    def generate_vlm_summary(self, video, transcript):
        # Init variables
        max_new_tokens=2048
        total_pixels=20480 * 32 * 32
        min_pixels=64 * 32 * 32
        max_frames=2048
        sample_fps=2
        
        # Prepare prompt with transcript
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

        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "video": video,
                        "total_pixels": total_pixels,
                        "min_pixels": min_pixels,
                        "max_frames": max_frames,
                        "sample_fps": sample_fps,
                    },
                    {"type": "text", "text": prompt},
                ],
            }
        ]

        # Apply chat template
        text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        # Process vision inputs
        image_inputs, video_inputs, video_kwargs = process_vision_info(
            [messages],
            return_video_kwargs=True,
            image_patch_size=16,
            return_video_metadata=True,
        )

        if video_inputs is not None:
            video_inputs, video_metadatas = zip(*video_inputs)
            video_inputs = list(video_inputs)
            video_metadatas = list(video_metadatas)
        else:
            video_metadatas = None

        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            video_metadata=video_metadatas,
            **video_kwargs,
            do_resize=False,
            return_tensors="pt",
        )

        inputs = inputs.to(self.device)

        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
            )

        generated_ids = [
            output_ids[i][len(inputs.input_ids[i]):]
            for i in range(len(output_ids))
        ]

        output_text = self.processor.batch_decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True,
        )

        return output_text[0]
