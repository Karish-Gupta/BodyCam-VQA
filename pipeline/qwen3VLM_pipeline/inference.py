import os
os.environ["QWEN_VL_VIDEO_READER"] = "decord"
import math
import hashlib
import requests
import warnings
import torch
import numpy as np
import re

from PIL import Image
from decord import VideoReader, cpu
from transformers import (
    AutoProcessor,
    AutoModelForVision2Seq,
    BitsAndBytesConfig,
)
from qwen_vl_utils import process_vision_info

from qwen_helpers import download_video, get_video_frames, create_image_grid

warnings.filterwarnings("ignore", category=FutureWarning)

class Qwen3VLInference:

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

    # --------------------------------------------------------
    # utility methods previously defined at module level
    # --------------------------------------------------------
    def download_video(self, url, dest_path):
        response = requests.get(url, stream=True)
        with open(dest_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        print(f"Video downloaded to {dest_path}")

    def get_video_frames(self, video_path, num_frames=128, cache_dir=".cache"):
        os.makedirs(cache_dir, exist_ok=True)

        video_hash = hashlib.md5(video_path.encode("utf-8")).hexdigest()

        if video_path.startswith("http://") or video_path.startswith("https://"):
            video_file_path = os.path.join(cache_dir, f"{video_hash}.mp4")
            if not os.path.exists(video_file_path):
                self.download_video(video_path, video_file_path)
        else:
            video_file_path = video_path

        frames_cache_file = os.path.join(cache_dir, f"{video_hash}_{num_frames}_frames.npy")
        timestamps_cache_file = os.path.join(cache_dir, f"{video_hash}_{num_frames}_timestamps.npy")

        if os.path.exists(frames_cache_file) and os.path.exists(timestamps_cache_file):
            frames = np.load(frames_cache_file)
            timestamps = np.load(timestamps_cache_file)
            return video_file_path, frames, timestamps

        vr = VideoReader(video_file_path, ctx=cpu(0))
        total_frames = len(vr)

        indices = np.linspace(0, total_frames - 1, num=num_frames, dtype=int)
        frames = vr.get_batch(indices).asnumpy()
        timestamps = np.array([vr.get_frame_timestamp(idx) for idx in indices])

        np.save(frames_cache_file, frames)
        np.save(timestamps_cache_file, timestamps)

        return video_file_path, frames, timestamps

    def create_image_grid(self, images, num_columns=8):
        pil_images = [Image.fromarray(image) for image in images]
        num_rows = math.ceil(len(images) / num_columns)

        img_width, img_height = pil_images[0].size
        grid_width = num_columns * img_width
        grid_height = num_rows * img_height

        grid_image = Image.new("RGB", (grid_width, grid_height))

        for idx, image in enumerate(pil_images):
            row_idx = idx // num_columns
            col_idx = idx % num_columns
            position = (col_idx * img_width, row_idx * img_height)
            grid_image.paste(image, position)

        return grid_image

    # ========================================================
    # Inference Function
    # ========================================================


    # ========================================================
    # Inference Function
    # ========================================================

    def inference(
        self,
        video,
        prompt,
        max_new_tokens=2048,
        total_pixels=20480 * 32 * 32,
        min_pixels=64 * 32 * 32,
        max_frames=2048,
        sample_fps=2,
    ):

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


    def process_video_folder(
        self,
        video_dir: str,
        output_dir: str,
        prompt: str,
        num_frames: int = 128,
        sample_fps: int = 2,
    ):
        """Run inference on a directory of videos and produce evaluation-ready files."""
        os.makedirs(output_dir, exist_ok=True)
        video_files = sorted(
            [f for f in os.listdir(video_dir) if f.lower().endswith(('.mp4', '.mov', '.avi', '.mkv'))]
        )

        for idx, vfile in enumerate(video_files, start=1):
            path = os.path.join(video_dir, vfile)
            print(f"Processing {vfile} ({idx}/{len(video_files)})...")
            _, frames, _ = self.get_video_frames(path, num_frames=num_frames)
            pil_frames = [Image.fromarray(f) for f in frames]

            summary = self.inference(pil_frames, prompt, sample_fps=sample_fps)
            qa_caption = ""
            nqa_caption = ""

            digits = re.findall(r"\d+", vfile)
            video_num = digits[0] if digits else idx
            outname = f"Video{video_num}_results.txt"
            outpath = os.path.join(output_dir, outname)
            with open(outpath, 'w', encoding='utf-8') as of:
                of.write(f"VIDEO: {path}\n\n")
                of.write("=== VLM SUMMARY ===\n")
                of.write(summary.strip() + "\n\n")
                of.write("=== QA CAPTION ===\n")
                of.write(qa_caption + "\n\n")
                of.write("=== NON-QA CAPTION ===\n")
                of.write(nqa_caption + "\n\n")
            print(f"  wrote {outpath}")


# ============================================================
# Example usage
# ============================================================

if __name__ == "__main__":
    model = Qwen3VLInference()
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
    """
    model.process_video_folder("pipeline/eval_videos", "pipeline/output_results_whisper", prompt)