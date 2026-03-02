from bodycam_vqa_pipeline.utils.pipeline_utils import *
from models.qwen3_vl_model import Qwen3VL
import os

# CONFIG
VIDEO_DIR = "data/eval_videos"
TRANSCRIPT_DIR = "data/eval_transcripts"
OUTPUT_DIR = "bodycam_vqa_pipeline/qwen_vlm_captions"

os.makedirs(OUTPUT_DIR, exist_ok=True)
qwen_model = Qwen3VL()


def process_pair(video_path, transcript_text, index):
    print(f"\nProcessing Video {index}...")

    non_qa_caption = qwen_model.generate_vlm_summary(video_path, transcript_text)

    # Save caption
    save_to_file_non_qa(OUTPUT_DIR, index, video_path, non_qa_caption)

    print(f"Finished Video {index} saved")


sorted_ids, video_map, transcript_map = get_video_transcript_pairs(VIDEO_DIR, TRANSCRIPT_DIR)

for index in sorted_ids:
    video_path = os.path.join(VIDEO_DIR, video_map[index])
    transcript_path = os.path.join(TRANSCRIPT_DIR, transcript_map[index])

    try:
        with open(transcript_path, "r") as t:
            process_pair(video_path, t.read(), index)
    except Exception as e:
        print(f"ERROR processing Video {index}: {e}")