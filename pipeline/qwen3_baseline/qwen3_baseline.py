import os
import re
from models.qwen3_vl_model import Qwen3VL

# CONFIG
VIDEO_DIR = "data/eval_videos"
TRANSCRIPT_DIR = "data/eval_transcripts"
OUTPUT_DIR = "pipeline/qwen_vlm_captions"

os.makedirs(OUTPUT_DIR, exist_ok=True)
qwen_model = Qwen3VL()

def extract_id(filename):
    match = re.search(r'(\d+)', filename)
    return match.group(1) if match else None

# Indexing
video_map = {extract_id(f): f for f in os.listdir(VIDEO_DIR) if f.lower().endswith(".mp4") and extract_id(f)}
transcript_map = {extract_id(f): f for f in os.listdir(TRANSCRIPT_DIR) if f.lower().endswith(".txt") and extract_id(f)}
common_ids = sorted(list(set(video_map.keys()) & set(transcript_map.keys())), key=int)

print(f"Found {len(common_ids)} valid pairs.")

# Processing Loop
for idx, vid_id in enumerate(common_ids, 1):
    vfile = video_map[vid_id]
    tfile = transcript_map[vid_id]
    
    video_path = os.path.join(VIDEO_DIR, vfile)
    transcript_path = os.path.join(TRANSCRIPT_DIR, tfile)
    
    print(f"Processing {vfile} ({idx}/{len(common_ids)})...")
    
    try:
        with open(transcript_path, "r") as t:
            transcript_text = t.read()

        # Generate caption
        caption = qwen_model.generate_vlm_summary(video_path, transcript_text)

        # Save Results
        output_file = os.path.join(OUTPUT_DIR, f"Video{vid_id}_results.txt")
        with open(output_file, "w") as f:
            f.write(f"VIDEO: {video_path}\n\n")
            f.write(f"=== NON-QA CAPTION ===\n{caption}\n\n")

        print(f"Done: {vid_id}")

    except Exception as e:
        print(f"ERROR on Video {vid_id}: {e}")

print("\nAll videos processed successfully!")