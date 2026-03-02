import os
import re

def extract_id(filename):
    """Extracts numerical ID from a filename"""
    match = re.search(r'(\d+)', filename)
    return match.group(1) if match else None

def get_video_transcript_pairs(video_dir, transcript_dir):
    """
    Scans directories and returns a sorted list of common IDs, along with maps for both file types
    """
    video_map = {}
    for f in os.listdir(video_dir):
        if f.lower().endswith(".mp4"):
            vid_id = extract_id(f)
            if vid_id: video_map[vid_id] = f

    transcript_map = {}
    for f in os.listdir(transcript_dir):
        if f.lower().endswith(".txt"):
            trans_id = extract_id(f)
            if trans_id: transcript_map[trans_id] = f

    # Find common IDs and sort numerically
    common_ids = sorted(list(set(video_map.keys()) & set(transcript_map.keys())), key=int)
    
    print(f"--- Indexing Files ---")
    print(f"Found {len(common_ids)} valid pairs.")
    print(f"Skipped {len(video_map) - len(common_ids)} unmatched videos.\n")
    
    return common_ids, video_map, transcript_map

def save_to_file_qa(output_dir, index, video_path, data):
    """Saves the pipeline results to a structured text file"""
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, f"Video{index}_results.txt")
    with open(output_file, "w") as f:
        f.write(f"VIDEO: {video_path}\n\n")
        f.write(f"=== VLM SUMMARY ===\n{data['vlm_summary']}\n\n")
        f.write(f"=== STRUCTURED OUTPUT ===\n{data['structured_output']}\n\n")
        f.write(f"=== GENERATED QUESTIONS ===\n{data['generated_qs']}\n\n")
        f.write(f"=== VLM ANSWERS ===\n{data['vlm_answers']}\n\n")
        f.write(f"=== QA CAPTION ===\n{data['qa_caption']}\n\n")
    print(f"Finished Video {index} saved to {output_file}")
    
    
def save_to_file_non_qa(output_dir, index, video_path, non_qa_caption):
    """Saves only the Non-QA summary/caption results"""
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, f"Video{index}_results.txt")
    
    with open(output_file, "w") as f:
        f.write(f"VIDEO: {video_path}\n\n")
        f.write(f"=== NON-QA CAPTION ===\n{non_qa_caption}\n\n")
        
    print(f"Finished Video {index} saved to {output_file}")
    return output_file