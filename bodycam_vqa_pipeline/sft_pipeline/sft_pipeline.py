from models.sft_question_generation_model import QuestionGenerationModelSFT
from bodycam_vqa_pipeline.utils.pipeline_utils import *
from models.gemini_model import *
import os

# CONFIG
VIDEO_DIR = "pipeline/eval_videos"
TRANSCRIPT_DIR = "data/eval_transcripts"
OUTPUT_DIR = "pipeline/sft_captions"
os.makedirs(OUTPUT_DIR, exist_ok=True)

BASE_MODEL = "Qwen/Qwen3-30B-A3B-Thinking-2507"  
ADAPTER_DIR = "./qwen3-30b-instruct-police-questions-lora-gemini-vlm"

vlm_model_name = "gemini-2.5-flash"
gemini = GeminiModel(vlm_model_name)
question_generation_model = QuestionGenerationModelSFT(BASE_MODEL, ADAPTER_DIR)



def process_pair(video_path, transcript_text, index):
    print(f"\nProcessing Video {index}...")

    # VLM Summary with Gemini Model
    print("\n Generating VLM Summary...")
    vlm_summary = gemini.generate_vlm_summary(video_path, transcript_text)

    # LLM Extraction
    print("\n Extracting structured output...")
    structured_output = gemini.generate_structured_details(vlm_summary)

    # Generate Questions
    print("\n Generating questions...")
    generated_qs = question_generation_model.generate_questions(structured_output)

    # Ask VLM to Answer
    print("\n Getting VLM answers to generated questions...")
    vlm_answers = gemini.answer_questions(video_path, generated_qs)

    # Generate Captions
    print("Creating QA captions...")
    qa_caption = gemini.generate_qa_caption(vlm_summary, vlm_answers)
    

    # Save Results using the util
    save_to_file_qa(OUTPUT_DIR, index, video_path, {
        "vlm_summary": vlm_summary,
        "structured_output": structured_output,
        "generated_qs": generated_qs,
        "vlm_answers": vlm_answers,
        "qa_caption": qa_caption
    })

    print(f"Finished Video {index} saved")


sorted_ids, video_map, transcript_map = get_video_transcript_pairs(VIDEO_DIR, TRANSCRIPT_DIR)

print("Starting processing pipeline...\n")

for index in sorted_ids:
    video_path = os.path.join(VIDEO_DIR, video_map[index])
    transcript_path = os.path.join(TRANSCRIPT_DIR, transcript_map[index])

    try:
        with open(transcript_path, "r") as t:
            transcript_text = t.read()
        process_pair(video_path, transcript_text, index)
    except Exception as e:
        print(f"ERROR processing Video {index}: {e}")

print("\n All videos processed successfully!")