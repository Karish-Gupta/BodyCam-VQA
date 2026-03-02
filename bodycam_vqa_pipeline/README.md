# BodyCam-VQA Pipelines

This directory contains the core execution logic for the five experimental pipelines and two baseline models. Each pipeline follows the multi-pass VQA-enhanced architecture but varies by the **Question Generation (QG)** model used.

## Prerequisites

> [!IMPORTANT]
> All scripts **must** be executed from the project root directory. Ensure your `data/` directory is structured as follows:
> - `data/eval_videos`: Path to BWC video files.
> - `data/eval_transcripts`: Path to corresponding JSON/text transcripts.

---

## QA-Enhanced Pipelines
These pipelines utilize the full four-stage process (Summary → QG → VQA → Synthesis).

| Pipeline | Question Generation Model | Execution Command |
| :--- | :--- | :--- |
| **Deepseek** | Deepseek V3.2 (Reasoning) | `python -m bodycam_vqa_pipeline.deepseek_pipeline.copa_video_pipeline_deepseek` |
| **Gemini** | Gemini 2.5 Flash | `python -m bodycam_vqa_pipeline.gemini_pipeline.copa_video_pipeline_gemini` |
| **Qwen** | Qwen3-4B-Thinking-2507 | `python -m bodycam_vqa_pipeline.qwen_pipeline.copa_video_pipeline_qwen` |
| **GRPO FT** | **Fine-tuned** Qwen3-4B (GRPO) | `python -m bodycam_vqa_pipeline.grpo_ft_pipeline.copa_video_pipeline_grpo` |
| **SFT FT** | **Fine-tuned** Qwen3-4B/30B (SFT) | `python -m bodycam_vqa_pipeline.sft_pipeline.sft_pipeline` |

*Note: For the SFT pipeline, you can toggle between the 4B and 30B variants by editing the `sft_question_generation_model` class.*

---

## Baseline (VLM Summary) Pipelines
These pipelines represent a single-pass VLM generation used as a control group for benchmarking.

| Baseline | VLM Engine | Execution Command |
| :--- | :--- | :--- |
| **Gemini Baseline** | Gemini 2.5 Flash | `python -m bodycam_vqa_pipeline.gemini_vlm_summary_baseline.gemini_baseline` |
| **Qwen Baseline** | Qwen3-VL-4B-Instruct | `python -m bodycam_vqa_pipeline.qwen_vlm_summary_baseline.qwen_baseline` |

---

## Configuration Tip
If you are running these pipelines in a headless environment (like a remote GPU server), ensure your directory is set to the project root.
