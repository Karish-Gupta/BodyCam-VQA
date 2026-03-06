# BodyCam-VQA 
### *Adaptive Visual Question Answering for Law Enforcement Investitaive Analysis*

[![Dataset](https://img.shields.io/badge/Dataset-HuggingFace-yellow)](https://huggingface.co/datasets/BodyCam-VQA/BWC-VideoText-359)
[![Affiliation](https://img.shields.io/badge/Collaboration-WPI%20x%20Axon-red)](https://www.wpi.edu)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)

**BodyCam-VQA** is an Adaptive Visual Question Answering (VQA) framework engineered specifically for high-stakes law enforcement environments. By employing a structured reasoning approach, our framework extracts fine-grained visual evidence—such as specific officer-citizen interactions and object identification—that traditional single-pass captioning systems often overlook.

---

## Key Contributions 
* **Novel Architecture:** A multi-pass VQA-enhanced pipeline that significantly improves caption factual accuracy and visual density.
* **BWC-VideoText-359 Dataset:** A specialized dataset featuring 359 high-resolution Body-Worn Camera (BWC) clips (60s each) with synchronized transcripts and expert-verified ground truth.
* **Performance Validation:** Comprehensive benchmarking against SOTA closed-source models and fine-tuned open-weight models (Qwen3-4B/30B) using GRPO and SFT.

---

## Architecture
<p align="center">
  <img src="assets/model_architecture.png" height="520" alt="BodyCam-VQA Pipeline Architecture">
</p>

The BodyCam-VQA pipeline operates through four modular stages to ensure forensic-level detail:

1.  **VLM Summarization:** A primary pass generating an initial visual context and baseline caption.
2.  **Question Generation:** Transformation of the summary and transcript into a structured JSON of investigative details, used to trigger four targeted VQA queries.
3.  **VQA (Second Pass):** The VLM re-evaluates the video, directed by specific questions to find nuanced evidence (e.g., "Was a warning issued?" or "Is a weapon visible?").
4.  **Caption Synthesis:** A final LLM integration layer that fuses the original summary with VQA evidence into a cohesive, enriched report.

---

## Evaluation & Dataset
We utilize the **BWC-VideoText-359** dataset, providing a human-evaluated ground truth across three dimensions:

* **Factual Accuracy (Human-Evaluated):** Ratio of grounded statements to total statements; strictly penalizes hallucinations or contradictions.
* **Completeness (LLM-as-a-Judge):** Proportion of "Major Events" successfully captured from the ground truth.
* **Visual Enrichment (LLM-as-a-Judge):** Density of specific visual attributes (objects, environment, actions) identified.

> [!TIP]
> **Dataset Access:** Our full dataset is available on Hugging Face: [BodyCam-VQA/BWC-VideoText-359](https://huggingface.co/datasets/BodyCam-VQA/BWC-VideoText-359)

---

## Experimental Results

### Performance Comparison
*Evaluation averaged across Gemini 2.5 Flash and Deepseek V3.2 as judges.*

| Metric | Visual Sum. (Qwen3) | Visual Sum. (Gemini) | Gemini QA | Deepseek QA | Qwen3 30B (SFT) | Qwen3 4B (GRPO) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Human Factual Acc.** | 0.86 | 0.86 | 0.89 | 0.90 | 0.86 | **0.91** |
| **Completeness (Avg)** | 0.25 | 0.51 | 0.62 | 0.58 | **0.64** | 0.55 |
| **Visual Enrich. (Avg)** | 0.55 | 0.51 | 0.61 | **0.63** | 0.56 | 0.58 |

### Ablation Study: Training Strategy
*Impact of model scale and reinforcement learning (GRPO) on 4B vs 30B parameters.*

| Configuration | HFA ↑ | Comp ↑ | VE ↑ |
| :---: | :---: | :---: | :---: |
| Qwen3 4B QA (Base) | 0.78 | 0.49 | 0.55 |
| Qwen3 4B SFT QA | 0.87 | **0.57** | 0.56 |
| **Qwen3 4B GRPO QA** | **0.91** | 0.55 | **0.58** |
| Qwen3 30B SFT QA | 0.86 | **0.64** | 0.56 |

---

## Quick Start

```bash
# Clone the repository
git clone [https://github.com/Karish-Gupta/BodyCam-VQA.git](https://github.com/Karish-Gupta/BodyCam-VQA.git)

# Navigate to the project
cd BodyCam-VQA

# Install dependencies
pip install -r requirements.txt

```
[Go to bodycam_vqa_pipeline README to see how to run each framework](./bodycam_vqa_pipeline/README.md)