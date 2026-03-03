# Fine-Tuning
This directory contains all strategies that were used to train models, as well as a model_utils folder containing various helpers

## Standard Fine Tuning
The Standard fine tuning script is contained within the SFT Folder. It incorporates:
* Memory-efficent Training: Uses 4-bit quantization through the BitsandBytes library and QLora to help finetune with less overhead.
* Low-Rank Adaptation: Focuses training on attention layers to minimize the parameters that require training.
* Gradient Checkpointing + Accumulation: Allows for larger batch sizes without running into memory issues.
* Integrated Evaluation: A validation loop is included utilizing Token F1 and BERTScore for better semantic validation.

The functions used for training are in distillation_ft.py
```python
def preprocess_dataset(self):
def init_model(self):
def train(self):
def evaluate(self):
def cleanup(self):
```

Examples of function usage are contained within run_distillation_ft.py

## GRPO
GRPO (Group Relative Policy Optimization) is a reinforcement learning technique that was used to train a Qwen-4B-Thinking model. GRPO works by generating multiple completions for a every prompt, and compares then against each other. The model is rewarded if one of the outputs shows improvement over the relative average, and penalized otherwise.

This implementation of GRPO contains two reward functions:
* format_complexity_score: Checks if the model outputs questions in a specific json format
* gemini_judge_reward: Uses Gemini as a judge to score based on the prompt outlined in GRPO_ft/utils.py


## Helper Functions
A few helper functions are contained in the model_utils folder for preprocessing, evaluation via F1 and BERT score, and loading/saving jsonl files.
