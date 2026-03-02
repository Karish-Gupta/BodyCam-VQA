from unsloth import FastLanguageModel
from models.prompts import generate_questions_qwen_system_prompt
import torch
from huggingface_hub import login
import os
import re

# Login to HF CLI
if "HF_TOKEN" in os.environ:
   login(token=os.environ["HF_TOKEN"])
   
class QuestionGenerationModelGRPO:
    def __init__(self, model_path="grpo_saved_model"):
        self.model, self.tokenizer = FastLanguageModel.from_pretrained(
            model_name = model_path,
            max_seq_length = 4096,
            dtype = None,
            load_in_4bit = True,
        )
        
        FastLanguageModel.for_inference(self.model)
        self.model.eval()
        print("Model loaded successfully.")
        
    def invoke(self, prompt):
        inputs = self.tokenizer(prompt, return_tensors="pt").to("cuda")
    
        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs, 
                max_new_tokens=1024,
                temperature=0.1,
                top_p=0.9,
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id
            )

        generated_tokens = outputs[0][inputs.input_ids.shape[1]:]
        generated_response = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)

        return generated_response
        
    def generate_questions(self, structured_output):
        system_prompt = generate_questions_qwen_system_prompt()
        
        user_prompt = f"Structured information provided:\n {structured_output}"

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]

        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        
        raw_response = self.invoke(prompt)
        
        # Isolate the actual response from the thought process
        if "</think>" in raw_response:
            # We take everything after the first occurrence of </think>
            actual_output = raw_response.split("</think>", 1)[1].strip()
        else:
            actual_output = raw_response.strip()

        # Try to extract from <question> tags within that clean output
        match = re.search(r"<question>(.*?)</question>", actual_output, re.DOTALL | re.IGNORECASE)
        
        if match:
            return match.group(1).strip()
        
        # Fallback - return the clean output without the "think" block
        print("Warning: <question> tags not found in final response.")
        return actual_output