# MODELS

This repository uses multiple models 

All models are structured as classes with an _init_ function that takes in a valid model name. The allowed models will be detailed in each section.

Example generic model initialization:
```python
model = Model() #Uses the model 
#OR
model = Model(model_name = "model-name")
```

## Deepseek
NOTE: Requires Deepseek API Token (paid)
The Deepseek model can be initialized via:
```python
deepseek = DeepSeekModel() #Uses the model 
#OR
deepseek = DeepSeekModel(model_name = "deepseek-reasoner")
```
Any deepseek model can be used here, however most users will use either deepseek-reasoner or deepseek-chat here.

This model contains 2 functions:
```python
def eval(self, prompt: str, system_message: Optional[str] = None, temperature: float = 0.1, json_mode: bool = False) 
def generate_questions(self, structured_output: Dict[str, Any]):
```
eval(): Generic command for running evaluation
generate_questions(): Generates questions based on structured_output passed into it

## Gemini
NOTE: Requires Gemini API Token (paid)
The Gemini model can be initialized via:
```python
gemini = GeminiModel() #Uses the model 
#OR
gemini = GeminiModel(model_name = "gemini-2.5-flash")
```
Any gemini model that supports video input works here.

This functions this model has are:
```python
def generate_ground_truths(self, transcript, video_path):
def generate_vlm_summary(self, video_path, transcript):
def generate_structured_details(self, vlm_summary):
def generate_questions(self, structured_output):
def answer_questions(self, video_path, generated_qs):
def generate_qa_caption(self, vlm_summary, vlm_answers):
```
All the generate functions will generate the corresponding output (see the gemini_model file for the specific prompts)

## GRPO_Question_Generator/Question_Generator_Model
These two models are functionally the same, but are seperated for ease of use due to slight parameter changes with each. 

Initializing:
```python
questiongenerationmodel = QuestionGenerationModel() 
questiongenerationmodelgrpo = QuestionGenerationModelGRPO()
```

Any Qwen3 Model can be used here as inputs, however only Qwen3-4B-Thinking-2507 and Qwen3-30B-A3B-Instruct have been tested

Both models contain a single function:
```python
def generate_questions(self, structured_output):
```

## Qwen3_VL
The Qwen3_VL Model can be initialized via:
```python
qwenVideo = Qwen3VL()
```

Any Qwen3 model that supports multimodal input can be used here.

The Qwen3 model contains a single function:
```python
def generate_vlm_summary(self, video, transcript):
```


### Enviornmnet Variables
The .env file located in this folder is where API Keys should be stored:
```bash
GEMINI_API_KEY="key"
DEEPSEEK_API_KEY="key"
```

If you are using either of these APIs paste your token here.