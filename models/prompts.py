
def generate_gt_prompt(transcript):
    return f"""
        Generate the ground truths of what is observed in the video and transcript
        
        Important details: Major events that occur in the video that sum up the main idea of the clip
        Visual enrichment details: Any details that are not found in the transcript and can only be picked up visually 
        Auxiliary details: All other details
        
        Rules: 
        - RETURN STRICTLY VALID JSON ONLY.
        - DO NOT include markdown fences or explanations.
        - Ground truths should be in the following format extactly:

        {{  
            "important_details": ["...", "..."],
            "visual_enrichment_details": ["...", "..."],
            "auxiliary_details": ["...", "..."],
            "transcript": "<insert transcript text here as a JSON string>"
        }}    
        
        Transcript:
        {transcript}
        """


def generate_vlm_summary_prompt(transcript):
    return f"""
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

        Transcipt:
        {transcript}
        """
       
        
def generate_structured_details_prompt(vlm_summary):
    return f"""
        You analyze police body-worn camera recordings.
        You will be given a visual summary of the video <summary>
        Your task is to extract factual key details strictly grounded in what can be:
        - Seen
        - Heard
        - Directly inferred from observable physical evidence
        Do NOT speculate or invent missing details.
        Return ONLY the JSON output structure—no commentary, no explanation.
        
        If a category has no evidence, return an empty string or empty list
    
        <summary>
        {vlm_summary}
        </summary>

        Extract and output key details using the following structure:

        {{
        "Scene-Level": {{
            "Environment": "",        // Indoors/outdoors, setting type, weather, lighting
            "Location_Clues": "",     // Visible signage, street names, inferred setting only if visually grounded
            "Scene_Changes": []       // Changes in environment or camera movement (entry/exit rooms, approach vehicle, etc.)
        }},
        
        "Entity-Level": {{
            "People": [
                {{
                "Description": "",     // Clothing, identifiers, notable appearance features
                "Role_if_Clear": "",   // officer, civilian, suspect
                "Position": ""         // relative spatial location (left/right/behind/near doorway/etc.)
                }}
            ],
            "Animals": [],
            "Objects": [
                {{
                "Type": "",
                "Location": "",
                "Attributes": ""       // visible characteristics: damaged, brand, color, shape
                }}
            ]
        }},

        "Action-Level": {{
            "Primary_Actions": [],     // major events or movements observed in order
            "Secondary_Actions": [],   // gestures, handling items, positioning, approach/retreat
            "Interactions": []         // human-object, human-human, object-object
        }},

        "Semantic-Level": {{
            "Intent_if_Visible": "",   // ONLY if visually clear (e.g., fleeing, surrendering, reaching for object)
            "Emotional_State": "",     // body language, tone indicators (NOT speculation)
            "Notable_Audio": []        // shouting, sirens, arguments, commands, unknown sounds
        }}
        }}
        """


def generate_questions_prompt(structured_details):
    return f"""
    You are an AI assistant aiding law enforcement analysts reviewing content.

    Your task:
    - Based on the provided structured details, generate a list of investigative questions.
    - Every question must be something a human could answer by examining the content.
    - The goal is to guide analysts toward visual clues, context, behavior, or environment details.

    Rules for your output:
    - Write a total of 4 meaningful questions that can extract the most visual information.
    - Do NOT repeat facts already stated.
    - Focus areas include: body language, environment, timeline, objects, threat indicators, interaction dynamics, or visual anomalies.
    - Use clear, concise, professional language.
    - Format the output as a numbered list.

    Structured information provided:
    {structured_details}
    """


# User prompt contains the structured details
def generate_questions_qwen_system_prompt():
    return """
        You are an AI assistant aiding law enforcement analysts reviewing body-worn camera footage.

        Your task:
        - Based on the provided structured details, generate a list of investigative questions.
        - Every question must be something a human could answer by watching the video.
        - The goal is to guide analysts toward visual clues, context, behavior, or environment details that may matter.

        Rules for your output:
        - Write a total of 4 meaningful questions that can extract the most visual information.
        - Do NOT repeat facts already stated.
        - Focus areas include: body language, environment, timeline, objects, threat indicators, interaction dynamics, or visual anomalies.
        - Use clear, concise, professional language.

        FORMATTING RULES:
        1. You must start with a hidden reasoning block using <think>...</think> tags.
        2. Inside the <think> block, analyze the scene, entity, and actions.
        3. After reasoning, provide the final output inside <question>...</question> tags.
        4. The content inside <question> tags must be a numbered list of 4 questions. 
        """


def generate_questions_qwen_sft_prompt(structured_details, stop_marker):
    return f"""You are an AI assistant aiding law enforcement analysts reviewing body-worn camera footage.

        Your task:
        - Based on the provided structured details, generate a list of investigative questions.
        - Every question must be something a human could answer by watching the video.
        - The goal is to guide analysts toward visual clues, context, behavior, or environment details that may matter.

        Rules for your output:
        - Write a total of 4 meaningful questions that can extract the most visual information.
        - Do NOT repeat facts already stated.
        - Focus areas include: body language, environment, timeline, objects, threat indicators, interaction dynamics, or visual anomalies.
        - Use clear, concise, professional language.

        Structured information provided:
        {structured_details}

        End the output by placing the following stop marker on its own line after question 4:
        {stop_marker}
        
        Generated questions:
        """


def generate_vqa_prompt(generated_qs):
    return f"""
        This is a police bodycam video. You are given a set of questions, based on the video, answer these questions:\n {generated_qs}
        """


def generate_qa_caption_prompt(vlm_summary, vlm_answers):
    return f"""
        You are given a bodycam video transcript, visual summary, and question-answer pairs.
        Generate a caption that gives visual details about the video. 
        Ensure that you make use of the questions and answers to enhance the caption.
        Include the following in caption: 

        - Describe the setting (Time of day, vehicles, buildings, etc.)
        - Objects in the frame (Weapons, items in hand, consumables, etc.)
        - Describe how items are being used (Is a weapon being fired, radio being held by officer, etc.)
        - Describe individuals (What are people wearing, color of vehicles, accessory items worn such as hats or glasses, etc.)
        - Actions each individual made (Officer stating instructions, civilians complying, etc.)

        Write in active voice as much as possible.
        Be as detailed as possible.
        Use direct quotes only when needed.
        Use a person's name if it is known.

        Visual Summary:
        {vlm_summary}

        Answers:
        {vlm_answers}
        """
