RUNNING THE PIPELINE:
    The original pipeline runs through the copa_video_pipeline.py file. Assuming you have everything set up as mentioned in the Needed to Run section, you will be able to run the code through the copa_video_pipeline.sh file (you may have to make modifications to the specifics of the script depending on enviornment)

    If you want to follow the flow of execution, check utils/llm and utils/vlm for the functions and prompts being used

    The output of this file will be a txt file containing the outputs for each section

    The outputs for each video will be:
        VISUAL SUMMARY: An initial summary from the VLM
        STRUCTURED OUTPUT: A structured output containing key details from the transcript and visual summary
        GENERATED QUESTIONS: Questions generated based on the key details from the structured output
        QUESTION ANSWERED: The VLM answers to these questions
        VQA CAPTION: Using all this information, create a video caption
        NON-VQA CAPTION: Video caption with just the visual summary and transcript



    For help with evaluation, please check the readme in evaluation
    