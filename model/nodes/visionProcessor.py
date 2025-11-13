from model.state import AgentState
import torch
from transformers import AutoProcessor, AutoModelForCausalLM

def parse_ocr(file: str) -> str:
    model_path = 'baidu/ERNIE-4.5-VL-28B-A3B-Thinking'
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        device_map="auto",
        dtype=torch.bfloat16,
        trust_remote_code=True
    )
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    model.add_image_preprocess(processor)

    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "What color clothes is the girl in the picture wearing?"
                },
                {
                    "type": "image_url",
                    "image_url": {
                        "url": file
                    }
                },
            ]
        },
    ]

    text = processor.tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    image_inputs, video_inputs = processor.process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )

    device = next(model.parameters()).device
    inputs = inputs.to(device)

    generated_ids = model.generate(
        inputs=inputs['input_ids'].to(device),
        **inputs,
        max_new_tokens=1024,
        use_cache=False
        )
    output_text = processor.decode(generated_ids[0][len(inputs['input_ids'][0]):])
    print(output_text)

    return output_text

def vision_processor_node(state: AgentState) -> AgentState:
    """
    This node handles the speech to text transcription
    """
    state['input_mode'] = 'image'
    state['user_input'] = parse_ocr(state['file'])
    return state