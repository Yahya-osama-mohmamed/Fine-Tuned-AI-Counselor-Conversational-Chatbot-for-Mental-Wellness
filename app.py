import gradio as gr
import torch
from unsloth import FastLanguageModel

def load_model():
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name="fintuned_model",
        max_seq_length=1024,
        dtype=None,  # auto
        load_in_4bit=True,
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    return model, tokenizer, device

model, tokenizer, device = load_model()

INSTRUCTION = "You are a compassionate mental health support assistant, providing encouragement and general information. You do not offer medical, legal, or crisis advice."


def chat(history, user_message):
    messages = [{"role": "system", "content": INSTRUCTION}]
    for past_user, past_bot in history:
        messages.append({"role": "user", "content": past_user})
        messages.append({"role": "assistant", "content": past_bot})
    messages.append({"role": "user", "content": user_message})
    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
        reasoning_effort="medium",
    ).to(device)
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=128,
            do_sample=True,
            temperature=0.7,
            top_p=0.95
        )
    completion = tokenizer.decode(
        output_ids[0, inputs["input_ids"].shape[-1]:],
        skip_special_tokens=True
    ).strip()
    return completion

def gradio_chat_fn(user_message, history=[]):
    if history is None:
        history = []
    response = chat(history, user_message)
    history.append((user_message, response))
    return "", history

DESCRIPTION = """
# Mental Health Support Chatbot 🤖

**Powered by unsloth/gpt-oss-20b, fine-tuned on [Amod Mental Health Counseling Conversations](https://huggingface.co/datasets/Amod/mental_health_counseling_conversations)**

*This tool is for educational and research purposes only. It does not provide medical or crisis advice. For urgent care, please contact professional services.*

---
"""

demo = gr.ChatInterface(
    fn=gradio_chat_fn,
    chatbot=gr.Chatbot(label="Mental Coach"),
    textbox=gr.Textbox(placeholder="How are you feeling today?", label="Type your message here"),
    title="Mental Health Support Chatbot",
    description=DESCRIPTION,
    analytics_enabled=False,
)

def main():
    demo.launch(server_name="0.0.0.0", server_port=7860)

if __name__ == "__main__":
    main()
