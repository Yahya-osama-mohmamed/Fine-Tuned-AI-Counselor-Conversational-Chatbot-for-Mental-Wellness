# Mental Coach Chatbot

**Research/academic use only** — Not for medical, crisis, or professional advice!

---

## Overview
This project demonstrates a Large Language Model chatbot for mental health support, fine-tuned on [Amod/Mental Health Counseling Conversations](https://huggingface.co/datasets/Amod/mental_health_counseling_conversations) using adapters/LoRA. The chatbot runs for inference only, via an interactive Gradio UI.

- **Base Model**: Unsloth/gpt-oss-20b (4-bit quantized)
- **Finetuning**: LoRA adapters, stored in `fintuned_model/`
- **Interface**: Gradio web app
- **License**: Research, educational, and academic use only. NO commercial or clinical/medical use. See LICENSE.

---

## Quickstart

### Local
```
pip install -r requirements.txt
python app.py
```

Gradio UI will run at [http://localhost:7860](http://localhost:7860).

### Docker
```
docker build -t mentalcoach .
docker run -p 7860:7860 mentalcoach
```

---

## Citation and Dataset License
This app is based on the [Amod Mental Health Counseling Conversations](https://huggingface.co/datasets/Amod/mental_health_counseling_conversations) dataset:
> Amod. (2025). Mental Health Counseling Conversations [Data set]. Hugging Face. https://huggingface.co/datasets/Amod/mental_health_counseling_conversations

The dataset is released under the RAIL-D license — research and non-commercial academic use only.

**Commercial use requires a donation to the CCC Foundation (see [dataset page](https://huggingface.co/datasets/Amod/mental_health_counseling_conversations)).**

---

## Disclaimer
- This tool is for informational and research purposes only.
- No professional, medical, legal, or crisis advice is provided.
- If you are in distress or need urgent help, please contact a licensed professional or emergency services (e.g., 988 Suicide & Crisis Lifeline in the US).

---

## License
See LICENSE (RAIL-D, research/non-commercial use only).

