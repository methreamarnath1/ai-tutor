
# 🧭 Local-Language AI Tutor (Streamlit + Hugging Face Spaces)

An open-source Streamlit app you can deploy to **Hugging Face Spaces**.  
Features:
- ✅ Ask questions in your local language (Hindi, Telugu, Tamil, Kannada, Malayalam, Marathi, Bengali, Gujarati, Punjabi, Urdu, Odia, Assamese, English)
- 🔁 Automatic translation via **NLLB‑200 distilled 600M**
- 🤖 Reasoning / tutoring via **Qwen2.5‑1.5B‑Instruct** (CPU-friendly)
- 🎙️ Optional speech input via **faster‑whisper** (small)
- 🧪 Practice mode: paste your answer and get feedback + hints

## Quick Start (Local)

```bash
python -m venv .venv && source .venv/bin/activate  # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Deploy to Hugging Face Spaces

1. Create a new Space → **SDK: Streamlit**.
2. Upload **`app.py`**, **`requirements.txt`**, and **`apt.txt`** to the Space.
3. Click **Restart**. The first build will download models (may take a few minutes).

> Tip: For faster responses, switch the Space hardware to a small GPU if available.

## Customize
- Replace the LLM in `load_llm()` with another instruct model (e.g., `google/gemma-2-2b-it`, `meta-llama/Llama-3.2-3B-Instruct`, `Phi-3-mini-4k-instruct`).  
- Add languages by extending the `LANGS` dict with their NLLB codes.
- Improve language detection by swapping `langdetect` with a stronger detector (e.g., FastText LID).

## Notes
- All models are **open-source** and run via the `transformers` / `faster-whisper` stacks.
- CPU will work, but GPU significantly improves responsiveness.
- This template keeps things simple; you can modularize, add user accounts, or log sessions.
