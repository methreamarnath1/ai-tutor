
import streamlit as st
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, AutoModelForCausalLM, pipeline
from langdetect import detect
from faster_whisper import WhisperModel
import numpy as np
import tempfile
import soundfile as sf
from audio_recorder_streamlit import audio_recorder

# ------------- CONFIG -------------
st.set_page_config(page_title="Local-Language AI Tutor", page_icon="🧭", layout="wide")

@st.cache_resource(show_spinner=True)
def load_llm():
    # Small, CPU-friendly(ish) instruct model with decent multilingual support
    model_name = "Qwen/Qwen2.5-1.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    mdl = AutoModelForCausalLM.from_pretrained(
        model_name,
        trust_remote_code=True,
        device_map="cpu",
    )
    pipe = pipeline(
        "text-generation",
        model=mdl,
        tokenizer=tok,
        max_new_tokens=512,
        do_sample=True,
        temperature=0.7,
        repetition_penalty=1.1,
    )
    return pipe

@st.cache_resource(show_spinner=True)
def load_nllb():
    # Distilled NLLB for translation
    trans_model_name = "facebook/nllb-200-distilled-600M"
    tok = AutoTokenizer.from_pretrained(trans_model_name)
    mdl = AutoModelForSeq2SeqLM.from_pretrained(trans_model_name)
    return tok, mdl

@st.cache_resource(show_spinner=True)
def load_whisper():
    # Use small for CPU; you can bump to medium/large if you have GPU
    return WhisperModel("small", device="cpu", compute_type="int8")

# NLLB language code map for popular Indian languages
LANGS = {
    "Auto-detect": None,
    "English": "eng_Latn",
    "Hindi (हिन्दी)": "hin_Deva",
    "Telugu (తెలుగు)": "tel_Telu",
    "Tamil (தமிழ்)": "tam_Taml",
    "Kannada (ಕನ್ನಡ)": "kan_Knda",
    "Malayalam (മലയാളം)": "mal_Mlym",
    "Marathi (मराठी)": "mar_Deva",
    "Bengali (বাংলা)": "ben_Beng",
    "Gujarati (ગુજરાતી)": "guj_Gujr",
    "Punjabi (ਪੰਜਾਬੀ)": "pan_Guru",
    "Urdu (اردو)": "urd_Arab",
    "Odia (ଓଡ଼ିଆ)": "ory_Orya",
    "Assamese (অসমীয়া)": "asm_Beng"
}

def nllb_translate(text, src_code, tgt_code, tok, mdl, max_length=512):
    if src_code is None:
        # Try to detect; fall back to English if unknown
        try:
            ld = detect(text)
        except Exception:
            ld = "en"
        # crude map
        guess_map = {
            "en": "eng_Latn",
            "hi": "hin_Deva",
            "te": "tel_Telu",
            "ta": "tam_Taml",
            "kn": "kan_Knda",
            "ml": "mal_Mlym",
            "mr": "mar_Deva",
            "bn": "ben_Beng",
            "gu": "guj_Gujr",
            "pa": "pan_Guru",
            "ur": "urd_Arab",
            "or": "ory_Orya",
            "as": "asm_Beng"
        }
        src_code = guess_map.get(ld, "eng_Latn")

    inputs = tok(text, return_tensors="pt")
    generated_tokens = mdl.generate(
        **inputs,
        forced_bos_token_id=tok.convert_tokens_to_ids(tgt_code),
        max_length=max_length
    )
    return tok.batch_decode(generated_tokens, skip_special_tokens=True)[0]

def llm_chat(pipe, system, user):
    prompt = f"<|im_start|>system\n{system}\n<|im_end|>\n<|im_start|>user\n{user}\n<|im_end|>\n<|im_start|>assistant\n"
    out = pipe(prompt)[0]["generated_text"]
    # Extract assistant message (simple split)
    if "<|im_start|>assistant" in out:
        reply = out.split("<|im_start|>assistant")[-1]
    else:
        reply = out
    return reply.strip()

def evaluate_answer(pipe, question, user_answer, rubric_language="eng_Latn"):
    system = (
        "You are a strict but friendly tutor. "
        "First, judge the student's answer concisely. "
        "Then give 2-3 specific pointers for improvement, and a short hint. "
        "Be clear and avoid jargon."
    )
    user = f"Question: {question}\nStudent answer: {user_answer}\nRespond in English."
    feedback = llm_chat(pipe, system, user)
    return feedback

# ------------- UI -------------
st.title("🧭 AI Tutor — Instant help in local languages")
st.caption("Open‑source, Streamlit + Hugging Face, with translation + speech.")

with st.sidebar:
    st.subheader("Language & I/O")
    src_lang = st.selectbox("Input language", list(LANGS.keys()), index=0)
    tgt_lang = st.selectbox("Response language", list(LANGS.keys()), index=1)
    st.markdown("---")
    st.subheader("Speech (optional)")
    mic_on = st.toggle("Use microphone", value=False, help="Record a question using your mic.")
    st.markdown("---")
    st.subheader("Models")
    st.write("LLM: Qwen2.5 1.5B Instruct")
    st.write("Translate: NLLB-200 distilled 600M")
    st.write("ASR: faster-whisper small")

tab1, tab2, tab3 = st.tabs(["Ask the Tutor", "Practice Check", "Settings"])

with tab1:
    st.markdown("#### Ask anything")
    tok, mdl = load_nllb()
    pipe = load_llm()

    user_text = st.text_area("Type your question:", height=130, placeholder="e.g., సమాంతర శ్రేణిలో nవ పదం ఎలా కనుగొనాలి? / How to find the nth term of an AP?")
    audio_bytes = None
    if mic_on:
        st.info("Click to record, click again to stop.")
        audio_bytes = audio_recorder(pause_threshold=3.0)
        if audio_bytes:
            st.audio(audio_bytes, format="audio/wav")

    if st.button("Get help", type="primary"):
        if audio_bytes and len(audio_bytes) > 0:
            with st.spinner("Transcribing..."):
                # Save temp wav
                with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
                    tmp.write(audio_bytes)
                    tmp_path = tmp.name
                # Whisper expects audio file path
                whisper = load_whisper()
                segments, info = whisper.transcribe(tmp_path, beam_size=1)
                transcribed = " ".join([seg.text for seg in segments])
                if user_text:
                    user_text = user_text + "\n" + transcribed
                else:
                    user_text = transcribed

        if not user_text:
            st.warning("Please type or record a question.")
            st.stop()

        # Translate to English for reasoning
        with st.spinner("Translating to English..."):
            en_text = nllb_translate(user_text, LANGS[src_lang], "eng_Latn", tok, mdl)

        # Get answer in English
        with st.spinner("Thinking..."):
            system = "You are a helpful tutor. Explain step-by-step and keep it short, with an example if useful."
            answer_en = llm_chat(pipe, system, en_text)

        # Translate back
        tgt_code = LANGS[tgt_lang] or "eng_Latn"
        with st.spinner("Translating answer..."):
            final_ans = nllb_translate(answer_en, "eng_Latn", tgt_code, tok, mdl)

        st.success("Tutor's answer:")
        st.write(final_ans)

with tab2:
    st.markdown("#### Get feedback on your answer")
    tok, mdl = load_nllb()
    pipe = load_llm()

    q_text = st.text_area("Question", placeholder="Paste the question here.")
    a_text = st.text_area("Your answer", placeholder="Write your attempt here.")
    if st.button("Check my answer ✅"):
        if not q_text or not a_text:
            st.warning("Please paste both question and your answer.")
            st.stop()

        # Translate both to English for evaluation
        with st.spinner("Translating..."):
            q_en = nllb_translate(q_text, LANGS[src_lang], "eng_Latn", tok, mdl)
            a_en = nllb_translate(a_text, LANGS[src_lang], "eng_Latn", tok, mdl)

        with st.spinner("Scoring..."):
            feedback_en = evaluate_answer(pipe, q_en, a_en)

        # Translate feedback to target
        with st.spinner("Translating feedback..."):
            tgt_code = LANGS[tgt_lang] or "eng_Latn"
            feedback_local = nllb_translate(feedback_en, "eng_Latn", tgt_code, tok, mdl)

        st.info("Feedback:")
        st.write(feedback_local)

with tab3:
    st.markdown("#### Tips")
    st.markdown(
        """
- For fastest performance, choose shorter prompts and prefer text input.
- If the Space is slow on CPU, consider switching Space hardware to a small GPU.
- You can replace models in `load_llm()` and `load_nllb()` with your favorites.
- Add more Indian languages by appending their NLLB codes to `LANGS`.
        """
    )
    st.markdown("#### About")
    st.write("Built with Streamlit, Hugging Face Transformers, faster-whisper, and NLLB-200.")

