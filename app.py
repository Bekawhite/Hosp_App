# GPU_app.py
"""
Health Chatbot - Integrated Streamlit App (Phase 1 + Phase 2 + Phase 3)
Features:
 - Generates knowledge base (Phase 1) if missing (basic English + Swahili QA)
 - Loads knowledge base and provides keyword fallback matching
 - Optional: load fine-tuned Hugging Face QA & Intent models (HF directories)
 - Optional: load ONNX models (qa_model.onnx, intent_model.onnx)
 - STT: Vosk (if installed & model provided) via uploaded audio files
 - TTS: gTTS (preferred for browser playback) or pyttsx3 fallback
 - Streamlit UI for text questions, audio uploads, KB browsing, model controls
"""

import streamlit as st
import os
import io
import json
import tempfile
import threading
from datetime import datetime
from typing import Optional, Tuple, Dict, Any, List

# ML libs (optional)
try:
    import torch
except Exception:
    torch = None

try:
    from transformers import pipeline, AutoTokenizer, AutoModelForQuestionAnswering, AutoModelForSequenceClassification
except Exception:
    pipeline = None

# ONNX runtime for inference if ONNX models available
try:
    import onnxruntime as ort
except Exception:
    ort = None

# STT/TTS optional libs
try:
    import vosk
    VOSK_AVAILABLE = True
except Exception:
    vosk = None
    VOSK_AVAILABLE = False

try:
    from gtts import gTTS
    GTTS_AVAILABLE = True
except Exception:
    gTTS = None
    GTTS_AVAILABLE = False

try:
    import pyttsx3
    PYTTSX3_AVAILABLE = True
except Exception:
    pyttsx3 = None
    PYTTSX3_AVAILABLE = False

# audio file reader for inspection
try:
    import soundfile as sf
    SF_AVAILABLE = True
except Exception:
    sf = None
    SF_AVAILABLE = False

st.set_page_config(page_title="Health Chatbot (Integrated)", layout="wide")
st.title("🏥 Health Chatbot — Integrated (Phase 1 ➜ Phase 3)")

# --------------------------
# Phase 1: KB generator (safe minimal KB)
# --------------------------
class HealthChatbotDataGenerator:
    def __init__(self):
        self.topics = {
            'hiv_prevention': {'en': 'HIV Transmission Prevention', 'sw': 'Kuzuia Usambazaji wa UKIMWI'},
            'cholera_symptoms': {'en': 'Symptoms of Cholera', 'sw': 'Dalili za Kipindupindu'},
            'handwashing': {'en': 'Importance of Handwashing', 'sw': 'Umuhimu wa Kuosha Mikono'},
            'water_safety': {'en': 'Water Safety and Treatment', 'sw': 'Usalama wa Maji na Matibabu'},
            'malaria_prevention': {'en': 'Malaria Prevention', 'sw': 'Kuzuia Malaria'}
        }
        self.generated_data = {'en': [], 'sw': []}

    def generate_questions_answers(self):
        # (Using the sets from your Phase 1 — shortened here for brevity)
        hiv_q_en = [
            "How is HIV transmitted?", "What are ways to prevent HIV infection?",
            "Can HIV be spread through mosquito bites?"
        ]
        hiv_a_en = [
            "HIV is transmitted through unprotected sex, sharing needles, or mother-to-child during pregnancy, delivery, or breastfeeding.",
            "Prevent HIV by using condoms, regular testing, avoiding needle sharing, and considering PrEP.",
            "No — HIV is not spread by mosquitoes."
        ]
        hiv_q_sw = ["Je, UKIMWI husambazaje?", "Ni njia gani za kuzuia UKIMWI?", "Je, mbu wanaweza kusambaza UKIMWI?"]
        hiv_a_sw = [
            "UKIMWI husambazwa kwa ngono isiyo salama, kushiriki sindano, au kutoka kwa mama kwa mtoto wakati wa ujauzito, kujifungua au kunyonyesha.",
            "Zuia UKIMWI kwa kondomi, uchunguzi wa mara kwa mara, kuepuka kushiriki sindano, na PrEP.",
            "Hapana — mbu hawawezi kusambaza UKIMWI."
        ]

        cholera_q_en = ["What are the symptoms of cholera?", "How quickly do cholera symptoms appear?"]
        cholera_a_en = [
            "Cholera causes severe watery diarrhea, vomiting, leg cramps, and dehydration; stools often look like 'rice water'.",
            "Symptoms can appear within hours up to 5 days, usually 2-3 days."
        ]
        cholera_q_sw = ["Je, ni dalili gani za kipindupindu?", "Dalili zinaonekana lini?"]
        cholera_a_sw = [
            "Dalili ni kuharisha maji makali, kutapika, kukakamaa kwa miguu na kutokwa na maji mwilini.",
            "Dalili zinaweza kuonekana ndani ya masaa machache hadi siku 5."
        ]

        # Handwashing
        hand_q_en = ["Why is handwashing important?", "When should I wash my hands?"]
        hand_a_en = ["Handwashing prevents many infections and reduces spread of disease.", "Wash hands after using toilet, before eating and after caring for sick people."]
        hand_q_sw = ["Kwa nini kuosha mikono ni muhimu?", "Ni lini ni lazima kuosha mikono?"]
        hand_a_sw = ["Kuosha mikono kunazuia maambukizi mengi.", "Osha mikono baada ya kutumia choo, kabla ya kula na baada ya kumtunza mgonjwa."]

        # Combine into generated_data
        def add_pairs(topic_id, q_en, a_en, q_sw, a_sw):
            for i in range(min(len(q_en), len(q_sw))):
                self.generated_data['en'].append({
                    'topic': self.topics[topic_id]['en'],
                    'question': q_en[i].lower(),
                    'answer': a_en[i],
                    'language': 'en',
                    'topic_id': topic_id
                })
                self.generated_data['sw'].append({
                    'topic': self.topics[topic_id]['sw'],
                    'question': q_sw[i].lower(),
                    'answer': a_sw[i],
                    'language': 'sw',
                    'topic_id': topic_id
                })

        add_pairs('hiv_prevention', hiv_q_en, hiv_a_en, hiv_q_sw, hiv_a_sw)
        add_pairs('cholera_symptoms', cholera_q_en, cholera_a_en, cholera_q_sw, cholera_a_sw)
        add_pairs('handwashing', hand_q_en, hand_a_en, hand_q_sw, hand_a_sw)

    def create_knowledge_base(self, path='health_knowledge_base.json'):
        knowledge_base = []
        for lang in ['en', 'sw']:
            for item in self.generated_data[lang]:
                knowledge_base.append({
                    'topic': item['topic'],
                    'question': item['question'],
                    'answer': item['answer'],
                    'language': lang,
                    'topic_id': item['topic_id'],
                    'timestamp': datetime.now().isoformat()
                })
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(knowledge_base, f, indent=2, ensure_ascii=False)
        return knowledge_base

# --------------------------
# Phase 2 + Phase 3: Chatbot class (KB loading, STT, TTS, model hooks)
# --------------------------
class HealthChatbot:
    def __init__(self):
        self.knowledge_base = []
        self.current_language = "en"
        self.stt_model = None
        self.qa_pipeline = None
        self.intent_pipeline = None
        self.qa_onnx_sess = None
        self.intent_onnx_sess = None
        self.intent_label_map = None
        self.tts_mode = "gTTS" if GTTS_AVAILABLE else ("pyttsx3" if PYTTSX3_AVAILABLE else None)
        self.load_knowledge_base()

    def load_knowledge_base(self, path='health_knowledge_base.json'):
        if os.path.exists(path):
            try:
                with open(path, 'r', encoding='utf-8') as f:
                    self.knowledge_base = json.load(f)
                return True
            except Exception as e:
                st.error(f"Error reading knowledge base: {e}")
                self.knowledge_base = []
                return False
        else:
            st.info("Knowledge base not found. You can generate a basic KB from sidebar.")
            self.knowledge_base = []
            return False

    def find_best_match(self, user_question: str):
        user_words = set(user_question.lower().split())
        best = None
        best_score = 0
        for entry in self.knowledge_base:
            if entry.get("language", "en") != self.current_language:
                continue
            q_words = set(entry.get("question","").lower().split())
            score = len(user_words & q_words)
            if user_question.lower() in entry.get("question","").lower():
                score += 5
            if score > best_score:
                best_score = score
                best = entry
        return best if best_score > 0 else None

    # Vosk initialization
    def init_vosk(self, model_path="vosk-model-small-en-us-0.15"):
        if not VOSK_AVAILABLE:
            st.warning("Vosk not installed.")
            return False
        if not os.path.exists(model_path):
            st.warning(f"Vosk model folder not found at: {model_path}")
            return False
        try:
            self.stt_model = vosk.Model(model_path)
            st.success("Vosk model loaded.")
            return True
        except Exception as e:
            st.error(f"Vosk load error: {e}")
            self.stt_model = None
            return False

    def speech_to_text_vosk(self, wav_bytes: bytes) -> str:
        if self.stt_model is None:
            return ""
        try:
            import wave, json
            wf = wave.open(io.BytesIO(wav_bytes), 'rb')
            rec = vosk.KaldiRecognizer(self.stt_model, wf.getframerate())
            results = []
            while True:
                data = wf.readframes(4000)
                if len(data) == 0:
                    break
                if rec.AcceptWaveform(data):
                    r = json.loads(rec.Result())
                    results.append(r.get("text",""))
            final = json.loads(rec.FinalResult()).get("text","")
            if final:
                results.append(final)
            transcript = " ".join([r for r in results if r]).strip()
            return transcript.lower()
        except Exception as e:
            st.error(f"Vosk STT error: {e}")
            return ""

    def text_to_speech(self, text: str, lang: str = "en"):
        if not text:
            return None
        # gTTS -> mp3 bytes
        if GTTS_AVAILABLE:
            try:
                tts = gTTS(text=text, lang=lang if lang in ["en","sw"] else "en")
                tmp = io.BytesIO()
                tts.write_to_fp(tmp)
                tmp.seek(0)
                return tmp.read()
            except Exception as e:
                st.error(f"gTTS error: {e}")
        # pyttsx3 fallback -> produce wav bytes
        if PYTTSX3_AVAILABLE:
            try:
                engine = pyttsx3.init()
                tmpfile = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
                tmpfile.close()
                engine.save_to_file(text, tmpfile.name)
                engine.runAndWait()
                with open(tmpfile.name, "rb") as f:
                    data = f.read()
                os.unlink(tmpfile.name)
                return data
            except Exception as e:
                st.error(f"pyttsx3 error: {e}")
        return None

    # HF pipeline loading hooks
    def load_transformers_pipelines(self, qa_dir="./fine_tuned_qa_model", intent_dir="./fine_tuned_intent_model"):
        if pipeline is None:
            st.warning("Transformers not installed.")
            return False
        loaded_any = False
        try:
            if os.path.exists(qa_dir):
                self.qa_pipeline = pipeline("question-answering", model=qa_dir, tokenizer=qa_dir,
                                           device=0 if torch is not None and torch.cuda.is_available() else -1)
                st.success("QA pipeline loaded.")
                loaded_any = True
            else:
                st.info("No HF QA model directory found.")
        except Exception as e:
            st.error(f"Error loading QA HF model: {e}")
            self.qa_pipeline = None
        try:
            if os.path.exists(intent_dir):
                self.intent_pipeline = pipeline("text-classification", model=intent_dir, tokenizer=intent_dir,
                                                device=0 if torch is not None and torch.cuda.is_available() else -1)
                st.success("Intent pipeline loaded.")
                # Try to pick up mapping file
                map_path = os.path.join(intent_dir, "intent_labels.json")
                if os.path.exists(map_path):
                    with open(map_path, 'r') as f:
                        mapping = json.load(f)
                    self.intent_label_map = {v:k for k,v in mapping.items()}
                loaded_any = True
            else:
                st.info("No HF intent model directory found.")
        except Exception as e:
            st.error(f"Error loading Intent HF model: {e}")
            self.intent_pipeline = None
        return loaded_any

    # ONNX hooks
    def load_onnx_sessions(self, qa_path="./qa_model.onnx", intent_path="./intent_model.onnx"):
        if ort is None:
            st.warning("ONNX Runtime not installed.")
            return False
        loaded_any = False
        try:
            if os.path.exists(qa_path):
                self.qa_onnx_sess = ort.InferenceSession(qa_path)
                st.success("QA ONNX loaded.")
                loaded_any = True
            else:
                st.info("No QA ONNX file found.")
        except Exception as e:
            st.error(f"ONNX QA load error: {e}")
            self.qa_onnx_sess = None
        try:
            if os.path.exists(intent_path):
                self.intent_onnx_sess = ort.InferenceSession(intent_path)
                st.success("Intent ONNX loaded.")
                loaded_any = True
            else:
                st.info("No Intent ONNX file found.")
        except Exception as e:
            st.error(f"ONNX Intent load error: {e}")
            self.intent_onnx_sess = None
        return loaded_any

    # Basic HF QA wrapper
    def answer_with_qa_pipeline(self, question: str, context: str) -> Tuple[str, float]:
        if self.qa_pipeline is None:
            return "", 0.0
        try:
            out = self.qa_pipeline(question=question, context=context)
            return out.get("answer",""), float(out.get("score",0.0))
        except Exception as e:
            st.error(f"QA pipeline inference error: {e}")
            return "", 0.0

    def build_context_by_topic(self, topic_id: str, max_items: int = 5):
        parts = [e.get("answer","") for e in self.knowledge_base if e.get("topic_id")==topic_id and e.get("language")==self.current_language]
        if not parts:
            parts = [e.get("answer","") for e in self.knowledge_base if e.get("language")==self.current_language][:max_items]
        return " ".join(parts)

    def process_question(self, user_question: str) -> Tuple[str,str]:
        q = user_question.strip()
        if not q:
            return ("", "Low")
        # 1) exact or keyword KB match
        kb_match = self.find_best_match(q)
        if kb_match:
            return (kb_match.get("answer",""), "High (KB match)")
        # 2) intent model -> context -> QA pipeline
        if self.intent_pipeline:
            try:
                res = self.intent_pipeline(q)
                if isinstance(res, list) and res:
                    label = res[0].get('label','')
                    score = float(res[0].get('score',0.0))
                    # Try to resolve label -> topic_id
                    topic_id = None
                    if self.intent_label_map:
                        try:
                            idx = int(label.replace("LABEL_",""))
                            topic_id = self.intent_label_map.get(idx)
                        except:
                            # fallback: look for label text in mapping values
                            for idx, tid in self.intent_label_map.items():
                                if str(tid).lower() == label.lower():
                                    topic_id = tid; break
                    # If we have a topic_id, get context and ask QA
                    if topic_id:
                        context = self.build_context_by_topic(topic_id)
                        if self.qa_pipeline:
                            answer, a_score = self.answer_with_qa_pipeline(q, context)
                            if answer:
                                return (answer, f"High (Intent+QA; {a_score:.2f})")
                        # fallback to a KB entry for that topic
                        for e in self.knowledge_base:
                            if e.get("topic_id")==topic_id and e.get("language")==self.current_language:
                                return (e.get("answer",""), "Medium (Intent -> KB)")
            except Exception as e:
                st.error(f"Intent inference error: {e}")

        # 3) global QA pipeline (if available)
        if self.qa_pipeline:
            try:
                context = " ".join([e.get("answer","") for e in self.knowledge_base if e.get("language")==self.current_language][:20])
                ans, score = self.answer_with_qa_pipeline(q, context)
                if ans:
                    return (ans, f"High (QA; {score:.2f})")
            except Exception as e:
                st.error(f"QA inference error: {e}")

        # 4) fallback message
        if self.current_language == "en":
            return ("I couldn't find an answer. Try asking about HIV, cholera, or hygiene, or generate/train models for better results.", "Low")
        else:
            return ("Sikuweza kupata jibu. Jaribu kuuliza kuhusu UKIMWI, kipindupindu, au usafi.", "Low")

    def toggle_language(self) -> str:
        self.current_language = "sw" if self.current_language=="en" else "en"
        return "Swahili" if self.current_language=="sw" else "English"

# --------------------------
# Streamlit UI
# --------------------------
# initialize objects in session_state
if "bot" not in st.session_state:
    st.session_state.bot = HealthChatbot()
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []  # list of (role, text, timestamp)

bot: HealthChatbot = st.session_state.bot

# Sidebar controls
st.sidebar.header("Controls & Models")

with st.sidebar.expander("Phase 1: Knowledge Base"):
    st.write("If you don't have `health_knowledge_base.json`, generate a basic one below.")
    if st.button("Generate basic KB (Phase 1)"):
        gen = HealthChatbotDataGenerator()
        gen.generate_questions_answers()
        kb = gen.create_knowledge_base()
        st.success(f"Generated KB with {len(kb)} entries and saved to health_knowledge_base.json")
        bot.load_knowledge_base()

with st.sidebar.expander("Load models (Phase 3)"):
    if st.button("Load HuggingFace pipelines (fine_tuned_qa_model / fine_tuned_intent_model)"):
        with st.spinner("Loading HF pipelines..."):
            ok = bot.load_transformers_pipelines()
            if ok:
                st.success("HF pipelines loaded (if directories exist).")
            else:
                st.info("HF pipelines not loaded (directories missing or error).")
    if st.button("Load ONNX models (qa_model.onnx / intent_model.onnx)"):
        with st.spinner("Loading ONNX sessions..."):
            ok = bot.load_onnx_sessions()
            if ok:
                st.success("ONNX sessions loaded (if files exist).")
            else:
                st.info("ONNX sessions not loaded (files missing or error).")

with st.sidebar.expander("Vosk STT"):
    st.write("If you want STT with local Vosk, place a Vosk model folder (e.g. 'vosk-model-small-en-us-0.15') and initialize it.")
    vosk_path = st.text_input("Vosk model path", value="vosk-model-small-en-us-0.15")
    if st.button("Init Vosk model"):
        bot.init_vosk(vosk_path)

with st.sidebar.expander("TTS Options"):
    st.write(f"Configured TTS: {bot.tts_mode}")
    st.write("gTTS requires internet and returns mp3 bytes playable by the browser. pyttsx3 works offline but may be platform-dependent.")

# top controls (language toggle)
col_left, col_right = st.columns([3,1])
with col_right:
    if st.button("Switch Language"):
        new_lang = bot.toggle_language()
        st.success(f"Language switched to {new_lang}")

st.markdown("### Conversation")
chat_area = st.container()

# display chat history
with chat_area:
    for entry in st.session_state.chat_history:
        role, text, ts = entry
        if role == "You":
            st.markdown(f"**👤 You ({ts}):** {text}")
        else:
            st.markdown(f"**🤖 Bot ({ts}):** {text}")

st.write("---")
st.write("You can type a question or upload an audio file (WAV/MP3).")

# input & audio upload
user_input = st.text_input("Type your question here", key="user_input")
send = st.button("Send")

audio_file = st.file_uploader("Upload audio (WAV/MP3) for STT (optional)", type=["wav","mp3","m4a","ogg"])

def add_to_history(role: str, text: str):
    st.session_state.chat_history.append((role, text, datetime.now().strftime("%H:%M:%S")))

def handle_message(msg: str):
    add_to_history("You", msg)
    with st.spinner("Processing..."):
        resp, conf = bot.process_question(msg)
    add_to_history("Bot", f"{resp}    _(Confidence: {conf})_")
    # attempt TTS
    tts_bytes = bot.text_to_speech(resp, lang=bot.current_language)
    if tts_bytes:
        st.audio(tts_bytes)

# If send clicked
if send and user_input:
    handle_message(user_input)
    st.experimental_rerun()

# If audio file uploaded: try to transcribe (Vosk) then handle
if audio_file is not None:
    audio_bytes = audio_file.read()
    st.audio(audio_bytes)  # preview
    transcription = ""
    if bot.stt_model is not None:
        with st.spinner("Transcribing with Vosk..."):
            transcription = bot.speech_to_text_vosk(audio_bytes)
            if transcription:
                st.success("Transcription: " + transcription)
                handle_message(transcription)
            else:
                st.warning("Vosk returned empty transcription.")
    else:
        # if soundfile available, inspect sample rate — advise user
        if SF_AVAILABLE:
            try:
                data, sr = sf.read(io.BytesIO(audio_bytes))
                st.info(f"Uploaded audio sample rate: {sr} Hz. No STT model loaded; initialize Vosk or type your question.")
            except Exception:
                st.info("Uploaded audio could not be parsed locally. No STT model loaded.")
        else:
            st.info("soundfile not available to inspect audio. Initialize Vosk to transcribe.")

# Quick knowledge base browser
with st.expander("Browse Knowledge Base (sample)"):
    if bot.knowledge_base:
        en_samples = [e for e in bot.knowledge_base if e.get("language")=="en"][:6]
        sw_samples = [e for e in bot.knowledge_base if e.get("language")=="sw"][:6]
        st.markdown("**English (sample):**")
        for e in en_samples:
            st.write(f"- **{e.get('topic')}** — Q: {e.get('question')} → A: {e.get('answer')}")
        st.markdown("**Swahili (sample):**")
        for e in sw_samples:
            st.write(f"- **{e.get('topic')}** — Q: {e.get('question')} → A: {e.get('answer')}")
    else:
        st.info("No KB loaded. Use sidebar to generate a basic KB or place `health_knowledge_base.json` here.")

# Diagnostics & help
with st.expander("Helpful Tips & Diagnostics"):
    st.write(f"- Torch available: {'Yes' if torch is not None else 'No'}")
    if torch is not None:
        st.write(f"  - CUDA available: {'Yes' if torch.cuda.is_available() else 'No'}")
        if torch.cuda.is_available():
            try:
                st.write(f"  - GPU: {torch.cuda.get_device_name(0)}")
            except Exception:
                pass
    st.write(f"- Vosk installed: {VOSK_AVAILABLE}")
    st.write(f"- gTTS installed: {GTTS_AVAILABLE} (requires internet at runtime)")
    st.write(f"- pyttsx3 installed: {PYTTSX3_AVAILABLE}")
    st.write(f"- ONNX Runtime: {'Yes' if ort is not None else 'No'}")
    st.write("Model notes:")
    st.write(" - To use fine-tuned HF models, place directories `fine_tuned_qa_model/` and `fine_tuned_intent_model/` and click the sidebar button.")
    st.write(" - To use ONNX, place `qa_model.onnx` and/or `intent_model.onnx` and click the sidebar button.")
    st.write(" - For local STT with Vosk, download a Vosk model and initialize it in the sidebar.")
    st.write(" - For live browser microphone recording, consider adding `streamlit-webrtc` in the future.")

st.write("---")
st.caption("Built with Streamlit. Keep models and KB in the same folder as this script (or generate the KB).")
