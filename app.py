import os
import io
import asyncio
import streamlit as st
import pandas as pd
import edge_tts
import speech_recognition as sr
from streamlit_mic_recorder import mic_recorder
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import CSVLoader, PyPDFLoader
from groq import Groq

# 1. Page Config
st.set_page_config(page_title="AI Virtual Technical Assistant", page_icon="🏭", layout="wide")
st.title("🏭 AI Virtual Technical Assistant - Plant Operations")
st.caption("ChE-445: AI in Chemical Engineering | EndTerm Assessment")

# 2. Direct API Key Handling with Fallback
raw_key = st.secrets.get("GROQ_API_KEY", "")
if not raw_key:
    raw_key = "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"

# Strip unwanted spaces or quotes
GROQ_API_KEY = str(raw_key).strip().replace('"', '').replace("'", "")

try:
    client = Groq(api_key=GROQ_API_KEY)
except Exception as e:
    st.error(f"Groq API Error: {e}")
    st.stop()

# Async helper for Edge TTS Audio Generation
async def generate_speech(text_content):
    communicate = edge_tts.Communicate(text_content, "en-US-ChristopherNeural")
    audio_stream = io.BytesIO()
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            audio_stream.write(chunk["data"])
    audio_stream.seek(0)
    return audio_stream

# 3. Session State
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# 4. Data Processing Sidebar
st.sidebar.header("📁 Operational Data Upload")
uploaded_file = st.sidebar.file_uploader("Upload Plant Log (CSV or PDF)", type=["csv", "pdf"])

if uploaded_file and st.sidebar.button("Process & Index Dataset"):
    with st.spinner("Processing Operational Data..."):
        temp_path = f"temp_{uploaded_file.name}"
        with open(temp_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        try:
            embeddings = load_embeddings()
            if uploaded_file.name.endswith(".csv"):
                loader = CSVLoader(temp_path)
            else:
                loader = PyPDFLoader(temp_path)

            docs = loader.load()
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
            splits = text_splitter.split_documents(docs)
            
            st.session_state.vector_store = FAISS.from_documents(splits, embeddings)
            st.sidebar.success("✅ Operational Data indexed successfully!")
        except Exception as e:
            st.sidebar.error(f"Error processing file: {e}")
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)

# 5. Query Section
st.subheader("💬 Plant Manager Interface")

col1, col2 = st.columns([1, 2])
user_query = ""

with col1:
    st.write("🎙️ **Voice Query:**")
    audio = mic_recorder(start_prompt="Record Voice 🎤", stop_prompt="Stop 🔴", key='recorder')
    if audio and 'bytes' in audio:
        recognizer = sr.Recognizer()
        audio_file = io.BytesIO(audio['bytes'])
        with sr.AudioFile(audio_file) as source:
            audio_data = recognizer.record(source)
            try:
                user_query = recognizer.recognize_google(audio_data)
                st.info(f"**Recognized Speech:** {user_query}")
            except Exception:
                st.warning("Voice samajh nahi aayi, please type karein.")

with col2:
    st.write("⌨️ **Text Query:**")
    text_input = st.text_input("Ask a technical question:", placeholder="e.g., What was the pressure anomaly before the shutdown?")
    if text_input:
        user_query = text_input

# 6. AI Reasoning & Audio Pipeline
if user_query:
    with st.spinner("Analyzing Operational Data..."):
        context = ""
        if st.session_state.vector_store:
            docs = st.session_state.vector_store.similarity_search(user_query, k=3)
            context = "\n".join([doc.page_content for doc in docs])
        else:
            context = "No dataset uploaded yet. Provide analysis using chemical engineering knowledge."

        system_prompt = f"""You are an expert Virtual Technical Assistant representing an absent Section Manager in a Fertilizer Manufacturing Complex (Ammonia, Urea, Utilities).
        Your task is to assist the Plant Manager in reviewing operational data, identifying process anomalies, and proposing data-driven troubleshooting solutions.

        Context:
        {context}
        """

        try:
            response = client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_query}
                ],
                temperature=0.3
            )
            answer = response.choices[0].message.content

            # Audio output with edge-tts
            audio_bytes = asyncio.run(generate_speech(answer))

            st.session_state.chat_history.append({"query": user_query, "answer": answer, "audio": audio_bytes})
        except Exception as err:
            st.error(f"Error: {err}")

# 7. Response Display
if st.session_state.chat_history:
    st.markdown("---")
    latest = st.session_state.chat_history[-1]
    st.markdown(f"**Query:** {latest['query']}")
    st.markdown(f"**Technical Response:**\n{latest['answer']}")
    st.audio(latest['audio'], format='audio/mp3')
