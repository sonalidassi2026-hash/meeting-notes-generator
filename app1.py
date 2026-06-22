import os
from datetime import datetime
from typing import Dict, List, Optional

import requests
import streamlit as st


# ============================================================
# App Configuration
# ============================================================

st.set_page_config(
    page_title="Meeting & Lecture Notes Generator",
    page_icon="📝",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# Session State
# ============================================================

def initialize_session_state() -> None:
    defaults = {
        "transcript": "",
        "analysis": {},
        "chat_messages": [],
        "last_uploaded_file_name": None,
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


initialize_session_state()


# ============================================================
# LLM Utility Layer
# ============================================================

def call_llm(
    prompt: str,
    provider: str,
    system_prompt: str = "",
    temperature: float = 0.2,
) -> str:
    """
    Central LLM utility.

    This is the only function the app should use to call an LLM.
    Later, you can connect:
    - Gemini API
    - Claude API
    - OpenAI-compatible APIs
    - Local Ollama models

    Current implementation returns a deterministic mock response so the
    hackathon prototype is runnable without credentials.
    """

    try:
        if provider == "Cloud API (Gemini/Claude)":
            return mock_cloud_llm_response(prompt, system_prompt)

        if provider == "Local LLM (Ollama)":
            return mock_ollama_response(prompt, system_prompt)

        raise ValueError(f"Unsupported provider selected: {provider}")

    except Exception as exc:
        return (
            "LLM call failed.\n\n"
            f"Provider: {provider}\n"
            f"Error: {exc}\n\n"
            "Check your API key, Ollama server, model name, or network connection."
        )


def mock_cloud_llm_response(prompt: str, system_prompt: str = "") -> str:
    """
    Placeholder for Gemini / Claude integration.

    Gemini example:
        import google.generativeai as genai
        genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
        model = genai.GenerativeModel("gemini-1.5-flash")
        response = model.generate_content(prompt)
        return response.text

    Claude example:
        import anthropic
        client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
        response = client.messages.create(...)
        return response.content[0].text
    """
    return generate_mock_intelligent_response(prompt)


def mock_ollama_response(prompt: str, system_prompt: str = "") -> str:
    """
    Real local Ollama integration.
    """

    try:
        full_prompt = f"""
{system_prompt}

{prompt}
"""

        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": "llama3.1",
                "prompt": full_prompt,
                "stream": False,
            },
            timeout=120,
        )

        response.raise_for_status()
        return response.json().get("response", "No response returned by Ollama.")

    except requests.exceptions.ConnectionError:
        return (
            "Could not connect to Ollama. "
            "Make sure Ollama is installed and running, then run: ollama pull llama3.1"
        )

    except requests.exceptions.Timeout:
        return "Ollama took too long to respond. Try a smaller transcript or a faster model."

    except Exception as exc:
        return f"Ollama request failed: {exc}"

def generate_mock_intelligent_response(prompt: str) -> str:
    """
    Simple deterministic mock response generator.
    This keeps the app usable during demos even without a real LLM.
    """

    lower_prompt = prompt.lower()

    if "executive summary" in lower_prompt:
        return (
            "- The meeting focused on project status, ownership, and upcoming delivery risks.\n"
            "- The team discussed current blockers and clarified immediate priorities.\n"
            "- Several follow-up actions were identified for execution before the next checkpoint.\n"
            "- Stakeholders aligned on the need for tighter tracking and clearer deadlines."
        )

    if "action items" in lower_prompt:
        return (
            "| Owner | Action Item | Deadline | Priority |\n"
            "|---|---|---|---|\n"
            "| Team Lead | Confirm ownership for open workstreams | Next checkpoint | High |\n"
            "| Project Manager | Track blockers and follow up with responsible owners | This week | High |\n"
            "| Engineering Team | Prepare implementation updates and risks | Before next meeting | Medium |"
        )

    if "key decisions" in lower_prompt:
        return (
            "### Key Decisions\n"
            "- Continue with the current implementation direction.\n"
            "- Prioritize deadline-sensitive tasks first.\n"
            "- Use the next meeting to validate progress and unresolved blockers.\n\n"
            "### Immediate Follow-Ups\n"
            "- Share meeting notes with all participants.\n"
            "- Confirm owners for each action item.\n"
            "- Review pending risks before the next project update."
        )

    if "answer strictly using the transcript" in lower_prompt:
        return (
            "Based on the active transcript, the answer should be derived only from the meeting content. "
            "This mock response confirms that RAG-style context grounding is wired correctly. "
            "Connect a real LLM in `call_llm()` for production-quality answers."
        )

    return (
        "Mock LLM response generated successfully. "
        "Replace the mock provider implementation with Gemini, Claude, or Ollama when ready."
    )


# ============================================================
# Transcription Layer
# ============================================================

def transcribe_audio(uploaded_file) -> str:
    """
    Mock transcription function.

    Integration options:
    - OpenAI Whisper
    - faster-whisper
    - whisper.cpp
    - AssemblyAI / Deepgram
    - Local Ollama-compatible speech pipeline if available

    For a real implementation, save the uploaded file temporarily,
    pass it to the transcription engine, then return the transcript text.
    """

    try:
        if uploaded_file is None:
            raise ValueError("No audio file was provided.")

        file_name = uploaded_file.name
        file_type = uploaded_file.type or "unknown"

        return (
            f"Mock transcribed text from `{file_name}`.\n\n"
            "Integration note: replace `transcribe_audio()` with Whisper, faster-whisper, "
            "whisper.cpp, or another speech-to-text engine.\n\n"
            "Example transcript:\n"
            "Ava opened the meeting by reviewing the product launch timeline. "
            "Rahul agreed to finalize the backend API by Friday. "
            "Maya will prepare the customer demo slides by Wednesday. "
            "The team decided to keep the beta release date unchanged. "
            "Jordan raised a concern about incomplete QA coverage, so the team agreed "
            "to add a focused regression testing session before release."
        )

    except Exception as exc:
        st.error(f"Audio transcription failed: {exc}")
        return ""


# ============================================================
# Agentic Workflow
# ============================================================

def summarizer_agent(transcript: str, provider: str) -> str:
    prompt = f"""
You are the Summarizer Agent.

Generate a concise, bulleted, high-level executive summary of the transcript.

Transcript:
{transcript}
"""
    return call_llm(
        prompt=prompt,
        provider=provider,
        system_prompt="You create concise executive summaries.",
    )


def project_manager_agent(transcript: str, provider: str) -> str:
    prompt = f"""
You are the Project Manager Agent.

Extract strict, deadline-driven action items from the transcript.
Assign owners when names are mentioned.
If a deadline is missing, infer a reasonable placeholder such as "Not specified".

Return the output as a markdown table.

Transcript:
{transcript}
"""
    return call_llm(
        prompt=prompt,
        provider=provider,
        system_prompt="You extract owners, tasks, deadlines, and priorities.",
    )


def strategist_agent(transcript: str, provider: str) -> str:
    prompt = f"""
You are the Strategist Agent.

Identify:
1. Key Decisions
2. Immediate Follow-Up Tasks
3. Risks or dependencies if visible

Transcript:
{transcript}
"""
    return call_llm(
        prompt=prompt,
        provider=provider,
        system_prompt="You identify decisions, follow-ups, and strategic risks.",
    )


def run_agentic_analysis(transcript: str, provider: str) -> Dict[str, str]:
    try:
        if not transcript.strip():
            raise ValueError("Transcript is empty. Upload audio or paste transcript text first.")

        return {
            "summary": summarizer_agent(transcript, provider),
            "action_items": project_manager_agent(transcript, provider),
            "strategy": strategist_agent(transcript, provider),
            "analyzed_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }

    except Exception as exc:
        st.error(f"Agentic analysis failed: {exc}")
        return {}


# ============================================================
# RAG Chat
# ============================================================

def answer_question_with_context(question: str, transcript: str, provider: str) -> str:
    try:
        if not transcript.strip():
            return "No active transcript found. Please upload or paste a transcript first."

        prompt = f"""
Answer strictly using the transcript below.
If the answer is not present in the transcript, say:
"I could not find that information in the active transcript."

Transcript:
{transcript}

Question:
{question}
"""
        return call_llm(
            prompt=prompt,
            provider=provider,
            system_prompt="You are a grounded RAG assistant for meeting notes.",
        )

    except Exception as exc:
        return f"Chat response failed: {exc}"


# ============================================================
# UI Helpers
# ============================================================

def render_markdown_box(title: str, body: str) -> None:
    st.markdown(
        f"""
        <div style="
            border: 1px solid #e5e7eb;
            border-radius: 8px;
            padding: 1rem;
            background-color: #ffffff;
            margin-bottom: 1rem;
        ">
            <h4 style="margin-top: 0;">{title}</h4>
            <div>{body}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def transcript_available() -> bool:
    return bool(st.session_state.get("transcript", "").strip())


# ============================================================
# Sidebar
# ============================================================

with st.sidebar:
    st.title("Configuration")

    provider = st.selectbox(
        "LLM Provider",
        options=[
            "Cloud API (Gemini/Claude)",
            "Local LLM (Ollama)",
        ],
    )

    st.divider()

    st.subheader("Model Settings")

    temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=1.0,
        value=0.2,
        step=0.1,
    )

    st.text_input(
        "Model Name",
        value="gemini-1.5-flash / claude-3.5 / llama3.1",
        help="Placeholder for future provider-specific model routing.",
    )

    st.divider()

    if transcript_available():
        st.success("Transcript loaded")
        st.caption(f"{len(st.session_state.transcript.split())} words")
    else:
        st.warning("No transcript loaded")


# ============================================================
# Main App
# ============================================================

st.title("Meeting & Lecture Notes Generator")
st.caption("Upload audio, generate agentic notes, and chat with your meeting history.")

tab1, tab2, tab3 = st.tabs(
    [
        "1. Upload & Transcribe",
        "2. Agentic Insights",
        "3. Chat with History (RAG)",
    ]
)


# ============================================================
# Tab 1: Upload & Transcribe
# ============================================================

with tab1:
    st.header("Ingestion & Transcription")

    col1, col2 = st.columns([1, 1])

    with col1:
        uploaded_file = st.file_uploader(
            "Upload audio file",
            type=["mp3", "wav", "m4a"],
            help="Supported formats: .mp3, .wav, .m4a",
        )

        if uploaded_file is not None:
            st.audio(uploaded_file)

            if st.button("Transcribe Audio", type="primary"):
                with st.spinner("Transcribing audio..."):
                    transcript = transcribe_audio(uploaded_file)

                if transcript:
                    st.session_state.transcript = transcript
                    st.session_state.last_uploaded_file_name = uploaded_file.name
                    st.success("Transcription complete.")

    with col2:
        pasted_transcript = st.text_area(
            "Or paste an existing transcript",
            height=260,
            placeholder="Paste meeting or lecture transcript here...",
        )

        if st.button("Use Pasted Transcript"):
            try:
                if not pasted_transcript.strip():
                    raise ValueError("Pasted transcript is empty.")

                st.session_state.transcript = pasted_transcript.strip()
                st.success("Transcript saved to session.")

            except Exception as exc:
                st.error(f"Could not save transcript: {exc}")

    st.divider()

    st.subheader("Active Transcript")

    if transcript_available():
        st.text_area(
            "Current transcript",
            value=st.session_state.transcript,
            height=280,
        )

        if st.button("Clear Transcript"):
            st.session_state.transcript = ""
            st.session_state.analysis = {}
            st.session_state.chat_messages = []
            st.rerun()
    else:
        st.info("Upload audio or paste transcript text to begin.")


# ============================================================
# Tab 2: Agentic Insights
# ============================================================

with tab2:
    st.header("Agentic Workflow")

    st.markdown(
        """
This workflow simulates three specialized AI agents:
- Summarizer Agent
- Project Manager Agent
- Strategist Agent
"""
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Transcript Status",
        "Ready" if transcript_available() else "Missing",
    )

    col2.metric(
        "Agents",
        "3",
    )

    col3.metric(
        "Provider",
        "Cloud" if provider.startswith("Cloud") else "Local",
    )

    analyze_clicked = st.button(
        "Analyze Meeting",
        type="primary",
        disabled=not transcript_available(),
    )

    if analyze_clicked:
        with st.spinner("Running agentic workflow..."):
            st.session_state.analysis = run_agentic_analysis(
                transcript=st.session_state.transcript,
                provider=provider,
            )

        if st.session_state.analysis:
            st.success("Agentic analysis complete.")

    analysis = st.session_state.get("analysis", {})

    if analysis:
        st.caption(f"Last analyzed: {analysis.get('analyzed_at', 'Unknown')}")

        with st.expander("Executive Summary", expanded=True):
            st.markdown(analysis.get("summary", ""))

        with st.expander("Action Items", expanded=True):
            st.markdown(analysis.get("action_items", ""))

        with st.expander("Key Decisions & Follow-Ups", expanded=True):
            st.markdown(analysis.get("strategy", ""))

    elif transcript_available():
        st.info("Click Analyze Meeting to generate insights.")
    else:
        st.warning("Load a transcript first in Tab 1.")


# ============================================================
# Tab 3: RAG Chat
# ============================================================

with tab3:
    st.header("Chat with History")

    if not transcript_available():
        st.warning("No transcript found. Upload audio or paste a transcript in Tab 1 first.")
    else:
        st.success("RAG context loaded from active transcript.")

    for message in st.session_state.chat_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    user_question = st.chat_input(
        "Ask a question about the active transcript...",
        disabled=not transcript_available(),
    )

    if user_question:
        st.session_state.chat_messages.append(
            {
                "role": "user",
                "content": user_question,
            }
        )

        with st.chat_message("user"):
            st.markdown(user_question)

        with st.chat_message("assistant"):
            with st.spinner("Searching transcript context..."):
                answer = answer_question_with_context(
                    question=user_question,
                    transcript=st.session_state.transcript,
                    provider=provider,
                )

            st.markdown(answer)

        st.session_state.chat_messages.append(
            {
                "role": "assistant",
                "content": answer,
            }
        )

    if st.session_state.chat_messages:
        if st.button("Clear Chat History"):
            st.session_state.chat_messages = []
            st.rerun()