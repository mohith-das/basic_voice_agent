"""Ollama-backed LLM helpers: conversational replies, SOAP clinical notes,
meeting minutes, summaries, and wake-word detection.

The LLM is *optional* in most modes: it only runs when explicitly asked, when
the wake word is detected, or (in conversation mode) on every turn.
"""

import logging
from typing import Optional

import requests
from fastapi import HTTPException

from config import OLLAMA_MODEL, OLLAMA_URL, WAKE_WORD

logger = logging.getLogger("voice_agent.llm")


def _chat(messages: list[dict], *, temperature: float = 0.3) -> str:
    payload = {
        "model": OLLAMA_MODEL,
        "messages": messages,
        "stream": False,
        "options": {"temperature": temperature},
    }
    url = f"{OLLAMA_URL.rstrip('/')}/api/chat"
    try:
        response = requests.post(url, json=payload, timeout=180)
        response.raise_for_status()
        data = response.json()
        return data.get("message", {}).get("content", "").strip()
    except requests.RequestException as exc:
        logger.exception("Ollama request failed: %s", exc)
        raise HTTPException(status_code=502, detail="Failed to get response from Ollama") from exc


# --- Live conversation / interjection -----------------------------------

def respond(query: str, context: str = "", *, system: Optional[str] = None) -> str:
    """Generate a spoken reply. ``context`` is recent transcript the assistant
    can use to answer questions about the ongoing conversation.
    """
    sys_prompt = system or (
        "You are a concise voice assistant embedded in a live conversation. "
        "Answer the user's question directly and briefly (1-3 sentences). "
        "Use the conversation context only if relevant."
    )
    messages = [{"role": "system", "content": sys_prompt}]
    if context:
        messages.append(
            {"role": "system", "content": f"Conversation so far:\n{context}"}
        )
    messages.append({"role": "user", "content": query})
    reply = _chat(messages, temperature=0.5)
    if not reply:
        raise HTTPException(status_code=502, detail="LLM returned empty response")
    return reply


# --- Wake-word detection -------------------------------------------------

def detect_wake_word(text: str) -> Optional[str]:
    """If ``text`` contains the wake word, return the query that follows it
    (or the whole utterance if nothing follows). Otherwise return ``None``.
    """
    if not WAKE_WORD:
        return None
    lowered = text.lower()
    idx = lowered.find(WAKE_WORD)
    if idx == -1:
        return None
    after = text[idx + len(WAKE_WORD):].lstrip(" ,.:;-").strip()
    return after or text.strip()


# --- End-of-session artifacts -------------------------------------------

def generate_summary(transcript: str, mode_label: str) -> str:
    if not transcript.strip():
        return ""
    messages = [
        {
            "role": "system",
            "content": (
                f"You summarize a transcript from a '{mode_label}' session. "
                "Write a clear, neutral summary in a short paragraph plus key bullet points. "
                "Do not invent facts."
            ),
        },
        {"role": "user", "content": transcript},
    ]
    return _chat(messages, temperature=0.2)


def generate_clinical_note(transcript: str) -> str:
    """Produce a SOAP note from a diarized doctor-patient transcript."""
    if not transcript.strip():
        return ""
    messages = [
        {
            "role": "system",
            "content": (
                "You are a clinical scribe. From the doctor-patient transcript, write a "
                "structured SOAP note with these exact headings:\n"
                "Subjective:\nObjective:\nAssessment:\nPlan:\n"
                "Be concise and factual. Only use information present in the transcript; "
                "write 'Not documented' for any section with no supporting information. "
                "This is a draft for clinician review, not medical advice."
            ),
        },
        {"role": "user", "content": transcript},
    ]
    return _chat(messages, temperature=0.1)


def generate_minutes(transcript: str) -> str:
    """Produce meeting minutes + action items from a multi-party transcript."""
    if not transcript.strip():
        return ""
    messages = [
        {
            "role": "system",
            "content": (
                "You produce meeting minutes from a transcript with multiple speakers. "
                "Output sections:\nOverview:\nKey points:\nDecisions:\nAction items: "
                "(list each as 'owner - task' when an owner is identifiable). "
                "Only use information present in the transcript."
            ),
        },
        {"role": "user", "content": transcript},
    ]
    return _chat(messages, temperature=0.2)
