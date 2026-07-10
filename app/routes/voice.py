from fastapi import APIRouter, UploadFile, File, Form
from app.services.voice.stt_service import STTService
from app.services.voice.tts_service import TTSService
from typing import Optional
import re

router = APIRouter()

stt = STTService()
tts = TTSService()

# Shared instance — set from main.py
chat_service = None


def set_chat_service(service):
    global chat_service
    chat_service = service


def prepare_tts_text(text: str) -> str:
    text = re.sub(
        r"For more details,\s*(?:please\s*)?(?:visit|visit the given link):\s*https?://\S+",
        "For more details, please visit the given link.",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"https?://\S+", "the given link", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def build_tts_text(response: dict) -> str:
    tts_text = prepare_tts_text(response["reply"])
    action = response.get("action") or {}

    if action.get("type") == "lead_submitted":
        tts_text = re.sub(
            r"Our team will contact you at .+? shortly\.",
            "Our team will contact you shortly.",
            tts_text,
            flags=re.IGNORECASE,
        )

    if response.get("follow_up"):
        tts_text += " " + response["follow_up"]

    return tts_text


@router.post("/voice/chat")
async def voice_chat(
    audio: Optional[UploadFile] = File(None),
    session_id: str = Form(...),
    is_first_message: bool = Form(False),
    speech_hint: str = Form(""),
):
    try:

        # FIRST MESSAGE — Send greeting
        if is_first_message:
            greeting_text = (
                "Hello! I'm WIA, WOW Infotech's AI assistant. How can I help you today?"
            )
            if chat_service:
                memory = chat_service.memory_service.get(session_id)
                memory["stt_fail_count"] = 0

            audio_base64 = tts.synthesize(greeting_text)

            return {
                "reply": greeting_text,
                "audio": audio_base64,
                "action": None,
                "stt_text": None,
                "input_mode": "voice_or_text",
            }

        # STEP 1 — Read audio bytes
        if audio is None:
            return {
                "reply": "No audio was received. Please record again.",
                "audio": tts.synthesize("No audio was received. Please record again."),
                "action": None,
                "stt_text": None,
                "input_mode": "voice_or_text",
            }

        audio_bytes = await audio.read()
        if not audio_bytes:
            return {
                "reply": "No audio was received. Please record again.",
                "audio": tts.synthesize("No audio was received. Please record again."),
                "action": None,
                "stt_text": None,
                "input_mode": "voice_or_text",
            }

        # STEP 2 — STT: Audio → Text
        print(
            "AUDIO RECEIVED:",
            {
                "filename": audio.filename,
                "content_type": audio.content_type,
                "bytes": len(audio_bytes),
            },
        )

        text = stt.transcribe(
            audio_bytes,
            filename=audio.filename or "audio.wav",
            content_type=audio.content_type or "audio/wav",
        )
        print("STT TEXT:", text)
        speech_hint = (speech_hint or "").strip()
        if not text and speech_hint:
            print("USING SPEECH HINT:", speech_hint)
            text = speech_hint

        if not text:
            if not chat_service:
                error_text = "The assistant is still starting up. Please try again shortly."
                return {
                    "reply": error_text,
                    "audio": tts.synthesize(error_text),
                    "action": None,
                    "stt_text": None,
                    "input_mode": "voice_or_text",
                }

            memory = chat_service.memory_service.get(session_id)
            lead = memory.get("lead", {})

            if lead.get("active"):
                current_step = chat_service.lead_service.current_step(memory)
                current_question = chat_service.lead_service.questions[current_step]
                fail_count = memory.get("lead_stt_fail_count", 0) + 1
                memory["lead_stt_fail_count"] = fail_count

                if fail_count >= 2:
                    error_text = f"I could not catch that. Please type it below. {current_question}"
                else:
                    error_text = f"I could not catch that. Please say again. {current_question}"

                return {
                    "reply": error_text,
                    "audio": tts.synthesize(error_text),
                    "action": None,
                    "stt_text": None,
                    "input_mode": "voice_or_text",
                }

            fail_count = memory.get("stt_fail_count", 0) + 1
            memory["stt_fail_count"] = fail_count

            if fail_count >= 2:
                error_text = (
                    "Sorry, I still could not hear you clearly. "
                    "You can also type your question if voice is unclear."
                )
            else:
                error_text = "Sorry, I could not hear you clearly. Please try again."

            return {
                "reply": error_text,
                "audio": tts.synthesize(error_text),
                "action": None,
                "stt_text": None,
                "input_mode": "voice_or_text",
            }

        # STEP 3 — Chat: Text → Response
        response = chat_service.ask(query=text, session_id=session_id)
        chat_service.memory_service.get(session_id)["stt_fail_count"] = 0
        chat_service.memory_service.get(session_id)["lead_stt_fail_count"] = 0

        print("CHAT RESPONSE:", response["reply"])

        # STEP 4 — TTS (Reply + Follow-up)
        tts_text = build_tts_text(response)

        print("TTS TEXT:", tts_text)

        audio_base64 = tts.synthesize(tts_text)

        response["audio"] = audio_base64
        response["stt_text"] = text

        return response

    except Exception as e:
        print("VOICE CHAT ERROR:", str(e))
        error_text = "Sorry, something went wrong. Please try again."
        return {
            "reply": error_text,
            "audio": tts.synthesize(error_text),
            "action": None,
            "stt_text": None,
            "input_mode": "voice_or_text",
        }


@router.post("/voice/chat/text")
async def text_chat_with_audio(
    session_id: str = Form(...),
    text_input: str = Form(...),
    is_first_message: bool = Form(False),
):
    try:
        print(f"TEXT INPUT: {text_input}")

        # STEP 1 — Chat
        response = chat_service.ask(query=text_input, session_id=session_id)

        print("CHAT RESPONSE:", response["reply"])

        # STEP 2 — TTS (Reply + Follow-up)
        tts_text = build_tts_text(response)

        print("TTS TEXT:", tts_text)

        audio_base64 = tts.synthesize(tts_text)

        response["audio"] = audio_base64
        response["stt_text"] = text_input

        return response

    except Exception as e:
        print("TEXT CHAT ERROR:", str(e))
        return {"error": str(e)}
