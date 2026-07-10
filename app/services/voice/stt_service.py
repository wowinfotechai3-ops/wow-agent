import requests


class STTService:

    def __init__(self):
        self.url = "https://v2.ml.stt.wowbharat.com/en/transcribe"

    def transcribe(
        self,
        audio_bytes: bytes,
        filename: str = "audio.wav",
        content_type: str = "audio/wav",
    ) -> str:
        try:
            files = {"file": (filename, audio_bytes, content_type)}

            response = requests.post(self.url, files=files, timeout=30)

            print("STT STATUS:", response.status_code)
            print("STT RAW RESPONSE:", response.text[:500])

            response.raise_for_status()

            data = response.json()
            print("STT RESPONSE:", data)

            text = data.get("transcript") or data.get("text", "")
            return text.strip()

        except Exception as e:
            print("STT ERROR:", str(e))
            return ""
