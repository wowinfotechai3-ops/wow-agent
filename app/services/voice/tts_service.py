import requests
import base64
import re


class TTSService:

    def __init__(self):
        self.url = "https://v1.english.tts.wowbharat.com/tts"

    def preprocess(self, text: str) -> str:
        # Fix pronunciation before sending to TTS. Display text is unchanged.
        # All rules use word boundaries so they never fire inside other words.

        # WIA -> "Wiyya"
        text = re.sub(
            r"(?<![A-Za-z0-9])W\.?\s*I\.?\s*A\.?(?![A-Za-z0-9])",
            "Wiyya",
            text,
            flags=re.IGNORECASE,
        )
        # Handge -> "Handgay"
        text = re.sub(
            r"(?<![A-Za-z0-9])Handge(?![A-Za-z0-9])",
            "Handgay",
            text,
            flags=re.IGNORECASE,
        )

        # Company name: any casing/spacing of "WOWinfotech" / "WOW infotech"
        # -> one consistent pronunciation. Do this BEFORE the standalone "WOW"
        # rule so the full name always wins.
        text = re.sub(
            r"(?<![A-Za-z0-9])WOW[\s-]?infotech(?![A-Za-z0-9])",
            "Wow Infotech",
            text,
            flags=re.IGNORECASE,
        )
        # Standalone "WOW" (WOW Cloud, WOW Studio, WOW Agent, ...) -> "Wow",
        # only as a whole word so it never mangles other text.
        text = re.sub(
            r"(?<![A-Za-z0-9])WOW(?![A-Za-z0-9])",
            "Wow",
            text,
            flags=re.IGNORECASE,
        )
        # "Hello" -> softer "Helo" (whole word only).
        text = re.sub(
            r"(?<![A-Za-z0-9])Hello(?![A-Za-z0-9])",
            "Helo",
            text,
            flags=re.IGNORECASE,
        )

        return text

    def synthesize(self, text: str) -> str:
        try:
            # Fix pronunciation first
            text = self.preprocess(text)
            print("TTS INPUT:", text)

            payload = {
                "text": text,
                "format": "wav",
                "speech_rate": 1,
                "pitch": 1,
                "volume": 1,
            }

            response = requests.post(self.url, json=payload, timeout=30)
            response.raise_for_status()

            audio_base64 = base64.b64encode(response.content).decode("utf-8")

            print("TTS SUCCESS — audio size:", len(response.content))
            return audio_base64

        except Exception as e:
            print("TTS ERROR:", str(e))
            return ""
