from datetime import datetime


def get_time_period():
    hour = datetime.now().hour

    if 5 <= hour < 12:
        return "morning"
    if 12 <= hour < 17:
        return "afternoon"
    if 17 <= hour < 21:
        return "evening"
    return "night"


def correct_greeting(user_text: str):
    text = str(user_text or "").lower()
    current = get_time_period()
    current_greeting = {
        "morning": "Good morning",
        "afternoon": "Good afternoon",
        "evening": "Good evening",
        "night": "Good night",
    }[current]

    if "good morning" in text and current != "morning":
        return f"It is actually {current} here! {current_greeting}!"

    if "good afternoon" in text and current != "afternoon":
        return f"It is actually {current} here! {current_greeting}!"

    if "good evening" in text and current != "evening":
        return f"It is actually {current} here! {current_greeting}!"

    if "good night" in text and current != "night":
        return f"It is actually {current} here! {current_greeting}!"

    return None
