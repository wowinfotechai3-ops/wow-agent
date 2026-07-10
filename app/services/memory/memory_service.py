class MemoryService:

    def __init__(self):
        self.sessions = {}

    def get(self, session_id: str) -> dict:
        if session_id not in self.sessions:
            self.sessions[session_id] = {"history": []}
        return self.sessions[session_id]

    def update_entity(self, session_id: str, entity: dict):
        memory = self.get(session_id)
        memory["current_entity"] = entity

    def add_to_history(self, session_id: str, role: str, text: str):
        memory = self.get(session_id)
        history = memory.get("history", [])
        history.append({"role": role, "text": text})
        memory["history"] = history[-10:]

    def get_history_text(self, session_id: str) -> str:
        memory = self.get(session_id)
        history = memory.get("history", [])
        if not history:
            return ""
        lines = []
        for h in history:
            role = "User" if h["role"] == "user" else "wia"
            lines.append(f"{role}: {h['text']}")
        return "\n".join(lines)

    def clear(self, session_id: str):
        self.sessions[session_id] = {"history": []}
