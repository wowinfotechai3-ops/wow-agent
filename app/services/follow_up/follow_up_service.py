from app.services.llm.groq_service import GroqService


class FollowUpService:

    def __init__(self):
        self.llm = GroqService()

    # =====================================================
    # SMART LLM FOLLOW-UP
    # =====================================================
    def get_follow_up(
        self, intent: str, chunk_type: str, entity: dict, memory: dict, answer: str = ""
    ) -> dict:

        if intent != "info":
            return {"text": None, "suggested_chunk_type": "consult"}

        if not entity:
            return {"text": None, "suggested_chunk_type": "consult"}

        entity_name = entity.get("name", "this service")

        prompt = f"""
You are wia, a smart sales assistant for WOWinfotech.

A user just asked about: {entity_name}
wia answered: {answer[:200]}

Your goal is to keep the conversation going and move toward booking a free consultation.

Generate ONE smart follow-up question that:
1. Feels natural and conversational
2. Helps understand the user's specific need
3. Moves toward lead generation
4. Is relevant to what was just discussed

Examples of GOOD follow-ups:
- "Are you looking to build this from scratch or upgrade an existing system?"
- "What industry is your business in?"
- "How soon are you looking to get started?"
- "Would you like our team to assess your current setup for free?"
- "Do you have a specific budget range in mind?"
- "Would you like to see a demo or case study?"

STRICT RULES:
- Maximum 15 words
- Must be a question
- Must end with ?
- Never mention competitor products
- Stay focused on WOWinfotech services
- Return ONLY the question, nothing else
"""
        result = self.llm.classify(prompt=prompt)
        result = result.strip()

        # Safety check
        if not result.endswith("?") or len(result.split()) > 20:
            result = "Would you like to book a free consultation with our team?"

        return {"text": result, "suggested_chunk_type": "consult"}

    # =====================================================
    # CLASSIFY USER RESPONSE
    # =====================================================
    def classify_follow_up_response(self, query: str, pending: dict) -> dict:
        query_lower = query.lower().strip()

        YES_WORDS = [
            "yes",
            "yeah",
            "yep",
            "sure",
            "ok",
            "okay",
            "please",
            "go ahead",
            "tell me",
            "of course",
            "absolutely",
            "why not",
            "do it",
            "sounds good",
            "great",
            "perfect",
            "definitely",
        ]

        NO_WORDS = [
            "no",
            "nope",
            "nah",
            "not now",
            "skip",
            "later",
            "no thanks",
            "dont",
            "don't",
            "cancel",
        ]

        if any(w in query_lower for w in YES_WORDS):
            return {"action": "accepted"}

        if any(w in query_lower for w in NO_WORDS):
            return {"action": "rejected"}

        return {"action": "redirected", "redirect_query": query}

    # =====================================================
    # SAVE / CLEAR PENDING
    # =====================================================
    def save_pending_follow_up(
        self, entity: dict, suggested_chunk_type: str, memory: dict
    ):
        memory["pending_follow_up"] = {
            "entity_name": entity.get("name"),
            "suggested_chunk_type": suggested_chunk_type,
        }

    def clear_pending_follow_up(self, memory: dict):
        memory["pending_follow_up"] = None
