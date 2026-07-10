"""Auto-split mixin for ChatService (see chat_service.py). Behaviour-identical."""

from app.services.chat.chat_shared import (
    json, os, random, re, datetime, SequenceMatcher,
    RAGService, FAQRAGService, GroqService, ResponseWriter, limit_voice_response,
    RouterService, IntentService, MemoryService, LeadService, correct_greeting,
    COMPANY_CONTEXT, CONFIRMATION_ACK_WORDS, CONFIRMATION_NO_WORDS,
    CONFIRMATION_THANKS_WORDS, CONFIRMATION_YES_WORDS, CONTACT_LINE,
    ENTITY_ALIASES, FACT_QUESTION_TERMS, FACT_RAG_MAX_DISTANCE, OUT_OF_SCOPE_TERMS,
    SERVICE_URLS, UNKNOWN_NAVIGATION_TERMS, VOICE_CONTROL_TERMS,
    business_flow, consultation_flow, navigation,
    natural_join, normalize_entity, normalize_query_text,
    DEBUG, LOCATION_URL_MARKERS, OUT_OF_SCOPE_PATTERN, _OUT_OF_SCOPE_PATTERN,
)


class UserMemoryMixin:
    """User-name memory: remember the user's name from the chat or lead form and
    answer "do you know my name?" from session memory."""

    def _remember_user_name(
        self, memory: dict, first_name: str = "", last_name: str = ""
    ):
        first_name = str(first_name or "").strip()
        last_name = str(last_name or "").strip()
        if not first_name and not last_name:
            return
        user = memory.get("user", {})
        if first_name:
            user["first_name"] = first_name
        if last_name:
            user["last_name"] = last_name
        memory["user"] = user

    def _sync_user_name_from_lead(self, memory: dict):
        lead_data = (memory.get("lead") or {}).get("data", {})
        self._remember_user_name(
            memory=memory,
            first_name=lead_data.get("first_name", ""),
            last_name=lead_data.get("last_name", ""),
        )

    def _remember_user_name_from_message(self, query: str, memory: dict) -> str:
        query_clean = self._normalize_query_text(query)
        words = query_clean.split()
        explicit_name_phrases = (
            "my name is",
            "my name",
            "call me",
            "you can call me",
            "myself",
            "i am",
            "i'm",
        )
        if not any(query_clean.startswith(phrase) for phrase in explicit_name_phrases):
            return ""
        if len(words) > 6:
            return ""
        business_terms = {
            "business",
            "company",
            "leads",
            "lead",
            "service",
            "services",
            "website",
            "app",
            "software",
            "seo",
            "marketing",
            "healthcare",
            "agriculture",
            "government",
            "department",
            "client",
            "project",
            "work",
            "working",
            "music",
            "hosting",
        }
        if any(term in query_clean for term in business_terms):
            return ""

        slots = self.lead_service.extract_name_slots(query)
        first_name = slots.get("first_name", "")
        last_name = slots.get("last_name", "")
        if not first_name and not last_name:
            return ""
        self._remember_user_name(memory, first_name=first_name, last_name=last_name)
        return self._memory_user_full_name(memory)

    def _memory_user_full_name(self, memory: dict) -> str:
        user = memory.get("user", {}) or {}
        first_name = str(user.get("first_name", "") or "").strip()
        last_name = str(user.get("last_name", "") or "").strip()

        if not first_name or not last_name:
            lead_data = (memory.get("lead") or {}).get("data", {})
            first_name = (
                first_name or str(lead_data.get("first_name", "") or "").strip()
            )
            last_name = last_name or str(lead_data.get("last_name", "") or "").strip()

        return " ".join(part for part in [first_name, last_name] if part).strip()

    def _is_user_name_memory_question(self, query: str) -> bool:
        query_lower = query.lower().strip()
        direct_patterns = (
            "do you know my name",
            "do you remember my name",
            "remember my name",
            "what is my name",
            "who am i",
            "do you know me",
        )
        if any(pattern in query_lower for pattern in direct_patterns):
            return True

        if "do you know " in query_lower or "do you remember " in query_lower:
            candidate = self._asked_name_candidate(query)
            return bool(
                candidate
                and not self._mentioned_service_names(query)
                and self.lead_service._can_be_name(candidate)
            )

        return False

    def _asked_name_candidate(self, query: str) -> str:
        query_text = str(query or "").strip()
        patterns = [
            r"\bdo\s+you\s+know\s+(.+?)\??$",
            r"\bdo\s+you\s+remember\s+(.+?)\??$",
        ]
        for pattern in patterns:
            match = re.search(pattern, query_text, flags=re.IGNORECASE)
            if match:
                candidate = self.lead_service._title_name(match.group(1))
                if candidate.lower() not in {"me", "my name"}:
                    return candidate
        return ""

    def _user_name_memory_response(self, query: str, memory: dict, session_id: str):
        remembered_name = self._memory_user_full_name(memory)
        asked_name = self._asked_name_candidate(query)

        if asked_name:
            if remembered_name and asked_name.lower() == remembered_name.lower():
                text = f"Yes, I remember you as {remembered_name}."
            else:
                text = "I don't know that name from our conversation yet."
        elif remembered_name:
            text = f"Yes, I remember your name is {remembered_name}."
        else:
            text = "I don't know your name yet. You can tell me your name anytime."

        return self._build_response(
            text=text,
            intent="conversation",
            follow_up="How can I help you today?",
            session_id=session_id,
        )
