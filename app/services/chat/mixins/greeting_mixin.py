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


class GreetingMixin:
    """Greetings & small talk: time-of-day-aware smart greeting, farewell handling,
    the sales-nudge follow-up, and continuing a thread after a short "yes/ok"."""

    def _time_greeting(self) -> str:
        hour = datetime.now().hour
        if 5 <= hour < 12:
            return "Good morning!"
        if 12 <= hour < 17:
            return "Good afternoon!"
        return "Good evening!"

    def _greeting_sales_follow_up(self, memory: dict) -> str:
        """
        Sales-agent nudge after greetings/small talk: never leave the user at
        a dead end — always point the conversation toward a business need.
        """
        if memory.get("current_entity"):
            return "Would you like to continue where we left off, or explore another WOWinfotech service?"
        return random.choice(
            [
                "Are you looking for a website, mobile app, AI solution, or digital marketing for your business?",
                "What are you working on right now — a new website, an app idea, or growing your business online?",
                "Is there a business problem I can help you solve with AI, software, or marketing?",
                "Would you like to see how WOWinfotech can grow your business with AI, apps, or SEO?",
            ]
        )

    def _follow_up_continuation_response(
        self, query: str, memory: dict, session_id: str
    ) -> dict:
        """
        The user replied ("yes", "ok", or anything short) to WIA's stored
        follow-up question. Let the LLM continue THAT thread: give the next
        useful detail for the discussed service and steer toward a project /
        consultation, attaching the service page URL for the frontend.
        """
        last_follow_up = (memory.get("last_follow_up") or "").strip()
        if not last_follow_up:
            return None

        current_entity = memory.get("current_entity") or {}
        entity_name = current_entity.get("name", "")

        context, matched = "", []
        if entity_name:
            context, matched = self._rag_search(
                query=f"{entity_name} {last_follow_up}",
                entity_name=entity_name,
                top_k=3,
            )

        generated = self._grounded_voice_response(
            query=(
                f'WIA asked the user: "{last_follow_up}". '
                f'The user replied: "{query}". '
                "Treat the reply as a direct answer to that follow-up question. "
                "Continue the same sales conversation naturally: share the next "
                "helpful detail about the discussed WOWinfotech service and move "
                "the user one step closer to starting a project or booking a "
                "free consultation."
            ),
            memory=memory,
            context=context,
            analysis={
                "category": "follow_up_continuation",
                "services": [entity_name] if entity_name else [],
            },
            mode="follow_up_continuation",
        )

        answer = generated.get("answer")
        if not answer:
            return None

        # Link must match a service NAMED in the answer; fall back to the
        # discussed entity only if the answer names no known service.
        link = self._link_from_answer_text(answer)
        if not link and entity_name and SERVICE_URLS.get(entity_name):
            link = {"title": entity_name, "url": SERVICE_URLS[entity_name]}
        if link:
            self._remember_page_link(memory, link["title"], link["url"])
            answer = self._with_more_details_link(answer, link["url"])
            entity_name = link["title"]

        follow_up = generated.get("follow_up") or (
            "Would you like to book a free consultation to take this forward?"
        )

        return self._build_response(
            text=answer,
            intent="business_query_followup",
            entity={"name": entity_name} if entity_name else None,
            matched_chunks=matched,
            follow_up=follow_up,
            session_id=session_id,
        )

    def _smart_greeting_response(
        self, query: str, memory: dict, session_id: str
    ) -> dict:
        query_lower = self._normalize_query_text(query)
        greeting_clean = re.sub(r"[^a-z0-9\s]", " ", query_lower)
        greeting_clean = re.sub(r"\s+", " ", greeting_clean).strip()
        sales_follow_up = self._greeting_sales_follow_up(memory)

        # Farewell is NOT a greeting — close warmly, leave the door open.
        if any(
            word in greeting_clean.split()
            for word in ("bye", "goodbye", "byebye")
        ) or greeting_clean in {"see you", "see you later", "bye bye", "ok bye"}:
            return self._build_response(
                text="Thank you for visiting WOWinfotech! Have a great day.",
                intent="greeting",
                follow_up=(
                    "Whenever you're ready, we'd love to help with your website, "
                    "app, AI, or digital marketing project."
                ),
                session_id=session_id,
            )

        correction = correct_greeting(query)
        if correction:
            return self._build_response(
                text=correction,
                intent="greeting",
                follow_up=sales_follow_up,
                session_id=session_id,
            )

        if any(
            phrase in greeting_clean
            for phrase in {
                "how are you",
                "how r you",
                "how are you wia",
                "how are you doing",
                "how you doing",
            }
        ):
            return self._build_response(
                text="I'm doing well, thanks for asking.",
                intent="greeting",
                follow_up=sales_follow_up,
                session_id=session_id,
            )

        if query_lower in {
            "hi",
            "hii",
            "hiii",
            "hello",
            "hey",
            "hi wia",
            "hello wia",
            "hey wia",
        }:
            return self._build_response(
                text="Hi! Welcome to WOWinfotech.",
                intent="greeting",
                follow_up=sales_follow_up,
                session_id=session_id,
            )

        # The classifier sometimes labels random/gibberish text as "greeting".
        # Only run the LLM greeting when there is a real greeting signal;
        # otherwise say we didn't understand instead of a false "Good evening!".
        greeting_signals = (
            "hi",
            "hii",
            "hello",
            "helo",
            "hey",
            "hai",
            "hola",
            "namaste",
            "yo",
            "sup",
            "greetings",
            "good morning",
            "good afternoon",
            "good evening",
            "good night",
            "morning",
            "afternoon",
            "evening",
            "how are you",
            "whats up",
            "what's up",
        )
        greeting_words = set(greeting_clean.split())
        has_greeting_signal = any(
            sig in greeting_clean if " " in sig else sig in greeting_words
            for sig in greeting_signals
        )
        if not has_greeting_signal:
            return self._build_response(
                text=(
                    "Sorry, I didn't quite understand that. Could you please "
                    "rephrase? You can ask about WOWinfotech's services, or tell "
                    "me what you're looking for."
                ),
                intent="conversation",
                follow_up=sales_follow_up,
                session_id=session_id,
            )

        has_history = bool(
            memory.get("current_entity")
            or memory.get("last_intent")
            or memory.get("last_follow_up")
        )

        current_time_greeting = self._time_greeting()

        greeting_prompt = f"""
        You are WIA, WOWinfotech's AI assistant.

        User message: "{query}"
        Current correct time greeting: "{current_time_greeting}"
        Has previous conversation: {has_history}

        Write a smart greeting response.

        Rules:
        - For simple greetings like "hi", "hello", or "hey", reply with a simple matching greeting.
        - If user says wrong time greeting, politely use the correct one.
        - If user says "good morning" but it is afternoon, say "Good afternoon!" naturally.
        - If user says WIA by name, do not introduce yourself again.
        - If no previous conversation, you may say "I'm WIA" once.
        - Keep answer short, warm, and natural.
        - Maximum 1 sentence.
        - Do NOT add "How can I help you today?" or any question — a follow-up question is added separately.
        - Return only the response text.

        Examples:
        User: good morning wia
        Correct greeting: Good morning!
        Answer: Good morning!

        User: good morning wia
        Correct greeting: Good afternoon!
        Answer: Good afternoon!

        User: hello
        Correct greeting: Good evening!
        Answer: Good evening! I'm WIA.
        """

        response = self.llm.classify(prompt=greeting_prompt)
        response = self._clean_reply(response)

        return self._build_response(
            text=response,
            intent="greeting",
            follow_up=sales_follow_up,
            session_id=session_id,
        )
