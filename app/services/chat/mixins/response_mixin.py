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


class ResponseMixin:
    """Response building & RAG glue: _build_response (voice-length limit + link
    extraction), text cleanup, RAG/FAQ search, grounded voice response, the
    business-flow delegating wrappers, and assorted small intent detectors."""

    def debug_log(self, title, data):
        if DEBUG:
            print(f"\n {title}")
            try:
                print(json.dumps(data, indent=2, default=str))
            except Exception:
                print(data)

    def _natural_join(self, items: list) -> str:
        return natural_join(items)

    def _clean_reply(self, text: str) -> str:
        if not text:
            return text
        text = text.strip()
        text = re.sub(r"\s+", " ", text)
        if len(text) >= 2 and text[0] == text[-1] and text[0] in {'"', "'"}:
            text = text[1:-1].strip()
        text = text.replace('" "', " ")
        text = text.strip("\"'")
        text = text.replace(' "For more details', " For more details")
        parts = re.split(r'(?<=[.!?])\s+(?=["\']?[A-Z])', text)
        deduped = []
        seen = set()
        for part in parts:
            cleaned = part.strip(" \"'")
            key = cleaned.lower()
            if cleaned and key not in seen:
                deduped.append(cleaned)
                seen.add(key)
        if deduped:
            text = " ".join(deduped)
        return text

    def _validate_requirement_with_llm(self, requirement: str) -> bool:
        prompt = f"""
You are validating a consultation requirement for WOWinfotech, an AI and software development company.

Decide whether the user's text is a real business or project requirement that WOWinfotech could discuss in a consultation.

Valid examples:
- I need a website and SEO for my business
- I want a CRM to manage leads
- I need a mobile app for my shop
- I want to automate customer support
- I need digital marketing for my company

Invalid examples:
- i am a don
- hello
- nothing
- just testing
- random personal statement
- unclear text with no project or business need

Return ONLY valid JSON:
{{"valid": true}} or {{"valid": false}}

User text: "{requirement}"
"""

        response = self.llm.classify(prompt=prompt)

        try:
            cleaned = response.strip()
            if cleaned.startswith("```"):
                cleaned = cleaned.split("```")[1]
                if cleaned.startswith("json"):
                    cleaned = cleaned[4:]
            data = json.loads(cleaned.strip())
            return data.get("valid") is True
        except Exception:
            return False

    def _with_more_details_link(self, text: str, url: str = None) -> str:
        text = self._clean_reply(text)
        if not url:
            return text
        if url in text:
            return text
        return f"{text}\n\nFor more details, please visit the given link: {url}"

    def _normalize_query_text(self, query: str) -> str:
        return normalize_query_text(query)

    def _is_wia_identity_question(self, query: str) -> bool:
        query_lower = self._normalize_query_text(query)
        return query_lower in {
            "who are you",
            "who are you wia",
            "what are you",
            "tell me about yourself",
        }

    def _is_company_work_question(self, query: str) -> bool:
        query_lower = self._normalize_query_text(query)
        return query_lower in {
            "what does your company do",
            "what does wowinfotech do",
            "what does wow infotech do",
            "what does company do",
            "what do you do",
            "what you do",
        }

    def _sanitize_generic_assistant_answer(self, text: str, intent: str) -> str:
        text_lower = str(text or "").lower()
        generic_markers = (
            "wide range of topics",
            "including technology, science, history",
            "summarizing content",
            "translating languages",
            "generating text",
            "answer questions on a wide range",
        )
        if intent in {"services_overview", "service_info", "conversation"} and any(
            marker in text_lower for marker in generic_markers
        ):
            return self._write_services_overview_answer(query="")
        return text

    def _is_best_service_question(self, query: str) -> bool:
        query_lower = self._normalize_query_text(query)
        best_words = ("best service", "which service is best", "top service")
        return any(word in query_lower for word in best_words)

    def _rag_search(
        self,
        query: str,
        entity_name: str = None,
        top_k: int = 3,
        max_distance: float = None,
    ) -> tuple:
        search_query = f"{entity_name} {query}" if entity_name else query
        chunks = self.rag.search(search_query, top_k=top_k, max_distance=max_distance)

        # Location-page chunks list every service, so they pollute ordinary
        # service queries (and cause hallucinations like "Pune-based company").
        # Keep them only when the user actually asked about that location.
        chunks = [
            chunk
            for chunk in chunks
            if self._location_page_matches_query(
                chunk.get("metadata", {}).get("url", ""), search_query
            )
        ]

        if entity_name:
            normalized_entity = self._normalize_entity(entity_name)
            entity_chunks = [
                chunk
                for chunk in chunks
                if self._normalize_entity(
                    chunk.get("metadata", {}).get("service_title", "")
                )
                == normalized_entity
            ]
            if entity_chunks:
                chunks = entity_chunks

        context = "\n\n".join(
            [
                f"[{c.get('metadata', {}).get('service_title', '')} - "
                f"{c.get('metadata', {}).get('heading', '')}]\n{c.get('text', '')}"
                for c in chunks
            ]
        )
        matched = [
            {
                "service": c.get("metadata", {}).get("service_title", ""),
                "heading": c.get("metadata", {}).get("heading", ""),
                "url": c.get("metadata", {}).get("url", ""),
            }
            for c in chunks
        ]
        return context, matched

    def _has_answer_request_word(self, query: str) -> bool:
        query_lower = query.lower()
        answer_words = (
            "tell me",
            "what is",
            "what are",
            "explain",
            "describe",
            "details",
            "detail",
            "about",
            "information",
            "info",
            "overview",
            "know about",
        )
        return any(word in query_lower for word in answer_words)

    def _is_obvious_out_of_scope(self, query: str) -> bool:
        query_lower = query.lower()
        if _OUT_OF_SCOPE_PATTERN.search(query_lower):
            return True
        if query_lower in {"stay silent", "be silent", "keep quiet"}:
            return True
        return False

    def _is_voice_control_request(self, query: str) -> bool:
        query_lower = query.lower()
        return any(term in query_lower for term in VOICE_CONTROL_TERMS)

    def _is_cost_question(self, query: str) -> bool:
        query_lower = self._normalize_query_text(query)
        cost_terms = (
            "cost",
            "price",
            "pricing",
            "charges",
            "charge",
            "rate",
            "rates",
            "budget",
            "estimate",
            "quotation",
            "quote",
            "package",
            "packages",
            "plan",
            "plans",
            "fee",
            "fees",
            "how much",
        )
        return any(term in query_lower for term in cost_terms)

    def _cost_response(self, session_id: str) -> dict:
        return self._build_response(
            text=(
                "Pricing depends on your exact requirement, features, and scope. "
                f"Our team can suggest the right WOWinfotech solution at {CONTACT_LINE}."
            ),
            intent="company_info",
            follow_up="Would you like to share your requirement for consultation?",
            session_id=session_id,
        )

    def _is_choice_help_question(self, query: str) -> bool:
        query_lower = self._normalize_query_text(query)
        confusion_terms = (
            "confused",
            "i am confused",
            "i was confused",
            "i'm confused",
            "not sure",
            "not understand",
            "don't understand",
            "dont understand",
            "unclear",
            "which service should i choose",
            "help me choose",
        )
        return any(term in query_lower for term in confusion_terms)

    def _choice_help_response(self, session_id: str) -> dict:
        return self._build_response(
            text=(
                "No worries. Tell me what you want to improve, like leads, website, "
                "automation, customer support, or operations, and I will suggest the right WOWinfotech service."
            ),
            intent="conversation",
            follow_up="What are you trying to solve?",
            session_id=session_id,
        )

    def _is_online_growth_question(self, query: str) -> bool:
        query_lower = query.lower()
        return (
            "grow my business online" in query_lower or "business online" in query_lower
        )

    def _is_human_question(self, query: str) -> bool:
        query_lower = query.lower().strip()
        return "are you human" in query_lower or "human?" in query_lower

    def _is_comparison_question(self, query: str) -> bool:
        query_lower = query.lower()
        return (
            "compare" in query_lower
            or "difference between" in query_lower
            or "which is better" in query_lower
        )

    def _follow_up_for(self, intent: str, entity_name: str = "") -> str:
        if intent in {"service_info", "faq", "info"}:
            return "Would you like features, pricing guidance, or a consultation?"
        if intent == "company_info":
            return "Would you like to explore our services?"
        if intent == "out_of_scope":
            return "Which WOWinfotech service would you like to explore?"
        if entity_name:
            return "What would you like to know next?"
        return "How can I help you next?"

    def _multi_service_rag_search(self, query: str, services: list) -> tuple:
        contexts = []
        matched_chunks = []
        seen = set()

        for service in services:
            context, matched = self._rag_search(
                query=query, entity_name=service, top_k=1
            )
            if context:
                contexts.append(context)
            for chunk in matched:
                key = (chunk.get("service"), chunk.get("heading"), chunk.get("url"))
                if key not in seen:
                    seen.add(key)
                    matched_chunks.append(chunk)

        return "\n\n".join(contexts), matched_chunks

    def _faq_search(self, query: str):
        match = self.faq_rag.search(query, top_k=1)
        if not match:
            return None
        metadata = match["metadata"]
        return {
            "answer": match.get("answer", ""),
            "url": match.get("url", ""),
            "service": metadata.get("service_title", ""),
            "heading": metadata.get("heading", ""),
            "distance": match.get("distance"),
        }

    def _parse_llm_json(self, response: str, fallback: dict = None) -> dict:
        fallback = fallback or {}
        if not response:
            return fallback

        try:
            cleaned = response.strip()
            if cleaned.startswith("```"):
                cleaned = cleaned.split("```", 2)[1].strip()
                if cleaned.lower().startswith("json"):
                    cleaned = cleaned[4:].strip()

            match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
            if match:
                cleaned = match.group(0)

            data = json.loads(cleaned)
            return data if isinstance(data, dict) else fallback
        except Exception:
            return fallback

    def _build_response(
        self,
        text: str,
        intent: str,
        entity: dict = None,
        action: dict = None,
        matched_chunks: list = None,
        follow_up: str = None,
        session_id: str = None,
    ) -> dict:
        text = self._clean_reply(text)
        text = self._sanitize_generic_assistant_answer(text, intent)

        # _with_more_details_link() appends "... For more details, please visit
        # the given link: <url>" as a trailing clause. limit_voice_response()
        # caps output at 2 sentences by default, which was silently dropping
        # this link whenever the spoken answer already used 2 sentences.
        # Split it off first so the frontend always gets the navigation link
        # regardless of how the voice-length limit trims the spoken answer.
        # The "For more details..." sentence is stripped from the reply and
        # the URL is returned in a separate "link" field — the frontend shows
        # it as its own element and TTS never speaks it.
        link_marker = "For more details, please visit the given link:"
        page_link_url = ""
        if link_marker in text:
            marker_index = text.index(link_marker)
            link_match = re.search(r"https?://\S+", text[marker_index:])
            if link_match:
                page_link_url = link_match.group(0).rstrip(".,;:)")
            text = text[:marker_index].strip()

        # Safety net: for a service/company answer that named a WOWinfotech
        # service but carries no link (some paths forget), attach the link of
        # the service named in the text. Only for link-expecting intents, so
        # greetings / out-of-scope stay link-free.
        if not page_link_url and intent in {
            "service_info",
            "faq",
            "business_query",
            "business_query_followup",
            "company_info",
        }:
            answer_link = self._link_from_answer_text(text)
            if answer_link.get("url"):
                page_link_url = answer_link["url"]

        if intent not in {"lead_collecting", "lead_collected", "consult"}:
            max_words = (
                65
                if intent == "services_overview"
                else 70
                if intent in {"business_query", "business_query_followup", "multi_task"}
                else 35
            )
            text = limit_voice_response(text, max_words=max_words)
        if session_id:
            memory = self.memory_service.get(session_id)
            lead = memory.get("lead", {})
            interrupted_lead = memory.get("lead_interrupted")
            pending_lead_resume = memory.get("pending_lead_resume")
            if (
                lead.get("active")
                and interrupted_lead
                and intent not in {"lead_collecting", "lead_collected", "consult"}
            ):
                # After answering the user's interruption, smoothly continue the active consultation form.
                # Keep this short because voice.py will speak reply + follow_up together.
                follow_up = interrupted_lead.get("question", "").strip()
                memory["lead_interrupted"] = None

            if pending_lead_resume and intent not in {
                "lead_collecting",
                "lead_collected",
                "consult",
            }:
                follow_up = "Can we continue the consultation form?"

            cancel_notice = memory.pop("lead_cancel_notice", "")
            if cancel_notice and intent not in {
                "lead_collecting",
                "lead_collected",
                "consult",
            }:
                text = self._clean_reply(f"{cancel_notice} {text}")
                text = limit_voice_response(text)

            follow_up = self._follow_up_after_completed_lead(follow_up, memory)
            memory["last_follow_up"] = follow_up
            memory["last_intent"] = intent
            memory["last_action"] = action
            if entity:
                memory["current_entity"] = entity

            # Save assistant response to history
            self.memory_service.add_to_history(
                session_id=session_id, role="assistant", text=text
            )

        return {
            "reply": text,
            "intent": intent,
            "entity": entity,
            "action": action,
            "follow_up": follow_up,
            "link": page_link_url,
            "session_id": session_id,
            "matched_chunks": matched_chunks or [],
            "input_mode": "voice_or_text",
        }

    def _store_direct_response(self, session_id: str, response: dict):
        memory = self.memory_service.get(session_id)
        memory["last_follow_up"] = response.get("follow_up")
        memory["last_intent"] = response.get("intent")
        memory["last_action"] = response.get("action")

        entity = response.get("entity")
        if entity:
            memory["current_entity"] = entity

        reply = response.get("reply")
        if reply:
            self.memory_service.add_to_history(
                session_id=session_id, role="assistant", text=reply
            )

    def _rag_fallback_response(self, query, session_id):
        memory = self.memory_service.get(session_id)
        context, matched = self._rag_search(query, top_k=5)

        generated = self._grounded_voice_response(
            query=query,
            memory=memory,
            context=context,
            analysis={"category": "general"},
            mode="general",
        )
        answer = generated.get("answer") or self.writer.write(
            query=query,
            intent="general",
            context=context,
            entity_name="WOWinfotech",
        )

        return self._build_response(
            text=answer,
            intent="general",
            matched_chunks=matched,
            follow_up=generated.get("follow_up")
            or "Would you like more details or services?",
            session_id=session_id,
        )

    def _should_run_business_analyzer(self, query: str) -> bool:
        return business_flow.should_run_business_analyzer(self, query)

    def _analyze_business_query(self, query: str, memory: dict) -> dict:
        return business_flow.analyze_business_query(self, query, memory)

    def _business_query_follow_up(self, analysis: dict) -> str:
        return business_flow.business_query_follow_up(self, analysis)

    def _grounded_voice_response(
        self,
        query: str,
        memory: dict,
        context: str,
        analysis: dict = None,
        mode: str = "business",
    ) -> dict:
        return business_flow.grounded_voice_response(
            service=self,
            query=query,
            memory=memory,
            context=context,
            analysis=analysis,
            mode=mode,
        )

    def _business_query_response(
        self, query: str, memory: dict, session_id: str, analysis: dict
    ) -> dict:
        return business_flow.business_query_response(
            service=self,
            query=query,
            memory=memory,
            session_id=session_id,
            analysis=analysis,
        )
