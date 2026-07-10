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


class LeadDialogMixin:
    """Consultation lead dialog: active-form handling (submit / confirm / cancel /
    interrupt / pause), short yes/no/ok replies, starting a pending
    consultation, and resuming a paused form."""

    def _has_completed_lead(self, memory: dict) -> bool:
        return consultation_flow.has_completed_lead(memory)

    def _follow_up_after_completed_lead(self, follow_up: str, memory: dict) -> str:
        return consultation_flow.follow_up_after_completed_lead(
            service=self, follow_up=follow_up, memory=memory
        )

    def _completed_lead_response(self, session_id: str) -> dict:
        return consultation_flow.completed_lead_response(
            service=self, session_id=session_id
        )

    def _start_consultation_if_pending(
        self, memory: dict, session_id: str, query: str = ""
    ) -> dict:
        """
        Single source of truth for "confirm a pending consultation offer".
        Used by both the early acknowledgement/yes intercepts and HARD RULE 3
        so a plain "ok"/"okay"/"yes" reliably starts the lead form instead of
        silently getting a generic acknowledgement reply.
        """
        # A negative reply must NEVER start the form, even if a consultation
        # offer is pending — clear the pending action instead.
        if query and self._normalize_query_text(query) in CONFIRMATION_NO_WORDS:
            memory["last_follow_up_action"] = None
            return None

        last_follow_up = memory.get("last_follow_up", "") or ""
        last_follow_up_lower = last_follow_up.lower()
        is_pending_consultation = memory.get("last_follow_up_action") == "consultation" or (
            "consultation" in last_follow_up_lower
            or "book" in last_follow_up_lower
            or "discuss your project" in last_follow_up_lower
        )
        if not is_pending_consultation:
            return None

        memory["business_yes_streak"] = 0
        memory["last_follow_up_action"] = None
        if self._has_completed_lead(memory):
            return self._completed_lead_response(session_id)

        first_question = self.lead_service.start(memory)
        return self._build_response(
            text=(
                "Great, let me collect your details for a free consultation. "
                + first_question
            ),
            intent="consult",
            session_id=session_id,
        )

    def _is_consultation_start_request(self, query: str) -> bool:
        return consultation_flow.is_consultation_start_request(
            query, self._normalize_query_text
        )

    def _start_consultation_response(self, memory: dict, session_id: str) -> dict:
        return consultation_flow.start_consultation_response(
            service=self, memory=memory, session_id=session_id
        )

    def _lead_step_label(self, step: str) -> str:
        labels = {
            "first_name": "first name",
            "last_name": "last name",
            "email": "email address",
            "phone": "phone number",
            "description": "project requirement",
            "requirement": "project requirement",
        }
        return labels.get(
            str(step or "").strip(), str(step or "detail").replace("_", " ")
        )

    def _classify_active_lead_message(self, query: str, memory: dict) -> dict:
        return consultation_flow.classify_active_lead_message(
            service=self, query=query, memory=memory
        )

    def _cancel_active_lead(self, memory: dict) -> dict:
        return consultation_flow.cancel_active_lead(memory)

    def _pause_active_lead(self, memory: dict):
        consultation_flow.pause_active_lead(service=self, memory=memory)

    def _pause_active_lead_for_interruption(self, memory: dict):
        consultation_flow.pause_active_lead_for_interruption(
            service=self, memory=memory
        )

    def _resume_paused_lead_response(self, memory: dict) -> dict:
        return consultation_flow.resume_paused_lead_response(
            service=self, memory=memory
        )

    def _is_resume_yes_response(self, query: str) -> bool:
        return consultation_flow.is_resume_yes_response(
            query, self._normalize_query_text
        )

    def _is_resume_no_response(self, query: str) -> bool:
        return consultation_flow.is_resume_no_response(
            query, self._normalize_query_text
        )

    def _remember_active_lead_interruption(self, memory: dict):
        current_step = self.lead_service.current_step(memory)
        question = self.lead_service.questions.get(
            current_step, "Please share your detail."
        )
        memory["lead_interrupted"] = {
            "step": current_step,
            "question": question,
        }

    def _handle_active_lead(
        self, query: str, query_lower: str, memory: dict, session_id: str
    ) -> dict:
        """
        HARD RULE 1 — handle a message while a consultation form is active.

        Returns a response dict to send immediately, or None to let ask()
        continue normally (form paused for an interruption, or a cancel that
        also asked an unrelated question).
        """
        lead = memory.get("lead", {})

        # Reviewing collected details — submit / re-ask / repeat summary.
        if lead.get("awaiting_confirm"):
            response = self.lead_service.handle_confirmation(
                query=query, memory=memory
            )
            self._sync_user_name_from_lead(memory)
            self._store_direct_response(session_id=session_id, response=response)
            return response

        if lead.get("pending_cancel_confirm"):
            lead["pending_cancel_confirm"] = False
            memory["lead"] = lead
            if self.lead_service.is_cancel_request(query_lower):
                response = self._cancel_active_lead(memory=memory)
                self._store_direct_response(session_id=session_id, response=response)
                return response
            # Not an explicit cancel — fall through to normal handling below,
            # so this message gets a fresh chance to be treated as a real
            # answer (or another bare "no" simply asks again next time).

        lead_decision = self._classify_active_lead_message(
            query=query, memory=memory
        )
        self.debug_log("Active Lead Decision", lead_decision)

        if lead_decision.get("type") == "confirm_cancel":
            current_step = self.lead_service.current_step(memory)
            current_question = self.lead_service.questions.get(
                current_step, "Please share your detail."
            )
            lead["pending_cancel_confirm"] = True
            memory["lead"] = lead
            response = {
                "reply": (
                    "Do you want to cancel this consultation request? "
                    f"Reply 'cancel' to stop, or answer: {current_question}"
                ),
                "intent": "lead_collecting",
                "entity": None,
                "action": None,
                "follow_up": None,
                "matched_chunks": [],
                "input_mode": "voice_or_text",
            }
            self._store_direct_response(session_id=session_id, response=response)
            return response

        if lead_decision.get("type") == "field_answer":
            response = self.lead_service.handle_step(query=query, memory=memory)
            self._sync_user_name_from_lead(memory)
            self._store_direct_response(session_id=session_id, response=response)
            return response

        if lead_decision.get("type") == "cancel":
            response = self._cancel_active_lead(memory=memory)
            # A cancel that ALSO asks something ("cancel, but what is SEO?")
            # is stored, the form is closed, and ask() continues to answer.
            if self._mentioned_service_names(query) or any(
                phrase in query_lower
                for phrase in {
                    "what is",
                    "tell me",
                    "asking about",
                    "ask about",
                    "who is",
                }
            ):
                self._store_direct_response(session_id=session_id, response=response)
                lead = memory.get("lead", {})
                lead["active"] = False
                lead["paused"] = False
                memory["lead"] = lead
            else:
                self._store_direct_response(session_id=session_id, response=response)
                return response

        if lead_decision.get("type") == "ack_continue":
            current_step = self.lead_service.current_step(memory)
            current_question = self.lead_service.questions.get(
                current_step, "Please share your detail."
            )
            prefix = "You're welcome! " if "thank" in query_lower else "Great! "
            response = {
                "reply": f"{prefix}{current_question}",
                "intent": "lead_collecting",
                "entity": None,
                "action": None,
                "follow_up": None,
                "matched_chunks": [],
                "input_mode": "voice_or_text",
            }
            self._store_direct_response(session_id=session_id, response=response)
            return response

        if lead_decision.get("type") == "pause":
            self._pause_active_lead(memory=memory)
            pause_text = "Sure, we can pause the consultation form."
            if query_lower in {"thanks", "thank you", "thank u", "thankyou"}:
                pause_text = "You're welcome."
            return self._build_response(
                text=pause_text,
                intent="acknowledgement",
                follow_up="How can I help you next?",
                session_id=session_id,
            )

        if lead_decision.get("type") in {"greeting", "unclear"}:
            current_step = self.lead_service.current_step(memory)
            current_question = self.lead_service.questions.get(
                current_step, "Please share your detail."
            )
            response = {
                "reply": f"I could not catch that. Please say again. {current_question}",
                "intent": "lead_collecting",
                "entity": None,
                "action": None,
                "follow_up": None,
                "matched_chunks": [],
                "input_mode": "voice_or_text",
            }
            self._store_direct_response(session_id=session_id, response=response)
            return response

        # An interruption (service/company question, navigation, out-of-scope)
        # pauses the form; ask() then answers it and resumes afterwards.
        if lead_decision.get("type") in {
            "service_question",
            "company_question",
            "navigation",
            "out_of_scope",
        }:
            self._pause_active_lead_for_interruption(memory=memory)

        return None

    def _handle_short_followup(
        self, query: str, memory: dict, session_id: str
    ) -> dict:
        """
        HARD RULE 3 — one-word replies to WIA's own follow-up question:
        yes / no / thanks / ok. Returns a response dict, or None if the
        message is not a short follow-up (ask() then continues to full
        intent handling).
        """
        query_lower = self._normalize_query_text(query)
        yes_words = CONFIRMATION_YES_WORDS
        no_words = CONFIRMATION_NO_WORDS
        ack_words = CONFIRMATION_ACK_WORDS
        thanks_words = CONFIRMATION_THANKS_WORDS
        last_follow_up = memory.get("last_follow_up", "") or ""

        if query_lower in yes_words:
            # Check FIRST: is "yes" answering a consultation/booking offer?
            # This works for ANY topic/location because it looks at what WIA
            # itself just asked and the stored follow-up action.
            consult_response = self._start_consultation_if_pending(
                memory, session_id, query=query
            )
            if consult_response:
                return consult_response

            # Otherwise: "yes" to continuing a business-requirement topic. A
            # generic streak counter (not a keyword check) prevents repeating
            # the same answer forever and pushes toward consultation after the
            # second "yes".
            if memory.get("last_intent") == "business_query":
                analysis = memory.get("last_business_analysis", {}) or {}
                previous_query = memory.get("last_business_query", "")
                yes_streak = memory.get("business_yes_streak", 0) + 1
                memory["business_yes_streak"] = yes_streak
                analysis["yes_streak"] = yes_streak

                generated = self._grounded_voice_response(
                    query=(
                        "The user said yes to exploring the suggested solution. "
                        "Continue the same business requirement conversation. "
                        "Do not list all WOWinfotech services. "
                        "If this is the second or later time the user has said yes "
                        "on this same topic, do not repeat earlier details — instead "
                        "wrap up briefly and ask if they'd like to book a free "
                        "consultation to move forward."
                    ),
                    memory=memory,
                    context=previous_query,
                    analysis=analysis,
                    mode="business_yes_followup",
                )

                answer = generated.get("answer") or (
                    "Yes, we can help you plan the right digital solution for this requirement."
                )

                follow_up = generated.get("follow_up") or (
                    "Would you like to book a free consultation to take this further?"
                    if yes_streak >= 2
                    else "Would you like more details on how this would work for you?"
                )

                # Attach the page link so business_query answers keep their URL.
                page_link = self._best_page_link_for_response(
                    query=previous_query, analysis=analysis
                )
                if page_link:
                    self._remember_page_link(
                        memory, page_link["title"], page_link["url"]
                    )
                    answer = self._with_more_details_link(answer, page_link["url"])

                return self._build_response(
                    text=answer,
                    intent=(
                        "business_query"
                        if yes_streak < 2
                        else "business_query_followup"
                    ),
                    entity={"name": page_link["title"]} if page_link else None,
                    follow_up=follow_up,
                    session_id=session_id,
                )

            # "yes" to any other stored follow-up: continue that thread
            # (service detail + URL), never a dead-end acknowledgement.
            continuation = self._follow_up_continuation_response(
                query=query, memory=memory, session_id=session_id
            )
            if continuation:
                return continuation

        if query_lower in no_words and last_follow_up:
            memory["last_follow_up_action"] = None
            return self._build_response(
                text="No problem. I can still help you explore WOWinfotech services.",
                intent="conversation",
                follow_up="Which service would you like to know about?",
                session_id=session_id,
            )

        if query_lower in thanks_words:
            return self._build_response(
                text="You're welcome.",
                intent="acknowledgement",
                follow_up=self._greeting_sales_follow_up(memory),
                session_id=session_id,
            )

        if query_lower in ack_words:
            continuation = self._follow_up_continuation_response(
                query=query, memory=memory, session_id=session_id
            )
            if continuation:
                return continuation
            current_entity = memory.get("current_entity", {})
            curr_entity_name = current_entity.get("name", "") if current_entity else ""
            return self._build_response(
                text="Sure.",
                intent="acknowledgement",
                entity={"name": curr_entity_name} if curr_entity_name else None,
                follow_up=self._greeting_sales_follow_up(memory),
                session_id=session_id,
            )

        return None
