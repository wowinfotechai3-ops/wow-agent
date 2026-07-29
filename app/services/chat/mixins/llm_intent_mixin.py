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


class LlmIntentMixin:
    """Master LLM intent stage: detect the intent and dispatch it (greeting, name,
    company/contact info, services overview, consult, navigate, business
    query, service_info / FAQ) — the first classifier ask() consults."""

    def _detect_llm_intent(self, query: str, memory: dict) -> dict:
        return self.intent_service.detect(query=query, memory=memory)

    def _handle_llm_intent(
        self,
        query: str,
        memory: dict,
        decision: dict,
        session_id: str,
    ) -> dict:
        intent = decision.get("intent")
        entity = decision.get("entity") or {}
        entity_name = self._normalize_entity(entity.get("name", "")) if entity else ""

        if intent == "unclear":
            return self._build_response(
                text=(
                    "Sorry, I didn't understand that. Could you please rephrase? "
                    "You can ask about WOWinfotech's services, or tell me what "
                    "you're looking for."
                ),
                intent="conversation",
                follow_up=self._greeting_sales_follow_up(memory),
                session_id=session_id,
            )

        if intent == "greeting":
            return self._smart_greeting_response(
                query=query, memory=memory, session_id=session_id
            )

        if intent == "assistant_identity":
            return self._build_response(
                text="My name is WIA, WOWinfotech's AI assistant.",
                intent="name_query",
                follow_up="How can I help you today?",
                session_id=session_id,
            )

        if intent == "remember_user_name":
            name = str(decision.get("name") or "").strip()

            if name:
                parts = name.split()
                first_name = parts[0]
                last_name = " ".join(parts[1:]) if len(parts) > 1 else ""

                self._remember_user_name(
                    memory=memory,
                    first_name=first_name,
                    last_name=last_name,
                )

                return self._build_response(
                    text=f"Nice to meet you, {name.title()}.",
                    intent="remember_user_name",
                    follow_up="How can I help you today?",
                    session_id=session_id,
                )

            remembered_name = self._remember_user_name_from_message(query, memory)
            if remembered_name:
                return self._build_response(
                    text=f"Nice to meet you, {remembered_name}.",
                    intent="remember_user_name",
                    follow_up="How can I help you today?",
                    session_id=session_id,
                )

        if intent == "user_name_memory":
            return self._user_name_memory_response(
                query=query,
                memory=memory,
                session_id=session_id,
            )

        if intent == "acknowledgement":
            # The classifier sometimes labels "no"/"not now" as acknowledgement —
            # handle negatives explicitly so they never trigger the lead form.
            if self._normalize_query_text(query) in CONFIRMATION_NO_WORDS:
                memory["last_follow_up_action"] = None
                return self._build_response(
                    text="No problem. I can still help you explore WOWinfotech services.",
                    intent="conversation",
                    follow_up="Which service would you like to know about?",
                    session_id=session_id,
                )
            consult_response = self._start_consultation_if_pending(
                memory, session_id, query=query
            )
            if consult_response:
                return consult_response
            # "ok"/"yes" is usually an answer to WIA's own follow-up question —
            # continue that thread instead of a dead-end "Sure."
            continuation = self._follow_up_continuation_response(
                query=query, memory=memory, session_id=session_id
            )
            if continuation:
                return continuation
            return self._build_response(
                text="Sure.",
                intent="acknowledgement",
                follow_up=self._greeting_sales_follow_up(memory),
                session_id=session_id,
            )

        if intent == "thanks":
            return self._build_response(
                text="You're welcome.",
                intent="thanks",
                follow_up=self._greeting_sales_follow_up(memory),
                session_id=session_id,
            )

        if intent == "polite_conversation":
            return self._build_response(
                text="Nice to meet you too.",
                intent="conversation",
                follow_up="How can I help you today?",
                session_id=session_id,
            )

        if intent == "company_info":
            # "We are a manufacturing company... we need a website and order
            # automation" mentions "company" but is a BUSINESS REQUIREMENT —
            # route it to the business analyzer, not company facts.
            requirement_signals = (
                "we need",
                "we want",
                "i need",
                "i want",
                "help us",
                "help me",
                "looking for",
                "struggling",
                "build",
                "develop",
                "automation for",
            )
            if any(
                term in self._normalize_query_text(query)
                for term in requirement_signals
            ):
                business_analysis = self._analyze_business_query(
                    query=query, memory=memory
                )
                if business_analysis.get("should_handle") is not True:
                    # The requirement signal is deterministic — never let a
                    # flaky analyzer run turn a real requirement into facts.
                    business_analysis = {
                        "should_handle": True,
                        "category": "business_query",
                        "problem": query,
                        "services": self._mentioned_service_names(query),
                        "suggested_page": "",
                        "suggested_url": "",
                        "industry": "",
                        "location": "",
                        "required_answer_points": ["service_fit"],
                        "needs_price": False,
                        "needs_timeline": False,
                        "needs_demo": False,
                        "needs_clarification": False,
                        "unsupported_topic": "",
                        "reason": "deterministic requirement signal",
                    }
                return self._business_query_response(
                    query=query,
                    memory=memory,
                    session_id=session_id,
                    analysis=business_analysis,
                )

            # A named service ("your AI development service") means the user
            # wants SERVICE info, not company facts — reroute below.
            mentioned = self._mentioned_service_names(query)
            if mentioned:
                intent = "service_info"
                entity_name = entity_name or mentioned[0]
            else:
                fact_answer = self._direct_company_fact_answer(
                    query
                ) or self._company_fact_answer_from_data(query)
                text = fact_answer or (
                    "WOWinfotech builds AI solutions, custom software, mobile apps, "
                    "websites, SEO, digital marketing, cloud, and business automation solutions."
                )
                # User asked about a place we have a page for (UK/Dubai/...)?
                # Attach that location page so the frontend gets the URL, and
                # open with a clear "Yes" for do-you/are-you questions.
                location_page = self._direct_location_page_for_query(query)
                if location_page.get("url"):
                    query_lower = self._normalize_query_text(query)
                    confirm_asked = any(
                        term in query_lower
                        for term in (
                            "do you",
                            "are you",
                            "you provide",
                            "you serve",
                            "you work",
                            "present in",
                            "office in",
                            "services in",
                            "available in",
                        )
                    )
                    if confirm_asked and not text.lower().startswith("yes"):
                        place = ""
                        url_lower = location_page["url"].lower()
                        for marker in LOCATION_URL_MARKERS:
                            if marker in url_lower:
                                slug = url_lower.split(marker, 1)[1].split("/")[0]
                                place = slug.replace("-", " ")
                                place = (
                                    place.upper() if len(place) <= 3 else place.title()
                                )
                                break
                        if place:
                            text = (
                                f"Yes, WOWinfotech provides services in {place}. "
                                + text
                            )
                    self._remember_page_link(
                        memory, location_page["title"], location_page["url"]
                    )
                    text = self._with_more_details_link(text, location_page["url"])
                return self._build_response(
                    text=text,
                    intent="company_info",
                    follow_up="Which service would you like to explore?",
                    session_id=session_id,
                )

        if intent == "contact_info":
            if self._has_navigation_word(query):
                contact_url = SERVICE_URLS.get("Contact Us")
                if contact_url:
                    self._remember_page_link(memory, "Contact Us", contact_url)
                    return self._build_response(
                        text="Opening the Contact Us page.",
                        intent="navigate",
                        entity={"name": "Contact Us"},
                        action={"type": "redirect", "url": contact_url},
                        session_id=session_id,
                    )

            answer = self._direct_company_fact_answer(query) or (
                f"You can contact WOWinfotech at {CONTACT_LINE}."
            )

            return self._build_response(
                text=answer,
                intent="contact_info",
                follow_up="How can I help you next?",
                session_id=session_id,
            )

        if intent == "services_overview":
            # "which solutions do you provide" must list actual solution items
            # (POS, ERP, CRM, ...), not the generic services catalog.
            if self._is_solutions_overview_question(query):
                return self._solutions_overview_response(
                    query=query, memory=memory, session_id=session_id
                )

            # If the user named a specific service ("I want to explore your AI
            # development service"), answer about THAT service instead of
            # dumping the full catalog. Reroute to the service_info branch.
            mentioned = self._mentioned_service_names(query)
            if mentioned:
                intent = "service_info"
                if not entity_name:
                    entity_name = mentioned[0]
            else:
                return self._build_response(
                    text=self._write_services_overview_answer(query=query),
                    intent="services_overview",
                    matched_chunks=self.service_overview_matched,
                    follow_up="Which service would you like to explore?",
                    session_id=session_id,
                )

        if intent == "consult":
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

        if intent == "navigate":
            target = entity_name or self._navigation_target_from_query(query)

            page_target = self._page_target_from_query(query)
            if page_target:
                self._remember_page_link(memory, page_target["title"], page_target["url"])

                return self._build_response(
                    text=f"Opening the {page_target['title']} page.",
                    intent="navigate",
                    entity={"name": page_target["title"]},
                    action={"type": "redirect", "url": page_target["url"]},
                    session_id=session_id,
                )

            url = SERVICE_URLS.get(target)
            if url:
                self._remember_page_link(memory, target, url)

                return self._build_response(
                    text=f"Opening the {target} page.",
                    intent="navigate",
                    entity={"name": target},
                    action={"type": "redirect", "url": url},
                    session_id=session_id,
                )

            # Contextual navigation: "redirect me to that page" / "open it"
            # after WIA just mentioned a page — use the remembered page link.
            last_page_link = memory.get("last_page_link") or {}
            if (
                self._is_contextual_navigation(query)
                and last_page_link.get("title")
                and last_page_link.get("url")
            ):
                return self._build_response(
                    text=f"Opening the {last_page_link['title']} page.",
                    intent="navigate",
                    entity={"name": last_page_link["title"]},
                    action={"type": "redirect", "url": last_page_link["url"]},
                    session_id=session_id,
                )

            return self._build_response(
                text="I could not find that exact page.",
                intent="navigate",
                follow_up="Which WOWinfotech page should I open?",
                session_id=session_id,
            )

        if intent == "business_query":
            required_points = decision.get("required_answer_points", []) or []
            # Keep only real service names — the classifier sometimes emits
            # junk like "company_info"; junk must trigger the full analyzer.
            services = [
                name
                for name in (decision.get("services") or [])
                if self._resolve_service_url_key(name) in SERVICE_URLS
            ]

            # If the master intent found no concrete services, run the full
            # business analyzer — its service-mapping rules resolve indirect
            # requirements ("flight booking app" -> Mobile App Development)
            # so the grounded answer doesn't misfire as out-of-scope.
            if not services:
                full_analysis = self._analyze_business_query(
                    query=query, memory=memory
                )
                self.debug_log("Business Query Analysis (fallback)", full_analysis)
                if full_analysis.get("should_handle") is True:
                    if required_points and not full_analysis.get(
                        "required_answer_points"
                    ):
                        full_analysis["required_answer_points"] = required_points
                    return self._business_query_response(
                        query=query,
                        memory=memory,
                        session_id=session_id,
                        analysis=full_analysis,
                    )

            analysis = {
                "should_handle": True,
                "category": "business_query",
                "problem": query,
                "services": services,
                "suggested_page": entity_name,
                "suggested_url": "",
                "industry": "",
                "location": "",
                "needs_price": "pricing" in required_points,
                "needs_timeline": "timeline" in required_points,
                "needs_demo": "demo" in required_points,
                "required_answer_points": required_points,
                "needs_clarification": False,
                "unsupported_topic": "",
                "reason": decision.get("reason", ""),
            }

            return self._business_query_response(
                query=query,
                memory=memory,
                session_id=session_id,
                analysis=analysis,
            )

        if intent in {"service_info", "faq"}:
            service_name = entity_name

            if not service_name:
                services = decision.get("services") or self._mentioned_service_names(query)
                service_name = services[0] if services else ""

            context, matched_chunks = self._rag_search(
                query=query,
                entity_name=service_name,
                top_k=3,
            )

            generated = self._grounded_voice_response(
                query=query,
                memory=memory,
                context=context,
                analysis={
                    "category": "service_info",
                    "services": [service_name] if service_name else [],
                },
                mode="service_info",
            )

            answer = generated.get("answer") or ""
            # A named WOWinfotech service is always in scope — if the strict
            # LLM returned the out-of-scope refusal, discard it and rebuild
            # the answer from the writer, then FAQ.
            if not answer or "i am focused on wowinfotech" in answer.lower():
                answer = self.writer.write(
                    query=query,
                    intent="service_info",
                    context=context,
                    entity_name=service_name,
                    memory=memory,
                )
            if not answer or "i am focused on wowinfotech" in answer.lower():
                faq = self._faq_search(f"{service_name} {query}")
                if faq and faq.get("distance", 1) < 0.5:
                    answer = faq.get("answer", "")
            if not answer or "i am focused on wowinfotech" in answer.lower():
                answer = f"Here is more about {service_name}." if service_name else ""

            url = self._get_url(service_name, matched_chunks)

            if service_name:
                self._remember_page_link(memory, service_name, url)

            return self._build_response(
                text=self._with_more_details_link(answer, url),
                intent="service_info",
                entity={"name": service_name} if service_name else None,
                matched_chunks=matched_chunks,
                follow_up=generated.get("follow_up")
                or "Would you like to book a free consultation?",
                session_id=session_id,
            )

        if intent == "out_of_scope":
            # The small classifier sometimes flags real company questions
            # ("what is your phone number") as out-of-scope. Rescue with the
            # deterministic fact lookup before refusing.
            fact_answer = self._direct_company_fact_answer(query)
            if fact_answer:
                return self._build_response(
                    text=fact_answer,
                    intent="company_info",
                    follow_up="How can I help you next?",
                    session_id=session_id,
                )
            return self._build_response(
                text=(
                    "I am focused on WOWinfotech services, solutions, company information, "
                    "website page guidance, and consultation support."
                ),
                intent="out_of_scope",
                follow_up="Which WOWinfotech service would you like to explore?",
                session_id=session_id,
            )

        return None
