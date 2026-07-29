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


class RoutedIntentMixin:
    """Final routed-intent stage: after the LLM router classifies the message, this
    dispatches every remaining intent (overrides, greeting, navigate, consult,
    follow-up yes/no, company/contact info, FAQ / service-info RAG fallback)."""

    def _handle_routed_intent(
        self, query: str, memory: dict, session_id: str
    ) -> dict:
        """
        Final stage of ask(): the LLM router classifies the message and this
        method dispatches to the matching handler — out-of-scope overrides,
        greeting, name, services_overview, consult, navigate, follow-up
        yes/no, company/contact info, and the FAQ / service-info RAG
        fallback. Always returns a response dict.
        """
        routed = self.router.route(query=query, memory=memory)
        intent = routed.get("intent", "service_info")
        entity_name = self._normalize_entity(routed.get("entity"))
        mentioned_services = self._mentioned_service_names(query)

        if mentioned_services and intent in {"service_info", "faq", "navigate"}:
            entity_name = mentioned_services[0]

        self.debug_log("Router", routed)

        # =====================================================
        # HARD RULE 4 - UNSUPPORTED / OUT-OF-SCOPE OVERRIDES
        # =====================================================
        if self._is_voice_control_request(query):
            return self._build_response(
                text="I cannot change voice volume from here, but you can adjust your device volume.",
                intent="conversation",
                follow_up="How can I help you with WOWinfotech services?",
                session_id=session_id,
            )

        if self._is_obvious_out_of_scope(query):
            return self._build_response(
                text=(
                    "I am focused on WOWinfotech services, solutions, company information, "
                    "website page guidance, and consultation support."
                ),
                intent="out_of_scope",
                follow_up="Which WOWinfotech service would you like to explore?",
                session_id=session_id,
            )

        if self._is_contextual_navigation(query):
            page_link = memory.get("last_page_link") or {}
            remembered_title = page_link.get("title")
            remembered_url = page_link.get("url")
            if remembered_title and remembered_url:
                return self._build_response(
                    text=f"Opening the {remembered_title} page.",
                    intent="navigate",
                    entity={"name": remembered_title},
                    action={"type": "redirect", "url": remembered_url},
                    session_id=session_id,
                )

        query_lower = query.lower()
        has_unknown_page_term = any(
            term in query_lower for term in UNKNOWN_NAVIGATION_TERMS
        )
        if self._is_unknown_navigation(query, entity_name) or (
            self._has_navigation_word(query)
            and has_unknown_page_term
            and not mentioned_services
        ):
            return self._build_response(
                text="I could not find that page. You can open pages like AI Development, SEO, Portfolio, or WOW Agent.",
                intent="navigate",
                follow_up="Which WOWinfotech page should I open?",
                session_id=session_id,
            )

        if self._is_human_question(query):
            return self._build_response(
                text="I am not human. I am wia, WOWinfotech's AI assistant for services and consultation help.",
                intent="conversation",
                follow_up="What would you like to explore today?",
                session_id=session_id,
            )

        # =====================================================
        # NATURAL RECOMMENDATION QUESTION
        # =====================================================
        if self._is_best_service_question(query):
            return self._build_response(
                text=(
                    "The best service depends on your goal. AI helps automation, "
                    "digital marketing grows sales, and ERP/CRM improves operations."
                ),
                intent="conversation",
                follow_up="What do you want to improve first: sales, automation, or operations?",
                session_id=session_id,
            )

        if self._is_choice_help_question(query):
            return self._choice_help_response(session_id=session_id)

        if self._is_online_growth_question(query):
            return self._build_response(
                text="For online growth, Digital Marketing and SEO are usually the best starting services.",
                intent="service_info",
                entity={"name": "Digital Marketing"},
                follow_up="Do you want leads, traffic, or brand awareness?",
                session_id=session_id,
            )

        # =====================================================
        # INTENT — GREETING
        # =====================================================
        if intent == "greeting":
            return self._smart_greeting_response(
                query=query, memory=memory, session_id=session_id
            )

        # =====================================================
        # INTENT — NAME QUERY
        # =====================================================
        if intent == "name_query":
            return self._build_response(
                text="My name is wia, WOWinfotech's Intelligent Assistant. How can I help you?",
                intent=intent,
                follow_up="Would you like to know about our services?",
                session_id=session_id,
            )

        # =====================================================
        # INTENT — SERVICES OVERVIEW
        # =====================================================
        if intent == "services_overview":
            if self._is_solutions_overview_question(query):
                return self._solutions_overview_response(
                    query=query, memory=memory, session_id=session_id
                )
            if mentioned_services:
                intent = "service_info"
                entity_name = entity_name or mentioned_services[0]
            else:
                response = self._write_services_overview_answer(query=query)
                return self._build_response(
                    text=response,
                    intent=intent,
                    matched_chunks=self.service_overview_matched,
                    follow_up="Which service would you like to know more about?",
                    session_id=session_id,
                )

        # =====================================================
        # INTENT — CONSULT
        # =====================================================
        if intent == "consult":
            if self._has_completed_lead(memory):
                return self._completed_lead_response(session_id)

            first_question = self.lead_service.start(memory)
            return self._build_response(
                text=(
                    "We'd love to help! "
                    "Let me collect your details for a free consultation. "
                    + first_question
                ),
                intent=intent,
                session_id=session_id,
            )

        # =====================================================
        # INTENT — NAVIGATE
        # =====================================================
        if intent == "navigate":
            solution_item = self._solution_item_from_query(query)
            if solution_item:
                item_url = solution_item.get("url")
                item_title = solution_item.get("heading")
                if item_url and item_title:
                    if self._has_answer_request_word(query):
                        return self._answer_then_redirect_response(
                            query=query,
                            memory=memory,
                            title=item_title,
                            url=item_url,
                            session_id=session_id,
                        )
                    self._remember_page_link(memory, item_title, item_url)
                    return self._build_response(
                        text=f"Opening the {item_title} page.",
                        intent=intent,
                        entity={"name": item_title},
                        action={"type": "redirect", "url": item_url},
                        session_id=session_id,
                    )

            if self._is_contextual_navigation(query):
                page_link = memory.get("last_page_link") or {}
                remembered_title = page_link.get("title")
                remembered_url = page_link.get("url")
                if remembered_title and remembered_url:
                    return self._build_response(
                        text=f"Opening the {remembered_title} page.",
                        intent=intent,
                        entity={"name": remembered_title},
                        action={"type": "redirect", "url": remembered_url},
                        session_id=session_id,
                    )

            page_target = self._page_target_from_query(query)
            if page_target:
                if self._has_answer_request_word(query):
                    return self._answer_then_redirect_response(
                        query=query,
                        memory=memory,
                        title=page_target["title"],
                        url=page_target["url"],
                        session_id=session_id,
                    )
                self._remember_page_link(
                    memory, page_target["title"], page_target["url"]
                )
                return self._build_response(
                    text=f"Opening the {page_target['title']} page.",
                    intent=intent,
                    entity={"name": page_target["title"]},
                    action={"type": "redirect", "url": page_target["url"]},
                    session_id=session_id,
                )

            url = SERVICE_URLS.get(entity_name)
            if url and entity_name:
                if self._has_answer_request_word(query):
                    return self._answer_then_redirect_response(
                        query=query,
                        memory=memory,
                        title=entity_name,
                        url=url,
                        session_id=session_id,
                    )
                self._remember_page_link(memory, entity_name, url)
                return self._build_response(
                    text=f"Opening the {entity_name} page.",
                    intent=intent,
                    entity={"name": entity_name},
                    action={"type": "redirect", "url": url},
                    session_id=session_id,
                )
            return self._build_response(
                text="I couldn't find that exact page. Please say the page name or URL slug.",
                intent=intent,
                follow_up='For example, say "open cloud integration and migration" or "open SEO services".',
                session_id=session_id,
            )

        # =====================================================
        # INTENT — YES TO FOLLOW-UP
        # =====================================================
        if intent == "yes_to_followup":

            # "ok" alone should not start lead form
            query_lower = query.lower().strip()
            if query_lower in {"ok", "okay", "k", "alright"}:
                intent = "acknowledgement"

            else:
                last_follow_up = memory.get("last_follow_up", "")

                # Yes to consultation
                if "consultation" in last_follow_up.lower():
                    if self._has_completed_lead(memory):
                        return self._completed_lead_response(session_id)

                    first_question = self.lead_service.start(memory)
                    return self._build_response(
                        text=(
                            "We'd love to help! "
                            "Let me collect your details. " + first_question
                        ),
                        intent="consult",
                        session_id=session_id,
                    )

                # Yes to services overview
                if "service" in last_follow_up.lower():
                    response = self._write_services_overview_answer(query=query)
                    return self._build_response(
                        text=response,
                        intent="services_overview",
                        matched_chunks=self.service_overview_matched,
                        follow_up="Which one interests you?",
                        session_id=session_id,
                    )

                # Yes to general → get more info about current entity
                current_entity = memory.get("current_entity", {})
                curr_entity_name = (
                    current_entity.get("name", "") if current_entity else ""
                )

                if curr_entity_name:
                    context, matched_chunks = self._rag_search(
                        query=query, entity_name=curr_entity_name
                    )
                    response = self.writer.write(
                        query=query,
                        intent=intent,
                        context=context,
                        entity_name=curr_entity_name,
                        memory=memory,
                    )
                    url = self._get_url(curr_entity_name, matched_chunks)
                    self._remember_page_link(memory, curr_entity_name, url)
                    return self._build_response(
                        text=self._with_more_details_link(response, url),
                        intent="info",
                        entity={"name": curr_entity_name},
                        matched_chunks=matched_chunks,
                        follow_up="Would you like to book a free consultation?",
                        session_id=session_id,
                    )

                # No entity context — start consultation
                if self._has_completed_lead(memory):
                    return self._completed_lead_response(session_id)

                first_question = self.lead_service.start(memory)
                return self._build_response(
                    text="We'd love to help! " + first_question,
                    intent="consult",
                    session_id=session_id,
                )

        # =====================================================
        # INTENT — NO TO FOLLOW-UP
        # =====================================================
        if intent == "no_to_followup":
            response = self.writer.write(
                query=query,
                intent=intent,
                entity_name=(
                    memory.get("current_entity", {}).get("name", "")
                    if memory.get("current_entity")
                    else ""
                ),
                memory=memory,
            )
            return self._build_response(
                text=response,
                intent="conversation",
                follow_up="Is there anything else I can help you with?",
                session_id=session_id,
            )

        # =====================================================
        # INTENT — ACKNOWLEDGEMENT
        # =====================================================
        if intent == "acknowledgement":
            current_entity = memory.get("current_entity", {})
            curr_entity_name = current_entity.get("name", "") if current_entity else ""
            context, _ = self._rag_search(query=query, entity_name=curr_entity_name)
            response = self.writer.write(
                query=query,
                intent=intent,
                context=context,
                entity_name=curr_entity_name,
                memory=memory,
            )
            return self._build_response(
                text=response,
                intent=intent,
                follow_up="Would you like to know more or book a free consultation?",
                session_id=session_id,
            )

        # =====================================================
        # INTENT — COMPLIMENT
        # =====================================================
        if intent == "compliment":
            response = self.writer.write(
                query=query, intent=intent, entity_name="", memory=memory
            )
            return self._build_response(
                text=response,
                intent=intent,
                follow_up="Are you exploring any WOWinfotech service today?",
                session_id=session_id,
            )

        # =====================================================
        # INTENT — COMPANY INFO
        # =====================================================
        if intent == "company_info":
            return self._fact_mode_response(query=query, session_id=session_id)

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
                intent=intent,
                follow_up="How can I help you next?",
                session_id=session_id,
            )

        # =====================================================
        # INTENT — CONVERSATION
        # =====================================================
        if intent == "conversation":
            response = self.writer.write(
                query=query, intent=intent, entity_name="", memory=memory
            )
            return self._build_response(
                text=response,
                intent=intent,
                follow_up="Which WOWinfotech service would you like to explore?",
                session_id=session_id,
            )

        # =====================================================
        # INTENT — OUT OF SCOPE
        # =====================================================
        if intent == "out_of_scope":
            return self._build_response(
                text=(
                    "I am focused on WOWinfotech services, solutions, company information, "
                    "website page guidance, and consultation support."
                ),
                intent=intent,
                follow_up="Which WOWinfotech service would you like to explore?",
                session_id=session_id,
            )

        # =====================================================
        # INTENT — FAQ or SERVICE INFO — RAG
        # =====================================================

        mentioned_services = self._mentioned_service_names(query)
        if intent in {"service_info", "faq"} and len(mentioned_services) >= 2:
            context, matched_chunks = self._multi_service_rag_search(
                query=query, services=mentioned_services[:3]
            )
            response = self.writer.write(
                query=query,
                intent="service_info",
                context=context,
                entity_name=", ".join(mentioned_services[:3]),
                memory=memory,
            )
            return self._build_response(
                text=response,
                intent="service_info",
                entity=None,
                matched_chunks=matched_chunks,
                follow_up="Which one should we explore first?",
                session_id=session_id,
            )

        # Try FAQ first
        faq = self._faq_search(query)
        if faq and faq.get("distance", 1) < 0.45:
            url = faq.get("url")

            # Use current entity context if no entity from router
            faq_entity = entity_name or faq.get("service", "")

            response = self.writer.write(
                query=query,
                intent="faq",
                context=faq.get("answer", ""),
                entity_name=faq_entity,
                memory=memory,
            )
            self._remember_page_link(memory, faq_entity, url)

            return self._build_response(
                text=self._with_more_details_link(response, url),
                intent="faq",
                entity={"name": faq_entity} if faq_entity else None,
                matched_chunks=[
                    {
                        "service": faq.get("service"),
                        "heading": faq.get("heading"),
                        "url": url,
                    }
                ],
                follow_up="Would you like to book a free consultation?",
                session_id=session_id,
            )

        # RAG search — use current entity for context if router has no entity
        current_entity = memory.get("current_entity", {})
        context_entity = entity_name or (
            current_entity.get("name", "") if current_entity else ""
        )

        context, matched_chunks = self._rag_search(
            query=query, entity_name=context_entity
        )

        generated = self._grounded_voice_response(
            query=query,
            memory=memory,
            context=context,
            analysis={
                "category": "service_info",
                "services": [context_entity] if context_entity else [],
            },
            mode="service_info",
        )
        response = generated.get("answer") or self.writer.write(
            query=query,
            intent=intent,
            context=context,
            entity_name=context_entity or "",
            memory=memory,
        )

        url = self._get_url(entity_name or context_entity, matched_chunks)
        entity = {"name": entity_name} if entity_name else None
        if entity:
            self.memory_service.update_entity(session_id, entity)
            self._remember_page_link(memory, entity_name, url)
        elif context_entity:
            self._remember_page_link(memory, context_entity, url)

        return self._build_response(
            text=self._with_more_details_link(
                response, url if context_entity else None
            ),
            intent=intent,
            entity=entity,
            matched_chunks=matched_chunks,
            follow_up=generated.get("follow_up")
            or "Would you like to book a free consultation?",
            session_id=session_id,
        )
