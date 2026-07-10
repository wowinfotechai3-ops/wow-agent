from app.services.chat.chat_shared import (
    json,
    os,
    random,
    re,
    datetime,
    SequenceMatcher,
    RAGService,
    FAQRAGService,
    GroqService,
    ResponseWriter,
    limit_voice_response,
    RouterService,
    IntentService,
    MemoryService,
    LeadService,
    correct_greeting,
    COMPANY_CONTEXT,
    CONFIRMATION_ACK_WORDS,
    CONFIRMATION_NO_WORDS,
    CONFIRMATION_THANKS_WORDS,
    CONFIRMATION_YES_WORDS,
    CONTACT_LINE,
    ENTITY_ALIASES,
    FACT_QUESTION_TERMS,
    FACT_RAG_MAX_DISTANCE,
    OUT_OF_SCOPE_TERMS,
    SERVICE_URLS,
    UNKNOWN_NAVIGATION_TERMS,
    VOICE_CONTROL_TERMS,
    business_flow,
    consultation_flow,
    navigation,
    natural_join,
    normalize_entity,
    normalize_query_text,
    DEBUG,
    LOCATION_URL_MARKERS,
    OUT_OF_SCOPE_PATTERN,
    _OUT_OF_SCOPE_PATTERN,
)

from app.services.chat.mixins.response_mixin import ResponseMixin
from app.services.chat.mixins.catalog_mixin import CatalogMixin
from app.services.chat.mixins.company_facts_mixin import CompanyFactsMixin
from app.services.chat.mixins.page_link_mixin import PageLinkMixin
from app.services.chat.mixins.greeting_mixin import GreetingMixin
from app.services.chat.mixins.lead_dialog_mixin import LeadDialogMixin
from app.services.chat.mixins.user_memory_mixin import UserMemoryMixin
from app.services.chat.mixins.planner_mixin import PlannerMixin
from app.services.chat.mixins.llm_intent_mixin import LlmIntentMixin
from app.services.chat.mixins.routed_intent_mixin import RoutedIntentMixin


class ChatService(
    ResponseMixin,
    CatalogMixin,
    CompanyFactsMixin,
    PageLinkMixin,
    GreetingMixin,
    LeadDialogMixin,
    UserMemoryMixin,
    PlannerMixin,
    LlmIntentMixin,
    RoutedIntentMixin,
):
    """
    WIA's conversation orchestrator for WOWinfotech.

    The behaviour is split across topical mixins (app/services/chat/mixins/)
    to keep this file small; each mixin's docstring says what it owns. This
    class holds only startup wiring (__init__) and the main ask() pipeline
    that routes each user message through the deterministic and LLM stages.
    Shared imports/constants live in app/services/chat/chat_shared.py.
    """

    def __init__(self):
        self.rag = RAGService()
        # FAQ RAG must use the real semantic embedder (its own default
        # SentenceTransformer) — passing the hash-based SimpleEmbedder here
        # breaks retrieval: paraphrased questions stop matching entirely.
        self.faq_rag = FAQRAGService()
        self.llm = GroqService()
        self.intent_service = IntentService()
        self.router = RouterService()
        self.writer = ResponseWriter()
        self.memory_service = MemoryService()
        self.lead_service = LeadService(
            requirement_validator=self._validate_requirement_with_llm
        )
        self.solution_categories, self.solution_items = self._load_solution_catalog()
        self.service_overview_context, self.service_overview_matched = (
            self._load_service_overview_catalog()
        )
        self.page_catalog = self._load_page_catalog()
        self.company_facts = self._load_company_facts()

    def ask(self, query: str, session_id: str) -> dict:

        memory = self.memory_service.get(session_id)

        # Save user message to history
        self.memory_service.add_to_history(
            session_id=session_id, role="user", text=query
        )

        query_lower = self._normalize_query_text(query)
        lead = memory.get("lead", {})

        # An active form is reviewing its details — handle confirm/correct
        # here, BEFORE consultation-start checks, so words like "submit form"
        # don't accidentally restart a brand-new form.
        if lead.get("active") and lead.get("awaiting_confirm"):
            response = self.lead_service.handle_confirmation(query=query, memory=memory)
            self._sync_user_name_from_lead(memory)
            self._store_direct_response(session_id=session_id, response=response)
            return response

        pending_lead_resume = memory.get("pending_lead_resume")
        if pending_lead_resume:
            if self._is_resume_yes_response(query):
                response = self._resume_paused_lead_response(memory=memory)
                self._store_direct_response(session_id=session_id, response=response)
                return response

            if self._is_resume_no_response(query):
                memory["pending_lead_resume"] = None
                response = self._cancel_active_lead(memory=memory)
                self._store_direct_response(session_id=session_id, response=response)
                return response

            memory["pending_lead_resume"] = None
            memory["lead_cancel_notice"] = (
                "I have paused the consultation form for now."
            )

        if lead.get("paused") and any(
            phrase in query_lower
            for phrase in {
                "continue form",
                "resume form",
                "continue consultation",
                "resume consultation",
                "back to form",
                "fill form",
            }
        ):
            response = self._resume_paused_lead_response(memory=memory)
            self._store_direct_response(session_id=session_id, response=response)
            return response

        if any(
            phrase in query_lower
            for phrase in {
                "continue consultation",
                "resume consultation",
                "continue form",
                "resume form",
                "back to form",
                "fill form",
            }
        ):
            return self._start_consultation_response(
                memory=memory, session_id=session_id
            )

        if self._is_consultation_start_request(query):
            return self._start_consultation_response(
                memory=memory, session_id=session_id
            )

        # =====================================================
        # HARD RULE 1 — ACTIVE LEAD COLLECTION
        # =====================================================
        lead = memory.get("lead", {})
        if lead.get("active"):
            active_response = self._handle_active_lead(
                query=query,
                query_lower=query_lower,
                memory=memory,
                session_id=session_id,
            )
            if active_response is not None:
                return active_response

        if self._is_user_name_memory_question(query):
            return self._user_name_memory_response(
                query=query, memory=memory, session_id=session_id
            )

        # =====================================================
        # CHEAP OUT-OF-SCOPE FAST PATH
        # Skip the LLM round-trips entirely for obviously unrelated topics
        # (cricket, weather, jokes, ...). Narrow keyword list only, so it
        # never blocks a real WOWinfotech/business query.
        # =====================================================
        if not lead.get("active") and self._is_obvious_out_of_scope(query):
            return self._build_response(
                text=(
                    "I am focused on WOWinfotech services, solutions, company information, "
                    "website page guidance, and consultation support."
                ),
                intent="out_of_scope",
                follow_up="Which WOWinfotech service would you like to explore?",
                session_id=session_id,
            )

        # =====================================================
        # LOCATION SERVICE QUESTION — deterministic, any known place
        # =====================================================
        location_response = self._location_service_response(
            query=query, memory=memory, session_id=session_id
        )
        if location_response:
            return location_response

        # =====================================================
        # INFO + REDIRECT COMBO
        # "tell me about X and redirect me to that page" — answer briefly
        # about X, then redirect. Deterministic, runs before the LLM intent
        # so the combo is never collapsed into a single intent.
        # =====================================================
        if self._has_navigation_word(query) and self._has_answer_request_word(query):
            mentioned = self._mentioned_service_names(query)
            nav_target = (
                mentioned[0] if mentioned else self._navigation_target_from_query(query)
            )
            nav_url = SERVICE_URLS.get(nav_target) if nav_target else None

            if not nav_url:
                page_target = self._page_target_from_query(query)
                if page_target:
                    nav_target = page_target.get("title")
                    nav_url = page_target.get("url")

            if not nav_url and self._is_contextual_navigation(query):
                last_page_link = memory.get("last_page_link") or {}
                nav_target = last_page_link.get("title")
                nav_url = last_page_link.get("url")

            if nav_target and nav_url:
                return self._answer_then_redirect_response(
                    query=query,
                    memory=memory,
                    title=nav_target,
                    url=nav_url,
                    session_id=session_id,
                )

        # =====================================================
        # DETERMINISTIC BUSINESS REQUIREMENT
        # "We are a manufacturing company... we need a website and order
        # automation" — requirement wording routes straight to the business
        # flow, before any flaky LLM classifier can send it elsewhere.
        # =====================================================
        requirement_signals = (
            "we need",
            "we want",
            "i need a",
            "i need an",
            "i need to",
            "i want a",
            "i want an",
            "i want to build",
            "i want to make",
            "i want to create",
            "help us with",
            "struggling",
            "automation for",
        )
        info_signals = ("tell me about", "what is", "explore", "how much", "price")
        if any(term in query_lower for term in requirement_signals) and not any(
            term in query_lower for term in info_signals
        ):
            business_analysis = self._analyze_business_query(query=query, memory=memory)
            self.debug_log("Business Requirement (deterministic)", business_analysis)
            if business_analysis.get("should_handle") is not True:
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

        # =====================================================
        # EARLY MULTI-INTENT PLANNER
        # "what services do you offer and what are your charges" — two asks
        # in one message. Must run before the single-intent LLM handler,
        # otherwise one part of the question gets silently dropped.
        # =====================================================
        if self._looks_multi_intent(query):
            plan = self._plan_user_query(query=query, memory=memory)
            self.debug_log("Query Plan (early)", plan)
            if self._is_multi_task_plan(plan):
                multi_response = self._handle_multi_task_plan(
                    query=query,
                    memory=memory,
                    plan=plan,
                    session_id=session_id,
                )
                if multi_response:
                    return multi_response

        # =====================================================
        # MASTER LLM INTENT FIRST
        # LLM detects intent, backend executes matching handler.
        # =====================================================
        decision = self._detect_llm_intent(query=query, memory=memory)
        self.debug_log("LLM Master Intent", decision)

        response = self._handle_llm_intent(
            query=query,
            memory=memory,
            decision=decision,
            session_id=session_id,
        )

        if response:
            return response

        # =====================================================
        # BUSINESS / SERVICE / PRESENCE ANALYZER
        # Run before RAG scope so location/service availability
        # questions get structured Yes/No + services + location page link.
        # =====================================================
        if self._should_run_business_analyzer(query):
            business_analysis = self._analyze_business_query(query=query, memory=memory)
            self.debug_log("Business Query Analysis", business_analysis)
            if business_analysis.get("should_handle") is True:
                return self._business_query_response(
                    query=query,
                    memory=memory,
                    session_id=session_id,
                    analysis=business_analysis,
                )

        # =====================================================
        # RAG-FIRST SCOPE PROBE
        # Use only after business analyzer does not handle query.
        # Skip short yes/no/ack replies so follow-up flow stays correct.
        # =====================================================
        if query_lower not in {
            "yes",
            "yeah",
            "yep",
            "sure",
            "yes sure",
            "ok",
            "okay",
            "k",
            "alright",
            "no",
            "nope",
            "not now",
            "thanks",
            "thank you",
        }:
            rag_scope_response = self._rag_scope_probe_response(
                query=query,
                memory=memory,
                session_id=session_id,
            )
            if rag_scope_response:
                return rag_scope_response

        remembered_name = self._remember_user_name_from_message(query, memory)
        if remembered_name:
            return self._build_response(
                text=f"Nice to meet you, {remembered_name}.",
                intent="conversation",
                follow_up="How can I help you today?",
                session_id=session_id,
            )

        if self._is_fact_question(query):
            return self._fact_mode_response(query=query, session_id=session_id)

        # =====================================================
        # HARD RULE 2 — PENDING PAGE REDIRECT
        # =====================================================
        pending_redirect = memory.get("pending_page_redirect")
        if pending_redirect:
            query_lower = self._normalize_query_text(query)
            greeting_clean = re.sub(r"[^a-z0-9\s]", " ", query_lower)
            greeting_clean = re.sub(r"\s+", " ", greeting_clean).strip()
            yes_words = CONFIRMATION_YES_WORDS
            no_words = CONFIRMATION_NO_WORDS

            if query_lower in yes_words:
                memory["pending_page_redirect"] = None
                title = pending_redirect.get("title", "page")
                url = pending_redirect.get("url")
                return self._build_response(
                    text=f"Opening {title} page.",
                    intent="navigate",
                    entity={"name": title},
                    action={"type": "redirect", "url": url},
                    session_id=session_id,
                )

            if query_lower in no_words:
                memory["pending_page_redirect"] = None
                response = self.writer.write(
                    query="user said no to opening page",
                    intent="no_to_followup",
                    entity_name=memory.get("current_entity", {}).get("name", ""),
                    memory=memory,
                )
                return self._build_response(
                    text=response, intent="conversation", session_id=session_id
                )

            memory["pending_page_redirect"] = None

        # =====================================================
        # HARD RULE 3 - SHORT FOLLOW-UP ANSWERS (yes / no / thanks / ok)
        # =====================================================
        short_followup = self._handle_short_followup(query, memory, session_id)
        if short_followup is not None:
            return short_followup

        if self._is_company_profile_navigation(query):
            url = SERVICE_URLS.get("Company Profile")
            self._remember_page_link(memory, "Company Profile", url)
            return self._build_response(
                text="Opening the Company Profile.",
                intent="navigate",
                entity={"name": "Company Profile"},
                action={"type": "redirect", "url": url},
                session_id=session_id,
            )

        redirect_solution_item = self._solution_item_from_query(query)
        if self._has_navigation_word(query) and redirect_solution_item:
            item_url = redirect_solution_item.get("url")
            item_title = redirect_solution_item.get("heading")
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
                    intent="navigate",
                    entity={"name": item_title},
                    action={"type": "redirect", "url": item_url},
                    session_id=session_id,
                )

        page_target = self._page_target_from_query(query)
        if self._has_navigation_word(query) and page_target:
            if self._has_answer_request_word(query):
                return self._answer_then_redirect_response(
                    query=query,
                    memory=memory,
                    title=page_target["title"],
                    url=page_target["url"],
                    session_id=session_id,
                )
            self._remember_page_link(memory, page_target["title"], page_target["url"])
            return self._build_response(
                text=f"Opening the {page_target['title']} page.",
                intent="navigate",
                entity={"name": page_target["title"]},
                action={"type": "redirect", "url": page_target["url"]},
                session_id=session_id,
            )

        navigation_target = self._navigation_target_from_query(query)
        if self._has_navigation_word(query) and navigation_target:
            url = SERVICE_URLS.get(navigation_target)
            if url:
                if self._has_answer_request_word(query):
                    return self._answer_then_redirect_response(
                        query=query,
                        memory=memory,
                        title=navigation_target,
                        url=url,
                        session_id=session_id,
                    )
                self._remember_page_link(memory, navigation_target, url)
                return self._build_response(
                    text=f"Opening the {navigation_target} page.",
                    intent="navigate",
                    entity={"name": navigation_target},
                    action={"type": "redirect", "url": url},
                    session_id=session_id,
                )

        last_follow_up_lower = (memory.get("last_follow_up") or "").lower()
        if (
            memory.get("last_intent") == "navigate"
            and "which page" in last_follow_up_lower
            and navigation_target
        ):
            url = SERVICE_URLS.get(navigation_target)
            if url:
                self._remember_page_link(memory, navigation_target, url)
                return self._build_response(
                    text=f"Opening the {navigation_target} page.",
                    intent="navigate",
                    entity={"name": navigation_target},
                    action={"type": "redirect", "url": url},
                    session_id=session_id,
                )

        solution_item = self._solution_item_from_query(query)
        if solution_item:
            context, matched_chunks = self._solution_item_context(solution_item)
            text = self._write_solution_answer(
                query=query,
                context=context,
                entity_name=solution_item["heading"],
                memory=memory,
            )
            url = solution_item.get("url")
            self._remember_page_link(memory, solution_item["heading"], url)
            return self._build_response(
                text=self._with_more_details_link(text, url),
                intent="service_info",
                entity={"name": solution_item["heading"]},
                matched_chunks=matched_chunks,
                follow_up="Would you like to book a free consultation?",
                session_id=session_id,
            )

        solution_category = self._solution_category_from_query(query)
        if solution_category:
            context, matched_chunks = self._solution_category_context(solution_category)
            text = self._write_solution_answer(
                query=query,
                context=context,
                entity_name=solution_category,
                memory=memory,
            )
            url = SERVICE_URLS.get(solution_category)
            self._remember_page_link(memory, solution_category, url)
            return self._build_response(
                text=self._with_more_details_link(text, url),
                intent="service_info",
                entity={"name": solution_category},
                matched_chunks=matched_chunks,
                follow_up="Which solution would you like to know more about?",
                session_id=session_id,
            )

        current_entity = memory.get("current_entity", {})
        current_entity_name = current_entity.get("name", "") if current_entity else ""
        if current_entity_name and any(
            term in query_lower
            for term in {
                "technology",
                "technologies",
                "tech stack",
                "tools",
                "using",
                "use in",
            }
        ):
            context, matched_chunks = self._rag_search(
                query=query, entity_name=current_entity_name
            )
            response = self.writer.write(
                query=query,
                intent="service_info",
                context=context,
                entity_name=current_entity_name,
                memory=memory,
            )
            url = self._get_url(current_entity_name, matched_chunks)
            self._remember_page_link(memory, current_entity_name, url)
            return self._build_response(
                text=self._with_more_details_link(response, url),
                intent="service_info",
                entity={"name": current_entity_name},
                matched_chunks=matched_chunks,
                follow_up="What would you like to know next?",
                session_id=session_id,
            )

        if self._is_solutions_overview_question(query):
            return self._solutions_overview_response(
                query=query, memory=memory, session_id=session_id
            )

        # =====================================================
        # LLM QUERY PLANNER — MULTI-INTENT HANDLING
        # =====================================================
        if self._industry_recommendation_profile(query):
            return self._industry_recommendation_response(
                query=query, session_id=session_id
            )

        if self._is_services_overview_question(query):
            return self._build_response(
                text=self._write_services_overview_answer(query=query),
                intent="services_overview",
                matched_chunks=self.service_overview_matched,
                follow_up="Which service would you like to explore?",
                session_id=session_id,
            )

        if self._is_what_we_do_points_question(query):
            return self._build_response(
                text=self._write_what_we_do_points_answer(),
                intent="services_overview",
                matched_chunks=self.service_overview_matched,
                follow_up="Which one would you like to know about?",
                session_id=session_id,
            )

        if self._is_cost_question(query):
            return self._cost_response(session_id=session_id)

        if self._is_choice_help_question(query):
            return self._choice_help_response(session_id=session_id)

        if self._is_wia_identity_question(query):
            return self._build_response(
                text="I am WIA, WOWinfotech's AI assistant for services, page guidance, and consultation support.",
                intent="name_query",
                follow_up="How can I help you today?",
                session_id=session_id,
            )

        if self._is_company_work_question(query):
            return self._build_response(
                text=(
                    "WOWinfotech builds AI solutions, software, mobile apps, websites, "
                    "SEO, digital marketing, cloud, and business automation solutions."
                ),
                intent="company_info",
                follow_up="Which service would you like to explore?",
                session_id=session_id,
            )

        if self._is_location_question(query) or self._is_contextual_location_followup(
            query=query, memory=memory
        ):
            return self._fact_mode_response(query=query, session_id=session_id)

        if self._has_navigation_word(query) and self._has_answer_request_word(query):
            mentioned_services = self._mentioned_service_names(query)
            if mentioned_services:
                nav_target = mentioned_services[0]
                url = SERVICE_URLS.get(nav_target)
                if url:
                    return self._answer_then_redirect_response(
                        query=query,
                        memory=memory,
                        title=nav_target,
                        url=url,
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

        available_service = self._service_availability_request(query)
        if available_service:
            context, matched_chunks = self._rag_search(
                query=query,
                entity_name=available_service,
                top_k=2,
            )
            response = self.writer.write(
                query=query,
                intent="service_info",
                context=context,
                entity_name=available_service,
                memory=memory,
            )
            if not response or "do not have that information" in response.lower():
                response = f"Yes, WOWinfotech provides {available_service}."
            url = self._get_url(available_service, matched_chunks)
            self._remember_page_link(memory, available_service, url)
            return self._build_response(
                text=self._with_more_details_link(response, url),
                intent="service_info",
                entity={"name": available_service},
                matched_chunks=matched_chunks,
                follow_up="Would you like to know more or book a free consultation?",
                session_id=session_id,
            )

        project_service = self._project_service_request(query)
        if project_service:
            context, matched_chunks = self._rag_search(
                query=query,
                entity_name=project_service,
                top_k=2,
            )
            response = self.writer.write(
                query=query,
                intent="service_info",
                context=context,
                entity_name=project_service,
                memory=memory,
            )
            url = self._get_url(project_service, matched_chunks)
            self._remember_page_link(memory, project_service, url)
            return self._build_response(
                text=self._with_more_details_link(response, url),
                intent="service_info",
                entity={"name": project_service},
                matched_chunks=matched_chunks,
                follow_up="Would you like to book a free consultation?",
                session_id=session_id,
            )

        plan = self._plan_user_query(query=query, memory=memory)
        self.debug_log("Query Plan", plan)
        if self._is_multi_task_plan(plan):
            multi_response = self._handle_multi_task_plan(
                query=query,
                memory=memory,
                plan=plan,
                session_id=session_id,
            )
            if multi_response:
                return multi_response

        # =====================================================
        # LLM ROUTER + REMAINING INTENT HANDLING
        # The router picks an intent; _handle_routed_intent dispatches it.
        # =====================================================
        return self._handle_routed_intent(
            query=query, memory=memory, session_id=session_id
        )
