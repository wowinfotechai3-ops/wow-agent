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


class PlannerMixin:
    """Multi-intent planner: split a compound message ("what services AND what are
    your charges") into tasks and answer each part from its own sub-query."""

    def _plan_user_query(self, query: str, memory: dict) -> dict:
        history = memory.get("history", [])[-6:] if memory else []
        history_text = "\n".join(
            [f"{item.get('role', '')}: {item.get('text', '')}" for item in history]
        )

        prompt = f"""
You are WIA's query planner for WOWinfotech's AI assistant.

User message:
"{query}"

Recent conversation:
{history_text or "None"}

WIA SCOPE:
WIA can only help with WOWinfotech, WOWinfotech services/products/solutions/pages/contact/company info, consultation, and real business/project requirements where WOWinfotech could help.

STRICT OUT-OF-SCOPE RULE:
- If the user message is unrelated to WOWinfotech and is not a real business/project requirement, return one task with intent "out_of_scope".
- Do not plan general knowledge, unrelated countries, unrelated people, sports, politics, jokes, coding help, school work, entertainment, medical/legal/financial advice, or random facts as conversation/service_info.
- If the user describes a real business/client/company/project need, it is in-scope even if it includes a location like London, Dubai, USA, or India.

Detect whether the user is asking one task or multiple tasks.
Return ONLY valid JSON:
{{
  "tasks": [
    {{
      "intent": "greeting | service_info | faq | navigate | consult | company_info | contact_info | pricing | out_of_scope | conversation | services_overview",
      "entity": "canonical service or page name if any, else empty string",
      "sub_query": "the exact part of the user message this task answers",
      "needs_answer": true,
      "needs_redirect": false
    }}
  ]
}}

Rules:
- If user says: "what is STT and redirect me to STT page", return TWO tasks: service_info and navigate.
- If user says: "good morning, which services do you provide", return greeting + services_overview/service_info as needed.
- If user says: "tell me about SEO and book consultation", return service_info + consult.
- If user says they want to fill, start, book, submit, or open a consultation/contact/enquiry form, return consult.
- If user asks "which services do you provide", "what services do you offer", or "what do you do", return services_overview for WOWinfotech.
- If user asks for phone, mobile number, email, address, office location, working hours, website, or contact details, return contact_info.
- If user asks price, cost, charges, fees, rates, or quote for services, return a pricing task for that part.
- Example: "what services do you offer and what are your charges" returns TWO tasks: services_overview and pricing.
- Questions about WOWinfotech projects, awards, team size, employees, founders, CEO, leadership, experience, or history are company_info tasks, never conversation.
- If user says they are confused, unsure, or do not understand, return conversation only.
- If the user only asks one thing, return one task.
- Ignore filler words.
- Do not invent services or pages.
- Keep planning strict and small; never add extra tasks the user did not ask for.
- Voice response control is mandatory: answers must stay short, but planning should still include every requested action.
- Never treat "your services" as generic AI assistant capabilities.
- Use these canonical entity names:
  STT = Speech to Text
  TTS = Text to Speech
  S2S = Speech to Speech
  LLM = Large Language Models
  SEO = SEO Services
  AI = AI Development
  Website = Website Design and Development
  Mobile App = Mobile App Development
  Software = Software Development
  Portfolio = Portfolio
  Company Profile = Company Profile
  WOW Agent = WOW Agent

Important:
- For navigation, set needs_redirect true.
- For service_info/faq/company_info/contact_info, set needs_answer true.
- For greeting, set needs_answer true but keep it short.
"""
        response = self.llm.classify(prompt=prompt)
        data = self._parse_llm_json(response, fallback={"tasks": []})

        tasks = data.get("tasks", [])
        if not isinstance(tasks, list):
            return {"tasks": []}

        valid_intents = {
            "greeting",
            "service_info",
            "faq",
            "navigate",
            "consult",
            "company_info",
            "contact_info",
            "pricing",
            "out_of_scope",
            "conversation",
            "services_overview",
        }

        cleaned_tasks = []
        for task in tasks[:4]:
            if not isinstance(task, dict):
                continue
            intent = str(task.get("intent", "conversation")).strip()
            if intent not in valid_intents:
                intent = "conversation"
            entity = self._normalize_entity(str(task.get("entity", "")).strip())
            cleaned_tasks.append(
                {
                    "intent": intent,
                    "entity": entity,
                    "sub_query": str(task.get("sub_query", "")).strip(),
                    "needs_answer": bool(task.get("needs_answer", True)),
                    "needs_redirect": bool(task.get("needs_redirect", False)),
                }
            )

        return {"tasks": cleaned_tasks}

    def _looks_multi_intent(self, query: str) -> bool:
        """
        Cheap gate: does the message likely contain TWO separate asks joined
        by a conjunction ("what services do you offer AND what are your
        charges")? Only then is the LLM query planner worth an early call.
        """
        query_lower = self._normalize_query_text(query)

        # A compound BUSINESS REQUIREMENT ("I need an AI chatbot... how long
        # and can I see a demo?") belongs to the business analyzer, which
        # decomposes it via required_answer_points — not to the task planner.
        requirement_terms = (
            "i need",
            "i want",
            "build",
            "create",
            "develop",
            "for my business",
            "for my shop",
            "for my company",
            "struggling",
            "help me",
        )
        if any(term in query_lower for term in requirement_terms):
            return False

        parts = re.split(r"\band\b|\balso\b|\bplus\b", query_lower)
        if len(parts) < 2:
            return False

        ask_signals = (
            "what",
            "how",
            "which",
            "who",
            "where",
            "when",
            "can you",
            "do you",
            "tell",
            "show",
            "open",
            "redirect",
            "take me",
            "price",
            "cost",
            "charge",
            "fee",
            "quote",
            "book",
            "consult",
            "demo",
            "contact",
            "services",
        )
        signal_parts = sum(
            1
            for part in parts
            if part.strip() and any(signal in part for signal in ask_signals)
        )
        return signal_parts >= 2

    def _is_multi_task_plan(self, plan: dict) -> bool:
        tasks = plan.get("tasks", []) if isinstance(plan, dict) else []
        if len(tasks) >= 2:
            return True
        if len(tasks) == 1:
            task = tasks[0]
            return task.get("needs_answer") and task.get("needs_redirect")
        return False

    def _handle_multi_task_plan(
        self, query: str, memory: dict, plan: dict, session_id: str
    ) -> dict:
        tasks = plan.get("tasks", []) if isinstance(plan, dict) else []
        answer_parts = []
        matched_chunks = []
        redirect_action = None
        final_entity = None
        started_consult = False

        for task in tasks:
            intent_task = task.get("intent", "conversation")
            entity_name = self._normalize_entity(task.get("entity", ""))
            # Answer each task from ITS part of the message, so two facts in
            # one query ("who is the CEO and how many projects...") don't
            # both resolve against the same full sentence.
            task_query = str(task.get("sub_query") or "").strip() or query

            if intent_task == "greeting":
                query_lower = query.lower().strip()
                greeting = ""
                if query_lower in {"hi", "hii", "hiii", "hello", "hey"}:
                    greeting = "Hi!"
                elif "good morning" in query_lower:
                    greeting = "Good morning!"
                elif "good afternoon" in query_lower:
                    greeting = "Good afternoon!"
                elif "good evening" in query_lower:
                    greeting = "Good evening!"
                if greeting:
                    answer_parts.append(greeting)
                continue

            if intent_task in {"service_info", "faq", "services_overview"}:
                if intent_task == "services_overview" or not entity_name:
                    answer = self._write_services_overview_answer(query=query)
                    answer_parts.append(answer)
                    matched_chunks.extend(self.service_overview_matched)
                    final_entity = {"name": "WOWinfotech Services"}
                    continue

                context, matched = self._rag_search(
                    query=task_query,
                    entity_name=entity_name,
                    top_k=2,
                )
                answer = self.writer.write(
                    query=task_query,
                    intent="service_info",
                    context=context,
                    entity_name=entity_name,
                    memory=memory,
                )
                if answer:
                    answer_parts.append(answer)
                matched_chunks.extend(matched)
                final_entity = {"name": entity_name}

                url = self._get_url(entity_name, matched)
                if url:
                    self._remember_page_link(memory, entity_name, url)
                continue

            if intent_task == "company_info":
                answer = self._direct_company_fact_answer(task_query)
                if not answer:
                    context, matched = self._rag_search(
                        query=task_query,
                        entity_name="WOWinfotech",
                        top_k=2,
                        max_distance=FACT_RAG_MAX_DISTANCE,
                    )
                    answer = self._extract_grounded_answer(context)
                    matched_chunks.extend(matched)
                if answer:
                    answer_parts.append(answer)
                continue

            if intent_task == "contact_info":
                answer = self._direct_company_fact_answer(task_query) or (
                    f"You can contact WOWinfotech at {CONTACT_LINE}."
                )
                answer_parts.append(answer)
                continue

            if intent_task == "navigate" or task.get("needs_redirect"):
                solution_item = self._solution_item_from_query(task_query)
                if solution_item:
                    nav_target = solution_item.get("heading")
                    url = solution_item.get("url")
                else:
                    nav_target = entity_name or self._navigation_target_from_query(
                        task_query
                    )

                if not nav_target:
                    page_target = self._page_target_from_query(task_query)
                    if page_target:
                        nav_target = page_target.get("title")
                        url = page_target.get("url")
                    else:
                        url = None
                elif not solution_item:
                    url = SERVICE_URLS.get(nav_target)

                if url and nav_target:
                    redirect_action = {"type": "redirect", "url": url}
                    self._remember_page_link(memory, nav_target, url)
                    answer_parts.append(f"Opening the {nav_target} page.")
                    final_entity = {"name": nav_target}
                else:
                    answer_parts.append("I could not find that exact page.")
                continue

            if intent_task == "pricing":
                answer_parts.append(
                    "Pricing depends on your exact requirement, features, and scope. "
                    f"Our team can suggest the right solution at {CONTACT_LINE}."
                )
                memory["last_follow_up_action"] = "consultation"
                continue

            if intent_task == "consult":
                if self._has_completed_lead(memory):
                    answer_parts.append(
                        "Your consultation request is already submitted. Our team will contact you shortly."
                    )
                    continue
                first_question = self.lead_service.start(memory)
                answer_parts.append(
                    "Sure, let me collect your details for a free consultation. "
                    + first_question
                )
                started_consult = True
                continue

            if intent_task == "out_of_scope":
                answer_parts.append("I can only help with WOWinfotech services.")
                continue

            if intent_task == "conversation":
                # Never silently drop a task — try facts, FAQ, then RAG for
                # this part of the message.
                answer = self._direct_company_fact_answer(task_query)
                if not answer:
                    faq = self._faq_search(task_query)
                    if faq and faq.get("distance", 1) < 0.45:
                        answer = faq.get("answer", "")
                if not answer:
                    context, matched = self._rag_search(
                        query=task_query,
                        top_k=2,
                        max_distance=FACT_RAG_MAX_DISTANCE,
                    )
                    answer = self._extract_grounded_answer(context)
                    matched_chunks.extend(matched)
                if answer:
                    answer_parts.append(answer)
                continue

        final_answer = self._clean_reply(
            " ".join([part for part in answer_parts if part])
        )
        if not final_answer:
            return None

        follow_up = None
        if not started_consult and not redirect_action:
            follow_up = "Which service would you like to explore next?"

        return self._build_response(
            text=final_answer,
            intent="multi_task",
            entity=final_entity,
            action=redirect_action,
            matched_chunks=matched_chunks,
            follow_up=follow_up,
            session_id=session_id,
        )
