import json

from app.services.config.chat_config import COMPANY_CONTEXT, CONTACT_LINE, SERVICE_URLS
from app.services.llm.response_writer import limit_voice_response


def industry_recommendation_profile(service, query: str) -> dict:
    return {}


def industry_recommendation_response(service, query: str, session_id: str) -> dict:
    profile = industry_recommendation_profile(service, query)

    services = service._natural_join(profile.get("services", [])[:5])
    industry = profile.get("industry", "your business")
    focus = profile.get("focus", "growth and operations")

    text = (
        f"For a {industry} company, I would suggest {services}. "
        f"These can help with {focus}."
    )

    return service._build_response(
        text=text,
        intent="service_info",
        follow_up="Which area do you want to improve first?",
        session_id=session_id,
    )


def service_availability_request(service, query: str) -> str:
    query_lower = service._normalize_query_text(query)

    availability_phrases = (
        "do you provide",
        "do you offer",
        "do you have",
        "do you do",
        "can you provide",
        "can you do",
        "are you providing",
        "is available",
        "available",
    )

    if not any(phrase in query_lower for phrase in availability_phrases):
        return ""

    mentioned = service._mentioned_service_names(query)

    if mentioned:
        return mentioned[0]

    return ""


def is_cost_question(service, query: str) -> bool:
    query_lower = service._normalize_query_text(query)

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


def cost_response(service, session_id: str) -> dict:
    return service._build_response(
        text=(
            "Pricing depends on your exact requirement, features, and scope. "
            f"Our team can suggest the right WOWinfotech solution at {CONTACT_LINE}."
        ),
        intent="company_info",
        follow_up="Would you like to share your requirement for consultation?",
        session_id=session_id,
    )


def project_service_request(service, query: str) -> str:
    query_lower = service._normalize_query_text(query)

    action_terms = (
        "i want to make",
        "want to make",
        "i want to build",
        "want to build",
        "i need",
        "need a",
        "need one",
        "build a",
        "make a",
        "create a",
        "develop a",
    )

    if not any(term in query_lower for term in action_terms):
        return ""

    mentioned = service._mentioned_service_names(query)

    if mentioned:
        return mentioned[0]

    return ""


def is_choice_help_question(service, query: str) -> bool:
    query_lower = service._normalize_query_text(query)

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


def choice_help_response(service, session_id: str) -> dict:
    return service._build_response(
        text=(
            "No worries. Tell me what you want to improve, like leads, website, "
            "automation, customer support, or operations, and I will suggest the right WOWinfotech service."
        ),
        intent="conversation",
        follow_up="What are you trying to solve?",
        session_id=session_id,
    )


def is_online_growth_question(service, query: str) -> bool:
    query_lower = str(query or "").lower()

    return "grow my business online" in query_lower or "business online" in query_lower


def is_best_service_question(service, query: str) -> bool:
    query_lower = service._normalize_query_text(query)

    best_words = (
        "best service",
        "which service is best",
        "top service",
    )

    return any(word in query_lower for word in best_words)


def is_comparison_question(service, query: str) -> bool:
    query_lower = str(query or "").lower()

    return (
        "compare" in query_lower
        or "difference between" in query_lower
        or "which is better" in query_lower
    )


def should_run_business_analyzer(service, query: str) -> bool:
    query_lower = service._normalize_query_text(query)
    words = query_lower.split()

    if not words:
        return False

    if service._is_consultation_start_request(query):
        return False

    if service._has_navigation_word(query) and not service._has_answer_request_word(
        query
    ):
        return False

    simple_messages = {
        "hi",
        "hii",
        "hiii",
        "hello",
        "hey",
        "ok",
        "okay",
        "k",
        "thanks",
        "thank you",
        "good morning",
        "good afternoon",
        "good evening",
        "good night",
    }

    if query_lower in simple_messages:
        return False

    if service._is_user_name_memory_question(query):
        return False

    if len(words) >= 4:
        return True

    business_signal_words = {
        "service",
        "services",
        "business",
        "company",
        "project",
        "cost",
        "price",
        "website",
        "app",
        "software",
        "seo",
        "marketing",
        "hosting",
        "automation",
        "chatbot",
        "demo",
        "timeline",
        "duration",
    }

    return any(word in query_lower for word in business_signal_words)


def analyze_business_query(service, query: str, memory: dict) -> dict:
    history = memory.get("history", [])[-6:] if memory else []

    history_text = "\n".join(
        [f"{item.get('role', '')}: {item.get('text', '')}" for item in history]
    )

    available_services = ", ".join(SERVICE_URLS.keys())

    prompt = f"""
You are WIA's business-intent analyzer for WOWinfotech, a sales-focused AI and software company assistant.

Read the full user message and decide if it is a real business/service/company query that WIA should answer.
Do NOT extract a user's name unless the message is only a short name introduction.
Infer the user's problem even when wording is imperfect, spoken, or informal.

Return ONLY valid JSON:
{{
  "should_handle": true,
  "category": "lead_generation | capability | industry_solution | pricing | timeline | demo | contact | company_info | service_area | presence | objection | unsupported | mixed | none",
  "problem": "what the user is trying to solve",
  "services": ["exact SERVICE_URLS keys that fit, or empty list"],
  "suggested_page": "one exact SERVICE_URLS key to link, or empty string",
  "suggested_url": "exact location/page URL from RAG if clearly known, otherwise empty string",
  "industry": "industry if any",
  "location": "location/country/region mentioned by user, or empty string",
  "required_answer_points": ["service_fit", "timeline", "demo"],
  "needs_price": false,
  "needs_timeline": false,
  "needs_demo": false,
  "needs_clarification": false,
  "unsupported_topic": "",
  "reason": "short reason"
}}

WOWinfotech available service/page names:
{available_services}

Important service mapping rules:
- Return services only from the above exact names.
- Do not invent service names.
- If user mentions AI chatbot, chatbot, chat bot, website bot, WhatsApp bot, customer support bot, or support automation, use "AI Development".
- If user mentions online orders, online selling, online store, e-commerce, ecommerce, ecom, marketplace, shopping website, product selling online, or order management for online sales, use "E-commerce".
- If user needs a company website, use "Website Design and Development".
- If user needs a mobile application, use "Mobile App Development".
- If user needs custom internal software, CRM, ERP, dashboard, portal, workflow, or automation, use "Software Development".
- If user needs leads, ranking, traffic, campaigns, or online growth, use "Digital Marketing" and/or "SEO Services".
- If user asks whether WOWinfotech provides services in a city/country/region, whether WOWinfotech works with clients there, or whether WOWinfotech has company presence there, set category to "service_area" or "presence".
- For service-area/presence/location questions, choose category "service_area" or "presence" and extract the location.
- For service-area/presence/location questions, return 4-6 core services such as AI Development, Software Development, Website Design and Development, Mobile App Development, Digital Marketing, and SEO Services when relevant.
- For service-area/presence/location questions, prefer a location-specific page URL from RAG if available. If the exact URL is not available inside analysis, leave suggested_url empty; the code will select it from RAG.
- suggested_page must be exactly one key from SERVICE_URLS or empty string. Do not invent service keys or page names.

Question decomposition rules:
- Split the user message into all business questions and required answer points.
- If user asks whether WOWinfotech can build, provide, develop, create, make, or support something, add "service_fit" to required_answer_points.
- If user asks "how long", "how much time", "timeline", "duration", "delivery time", "when can it be ready", or "how soon", add "timeline" to required_answer_points and set needs_timeline true.
- If user asks "demo", "can I see a demo", "show demo", "trial", "sample", or "prototype", add "demo" to required_answer_points and set needs_demo true.
- If user asks price, cost, package, estimate, quotation, or quote, add "pricing" to required_answer_points and set needs_price true.
- For a multi-question message, every question must be represented in required_answer_points.
- Example:
User: "need an AI chatbot for my business. How long does it take, and can I see a demo?"
Return:
required_answer_points: ["service_fit", "timeline", "demo"]
needs_timeline: true
needs_demo: true
services: ["AI Development"]

Rules:
- Map the user's problem to 2-5 relevant WOWinfotech services.
- If the user asks about something adjacent to delivery, setup, publishing, hosting, or support, treat it as capability if WOWinfotech can reasonably support it with software/app/website delivery.
- If the user asks cost, set needs_price true but still keep the capability/services in services.
- If the exact topic is not in data, still guide toward the nearest WOWinfotech service or consultation without inventing facts.
- If user challenges a website claim, category objection and needs_clarification true.
- Unsupported means clearly outside WOWinfotech's AI/software/web/app/digital services.

Scope decision rule:
- should_handle must be true only when the user message is about WOWinfotech, WOWinfotech services/products/company/pages/contact, consultation, or a real business/project requirement that WOWinfotech could help with.
- should_handle must be false for any unrelated general knowledge, country/location facts, unrelated people, sports, politics, entertainment, jokes, coding help, school work, medical/legal/financial advice, or casual topic outside WOWinfotech's business scope.
- Do not treat unrelated general questions as business opportunities.
- If the user gives a business/client/company/project problem, even with a location like London, Dubai, USA, or India, keep should_handle true and map it to the closest WOWinfotech services.

Recent conversation:
{history_text or "None"}

User message: "{query}"
"""

    response = service.llm.classify(prompt=prompt)

    data = service._parse_llm_json(
        response,
        fallback={
            "should_handle": False,
            "category": "none",
            "services": [],
            "suggested_page": "",
            "suggested_url": "",
            "industry": "",
            "location": "",
            "required_answer_points": [],
            "needs_price": False,
            "needs_timeline": False,
            "needs_demo": False,
            "needs_clarification": False,
            "unsupported_topic": "",
            "reason": "fallback",
        },
    )

    required_points = data.get("required_answer_points", [])

    if not isinstance(required_points, list):
        data["required_answer_points"] = []

    return data


def grounded_voice_response(
    service,
    query: str,
    memory: dict,
    context: str,
    analysis: dict = None,
    mode: str = "business",
) -> dict:
    history = (memory or {}).get("history", [])[-6:] if memory else []

    history_text = "\n".join(
        [f"{item.get('role', '')}: {item.get('text', '')}" for item in history]
    )

    service_catalog = (
        service.service_overview_context or service._write_services_overview_answer("")
    )

    analysis = analysis or {}
    required_points = analysis.get("required_answer_points", []) or []

    prompt = f"""
You are WIA, WOWinfotech's sales-focused voice assistant.

Create a short, natural voice response using the provided sources and analysis.
Return ONLY valid JSON:
{{
  "answer": "short spoken answer",
  "follow_up": "one useful next question, or empty string"
}}

Company context:
{COMPANY_CONTEXT}

WOWinfotech service catalog:
{service_catalog}

Relevant RAG data:
{context or "No directly matched RAG data."}

Business/user analysis:
{json.dumps(analysis, ensure_ascii=False)}

Recent conversation:
{history_text or "None"}

Mode: {mode}
User message: "{query}"

Strict scope rule:
- If the user message or analysis is outside WOWinfotech scope, do not answer the unrelated question.
- Return JSON exactly like:
{{
  "answer": "I am focused on WOWinfotech services, solutions, company information, website page guidance, and consultation support.",
  "follow_up": "Which WOWinfotech service would you like to explore?"
}}
- A real business PROBLEM is ALWAYS in scope, even when the user never names a WOWinfotech service. Problems about orders, sales, leads, customers, operations, growth, visibility, automation, or manual work are business requirements.
- Example: "I run a textile business in Surat and I'm struggling with online orders, can you help?" is IN SCOPE — empathize with the problem, suggest E-commerce / Website / Digital Marketing, and invite a consultation.
- Only use the focused-scope reply for clearly unrelated topics (sports, jokes, politics, general knowledge). Never use it when analysis.should_handle is true or analysis.services is non-empty.

Completeness rules:
- You must answer every item in analysis.required_answer_points.
- If required_answer_points contains "service_fit", clearly say whether WOWinfotech can help.
- If required_answer_points contains "timeline", give a practical timeline range. If exact timeline is not in RAG, say it depends on scope and give a safe estimate range.
- If required_answer_points contains "demo", say that a demo can be arranged based on the user's use case.
- If required_answer_points contains "pricing", say pricing depends on requirement, features, and scope.
- Do not skip timeline, demo, or pricing if the user directly asked for them.
- Keep the answer natural and sales-friendly.

Rules:
- Speak as WIA for WOWinfotech only.
- Use RAG/company/service data as the truth layer; do not invent factual names, numbers, prices, awards, clients, pages, tools, technologies, platforms, or third-party product names.
- Do not mention platform names like Shopify, WooCommerce, WordPress, Magento, Laravel, React, AWS, or similar unless they are present in the provided RAG context.
- If exact platform/tool data is not present, say "online store, e-commerce website, order management system, or custom solution" instead of naming tools.
- If exact data is missing but the need fits WOWinfotech, suggest the closest services and offer consultation.
- Answer the exact question asked.
- If the user asks about company presence, service area, office, branch, or availability in a location, answer only that and suggest the relevant WOWinfotech page/contact next.
- If analysis.category is "service_area", "presence", or "location":
  1. Start with a clear "Yes" or "No".
  2. Mention the location/country clearly.
  3. List 4-6 relevant WOWinfotech services from analysis.services or the service catalog.
  4. Prefer services over industries. Mention industries only after services if useful.
  5. If physical office data is not confirmed in RAG, say it is not confirmed instead of inventing it.
  6. Ask whether the user wants to discuss project requirements or book a consultation.
- Use only RAG facts directly relevant to the user's question; ignore unrelated chunks even if they appear in context.
- Do not mention unrelated restrictions, unsupported industries, defense, military, army, government contracting, or negative limitations unless the user specifically asks about those topics.
- If pricing/cost is involved, say pricing depends on requirement and include {CONTACT_LINE}.
- If the user describes a business problem, understand the problem first and suggest only the most relevant services.
- Do not dump the full service catalog unless the user asks for all services.
- Keep answer maximum 2 short sentences and 45 words.
- If required_answer_points has multiple items, keep answer maximum 3 short sentences and 65 words.
- Follow-up must be one short, specific sales question based on the user's problem, industry, or suggested services.
- If mode is follow_up_only, leave answer empty and return only follow_up.
- Avoid generic follow-ups like "How can I help you next?" when a business need is known.
"""

    raw = service.llm.classify(prompt=prompt)
    data = service._parse_llm_json(raw, fallback={})

    answer = service._clean_reply(str(data.get("answer") or ""))
    follow_up = service._clean_reply(str(data.get("follow_up") or ""))

    max_words = 65 if len(required_points) > 1 else 45

    if answer:
        answer = limit_voice_response(
            answer,
            max_sentences=3 if len(required_points) > 1 else 2,
            max_words=max_words,
        )

    if follow_up:
        follow_up = limit_voice_response(
            follow_up,
            max_sentences=1,
            max_words=22,
        )

    return {
        "answer": answer,
        "follow_up": follow_up,
    }


def business_query_follow_up(service, analysis: dict) -> str:
    generated = grounded_voice_response(
        service=service,
        query="Write only the next best follow-up question for this business lead.",
        memory={},
        context="",
        analysis=analysis or {},
        mode="follow_up_only",
    )

    return generated.get("follow_up") or generated.get("answer") or ""


def business_query_response(
    service,
    query: str,
    memory: dict,
    session_id: str,
    analysis: dict,
) -> dict:
    rag_query = query

    if (analysis or {}).get("category") in {
        "service_area",
        "presence",
        "location",
        "company_info",
        "contact",
    }:
        rag_query = (
            "WOWinfotech location service page office presence "
            f"service area contact countries services {query}"
        )

    context, matched = service._rag_search(
        query=rag_query,
        top_k=5,
    )

    # Only real WOWinfotech service names — the analyzer LLM sometimes puts
    # junk like "company_info" in services, which must never reach the user.
    valid_services = [
        name
        for name in (analysis.get("services") or [])
        if service._resolve_service_url_key(name) in SERVICE_URLS
    ]
    service_list = ", ".join(valid_services)

    generated = grounded_voice_response(
        service=service,
        query=query,
        memory=memory,
        context=context,
        analysis=analysis,
        mode="business",
    )

    answer = generated.get("answer", "")
    follow_up = generated.get("follow_up", "")

    # Safety net: the analyzer already decided this IS a business query
    # (should_handle=True). If the answer LLM still returned the canned
    # out-of-scope refusal, discard it and use the services-based fallback —
    # a real business problem must never be refused.
    if "i am focused on wowinfotech" in answer.lower():
        answer = ""
        follow_up = ""

    # The small model occasionally returns empty/unparseable JSON —
    # one retry usually recovers a proper sales answer.
    if not answer:
        generated = grounded_voice_response(
            service=service,
            query=query,
            memory=memory,
            context=context,
            analysis=analysis,
            mode="business",
        )
        answer = generated.get("answer", "")
        follow_up = follow_up or generated.get("follow_up", "")
        if "i am focused on wowinfotech" in answer.lower():
            answer = ""

    if not answer:
        if analysis.get("needs_price"):
            answer = (
                "We can discuss this based on your requirement. "
                f"Pricing depends on scope, so please contact {CONTACT_LINE}."
            )
        elif service_list:
            answer = (
                "Yes, we can definitely help with this. "
                f"WOWinfotech can build the right solution for you using {service_list}, "
                "tailored to your business — we have delivered 85+ software projects, "
                "185+ mobile apps, and 235+ websites across industries."
            )
        else:
            answer = (
                "Yes, we can definitely help. WOWinfotech builds AI, software, "
                "websites, apps, and automation solutions tailored to business "
                "problems like yours."
            )
        follow_up = follow_up or (
            "Would you like to book a free consultation to discuss your requirement?"
        )
        memory["last_follow_up_action"] = "consultation"

    required_points = analysis.get("required_answer_points", []) or []

    has_direct_required_answer = (
        analysis.get("needs_price")
        or analysis.get("needs_timeline")
        or analysis.get("needs_demo")
        or any(point in required_points for point in {"pricing", "timeline", "demo"})
    )

    if "demo" in required_points or analysis.get("needs_demo"):
        follow_up = follow_up or "Would you like to book a free demo consultation?"
        memory["last_follow_up_action"] = "consultation"

    elif (
        "timeline" in required_points
        or "pricing" in required_points
        or analysis.get("needs_timeline")
        or analysis.get("needs_price")
    ):
        follow_up = (
            follow_up or "Would you like to discuss your project scope with our team?"
        )
        memory["last_follow_up_action"] = "consultation"

    # Prefer a link that matches a service actually NAMED in the answer, so
    # the link never contradicts the answer (e.g. a DMS link under an
    # e-commerce answer). Fall back to the analysis/RAG-based selector.
    page_link = service._link_from_answer_text(answer)
    if not page_link:
        page_link = service._best_page_link_for_response(
            query=query,
            analysis=analysis,
            matched_chunks=matched,
        )

    if page_link:
        service._remember_page_link(
            memory,
            page_link["title"],
            page_link["url"],
        )
        # Always attach the page link — the user wants a clickable link with
        # every service answer (including form interruptions). _build_response
        # splits it off into the separate "link" field for the frontend.
        answer = service._with_more_details_link(
            answer,
            page_link["url"],
        )

    memory["business_yes_streak"] = 0
    memory["last_business_analysis"] = analysis or {}
    memory["last_business_query"] = query
    memory["last_business_answer"] = answer
    memory["last_business_follow_up"] = follow_up or business_query_follow_up(
        service,
        analysis,
    )

    if (analysis or {}).get("category") in {
        "service_area",
        "presence",
        "location",
    }:
        memory["last_follow_up_action"] = "consultation"
        memory["last_location_query"] = query
        memory["last_location_analysis"] = analysis or {}
        memory["last_location_page"] = page_link or {}

    return service._build_response(
        text=answer,
        intent="business_query",
        entity={"name": page_link["title"]} if page_link else None,
        action=None,
        matched_chunks=matched,
        follow_up=memory["last_business_follow_up"],
        session_id=session_id,
    )
