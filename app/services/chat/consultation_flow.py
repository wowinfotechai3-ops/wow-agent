def is_consultation_start_request(query: str, normalize_query_text) -> bool:
    query_lower = normalize_query_text(query)
    if not query_lower:
        return False

    action_terms = {
        "book",
        "start",
        "fill",
        "submit",
        "schedule",
        "request",
        "need",
        "want",
        "apply",
        "register",
    }
    consult_terms = {
        "consultation",
        "consult",
        "appointment",
        "meeting",
        "callback",
        "call back",
        "contact form",
        "enquiry form",
        "inquiry form",
        "lead form",
        "form",
    }
    has_action = any(term in query_lower for term in action_terms)
    has_consult = any(term in query_lower for term in consult_terms)

    if has_action and has_consult:
        return True

    return query_lower in {
        "consultation form",
        "free consultation",
        "book consultation",
        "start consultation",
        "fill consultation form",
        "fill out consultation form",
        "i want consultation",
        "i need consultation",
    }


def start_consultation_response(service, memory: dict, session_id: str) -> dict:
    if service._has_completed_lead(memory):
        return service._completed_lead_response(session_id)

    lead = memory.get("lead", {})
    if lead.get("active"):
        current_step = service.lead_service.current_step(memory)
        current_question = service.lead_service.questions.get(
            current_step, "Please share your detail."
        )
        return service._build_response(
            text=current_question,
            intent="lead_collecting",
            session_id=session_id,
        )

    first_question = service.lead_service.start(memory)
    return service._build_response(
        text="Sure, let me collect your details for a free consultation. "
        + first_question,
        intent="consult",
        session_id=session_id,
    )


def has_completed_lead(memory: dict) -> bool:
    lead = memory.get("lead") or {}
    return lead.get("completed") is True


def follow_up_after_completed_lead(service, follow_up: str, memory: dict) -> str:
    if not follow_up or not service._has_completed_lead(memory):
        return follow_up

    follow_up_lower = follow_up.lower()
    if "consultation" in follow_up_lower or "book" in follow_up_lower:
        return "Would you like to explore any WOWinfotech service or open a page?"

    return follow_up


def completed_lead_response(service, session_id: str) -> dict:
    return service._build_response(
        text=(
            "Your consultation request is already submitted. "
            "Our team will contact you shortly."
        ),
        intent="lead_collected",
        follow_up="Would you like to explore any WOWinfotech service or open a page?",
        session_id=session_id,
    )


def classify_active_lead_message(service, query: str, memory: dict) -> dict:
    current_step = service.lead_service.current_step(memory)
    expected_question = service.lead_service.questions.get(
        current_step, "Please share your detail."
    )
    expected_field = service._lead_step_label(current_step)

    query_text = (query or "").strip()
    query_lower = query_text.lower()

    if not query_text:
        return {"type": "unclear", "reason": "empty message"}

    cancel_words = {
        "cancel",
        "stop",
        "exit",
        "quit",
        "leave it",
        "skip form",
        "cancel form",
        "stop form",
        "i don't want",
        "i dont want",
        "not interested",
        "stop consultation",
    }
    cancel_phrases = (
        "do not want to fill",
        "don't want to fill",
        "dont want to fill",
        "do not want that form",
        "don't want that form",
        "dont want that form",
        "i just ask",
        "i am just asking",
        "i'm just asking",
    )
    if query_lower in cancel_words or any(
        phrase in query_lower for phrase in cancel_phrases
    ):
        return {"type": "cancel", "reason": "user cancelled form"}

    # A bare "no"/"nope"/"nah" is ambiguous mid-form — it could mean "cancel
    # this form" or just be a terse answer to something else. Ask for
    # confirmation instead of silently wiping an in-progress lead.
    if query_lower in {"no", "nope", "nah"}:
        return {"type": "confirm_cancel", "reason": "bare negative needs confirmation"}

    # Bare acknowledgements mid-form ("ok" to "What is your first name?")
    # mean the user is ready — re-ask the current question, don't pause.
    ack_continue_words = {
        "thanks",
        "thank you",
        "thank u",
        "thankyou",
        "ok",
        "okay",
        "alright",
    }
    if query_lower in ack_continue_words:
        return {"type": "ack_continue", "reason": "user acknowledged during form"}

    try:
        if service.lead_service.is_likely_current_step_answer(query_text, memory):
            return {"type": "field_answer", "reason": "matches current lead field"}
    except Exception:
        pass

    prompt = f"""You are classifying a user's message while WOWinfotech's consultation form is active.

Current expected field: {expected_field}
Current question wia asked: {expected_question}
User message: "{query_text}"

Return ONLY valid JSON in this exact format:
{{
  "type": "field_answer | greeting | service_question | company_question | navigation | out_of_scope | cancel | pause | unclear",
  "reason": "short reason"
}}

Definitions:
- field_answer: The message is a real answer for the current expected field.
- greeting: User only greets, says ok, thanks, or casual acknowledgement.
- service_question: User asks about WOWinfotech services, solutions, AI, SEO, website, app, CRM, ERP, pricing, portfolio, or project help.
- company_question: User asks about WOWinfotech address, timing, email, phone, company, experience, or contact.
- navigation: User asks to open, show, redirect, navigate, or go to a page.
- out_of_scope: User asks something unrelated to WOWinfotech business/services.
- cancel: User wants to stop/cancel/exit the consultation form.
- pause: User acknowledges, thanks, or wants to ask something else before continuing the form.
- unclear: Message is too unclear to classify.

Important rules:
- Do NOT treat greetings like "hello hello hello" as a first name.
- Do NOT treat questions as form answers.
- For first name and last name, only choose field_answer when it looks like a person's name, not a sentence.
- For email, only choose field_answer when it looks like an email address.
- For phone, only choose field_answer when it looks like a phone number.
- For requirement/description, choose field_answer only if it describes a real business or project need.
"""
    response = service.llm.classify(prompt=prompt)
    data = service._parse_llm_json(
        response, fallback={"type": "unclear", "reason": "llm parse failed"}
    )
    valid_types = {
        "field_answer",
        "greeting",
        "service_question",
        "company_question",
        "navigation",
        "out_of_scope",
        "cancel",
        "confirm_cancel",
        "pause",
        "ack_continue",
        "unclear",
    }
    if data.get("type") not in valid_types:
        data["type"] = "unclear"
    return data


def cancel_active_lead(memory: dict) -> dict:
    lead = memory.get("lead", {})
    lead.clear()
    lead["active"] = False
    lead["paused"] = False
    memory["lead"] = lead
    memory["lead_interrupted"] = None
    memory["pending_lead_resume"] = None
    return {
        "reply": "No problem. I have cancelled the consultation form.",
        "intent": "conversation",
        "entity": None,
        "action": None,
        "follow_up": "How can I help you with WOWinfotech services?",
        "matched_chunks": [],
        "input_mode": "voice_or_text",
    }


def pause_active_lead(service, memory: dict):
    lead = memory.get("lead", {})
    if lead.get("active"):
        lead["active"] = False
        lead["paused"] = True
        memory["lead"] = lead
    memory["lead_interrupted"] = None


def pause_active_lead_for_interruption(service, memory: dict):
    current_step = service.lead_service.current_step(memory)
    question = service.lead_service.questions.get(
        current_step, "Please share your detail."
    )
    pause_active_lead(service=service, memory=memory)
    memory["pending_lead_resume"] = {
        "step": current_step,
        "question": question,
    }


def resume_paused_lead_response(service, memory: dict) -> dict:
    lead = memory.get("lead", {})
    lead["active"] = True
    lead["paused"] = False
    memory["lead"] = lead
    memory["pending_lead_resume"] = None
    current_step = service.lead_service.current_step(memory)
    current_question = service.lead_service.questions.get(
        current_step, "Please share your detail."
    )
    return {
        "reply": f"Sure, let's continue. {current_question}",
        "intent": "lead_collecting",
        "entity": None,
        "action": None,
        "follow_up": None,
        "matched_chunks": [],
        "input_mode": "voice_or_text",
    }


def is_resume_yes_response(query: str, normalize_query_text) -> bool:
    query_lower = normalize_query_text(query)
    words = set(query_lower.split())
    yes_terms = {"yes", "yeah", "yep", "sure", "ok", "okay"}
    resume_terms = {
        "continue",
        "resume",
        "form",
        "consultation",
        "back",
        "please",
    }
    if query_lower in yes_terms or query_lower in resume_terms:
        return True
    if words & yes_terms:
        return True
    return bool(
        words & resume_terms
        and any(term in query_lower for term in {"form", "consultation", "continue", "resume"})
    )


def is_resume_no_response(query: str, normalize_query_text) -> bool:
    query_lower = normalize_query_text(query)
    no_phrases = {
        "no",
        "nope",
        "nah",
        "not now",
        "no thanks",
        "cancel",
        "stop",
        "dont continue",
        "do not continue",
        "don't continue",
        "cancel form",
        "stop form",
        "cancel consultation",
        "stop consultation",
    }
    if query_lower in no_phrases:
        return True
    return any(phrase in query_lower for phrase in no_phrases if len(phrase) > 3)
