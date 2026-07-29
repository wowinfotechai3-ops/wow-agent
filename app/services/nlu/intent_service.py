import json
import re
from app.services.llm.groq_service import GroqService


class IntentService:

    def __init__(self):
        self.llm = GroqService()

        self.entities = [
            # What We Do
            "AI Development",
            "Software Development",
            "Mobile App Development",
            "Website Design and Development",
            "Digital Marketing",
            "SEO Services",
            # AI Lab
            "Speech to Text",
            "Text to Speech",
            "Speech to Speech",
            "Large Language Models",
            # Main Solutions
            "Solutions",
            "Best Rated Solutions",
            "Smart Solutions",
            "Top Solutions",
            # Best Rated
            "POS Software for Retail Business",
            "Distributor Management System",
            "Payroll Management System",
            "WOW Suite",
            # Smart
            "Bulk SMS",
            "WhatsApp Marketing",
            "Email Marketing",
            "Cyber Security",
            # Top
            "Custom ERP Software",
            "Custom CRM Software",
            "Sales Team Tracking",
            "Truleads",
            "FinEye",
            "ProdPlus",
            "WOW Agent",
            # Cloud & Studio
            "WOW Cloud",
            "WOW Studio",
            # Resources
            "Company Profile",
            "Portfolio",
            "Contact Us",
        ]

        self.allowed_intents = {
            "greeting",
            "assistant_identity",
            "remember_user_name",
            "user_name_memory",
            "acknowledgement",
            "thanks",
            "polite_conversation",
            "company_info",
            "contact_info",
            "services_overview",
            "service_info",
            "business_query",
            "navigate",
            "consult",
            "faq",
            "out_of_scope",
            "unclear",
            "general_answer",
        }

        self.allowed_chunk_types = {
            "description",
            "features",
            "process",
            "benefits",
            "pricing",
            "timeline",
            "demo",
            None,
        }

        self.intent_aliases = {
            "info": "service_info",
            "service": "service_info",
            "services": "services_overview",
            "conversation": "general_answer",
            "name_query": "assistant_identity",
        }

    def _parse_json(self, response: str) -> dict:
        try:
            cleaned = str(response or "").strip()

            if cleaned.startswith("```"):
                cleaned = cleaned.split("```", 2)[1].strip()
                if cleaned.lower().startswith("json"):
                    cleaned = cleaned[4:].strip()

            match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
            if match:
                cleaned = match.group(0)

            data = json.loads(cleaned)

            if not isinstance(data, dict):
                return {}

            return data

        except Exception:
            return {}

    def _clean_entity(self, entity):
        if not entity:
            return None

        if isinstance(entity, dict):
            name = entity.get("name")
        else:
            name = entity

        name = str(name or "").strip()

        if not name or name.lower() in {"null", "none", "na"}:
            return None

        # exact match
        for item in self.entities:
            if item.lower() == name.lower():
                return {"name": item}

        # common aliases
        aliases = {
            "stt": "Speech to Text",
            "speech to text": "Speech to Text",
            "tts": "Text to Speech",
            "text to speech": "Text to Speech",
            "s2s": "Speech to Speech",
            "sts": "Speech to Speech",
            "speech to speech": "Speech to Speech",
            "llm": "Large Language Models",
            "large language model": "Large Language Models",
            "large language models": "Large Language Models",
            "ai": "AI Development",
            "ai chatbot": "AI Development",
            "chatbot": "AI Development",
            "website": "Website Design and Development",
            "web development": "Website Design and Development",
            "mobile app": "Mobile App Development",
            "app development": "Mobile App Development",
            "software": "Software Development",
            "seo": "SEO Services",
            "digital marketing": "Digital Marketing",
            "crm": "Custom CRM Software",
            "erp": "Custom ERP Software",
            "pos": "POS Software for Retail Business",
            "dms": "Distributor Management System",
            "payroll": "Payroll Management System",
            "company profile pdf": "Company Profile",
            "company profile": "Company Profile",
        }

        alias_match = aliases.get(name.lower())
        if alias_match:
            return {"name": alias_match}

        return {"name": name}

    def _clean_services(self, services):
        if not isinstance(services, list):
            return []

        clean_services = []

        for service in services:
            service_name = str(service or "").strip()

            if not service_name:
                continue

            matched = None

            for item in self.entities:
                if item.lower() == service_name.lower():
                    matched = item
                    break

            if matched:
                clean_services.append(matched)
                continue

            entity = self._clean_entity(service_name)
            if entity and entity.get("name"):
                clean_services.append(entity["name"])

        # remove duplicates while keeping order
        seen = set()
        final_services = []

        for item in clean_services:
            key = item.lower()
            if key not in seen:
                final_services.append(item)
                seen.add(key)

        return final_services

    def detect(self, query: str, memory: dict = None) -> dict:
        memory = memory or {}
        history = memory.get("history", [])[-6:]

        history_text = "\n".join(
            [f"{item.get('role', '')}: {item.get('text', '')}" for item in history]
        )

        prompt = f"""
You are the master intent classification system for WIA, WOWinfotech's AI assistant.

WOWinfotech is an AI, software, mobile app, website, SEO, digital marketing, cloud, and automation company.

Available WOWinfotech entities:
{json.dumps(self.entities, ensure_ascii=False)}

User query:
"{query}"

Recent conversation:
{history_text or "None"}

Return ONLY valid JSON with exactly these fields:
{{
  "intent": "greeting | assistant_identity | remember_user_name | user_name_memory | acknowledgement | thanks | polite_conversation | company_info | contact_info | services_overview | service_info | business_query | navigate | consult | faq | out_of_scope | unclear | general_answer",
  "chunk_type": "description | features | process | benefits | pricing | timeline | demo | null",
  "entity": {{"name": "matched entity name"}} or null,
  "name": "user name if user introduced their name, otherwise empty",
  "services": ["matched service names"],
  "needs_rag": false,
  "needs_business_analyzer": false,
  "needs_redirect": false,
  "needs_lead": false,
  "required_answer_points": [],
  "confidence": 0.0,
  "reason": "short reason"
}}

Intent rules:

1. Greeting:
- hi, hello, hey, hii, hi wia, hello wia, good morning, good afternoon, good evening, good night
=> intent = greeting

2. Assistant identity:
- what is your name
- who are you
- your name
- tell me your name
=> intent = assistant_identity

3. User name memory:
- my name is Komal
- I am Komal
- myself Komal
- yes but my name is Komal
=> intent = remember_user_name
=> name = detected user name

- what is my name
- do you remember my name
- can you tell my name
=> intent = user_name_memory

4. Small talk:
- ok, okay, okk, nice, great, cool, awesome, good
=> intent = acknowledgement

- thanks, thank you, thank u
=> intent = thanks

- nice to meet you, good to meet you
=> intent = polite_conversation

5. Company:
- what does your company do
- what does WOWinfotech do
- about your company
- tell me about WOWinfotech
- who is the founder of WOWinfotech, who founded WOWinfotech
- who is the co-founder, who is the CEO, who is the managing director
- who is Krishna Handge, who is Kanchan Handge (WOWinfotech leadership names)
- how many people work at WOWinfotech, how many employees, team size
- WOWinfotech's GST number, registration number, ISO certification, awards, projects
=> intent = company_info
(Any question about WOWinfotech's founders, leadership, team, registration,
certifications, awards, or projects is company_info — never out_of_scope,
even if it does not match the exact example phrasing above.)

6. Contact:
- phone, email, address, office, location, contact number, website
=> intent = contact_info
(This is for a direct question asking FOR the contact details. If the user
instead uses navigation wording — open/show/redirect/go to/take me to the
"contact page"/"contact us" — that is intent = navigate with
entity = {{"name": "Contact Us"}}, not contact_info.)

7. Services overview:
- what services do you provide
- which services do you offer
- what do you do
- your services
=> intent = services_overview

8. Service information:
- STT, TTS, Speech to Text, Text to Speech, Speech to Speech, LLM
- AI, chatbot, SEO, website, app, software, CRM, ERP, e-commerce, POS, DMS, WOW Agent
=> intent = service_info
=> needs_rag = true
=> entity = closest matched entity from available entities
=> chunk_type = description unless user asks features/process/benefits/pricing/timeline/demo

9. Chunk type:
- what is, tell me about, explain, details => description
- features, includes, modules => features
- process, how it works, steps => process
- benefits, advantages, why choose => benefits
- price, cost, charges, quote => pricing
- time, how long, duration, timeline => timeline
- demo, sample, trial => demo

10. Navigation:
- open, show, redirect, navigate, go to, take me to, page, PDF
=> intent = navigate
=> needs_redirect = true
=> entity = matched page/service

11. Consultation:
- consultation, demo booking, contact me, enquiry, talk to team, book call, free consultation
=> intent = consult
=> needs_lead = true

12. Business query:
If user describes a business/project requirement, use business_query.

Examples:
- Need an AI chatbot for my business. How long does it take, and can I see a demo?
- I need an app for my shop.
- Can you build CRM for my sales team?
- I want SEO and lead generation.
- I need ERP for manufacturing company.
- I want e-commerce app for my business.

For business_query:
=> needs_business_analyzer = true
=> needs_rag = true
=> entity = closest matched service
=> services = related WOWinfotech services

Required answer points:
- If user asks price/cost/budget/quote, add "pricing".
- If user asks time/how long/duration/timeline, add "timeline".
- If user asks demo/sample/trial, add "demo".
- If user asks can you build/help/provide, add "service_fit".

13. FAQ:
If user asks a specific question about a service, service_info is acceptable.
Use faq only when the query is clearly a question about service details.

14. Out of scope:
If unrelated to WOWinfotech and not a real business/project requirement, use out_of_scope.
Any question that names WOWinfotech, or asks about its founders, leadership,
team, employees, registration, GST, ISO certification, awards, projects, or
history, is about WOWinfotech and must use company_info — it is never
out_of_scope.

15. General answer:
Use general_answer only for harmless friendly messages that do not match other intents.

16. Unclear:
If the message is gibberish, random characters, made-up words, keyboard mashing,
or is genuinely incomprehensible with no real meaning, use "unclear".
- Examples of unclear: "Abad-Tabad-Gudoba", "asdf qwerty zxcv", "xkcd blorp",
  "aaaa bbbb", random symbol strings.
- Do NOT use unclear for a real off-topic question (that is out_of_scope) or a
  real WOWinfotech/business message.

Examples:
Query: Abad-Tabad-Gudoba
{{
  "intent": "unclear",
  "chunk_type": null,
  "entity": null,
  "name": "",
  "services": [],
  "needs_rag": false,
  "needs_business_analyzer": false,
  "needs_redirect": false,
  "needs_lead": false,
  "required_answer_points": [],
  "confidence": 0.9,
  "reason": "Gibberish / no real meaning"
}}

Examples:

Query: what is your name
{{
  "intent": "assistant_identity",
  "chunk_type": null,
  "entity": null,
  "name": "",
  "services": [],
  "needs_rag": false,
  "needs_business_analyzer": false,
  "needs_redirect": false,
  "needs_lead": false,
  "required_answer_points": [],
  "confidence": 0.98,
  "reason": "User asks assistant identity"
}}

Query: my name is Komal
{{
  "intent": "remember_user_name",
  "chunk_type": null,
  "entity": null,
  "name": "Komal",
  "services": [],
  "needs_rag": false,
  "needs_business_analyzer": false,
  "needs_redirect": false,
  "needs_lead": false,
  "required_answer_points": [],
  "confidence": 0.98,
  "reason": "User introduced their name"
}}

Query: what is my name
{{
  "intent": "user_name_memory",
  "chunk_type": null,
  "entity": null,
  "name": "",
  "services": [],
  "needs_rag": false,
  "needs_business_analyzer": false,
  "needs_redirect": false,
  "needs_lead": false,
  "required_answer_points": [],
  "confidence": 0.98,
  "reason": "User asks remembered name"
}}

Query: okk
{{
  "intent": "acknowledgement",
  "chunk_type": null,
  "entity": null,
  "name": "",
  "services": [],
  "needs_rag": false,
  "needs_business_analyzer": false,
  "needs_redirect": false,
  "needs_lead": false,
  "required_answer_points": [],
  "confidence": 0.95,
  "reason": "User acknowledgement"
}}

Query: STT
{{
  "intent": "service_info",
  "chunk_type": "description",
  "entity": {{"name": "Speech to Text"}},
  "name": "",
  "services": ["Speech to Text"],
  "needs_rag": true,
  "needs_business_analyzer": false,
  "needs_redirect": false,
  "needs_lead": false,
  "required_answer_points": [],
  "confidence": 0.95,
  "reason": "User asks about STT service"
}}

Query: what does your company do
{{
  "intent": "company_info",
  "chunk_type": null,
  "entity": null,
  "name": "",
  "services": [],
  "needs_rag": false,
  "needs_business_analyzer": false,
  "needs_redirect": false,
  "needs_lead": false,
  "required_answer_points": [],
  "confidence": 0.95,
  "reason": "User asks company work"
}}

Query: who is the founder of WOWinfotech
{{
  "intent": "company_info",
  "chunk_type": null,
  "entity": null,
  "name": "",
  "services": [],
  "needs_rag": false,
  "needs_business_analyzer": false,
  "needs_redirect": false,
  "needs_lead": false,
  "required_answer_points": [],
  "confidence": 0.95,
  "reason": "User asks about WOWinfotech's founder"
}}

Query: Need AI chatbot for my business, how long does it take and can I see demo?
{{
  "intent": "business_query",
  "chunk_type": null,
  "entity": {{"name": "AI Development"}},
  "name": "",
  "services": ["AI Development"],
  "needs_rag": true,
  "needs_business_analyzer": true,
  "needs_redirect": false,
  "needs_lead": false,
  "required_answer_points": ["service_fit", "timeline", "demo"],
  "confidence": 0.96,
  "reason": "User has a business requirement with timeline and demo questions"
}}

Classify the user query now.
"""

        response = self.llm.classify(prompt=prompt)
        data = self._parse_json(response)

        if not data:
            return self._fallback_intent("LLM JSON parsing failed")

        intent = str(data.get("intent") or "general_answer").strip()
        intent = self.intent_aliases.get(intent, intent)

        if intent not in self.allowed_intents:
            intent = "general_answer"

        chunk_type = data.get("chunk_type")
        if chunk_type not in self.allowed_chunk_types:
            chunk_type = None

        entity = self._clean_entity(data.get("entity"))

        services = self._clean_services(data.get("services") or [])

        if entity and entity.get("name") and entity["name"] not in services:
            if intent in {"service_info", "business_query", "faq"}:
                services.insert(0, entity["name"])

        required_answer_points = data.get("required_answer_points") or []
        if not isinstance(required_answer_points, list):
            required_answer_points = []

        confidence = data.get("confidence", 0.7)
        try:
            confidence = float(confidence)
        except Exception:
            confidence = 0.7

        return {
            "intent": intent,
            "chunk_type": chunk_type,
            "entity": entity,
            "name": str(data.get("name") or "").strip(),
            "services": services,
            "needs_rag": bool(data.get("needs_rag", False)),
            "needs_business_analyzer": bool(data.get("needs_business_analyzer", False)),
            "needs_redirect": bool(data.get("needs_redirect", False)),
            "needs_lead": bool(data.get("needs_lead", False)),
            "required_answer_points": required_answer_points,
            "confidence": confidence,
            "reason": str(data.get("reason") or "").strip(),
        }

    def _fallback_intent(self, reason: str) -> dict:
        return {
            "intent": "general_answer",
            "chunk_type": None,
            "entity": None,
            "name": "",
            "services": [],
            "needs_rag": False,
            "needs_business_analyzer": False,
            "needs_redirect": False,
            "needs_lead": False,
            "required_answer_points": [],
            "confidence": 0.5,
            "reason": reason,
        }
