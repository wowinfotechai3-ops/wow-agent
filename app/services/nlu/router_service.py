import json
import re
from app.services.llm.groq_service import GroqService


class RouterService:

    def __init__(self):
        self.llm = GroqService()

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
                raise ValueError("Router response is not a JSON object")

            return data

        except Exception:
            return {
                "intent": "out_of_scope",
                "entity": None,
                "confidence": 0.5,
                "reason": "router fallback",
            }

    def route(self, query: str, memory: dict) -> dict:

        current_entity = memory.get("current_entity", {}) if memory else {}
        last_follow_up = memory.get("last_follow_up", "") if memory else ""
        entity_name = current_entity.get("name", "") if current_entity else ""

        history = memory.get("history", []) if memory else []
        history_text = ""

        if history:
            lines = []
            for h in history[-6:]:
                role = "User" if h.get("role") == "user" else "WIA"
                lines.append(f"{role}: {h.get('text', '')}")
            history_text = "\n".join(lines)

        prompt = f"""
You are the intent router for WIA, WOWinfotech's closed-domain AI sales assistant.

Recent conversation history:
{history_text or "No previous conversation"}

Current context:
- Service being discussed: {entity_name or "None"}
- Last follow-up asked: {last_follow_up or "None"}

WIA SCOPE:
WIA can only help with:
1. WOWinfotech.
2. WOWinfotech services, products, solutions, website pages, portfolio, pricing, contact details, and company information.
3. Real business or project requirements where WOWinfotech could help with AI, software, mobile apps, websites, SEO, digital marketing, CRM, ERP, cloud, automation, dashboards, portals, or related technology delivery.
4. Consultation, enquiry, quote, project discussion, or business requirement collection.

STRICT OUT-OF-SCOPE RULE:
If the user message is not related to WOWinfotech, WOWinfotech services, company information, website pages, consultation, or a real business/project requirement, return out_of_scope.

Do NOT classify unrelated messages as conversation.
Do NOT classify general knowledge as service_info.
Do NOT classify unrelated coding, school work, jokes, countries, cities, celebrities, sports, politics, weather, entertainment, medical, legal, financial advice, or random facts as conversation.
Do NOT answer the question. Only classify it.

IMPORTANT BUSINESS REQUIREMENT RULE:
If the user describes a real business need, client requirement, company requirement, startup requirement, or project requirement, it is in-scope even if it includes a location like London, Dubai, USA, India, or any other place.

Examples:
User: "where is pakistan"
Return:
{{"intent": "out_of_scope", "entity": null, "confidence": 1.0, "reason": "General geography question outside WOWinfotech scope"}}

User: "who is Virat Kohli"
Return:
{{"intent": "out_of_scope", "entity": null, "confidence": 1.0, "reason": "Unrelated person question outside WOWinfotech scope"}}

User: "write python code"
Return:
{{"intent": "out_of_scope", "entity": null, "confidence": 1.0, "reason": "Coding help outside WOWinfotech scope"}}

User: "tell me a joke"
Return:
{{"intent": "out_of_scope", "entity": null, "confidence": 1.0, "reason": "Entertainment request outside WOWinfotech scope"}}

User: "I am from London and need a website for my company"
Return:
{{"intent": "service_info", "entity": "Website Design and Development", "confidence": 1.0, "reason": "Business requirement related to WOWinfotech website service"}}

User: "Do you provide software for my company?"
Return:
{{"intent": "service_info", "entity": "Software Development", "confidence": 1.0, "reason": "Business service query"}}

User: "where are you located"
Return:
{{"intent": "contact_info", "entity": null, "confidence": 1.0, "reason": "WOWinfotech location question"}}

User: "what is SEO"
Return:
{{"intent": "service_info", "entity": "SEO Services", "confidence": 1.0, "reason": "SEO is a WOWinfotech service"}}

User: "what is cricket"
Return:
{{"intent": "out_of_scope", "entity": null, "confidence": 1.0, "reason": "Sports/general knowledge outside WOWinfotech scope"}}

User: "How many people work at WOWinfotech?"
Return:
{{"intent": "company_info", "entity": null, "confidence": 1.0, "reason": "WOWinfotech team size question"}}

User: "Who is the co-founder?"
Return:
{{"intent": "company_info", "entity": null, "confidence": 1.0, "reason": "Follow-up company leadership question about WOWinfotech"}}

User: "Who is the founder of WOWinfotech?"
Return:
{{"intent": "company_info", "entity": null, "confidence": 1.0, "reason": "WOWinfotech founder question"}}

User: "How many employees do you have?"
Return:
{{"intent": "company_info", "entity": null, "confidence": 1.0, "reason": "WOWinfotech team strength question"}}

IMPORTANT ROUTING RULES:
- "Which services do you provide?", "what services do you offer?", "what do you do?", and similar broad messages mean WOWinfotech services. Return services_overview only when no industry or business context is given.
- If the user gives industry/business context like healthcare, hospital, fintech, education, agriculture, real estate, e-commerce, enterprise, or big company and asks which services fit, return conversation so ChatService can recommend services.
- Never interpret "your services" as generic AI assistant capabilities.
- If the user discusses a specific service and asks a general question like "how secure", "how fast", "how long", or "how does it work", keep intent as service_info for the current service.
- Only switch service if the user explicitly mentions another service name.
- "ok", "okay", "k", "alright" alone means acknowledgement, not yes_to_followup.
- Random text, junk text, or alphanumeric strings like "vzsdg33" are out_of_scope unless the consultation form is active.
- "tell me more", "more details", "explain more" means service_info for the current service.
- Questions like "which service is best", "best from your company", or "top service" mean conversation.
- Statements like "I am confused", "I was confused", "not sure", or "I don't understand" mean conversation, not greeting and not out_of_scope.
- User opinions or definitions like "digital marketing means selling well" mean service_info for that service.
- If user says "open", "navigate", "direct", "redirect", "show page", or "take me to" with a service/page, use navigate.
- If user says they want to fill, start, book, submit, or open a consultation/contact/enquiry form, use consult.
- If user asks about two or more services in one message, use service_info and choose the most relevant entity.
- Greetings like "good morning wia", "hello wia", or "hi" mean greeting.
- If speech-to-text writes WIA as Mia, Maya, Leah, Lia, Via, Wiya, Weya, or W I A, treat it as WIA.
- Small talk like "how are you" means greeting.
- Questions like "what is your name?" mean name_query.
- Questions like "do you know my name?", "what is my name?", or "do you know [person name]?" are conversation because they must be answered from session memory, not WIA identity.
- Requests for phone number, mobile number, email, address, office location, working hours, website, or contact details mean contact_info.
- If the user says "continue concentration", treat "concentration" as a speech recognition mistake for "consultation".
- Questions about WOWinfotech team size, employees, staff, people working, headcount, founders, co-founders, CEO, directors, leadership, projects, awards, registration, location, contact, and company details are company_info, not out_of_scope.
- If the user asks a follow-up like "Who is the co-founder?", "Who is the CEO?", "How many people work there?", or "Who founded it?" after discussing WOWinfotech, treat it as WOWinfotech company_info.
- If the user message contains "WOWinfotech", "WOW Infotech", "your company", "your team", "your founder", "your co-founder", or "your employees", it is in-scope company_info.
WOWinfotech services:
AI Development, Software Development, Mobile App Development,
Website Design and Development, Digital Marketing, SEO Services,
Speech to Text, Text to Speech, Speech to Speech, Large Language Models,
POS Software for Retail Business, Distributor Management System,
Payroll Management System, WOW Suite, Bulk SMS, WhatsApp Marketing,
Email Marketing, Cyber Security, Custom ERP Software, Custom CRM Software,
Sales Team Tracking, Truleads, FinEye, ProdPlus, WOW Agent,
WOW Cloud, WOW Studio, Portfolio, Company Profile.

Classify into ONE intent:
- greeting
- name_query
- services_overview
- service_info
- faq
- navigate
- consult
- yes_to_followup
- no_to_followup
- acknowledgement
- compliment
- company_info
- contact_info
- out_of_scope
- conversation

Return ONLY valid JSON:
{{
  "intent": "intent_name",
  "entity": "exact service name or null",
  "confidence": 0.0,
  "reason": "one line explanation"
}}

User message: "{query}"
"""

        response = self.llm.classify(prompt=prompt)
        data = self._parse_json(response)

        valid_intents = {
            "greeting",
            "name_query",
            "services_overview",
            "service_info",
            "faq",
            "navigate",
            "consult",
            "yes_to_followup",
            "no_to_followup",
            "acknowledgement",
            "compliment",
            "company_info",
            "contact_info",
            "out_of_scope",
            "conversation",
        }

        if data.get("intent") not in valid_intents:
            data["intent"] = "out_of_scope"
            data["reason"] = "Invalid router intent converted to out_of_scope"

        if "entity" not in data:
            data["entity"] = None

        if "confidence" not in data:
            data["confidence"] = 0.7

        if "reason" not in data:
            data["reason"] = "classified"

        return data
