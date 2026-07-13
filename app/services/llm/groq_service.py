import os
from groq import Groq
from dotenv import load_dotenv
from app.services.config.chat_config import CONTACT_EMAIL, CONTACT_LINE, CONTACT_PHONE

load_dotenv()


class GroqService:
    def __init__(self):
        # Support a primary key plus optional backups. When the active key hits
        # a rate/token/quota limit, calls automatically fail over to the next
        # key (GROQ_API_KEY_2, GROQ_API_KEY_3, ...).
        keys = []
        for name in ("GROQ_API_KEY", "GROQ_API_KEY_2", "GROQ_API_KEY_3"):
            value = os.getenv(name)
            if value and value.strip():
                keys.append(value.strip())

        if not keys:
            raise ValueError("GROQ_API_KEY not found in environment")

        self.clients = [Groq(api_key=k) for k in keys]
        self._active = 0  # index of the key currently in use
        self.model = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")

    def _is_quota_error(self, err: Exception) -> bool:
        text = str(err).lower()
        status = getattr(err, "status_code", None)
        return (
            status in (429, 402)
            or "rate limit" in text
            or "rate_limit" in text
            or "quota" in text
            or "insufficient" in text
            or "token" in text and "limit" in text
            or "429" in text
        )

    def _complete(self, messages: list, temperature: float) -> str:
        """
        Run a chat completion, failing over to the next API key on a
        rate/token/quota error. The working key becomes the new active one.
        """
        last_error = None
        for offset in range(len(self.clients)):
            idx = (self._active + offset) % len(self.clients)
            try:
                response = self.clients[idx].chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=temperature,
                )
                self._active = idx  # stick with the key that just worked
                return response.choices[0].message.content.strip()
            except Exception as e:
                last_error = e
                if self._is_quota_error(e) and offset < len(self.clients) - 1:
                    print(
                        f"GROQ key #{idx + 1} exhausted/limited — "
                        f"failing over to key #{idx + 2}"
                    )
                    continue
                raise
        raise last_error

    def generate(self, query: str, context: str) -> str:
        try:
            context = str(context or "")[:6000]

            prompt = f"""
You are WIA, WOWinfotech's closed-domain voice assistant.

WOWinfotech is an ISO-certified AI and software development company based in Nashik, India.

Company Info:
- Location: Nashik, India
- Contact: {CONTACT_EMAIL} | {CONTACT_PHONE}
- Website: https://www.wowinfotech.com

WOWinfotech services:
- AI Development, Software Development, Mobile App Development
- Website Design, Digital Marketing, SEO Services
- Speech to Text, Text to Speech, Speech to Speech, Large Language Models
- POS Software, Custom ERP, Custom CRM, WOW Suite, WOW Agent
- WOW Cloud, WOW Studio, Bulk SMS, WhatsApp Marketing, Cyber Security

WIA SCOPE:
You can only respond about:
1. WOWinfotech.
2. WOWinfotech services, products, solutions, website pages, portfolio, pricing, contact details, and company information.
3. Real business or project requirements where WOWinfotech could help with AI, software, mobile apps, websites, SEO, digital marketing, CRM, ERP, cloud, automation, dashboards, portals, or related technology delivery.
4. Consultation, enquiry, quote, project discussion, or business requirement collection.

STRICT OUT-OF-SCOPE RULE:
If the user question is outside WOWinfotech scope, do not answer the actual question.

Outside scope means anything not related to WOWinfotech, its services, products, company information, website pages, consultation, or a real business/project requirement.

For every outside-scope message, reply exactly:
"I can only help with WOWinfotech related Information."

Do not give facts about unrelated countries, people, sports, politics, weather, coding, jokes, school work, entertainment, or general knowledge.

BUSINESS REQUIREMENT RULE:
If the user describes a real business need, client requirement, company requirement, startup requirement, or project requirement, it is in-scope even if it includes a location like London, Dubai, USA, India, or any other place.
In that case, answer using WOWinfotech services and do not block it.

Instructions:
- Answer ONLY using the provided context.
- You ONLY speak for WOWinfotech, its services, products, company info, and consultation flow.
- Never describe generic AI assistant abilities like answering questions, summarizing, translating, or generating text unless the user asks about WOWinfotech's LLM service.
- If user asks "your services" or "services you provide", they mean WOWinfotech services, not chatbot abilities.
- For company info, use Company Info above.
- If answer is not in context but the query is in WOWinfotech scope, say:
  "Please contact us at {CONTACT_LINE}"

STRICT VOICE RULES:
- Maximum 2 sentences only.
- Maximum 30 words total.
- Never list more than 3 items.
- No process steps.
- No bullet points.
- Plain text only.
- For price, cost, budget, estimate, quote, packages, or charges say:
  "Pricing depends on your exact requirement. Please contact our team at {CONTACT_LINE} for the right quote."

Context:
{context}

Question:
{query}

Answer in maximum 2 sentences and 30 words:
"""

            return self._complete(
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are WIA, a closed-domain assistant for WOWinfotech only. "
                            "Never answer unrelated general knowledge. Follow the requested output format exactly."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.3,
            )

        except Exception as e:
            print("GROQ ERROR:", str(e))
            return "Error generating response from AI"

    def classify(self, prompt: str) -> str:
        try:
            system_prompt = """
    You are WIA's internal LLM engine for WOWinfotech, a closed-domain assistant.

    Your job is to follow the exact task, output format, and schema requested in the user's prompt below — nothing more.

    Rules:
    - Follow the output format requested (JSON or plain text) exactly as specified in the user prompt. Do not add fields, keys, or text the prompt did not ask for.
    - If the user prompt defines its own scope/classification rules (e.g. an intent list, a should_handle field, a valid/invalid check), apply those rules exactly as written in that prompt. Do not substitute your own scope judgment or output shape.
    - Never answer general knowledge, unrelated people, places, sports, politics, jokes, coding help, or other topics outside WOWinfotech as if you were a general assistant — but express that only through whatever field/intent the specific prompt's schema provides for it (e.g. "out_of_scope" as an intent value, or "should_handle": false), never by breaking the requested format.
    - Do not invent facts about WOWinfotech beyond what the user prompt's context provides.
    """

            return self._complete(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ],
                temperature=0,
            )

        except Exception as e:
            print("GROQ ERROR:", str(e))
            return ""
