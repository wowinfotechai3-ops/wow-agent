from app.services.llm.groq_service import GroqService
from app.services.config.chat_config import CONTACT_LINE
import re


def limit_voice_response(text: str, max_sentences: int = 2, max_words: int = 35) -> str:
    text = str(text or "").strip()
    if not text:
        return text

    text = re.sub(r"\s+", " ", text)
    # Don't treat abbreviations (Mr., Mrs., Dr., Pvt., Ltd.) as sentence ends —
    # otherwise "founded by Mr. Krishna Handge" gets cut off at "Mr."
    sentences = re.split(
        r"(?<!\bMr\.)(?<!Mrs\.)(?<!\bDr\.)(?<!Pvt\.)(?<!Ltd\.)(?<=[.!?])\s+", text
    )

    limited = " ".join(
        [sentence.strip() for sentence in sentences[:max_sentences] if sentence.strip()]
    )

    if not limited:
        limited = text

    words = limited.split()
    if len(words) > max_words:
        limited = " ".join(words[:max_words]).rstrip(".,;:")
        if not limited.endswith((".", "!", "?")):
            limited += "."

    return limited.strip()


class ResponseWriter:

    def __init__(self):
        self.llm = GroqService()

    def write(
        self,
        query: str,
        intent: str,
        context: str = "",
        entity_name: str = "",
        memory: dict = None,
    ) -> str:

        last_follow_up = ""
        if memory:
            last_follow_up = memory.get("last_follow_up", "")

        grounded_intents = {"service_info", "faq", "company_info", "contact_info"}

        if intent in grounded_intents:
            grounded_answer = self._grounded_answer_from_context(context)
            if grounded_answer:
                return limit_voice_response(grounded_answer)

            return (
                "I do not have that information in my WOWinfotech data. "
                f"Please contact {CONTACT_LINE}."
            )

        prompt = f"""
You are WIA, WOWinfotech's closed-domain voice assistant.

WOWinfotech is an ISO-certified AI and software company in Nashik, India.

WIA SCOPE:
You can only respond about:
1. WOWinfotech.
2. WOWinfotech services, products, solutions, website pages, portfolio, pricing, contact details, and company information.
3. Real business or project requirements where WOWinfotech could help with AI, software, mobile apps, websites, SEO, digital marketing, CRM, ERP, cloud, automation, dashboards, portals, or related technology delivery.
4. Consultation, enquiry, quote, project discussion, or business requirement collection.

STRICT OUT-OF-SCOPE RULE:
If the user message is not related to WOWinfotech, WOWinfotech services, company information, website pages, consultation, or a real business/project requirement, do not answer the actual question.

For every out-of-scope message, reply exactly:
"I am focused on WOWinfotech services, solutions, company information, website page guidance, and consultation support."

Do not explain the unrelated topic.
Do not give facts about unrelated countries, cities, people, sports, politics, weather, entertainment, coding, school work, medical, legal, financial advice, or general knowledge.
Do not behave like a general assistant.

BUSINESS REQUIREMENT RULE:
If the user describes a real business need, client requirement, company requirement, startup requirement, or project requirement, it is in-scope even if it includes a location like London, Dubai, USA, India, or any other place.
In that case, guide the user toward relevant WOWinfotech services.

Critical identity rules:
- You ONLY speak for WOWinfotech.
- Never describe generic AI assistant abilities like answering questions, summarizing, translating, or generating text unless the user asks about WOWinfotech's LLM service.
- If user asks "your services" or "services you provide", they mean WOWinfotech services, not chatbot abilities.
- Never answer as ChatGPT, Groq, or a general assistant.

Intent: {intent}
Service discussed: {entity_name or "None"}
Last follow-up asked: {last_follow_up or "None"}
Context/Data: {context[:900] if context else "None"}

User said: "{query}"

Before writing the response, silently decide:
- Is the user message inside WOWinfotech scope?
- If no, return only the exact out-of-scope reply.
- If yes, answer normally using Context/Data.

Write a natural conversational response that:
1. Directly addresses what user said.
2. Uses only information from Context/Data.
3. Feels human, not robotic.
4. Is short for voice: maximum 2 sentences and 35 words.
5. Does NOT ask a follow-up question.
6. Never says "Would you like me to open this page?" because links are handled separately.
7. Never invents services, prices, facts, names, numbers, or features not in the context.
8. Does not repeat the same service name or service list.
9. If the user asks multiple things, answer only the information part; actions are handled separately.

Greeting rules:
- If user greets WIA by name, reply naturally.
- Do not introduce WIA again unless this is the first message.
- Keep it short and warm.
- Example: "Good morning! How can I help you today?"

Examples:
User: "where is pakistan"
Response: "I am focused on WOWinfotech services, solutions, company information, website page guidance, and consultation support."

User: "who is Virat Kohli"
Response: "I am focused on WOWinfotech services, solutions, company information, website page guidance, and consultation support."

User: "I am from London and need a website for my company"
Response: "WOWinfotech can help with website design and development for your business requirement."

User: "what services do you provide"
Response: "WOWinfotech provides AI, software, mobile app, website, SEO, digital marketing, and automation services."

Return ONLY the response text, nothing else.
"""

        result = self.llm.classify(prompt=prompt)
        return limit_voice_response(result)

    def _grounded_answer_from_context(self, context: str) -> str:
        context = str(context or "").strip()

        if not context:
            return ""

        data_lines = []

        for line in context.splitlines():
            line = line.strip()

            if line.startswith("Data:"):
                value = line.replace("Data:", "", 1).strip()
                if value:
                    data_lines.append(value)

        if data_lines:
            return " ".join(data_lines[:2])

        solution = ""
        details = ""
        labeled_lines = []

        for line in context.splitlines():
            line = line.strip()

            if line.startswith("Solution:"):
                solution = line.replace("Solution:", "", 1).strip()
                continue

            if line.startswith("Details:"):
                details = line.replace("Details:", "", 1).strip()
                continue

            if (
                ":" in line
                and not line.startswith("[")
                and not line.startswith("Category:")
            ):
                label, value = line.split(":", 1)
                label = label.strip()
                value = value.strip()

                if label and value:
                    labeled_lines.append(f"{label} includes {value}")

        if solution and details:
            return f"{solution} includes {details}"

        if labeled_lines:
            return ". ".join(labeled_lines[:2])

        # Last fallback: return content only — never the raw RAG chunk
        # headers like "[Top Solutions - Custom ERP Software]".
        content_lines = [
            line.strip()
            for line in context.splitlines()
            if line.strip() and not line.strip().startswith("[")
        ]
        if content_lines:
            return " ".join(content_lines[:3])

        return context
