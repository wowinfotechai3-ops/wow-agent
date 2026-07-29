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
    DEBUG, LOCATION_URL_MARKERS, OUT_OF_SCOPE_PATTERN, _OUT_OF_SCOPE_PATTERN, SERVICES_DIR,
)


class CompanyFactsMixin:
    """Company facts: founder / CEO / team-size / GST / address / contact answers
    (deterministic, from portfolio.json), the fact-mode response, and the
    RAG scope probe that rescues company questions before an out-of-scope reply."""

    def _load_company_facts(self) -> dict:
        path = os.path.join(
            SERVICES_DIR, "data", "portfolio", "portfolio.json"
        )
        facts = {}
        fact_sources = []
        try:
            with open(path, "r", encoding="utf-8") as f:
                pages = json.load(f)

            if not isinstance(pages, list):
                pages = [pages]

            for page in pages:
                if not isinstance(page, dict):
                    continue
                for chunk in page.get("chunks", []):
                    if not isinstance(chunk, dict):
                        continue
                    chunk_facts = chunk.get("facts") or {}
                    for key, value in chunk_facts.items():
                        facts[key] = value
                        fact_sources.append(
                            {
                                "key": key,
                                "value": value,
                                "heading": chunk.get("heading", ""),
                                "content": chunk.get("content", ""),
                                "url": chunk.get("url", ""),
                            }
                        )
                    heading = str(chunk.get("heading", "")).lower().replace(" ", "_")
                    content = chunk.get("content")
                    if heading and content:
                        facts[f"{heading}_content"] = content
        except Exception as exc:
            print("Company facts load error:", exc)

        facts["_fact_sources"] = fact_sources
        return facts

    def _is_fact_question(self, query: str) -> bool:
        query_lower = self._normalize_query_text(query)
        if self._company_fact_answer_from_data(query):
            return True

        if not any(term in query_lower for term in FACT_QUESTION_TERMS):
            return False

        company_terms = (
            "wowinfotech",
            "wow infotech",
            "company",
            "your",
            "you",
            "wia",
            "ceo",
            "founder",
            "gst",
            "registration",
            "address",
            "location",
            "located",
            "office",
            "working",
            "headquarter",
            "headquarters",
            "phone",
            "mobile",
            "mobile number",
            "number",
            "call",
            "email",
            "contact",
            "reach",
            "reach you",
            "get in touch",
            "connect",
        )
        return any(term in query_lower for term in company_terms)

    def _extract_grounded_answer(self, context: str) -> str:
        if not context:
            return ""

        data_lines = []
        for line in str(context).splitlines():
            line = line.strip()
            if line.startswith("Data:"):
                value = line.replace("Data:", "", 1).strip()
                if value:
                    data_lines.append(value)

        if data_lines:
            return " ".join(data_lines[:2])

        # Never return raw RAG chunk headers like "[Service - Heading]" to the
        # user — keep only the content lines.
        content_lines = [
            line.strip()
            for line in str(context).splitlines()
            if line.strip() and not line.strip().startswith("[")
        ]
        if content_lines:
            return " ".join(content_lines[:3])

        return str(context).strip()

    def _company_context_value(self, label: str) -> str:
        match = re.search(
            rf"^{re.escape(label)}:\s*(.+?)(?=\n[A-Z][A-Za-z ]+?:|\Z)",
            COMPANY_CONTEXT.strip(),
            flags=re.MULTILINE | re.DOTALL,
        )
        if not match:
            return ""
        return re.sub(r"\s+", " ", match.group(1)).strip()

    def _tokens_for_match(self, text: str) -> set:
        stop_words = {
            "what",
            "which",
            "who",
            "where",
            "when",
            "how",
            "is",
            "are",
            "do",
            "does",
            "your",
            "you",
            "the",
            "a",
            "an",
            "of",
            "for",
            "to",
            "me",
            "tell",
            "give",
            "show",
            "wowinfotech",
            "wow",
            "infotech",
            "company",
            # "service(s)" matches the Services Offered chunk with a heavy key
            # weight and hijacks ordinary service questions into fact mode.
            "service",
            "services",
        }
        normalized = self._normalize_query_text(str(text or "").replace("_", " "))
        return {
            self._light_stem(token)
            for token in re.findall(r"[a-z0-9]+", normalized)
            if len(token) > 2 and token not in stop_words
        }

    def _light_stem(self, token: str) -> str:
        """
        Light suffix stripping so "work" matches "working", "employee"
        matches "employees", "award" matches "awards" during fact matching.
        """
        for suffix in ("ing", "ed", "s"):
            if len(token) > len(suffix) + 2 and token.endswith(suffix):
                return token[: -len(suffix)]
        return token

    def _company_fact_answer_from_data(self, query: str) -> str:
        query_tokens = self._tokens_for_match(query)
        if not query_tokens:
            return ""

        facts = getattr(self, "company_facts", {}) or {}
        sources = facts.get("_fact_sources", [])
        best_source = None
        best_score = 0

        for source in sources:
            key_tokens = self._tokens_for_match(source.get("key", ""))
            heading_tokens = self._tokens_for_match(source.get("heading", ""))
            content_tokens = self._tokens_for_match(source.get("content", ""))
            score = len(query_tokens & key_tokens) * 4
            score += len(query_tokens & heading_tokens) * 2
            score += len(query_tokens & content_tokens)
            if score > best_score:
                best_score = score
                best_source = source

        if not best_source or best_score < 3:
            return ""

        content = str(best_source.get("content") or "").strip()
        value = best_source.get("value")
        key = str(best_source.get("key") or "").replace("_", " ").strip()

        if content:
            # Don't split after common abbreviations ("Pvt.", "Ltd.", "Mr.", "Dr.")
            # so a company name like "... Infotech Pvt. Ltd. was founded ..."
            # stays one sentence instead of fragmenting mid-name.
            sentences = re.split(
                r"(?<!Pvt\.)(?<!Ltd\.)(?<!\bMr\.)(?<!Mrs\.)(?<!\bDr\.)(?<=[.!?])\s+",
                content,
            )
            focused = [
                sentence.strip()
                for sentence in sentences
                if self._tokens_for_match(sentence) & query_tokens
            ]
            return " ".join(focused[:2]) if focused else content

        if value in (None, "", []):
            return ""
        if isinstance(value, list):
            value = self._natural_join(value)
        return f"WOWinfotech {key} is {value}."

    def _direct_company_fact_answer(self, query: str) -> str:
        query_lower = self._normalize_query_text(query)
        facts = getattr(self, "company_facts", {}) or {}

        if any(
            term in query_lower
            for term in {
                "about wowinfotech",
                "about wow infotech",
                "tell me about wowinfotech",
                "tell me about wow infotech",
                "what is wowinfotech",
                "what is wow infotech",
            }
        ) or (
            "company" in query_lower
            and any(
                term in query_lower
                for term in {"about", "overview", "tell me", "what is"}
            )
        ):
            company_type = self._company_context_value("Type")
            experience = self._company_context_value("Experience")
            projects = self._company_context_value("Projects")
            if company_type and experience:
                return (
                    f"WOWinfotech is an {company_type} with {experience.lower()} of experience, "
                    f"delivering {projects}."
                )
            return (
                "WOWinfotech is an ISO-certified AI and software development company "
                "with over 9 years of experience in AI, software, websites, apps, and digital marketing."
            )

        # Combined contact ask — "what is your phone number and where is your
        # office" must answer BOTH parts, not just the first match.
        phone_ask = any(
            term in query_lower for term in {"phone", "mobile", "call", "number"}
        )
        address_ask = any(
            term in query_lower
            for term in {"office", "address", "located", "location"}
        )
        if phone_ask and address_ask:
            phone = self._company_context_value("Phone")
            address = self._company_context_value("Address")
            if phone and address:
                return (
                    f"You can call WOWinfotech at {phone}. "
                    f"Our office is at {address}."
                )

        # Short, targeted answers FIRST — a voice bot must answer exactly what
        # was asked ("who is the co-founder?" -> one line), not recite the
        # whole founding paragraph. Generic content extraction runs only as a
        # fallback below.
        if any(
            term in query_lower for term in {"co-founder", "co founder", "cofounder"}
        ):
            co_founder = facts.get("co_founder")
            if co_founder:
                return f"{co_founder} is the Co-Founder of WOWinfotech."

        # Leadership by name — "who is Krishna Handge / Kanchan Handge".
        if "kanchan" in query_lower:
            md = facts.get("managing_director")
            if md:
                return f"{md} is the Managing Director and Co-Founder of WOWinfotech."
        if "krishna" in query_lower or "handge" in query_lower:
            ceo = facts.get("ceo")
            if ceo:
                return f"{ceo} is the Co-Founder and CEO of WOWinfotech."

        # Team size — "how many people work at your company", "employees",
        # "team size", "staff strength" etc.
        if any(
            term in query_lower
            for term in {
                "how many people",
                "employees",
                "employee",
                "team size",
                "team members",
                "team strength",
                "staff",
                "headcount",
                "people work",
                "how big is your team",
            }
        ):
            team_size = facts.get("team_size")
            if team_size:
                return (
                    f"WOWinfotech has a strong team of {team_size} IT graduates "
                    "and professionals across software, AI, web, mobile, and digital marketing."
                )
            if facts.get("team_strength_content"):
                return facts["team_strength_content"]

        if "ceo" in query_lower:
            ceo = facts.get("ceo")
            if ceo:
                return f"{ceo} is the CEO of WOWinfotech."

        if "managing director" in query_lower or "director" in query_lower:
            director = facts.get("managing_director")
            if director:
                return f"{director} is the Managing Director of WOWinfotech."

        if "founder" in query_lower or "founded" in query_lower:
            year = facts.get("founded_year")
            founder = facts.get("founder")
            if year and founder:
                return f"WOWinfotech was founded in {year} by {founder}."
            if facts.get("company_overview_content"):
                return facts["company_overview_content"]

        fact_answer = self._company_fact_answer_from_data(query)
        if fact_answer:
            return fact_answer

        if "gst" in query_lower:
            gst = facts.get("gst")
            if gst:
                return f"WOWinfotech GST number is {gst}."

        if "registration" in query_lower:
            registration = facts.get("registration_number")
            if registration:
                return f"WOWinfotech registration number is {registration}."

        if any(
            term in query_lower
            for term in {
                "address",
                "location",
                "located",
                "where are you located",
                "where you are working",
                "where are you working",
                "where do you work",
                "office",
                "headquarter",
                "headquarters",
            }
        ):
            address = self._company_context_value("Address")
            if address:
                return f"WOWinfotech address is {address}."

        if any(
            term in query_lower
            for term in {
                "time",
                "timing",
                "hours",
                "working hours",
                "opening hours",
                "are you open",
                "do you open",
                "when do you open",
                "what time do you open",
            }
        ):
            hours = self._company_context_value("Working Hours")
            if hours:
                return f"WOWinfotech working hours are {hours}."

        if any(term in query_lower for term in {"website", "site", "web site"}):
            website = self._company_context_value("Website")
            if website:
                return f"WOWinfotech website is {website}."

        if "portfolio" in query_lower:
            portfolio = self._company_context_value("Portfolio")
            if portfolio:
                return f"WOWinfotech portfolio is {portfolio}."

        if any(
            term in query_lower
            for term in {
                "phone",
                "mobile",
                "mobile number",
                "number",
                "call",
                "email",
                "contact",
                "reach",
                "reach you",
                "get in touch",
                "connect",
            }
        ):
            if any(
                term in query_lower
                for term in {"phone", "mobile", "mobile number", "number", "call"}
            ):
                phone = self._company_context_value("Phone")
                return f"You can call WOWinfotech at {phone}." if phone else ""
            if "email" in query_lower:
                email = self._company_context_value("Email")
                return f"You can email WOWinfotech at {email}." if email else ""
            phone = self._company_context_value("Phone")
            email = self._company_context_value("Email")
            if phone and email:
                return f"You can contact WOWinfotech at {phone} or {email}."
            if facts.get("contact_information_content"):
                return facts["contact_information_content"]

        return ""

    def _is_location_question(self, query: str) -> bool:
        query_lower = self._normalize_query_text(query)
        return any(
            phrase in query_lower
            for phrase in {
                "where are you located",
                "where you located",
                "where you are working",
                "where are you working",
                "where do you work",
                "where is your office",
                "office location",
                "your location",
                "your address",
                "office address",
            }
        )

    def _is_contextual_location_followup(self, query: str, memory: dict) -> bool:
        query_lower = self._normalize_query_text(query)
        words = query_lower.split()
        if "nashik" not in query_lower or len(words) > 5:
            return False

        previous_history = (memory.get("history") or [])[:-1]
        recent_text = " ".join(item.get("text", "") for item in previous_history[-4:])
        recent_text = self._normalize_query_text(recent_text)
        location_terms = (
            "located",
            "location",
            "address",
            "office",
            "where you are working",
            "where are you working",
            "where do you work",
        )
        return any(term in recent_text for term in location_terms)

    def _fact_mode_response(self, query: str, session_id: str) -> dict:
        memory = self.memory_service.get(session_id)
        generated = {}
        direct_answer = self._direct_company_fact_answer(query)
        if direct_answer:
            generated = self._grounded_voice_response(
                query=query,
                memory=memory,
                context=direct_answer,
                analysis={"category": "company_info"},
                mode="company_fact",
            )
            return self._build_response(
                text=generated.get("answer") or direct_answer,
                intent="company_info",
                matched_chunks=[],
                follow_up=generated.get("follow_up") or "",
                session_id=session_id,
            )

        context, matched_chunks = self._rag_search(
            query=query,
            entity_name="WOWinfotech",
            top_k=2,
            max_distance=FACT_RAG_MAX_DISTANCE,
        )
        answer = self._extract_grounded_answer(context)
        if not answer:
            answer = (
                "I do not have that exact fact in my WOWinfotech data. "
                f"Please contact {CONTACT_LINE}."
            )
        else:
            generated = self._grounded_voice_response(
                query=query,
                memory=memory,
                context=context,
                analysis={"category": "company_info"},
                mode="company_fact",
            )
            answer = generated.get("answer") or answer

        return self._build_response(
            text=answer,
            intent="company_info",
            matched_chunks=matched_chunks,
            follow_up=generated.get("follow_up") or "",
            session_id=session_id,
        )

    def _rag_scope_probe_response(
        self, query: str, memory: dict, session_id: str
    ) -> dict:
        """
        RAG-first scope probe.

        Before WIA says out_of_scope, check if the user's question can be answered
        from WOWinfotech RAG/company/service data. This avoids hardcoding every
        company fact such as co-founder, team size, awards, projects, etc.
        """

        history = memory.get("history", [])[-6:] if memory else []
        history_text = "\n".join(
            [f"{item.get('role', '')}: {item.get('text', '')}" for item in history]
        )

        context, matched_chunks = self._rag_search(
            query=f"WOWinfotech company services facts information {query}",
            entity_name=None,
            top_k=5,
            max_distance=FACT_RAG_MAX_DISTANCE,
        )

        if not context:
            return None

        prompt = f"""
You are WIA's RAG scope checker for WOWinfotech.

Your job:
Decide whether the user's question can be answered using the provided WOWinfotech RAG context.

User message:
"{query}"

Recent conversation:
{history_text or "None"}

WOWinfotech RAG context:
{context}

Return ONLY valid JSON:
{{
  "in_scope": true,
  "intent": "company_info | service_info | faq | out_of_scope",
  "answer": "short answer using only RAG context",
  "follow_up": "short helpful follow-up or empty string",
  "reason": "short reason"
}}

Rules:
- If the RAG context contains the answer about WOWinfotech, return in_scope true.
- WOWinfotech company facts are in scope. This includes founders, co-founders, leadership, team size, employees, staff, projects, awards, registration, location, contact, services, products, and achievements.
- If the question is a short follow-up like "Who is the co-founder?", "How many people work there?", "Who founded it?", or "Who is the CEO?", use recent conversation and WIA context to treat it as about WOWinfotech.
- Use only the provided RAG context.
- Do not invent facts.
- If the RAG context does not answer the question, return in_scope false.
- If the query is unrelated general knowledge, return in_scope false.
- Keep answer maximum 2 short sentences.
"""

        raw = self.llm.classify(prompt=prompt)
        data = self._parse_llm_json(raw, fallback={})

        if data.get("in_scope") is not True:
            return None

        answer = self._clean_reply(str(data.get("answer") or ""))
        if not answer:
            return None

        intent = data.get("intent") or "company_info"
        if intent not in {"company_info", "service_info", "faq"}:
            intent = "company_info"

        follow_up = self._clean_reply(str(data.get("follow_up") or ""))

        # Never leak internal jargon to the user.
        answer = re.sub(
            r"\b(?:the\s+)?RAG\s+context\b", "our records", answer, flags=re.IGNORECASE
        )

        # Attach a link only when it is clearly relevant: a location page
        # matching the user's place, or a service the user actually named.
        # A random RAG chunk's link is worse than no link.
        page_link = {}
        has_matching_location_page = any(
            any(
                marker in (chunk.get("url") or "").lower()
                for marker in LOCATION_URL_MARKERS
            )
            and self._location_page_matches_query(chunk.get("url"), query)
            for chunk in matched_chunks
        )
        if has_matching_location_page:
            page_link = self._best_page_link_for_response(
                query=query,
                analysis={"category": "service_area"},
                matched_chunks=matched_chunks,
            )
        else:
            mentioned = self._mentioned_service_names(query)
            if mentioned and SERVICE_URLS.get(mentioned[0]):
                page_link = {
                    "title": mentioned[0],
                    "url": SERVICE_URLS[mentioned[0]],
                }
        if page_link:
            self._remember_page_link(memory, page_link["title"], page_link["url"])
            answer = self._with_more_details_link(answer, page_link["url"])

        return self._build_response(
            text=answer,
            intent=intent,
            matched_chunks=matched_chunks,
            follow_up=follow_up,
            session_id=session_id,
        )
