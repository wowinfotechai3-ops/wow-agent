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


class PageLinkMixin:
    """Page links & location logic: pick the best/correct page URL for an answer,
    match location pages (UK/Dubai/...) to the user's place, navigation-word
    detection, and the answer-then-redirect response."""

    def _get_url(self, entity_name: str, matched_chunks: list = None) -> str:
        url = SERVICE_URLS.get(entity_name)
        if not url and matched_chunks:
            url = matched_chunks[0].get("url")
        return url

    def _link_from_answer_text(self, answer: str) -> dict:
        """
        Pick the page link from a service/solution actually NAMED in the
        answer, so the link can never point somewhere the answer never
        mentioned (e.g. a DMS link under an e-commerce answer). Longest
        names first so "E-commerce Development" beats "Development".
        """
        answer_lower = self._normalize_query_text(answer)
        if not answer_lower:
            return {}

        # Specific solution items (POS, DMS, ERP, ...) first — most precise.
        for heading_key, item in sorted(
            self.solution_items.items(), key=lambda pair: len(pair[0]), reverse=True
        ):
            normalized = heading_key.replace("&", "and").replace("/", " ")
            if (
                item.get("url")
                and item.get("heading")
                and (heading_key in answer_lower or normalized in answer_lower)
            ):
                return {"title": item["heading"], "url": item["url"]}

        # Then top-level services from SERVICE_URLS.
        for service in sorted(SERVICE_URLS.keys(), key=len, reverse=True):
            if service.lower() in answer_lower:
                return {"title": service, "url": SERVICE_URLS[service]}

        return {}

    def _location_page_link_from_rag(self, query: str) -> dict:
        """
        Find the best location-specific page from RAG without hardcoding
        countries/cities like UK, London, Dubai, Pune, Mumbai, etc.
        """
        try:
            context, matched_chunks = self._rag_search(
                query=f"location service page office presence service area {query}",
                entity_name=None,
                top_k=8,
                max_distance=FACT_RAG_MAX_DISTANCE,
            )
        except TypeError:
            context, matched_chunks = self._rag_search(
                query=f"location service page office presence service area {query}",
                top_k=8,
            )

        page_options = []
        seen_urls = set()

        for chunk in matched_chunks or []:
            url = chunk.get("url")
            if not url or url in seen_urls:
                continue

            url_lower = url.lower()
            is_location_page = any(
                marker in url_lower for marker in LOCATION_URL_MARKERS
            )
            if not is_location_page:
                continue

            # Only offer pages whose location the user actually mentioned.
            if not self._location_page_matches_query(url, query):
                continue

            seen_urls.add(url)
            page_options.append(
                {
                    "title": chunk.get("heading")
                    or chunk.get("service")
                    or chunk.get("title")
                    or "Location Page",
                    "url": url,
                    "content": str(chunk.get("content", ""))[:700],
                }
            )

        if not page_options:
            return {}

        prompt = f"""
You are WIA's location page selector.

User query:
"{query}"

Available RAG page options:
{json.dumps(page_options, ensure_ascii=False)}

Select the best location-specific page for the user's query.

Return ONLY valid JSON:
{{
  "selected": true,
  "title": "short page title",
  "url": "exact url from options"
}}

Rules:
- Select a location-specific page if the user asks about services, office, presence, availability, or working with clients in a city/country/region.
- Example: if the user asks about UK, United Kingdom, London, Harrow, or British clients, select the UK page if present.
- Example: if the user asks about Dubai, select the Dubai page if present.
- Use only exact URLs from the provided options.
- Do not select a generic services page when a location-specific page exists.
- If no relevant page is found, return {{"selected": false, "title": "", "url": ""}}.
"""
        raw = self.llm.classify(prompt=prompt)
        data = self._parse_llm_json(raw, fallback={})

        selected_url = data.get("url")
        if data.get("selected") is True and selected_url:
            for option in page_options:
                if option["url"] == selected_url:
                    return {
                        "title": data.get("title")
                        or option.get("title")
                        or "Location Page",
                        "url": selected_url,
                    }

        return {}

    def _known_locations_in_query(self, query: str) -> list:
        """Places from company data (countries/cities facts) found in the query."""
        facts = getattr(self, "company_facts", {}) or {}
        candidates = list(facts.get("countries") or []) + list(
            facts.get("cities") or []
        )
        query_lower = self._normalize_query_text(query)
        found = []
        seen = set()
        for location in candidates:
            name = str(location or "").strip()
            if not name or name.lower() in seen:
                continue
            if re.search(r"\b" + re.escape(name.lower()) + r"\b", query_lower):
                found.append(name)
                seen.add(name.lower())
        return found

    def _location_service_response(
        self, query: str, memory: dict, session_id: str
    ) -> dict:
        """
        Deterministic "do you serve <place>?" handler for ANY location in the
        company data — including two places in one question ("UK and Dubai").
        """
        query_lower = self._normalize_query_text(query)

        presence_terms = (
            "do you",
            "are you",
            "can you",
            "provide",
            "serve",
            "serving",
            "work with",
            "working in",
            "services in",
            "clients",
            "present",
            "presence",
            "available",
            "i am in",
            "i am from",
        )
        if not any(term in query_lower for term in presence_terms):
            return None

        # Address questions ("where is your office in Nashik") and real
        # project requirements go to their own dedicated flows.
        if "where" in query_lower or "address" in query_lower:
            return None
        requirement_terms = (
            "i want a",
            "i want an",
            "i want to",
            "i need a",
            "i need an",
            "i need to",
            "build",
            "create",
            "develop",
            "app for",
            "website for",
            "looking for",
            "struggling",
            "automate",
        )
        if any(term in query_lower for term in requirement_terms):
            return None

        locations = self._known_locations_in_query(query)
        if not locations:
            return None

        link = {}
        for location in locations:
            link = self._direct_location_page_for_query(f"services in {location}")
            if link.get("url"):
                break

        places = self._natural_join(locations)
        text = (
            f"Yes, WOWinfotech provides services in {places}. "
            "We work with clients across India, UK, USA, Australia, South Africa, "
            "and Singapore, delivering AI development, software, websites, mobile "
            "apps, SEO, and digital marketing."
        )
        if link.get("url"):
            self._remember_page_link(memory, link["title"], link["url"])
            text = self._with_more_details_link(text, link["url"])

        memory["last_follow_up_action"] = "consultation"
        return self._build_response(
            text=text,
            intent="company_info",
            follow_up="Would you like to discuss your project or book a free consultation?",
            session_id=session_id,
        )

    def _direct_location_page_for_query(self, query: str) -> dict:
        """
        Deterministic location-page lookup: scan the loaded page catalog for a
        location page (in-uk / in-dubai / ...) whose slug matches a place the
        user actually mentioned. No RAG or LLM involved, so short tokens like
        "UK" can't get lost.
        """
        for page in self.page_catalog:
            url = (page.get("url") or "").lower()
            if not any(marker in url for marker in LOCATION_URL_MARKERS):
                continue
            if self._location_page_matches_query(url, query):
                return {
                    "title": page.get("title") or "Location Page",
                    "url": page.get("url"),
                }
        return {}

    def _location_page_matches_query(self, url: str, query: str) -> bool:
        """
        For a location-specific page URL, check the location slug actually
        appears in the user's message (fuzzy, so "Nasik" matches "nashik").
        Non-location URLs always pass — there is nothing to mismatch.
        """
        url_lower = str(url or "").lower()
        for marker in LOCATION_URL_MARKERS:
            if marker in url_lower:
                slug = url_lower.split(marker, 1)[1].split("/")[0].split("?")[0]
                slug_words = [w for w in slug.replace("-", " ").split() if len(w) > 1]
                if not slug_words:
                    return False
                # findall strips punctuation — "the UK?" must yield "uk".
                query_words = re.findall(
                    r"[a-z0-9]+", self._normalize_query_text(query)
                )
                for slug_word in slug_words:
                    for query_word in query_words:
                        if slug_word == query_word:
                            return True
                        if (
                            len(query_word) > 3
                            and SequenceMatcher(None, slug_word, query_word).ratio()
                            >= 0.8
                        ):
                            return True
                return False
        return True

    def _best_page_link_for_response(
        self, query: str, analysis: dict = None, matched_chunks: list = None
    ) -> dict:
        """
        Pick the most useful page link for the response.

        Priority:
        1. Direct URL from LLM analysis, if available.
        2. Location-specific RAG page for service_area / presence / location queries.
        3. Explicit LLM page recommendation from SERVICE_URLS.
        4. Exact/semantic service mapping from analysis["services"].
        5. Specific solution item detected from the user query.
        6. Relevant RAG matched chunk URL.

        This avoids hardcoding every possible user query while still allowing
        UK, Dubai, Mumbai, Pune, Delhi, Bangalore, etc. location pages to be
        selected from RAG automatically.
        """
        analysis = analysis or {}
        matched_chunks = matched_chunks or []
        query_lower = self._normalize_query_text(query)

        # -----------------------------------------------------
        # 1. Direct URL from LLM analysis
        # Example:
        # analysis["suggested_url"] = "https://www.wowinfotech.com/software-development-services-in-uk"
        # -----------------------------------------------------
        for url_key in [
            "suggested_url",
            "page_url",
            "location_page_url",
            "recommended_url",
            "url",
        ]:
            url = analysis.get(url_key)
            if isinstance(url, str) and url.startswith("http"):
                # Guard against LLM-hallucinated location pages: never link a
                # UK/Dubai/... page unless the user actually mentioned that place.
                if not self._location_page_matches_query(url, query):
                    continue
                return {
                    "title": analysis.get("suggested_page")
                    or analysis.get("page")
                    or analysis.get("title")
                    or "Recommended Page",
                    "url": url,
                }

        category = str(analysis.get("category") or "").lower().strip()

        # -----------------------------------------------------
        # 2. For service_area / presence / location questions,
        # prefer location-specific RAG page over generic /it-services.
        # -----------------------------------------------------
        if category in {
            "service_area",
            "presence",
            "location",
            "office",
            "service_location",
        }:
            location_candidates = []
            seen_urls = set()

            for chunk in matched_chunks:
                url = chunk.get("url")
                if not url or url in seen_urls:
                    continue

                url_lower = url.lower()
                is_location_page = any(
                    marker in url_lower for marker in LOCATION_URL_MARKERS
                )
                if not is_location_page:
                    continue

                # Only consider a location page when the user actually
                # mentioned that location — otherwise a Nashik user would get
                # the UK page just because it scored a generic boost.
                if not self._location_page_matches_query(url, query):
                    continue

                seen_urls.add(url)

                title = (
                    chunk.get("heading")
                    or chunk.get("service")
                    or chunk.get("title")
                    or "Location Page"
                )

                content = self._normalize_query_text(
                    f"{title} {chunk.get('content', '')} {url}"
                )

                query_words = {
                    word
                    for word in query_lower.split()
                    if len(word) > 2
                    and word
                    not in {
                        "the",
                        "and",
                        "for",
                        "you",
                        "your",
                        "our",
                        "are",
                        "can",
                        "with",
                        "from",
                        "client",
                        "service",
                        "services",
                        "provide",
                        "company",
                        "presence",
                    }
                }

                score = sum(1 for word in query_words if word in content)
                if chunk.get("type") in {"contact", "definition", "service_list"}:
                    score += 2

                location_candidates.append(
                    {
                        "title": title,
                        "url": url,
                        "score": score,
                    }
                )

            if location_candidates:
                location_candidates.sort(key=lambda item: item["score"], reverse=True)
                best = location_candidates[0]
                return {
                    "title": best["title"],
                    "url": best["url"],
                }

            # Deterministic catalog lookup first — RAG token matching drops
            # short place names like "UK", so never rely on it alone.
            direct_location = self._direct_location_page_for_query(query)
            if direct_location.get("url"):
                return direct_location

            # If current matched chunks do not contain location page,
            # call RAG selector helper.
            location_link = self._location_page_link_from_rag(query)
            if location_link and location_link.get("url"):
                return location_link

        # For pure location/presence questions, ONLY a matching location page
        # is an acceptable link — never suggested pages, service pages, or
        # random RAG chunks (that's how Canada got a PDF/WhatsApp link).
        # A location merely MENTIONED inside a business requirement still
        # gets service links from steps 3-4 below.
        if category in {
            "service_area",
            "presence",
            "location",
            "office",
            "service_location",
        }:
            return {}

        # -----------------------------------------------------
        # 3. LLM can recommend any exact page/service key from SERVICE_URLS.
        # -----------------------------------------------------
        for page_key in [
            analysis.get("suggested_page"),
            analysis.get("suggested_page_key"),
            analysis.get("page"),
            analysis.get("page_key"),
            analysis.get("primary_page"),
        ]:
            resolved_page = self._resolve_service_url_key(page_key)
            url = SERVICE_URLS.get(resolved_page)
            if url:
                return {
                    "title": resolved_page,
                    "url": url,
                }

        # -----------------------------------------------------
        # 4. Prefer business analyzer services before generic RAG chunks.
        # -----------------------------------------------------
        for service in analysis.get("services", []) or []:
            service_name = self._resolve_service_url_key(service)
            url = SERVICE_URLS.get(service_name)
            if url:
                return {
                    "title": service_name,
                    "url": url,
                }

        # -----------------------------------------------------
        # 5. Then detect exact solution item from user query.
        # -----------------------------------------------------
        solution_item = self._solution_item_from_query(query)
        if solution_item.get("url") and solution_item.get("heading"):
            return {
                "title": solution_item["heading"],
                "url": solution_item["url"],
            }

        # -----------------------------------------------------
        # 6. Last fallback: use RAG chunk URL only if no stronger signal exists.
        # Skipped when a location was mentioned — a random chunk's link is
        # worse than no link for "do you have clients in <place>" questions.
        # -----------------------------------------------------
        if str(analysis.get("location") or "").strip():
            return {}

        for chunk in matched_chunks:
            url = chunk.get("url")
            title = chunk.get("heading") or chunk.get("service") or chunk.get("title")
            if not url or not title:
                continue
            # Never fall back to a location page the user didn't ask about.
            if not self._location_page_matches_query(url, query):
                continue
            return {
                "title": title,
                "url": url,
            }

        return {}

    def _remember_page_link(self, memory: dict, title: str, url: str = None):
        if title and url:
            memory["last_page_link"] = {"title": title, "url": url}

    def _has_navigation_word(self, query: str) -> bool:
        query_lower = query.lower()
        nav_words = (
            "open",
            "navigate",
            "direct",
            "redirect",
            "show page",
            "take me to",
            "go to",
        )
        return any(word in query_lower for word in nav_words)

    def _answer_then_redirect_response(
        self,
        query: str,
        memory: dict,
        title: str,
        url: str,
        session_id: str,
    ) -> dict:
        entity_name = self._normalize_entity(title)
        context, matched_chunks = self._rag_search(
            query=query,
            entity_name=entity_name,
            top_k=2,
        )
        generated = self._grounded_voice_response(
            query=query,
            memory=memory,
            context=context,
            analysis={"category": "service_info", "services": [entity_name]},
            mode="answer_then_redirect",
        )
        answer = generated.get("answer") or ""

        # The strict LLM sometimes returns the out-of-scope refusal for a
        # real service — never let that reach the user. Fall back to the
        # writer, then FAQ, then a safe generic line.
        if not answer or "i am focused on wowinfotech" in answer.lower():
            answer = self.writer.write(
                query=query,
                intent="service_info",
                context=context,
                entity_name=entity_name,
                memory=memory,
            )
        if not answer or "i am focused on wowinfotech" in answer.lower():
            faq = self._faq_search(f"{entity_name} {query}")
            if faq and faq.get("distance", 1) < 0.5:
                answer = faq.get("answer", "")
        if not answer or "i am focused on wowinfotech" in answer.lower():
            answer = f"Here is more about {entity_name}."

        # Keep the answer short so "Opening the X page." survives the outer
        # voice word-cap and the user hears both the info and the redirect.
        answer = limit_voice_response(answer, max_sentences=1, max_words=22)
        self._remember_page_link(memory, entity_name, url)
        return self._build_response(
            text=f"{answer} Opening the {entity_name} page.",
            intent="navigate",
            entity={"name": entity_name},
            action={"type": "redirect", "url": url},
            matched_chunks=matched_chunks,
            follow_up=None,
            session_id=session_id,
        )

    def _is_contextual_navigation(self, query: str) -> bool:
        return navigation.is_contextual_navigation(query)

    def _is_unknown_navigation(self, query: str, entity_name: str = None) -> bool:
        if not self._has_navigation_word(query):
            return False
        if entity_name in SERVICE_URLS:
            return False
        query_lower = query.lower()
        return any(term in query_lower for term in UNKNOWN_NAVIGATION_TERMS)

    def _navigation_target_from_query(self, query: str) -> str:
        query_lower = self._normalize_query_text(query)
        top_level_pages = (
            ("Who We Help", ("who we help", "who you help", "whom you help")),
            ("Resources", ("resources", "resource page", "resources page")),
            ("About Us", ("about us", "about-us", "about wowinfotech")),
            ("Life at WOW", ("life at wow", "life-at-wow", "wow life")),
            ("Blogs", ("blogs", "blog page", "blogs page")),
            ("Career", ("career", "careers", "career page", "careers page")),
        )
        for target, phrases in top_level_pages:
            if any(phrase in query_lower for phrase in phrases):
                return target

        if "what we do" in query_lower:
            return "What We Do"
        if "it services" in query_lower or "it service" in query_lower:
            return "IT Services"

        solution_category = self._solution_category_from_query(query)
        if solution_category:
            return solution_category

        mentioned_services = self._mentioned_service_names(query)
        if mentioned_services:
            return mentioned_services[0]

        if (
            "software solution" in query_lower
            or "solutions page" in query_lower
            or "solution section" in query_lower
            or "solutions section" in query_lower
        ):
            return "Software Solutions"

        return ""

    def _page_target_from_query(self, query: str) -> dict:
        return navigation.page_target_from_query(query, self.page_catalog)

    def _is_company_profile_navigation(self, query: str) -> bool:
        query_lower = self._normalize_query_text(query)
        if (
            "company profile" not in query_lower
            and "company brochure" not in query_lower
        ):
            return False

        action_words = (
            "show",
            "open",
            "view",
            "download",
            "redirect",
            "navigate",
            "go to",
            "take me",
        )
        return any(word in query_lower for word in action_words)
