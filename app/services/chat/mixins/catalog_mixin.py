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


class CatalogMixin:
    """Service & solution catalog: loads the solutions / what-we-do / page-catalog
    data at startup and answers "which services/solutions do you provide",
    resolves service names, and detects solution items/categories from a query."""

    def _load_solution_catalog(self) -> tuple:
        data_dir = os.path.join(SERVICES_DIR, "data", "solutions")
        categories = {}
        items = {}

        try:
            for filename in os.listdir(data_dir):
                if not filename.endswith(".json"):
                    continue

                path = os.path.join(data_dir, filename)
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)

                category = data.get("title") or data.get("slug", "")
                category_url = data.get("url", "")
                categories.setdefault(category, [])

                # Data files use either "sections" (heading/content) or the
                # newer "chunks" (name/fact) shape — support both, otherwise
                # the whole solutions catalog silently loads empty.
                sections = data.get("sections") or data.get("chunks") or []
                for section in sections:
                    heading = (
                        section.get("heading") or section.get("name") or ""
                    ).strip()
                    content = (
                        section.get("content") or section.get("fact") or ""
                    ).strip()
                    url = section.get("url") or category_url
                    if not heading:
                        continue

                    item = {
                        "category": category,
                        "category_url": category_url,
                        "heading": heading,
                        "content": content,
                        "url": url,
                    }
                    categories[category].append(item)
                    items[heading.lower()] = item
        except Exception as e:
            print("SOLUTION CATALOG LOAD ERROR:", str(e))

        return categories, items

    def _load_service_overview_catalog(self) -> tuple:
        base_dir = os.path.join(SERVICES_DIR, "data")
        data_dirs = [
            os.path.join(base_dir, "what_we_do"),
            os.path.join(base_dir, "ai_lab"),
        ]
        url_to_title = {url: title for title, url in SERVICE_URLS.items()}
        context_parts = []
        matched = []
        self.service_overview_groups = {"what_we_do": [], "ai_lab": []}

        try:
            for data_dir in data_dirs:
                group_name = os.path.basename(data_dir)
                for filename in os.listdir(data_dir):
                    if not filename.endswith(".json"):
                        continue

                    path = os.path.join(data_dir, filename)
                    with open(path, "r", encoding="utf-8") as f:
                        data = json.load(f)

                    url = data.get("url", "")
                    title = (
                        url_to_title.get(url)
                        or data.get("title")
                        or data.get("slug", "")
                    )
                    sections = data.get("sections") or data.get("chunks") or []
                    summary = data.get("meta", {}).get("description", "")
                    if not summary and sections:
                        summary = (
                            sections[0].get("content") or sections[0].get("fact") or ""
                        )

                    if not title or not summary:
                        continue

                    context_parts.append(f"{title}: {summary}")
                    matched.append(
                        {
                            "service": title,
                            "heading": title,
                            "url": url,
                        }
                    )
                    self.service_overview_groups.setdefault(group_name, []).append(
                        {
                            "service": title,
                            "summary": summary,
                            "url": url,
                        }
                    )
        except Exception as e:
            print("SERVICE OVERVIEW CATALOG LOAD ERROR:", str(e))

        return "\n".join(context_parts), matched

    def _write_what_we_do_points_answer(self) -> str:
        services = [
            item.get("service")
            for item in getattr(self, "service_overview_groups", {}).get(
                "what_we_do", []
            )
        ]
        if not services:
            services = [
                item.get("service")
                for item in self.service_overview_matched
                if item.get("url", "").startswith("https://www.wowinfotech.com/")
            ]
        return f"In our What We Do section, we cover {self._natural_join(services)}."

    def _is_what_we_do_points_question(self, query: str) -> bool:
        query_lower = self._normalize_query_text(query)
        if "what we do" not in query_lower and "it services" not in query_lower:
            return False
        info_words = (
            "which",
            "what",
            "points",
            "covering",
            "covered",
            "include",
            "includes",
            "list",
            "provide",
            "offer",
            "tell",
        )
        return any(word in query_lower for word in info_words)

    def _load_page_catalog(self) -> list:
        catalog = []

        for title, url in SERVICE_URLS.items():
            navigation.add_page_catalog_entry(catalog, title=title, url=url)

        data_dir = os.path.join(SERVICES_DIR, "data")
        try:
            for root, _, filenames in os.walk(data_dir):
                for filename in filenames:
                    if not filename.endswith(".json"):
                        continue
                    if filename.lower() == "faq.json":
                        continue

                    path = os.path.join(root, filename)
                    with open(path, "r", encoding="utf-8") as f:
                        data = json.load(f)

                    pages = data if isinstance(data, list) else [data]
                    for page in pages:
                        if not isinstance(page, dict):
                            continue

                        page_title = (
                            page.get("title")
                            or page.get("name")
                            or page.get("slug")
                            or ""
                        )
                        page_url = page.get("url", "")
                        page_slug = page.get("slug", "")
                        navigation.add_page_catalog_entry(
                            catalog,
                            title=page_title,
                            url=page_url,
                            slug=page_slug,
                        )

                        for section in page.get("sections", []):
                            if not isinstance(section, dict):
                                continue
                            section_title = section.get("heading", "")
                            section_url = section.get("url") or page_url
                            navigation.add_page_catalog_entry(
                                catalog,
                                title=section_title,
                                url=section_url,
                                category=page_title,
                            )
        except Exception as e:
            print("PAGE CATALOG LOAD ERROR:", str(e))

        unique = {}
        for page in catalog:
            key = (page["title"], page["url"])
            if key not in unique:
                unique[key] = page

        return list(unique.values())

    def _normalize_entity(self, name: str) -> str:
        return normalize_entity(name)

    def _resolve_service_url_key(self, service_name: str) -> str:
        """
        Resolve LLM-generated service names to exact SERVICE_URLS keys.
        Example: "E-commerce Development" -> "E-commerce".
        """

        raw = str(service_name or "").strip()
        if not raw:
            return ""

        normalized = self._normalize_entity(raw)

        # Exact match
        if normalized in SERVICE_URLS:
            return normalized

        normalized_lower = normalized.lower().replace("_", " ").strip()

        # Entity alias match
        for alias, canonical in ENTITY_ALIASES.items():
            alias_lower = str(alias or "").lower().replace("_", " ").strip()
            if alias_lower and alias_lower in normalized_lower:
                canonical_name = self._normalize_entity(canonical)
                if canonical_name in SERVICE_URLS:
                    return canonical_name

        # Dynamic partial match against SERVICE_URLS keys
        for key in SERVICE_URLS.keys():
            key_lower = key.lower()
            if key_lower in normalized_lower or normalized_lower in key_lower:
                return key

        # Strong semantic fallbacks for common LLM variations
        if any(
            term in normalized_lower
            for term in [
                "ecommerce",
                "e-commerce",
                "e commerce",
                "ecom",
                "online store",
                "online order",
                "online selling",
                "shopping",
                "marketplace",
            ]
        ):
            return "E-commerce"

        if any(
            term in normalized_lower
            for term in ["website", "web development", "web design", "company site"]
        ):
            return "Website Design and Development"

        if any(term in normalized_lower for term in ["mobile app", "android", "ios"]):
            return "Mobile App Development"

        if any(
            term in normalized_lower for term in ["seo", "ranking", "search engine"]
        ):
            return "SEO Services"

        if any(
            term in normalized_lower
            for term in ["digital marketing", "lead generation", "campaign", "ads"]
        ):
            return "Digital Marketing"

        if any(
            term in normalized_lower
            for term in ["software", "crm", "erp", "portal", "dashboard", "automation"]
        ):
            return "Software Development"

        return normalized

    def _solution_category_from_query(self, query: str) -> str:
        query_lower = self._normalize_query_text(query)
        category_phrases = (
            ("Best Rated Solutions", ("best rated", "best solution", "best solutions")),
            ("Smart Solutions", ("smart solution", "smart solutions")),
            ("Top Solutions", ("top solution", "top solutions")),
            ("WOW Cloud", ("wow cloud", "cloud solution", "cloud solutions")),
            ("WOW Studio", ("wow studio", "studio solution", "design solution")),
        )

        for category, phrases in category_phrases:
            if any(phrase in query_lower for phrase in phrases):
                return category

        return ""

    def _solution_item_from_query(self, query: str) -> dict:
        query_lower = self._normalize_query_text(query)
        aliases = {
            "pos": "pos software for retail business",
            "pos software": "pos software for retail business",
            "dms": "distributor management system",
            "distributor management": "distributor management system",
            "payroll": "payroll management system",
            "bulk sms": "bulk sms",
            "whatsapp": "whatsapp marketing",
            "whatsapp marketing": "whatsapp marketing",
            "email marketing": "email marketing",
            "cyber security": "cyber security",
            "erp": "custom erp software",
            "crm": "custom crm software",
            "sales tracking": "sales team tracking",
            "sales team tracking": "sales team tracking",
            "truleads": "truleads",
            "fineye": "fineye",
            "fin eye": "fineye",
            "prodplus": "prodplus",
            "prod plus": "prodplus",
            "cloud managed": "cloud managed services",
            "managed services": "cloud managed services",
            "hosting": "cloud managed services",
            "website hosting": "cloud managed services",
            "web hosting": "cloud managed services",
            "domain hosting": "cloud managed services",
            "server hosting": "cloud infrastructure services",
            "cloud migration": "cloud integration & migration",
            "cloud integration": "cloud integration & migration",
            "cloud infrastructure": "cloud infrastructure services",
            "server setup": "cloud infrastructure services",
            "cloud setup": "cloud infrastructure services",
            "design research": "design research",
            "ui ux": "ui/ux design",
            "ui/ux": "ui/ux design",
            "brand strategy": "brand strategy",
            "ai for design": "ai first design",
            "ai for design solution": "ai first design",
            "ai design": "ai first design",
            "ai design solution": "ai first design",
            "ai first design": "ai first design",
        }

        for alias, heading_key in aliases.items():
            if alias in query_lower and heading_key in self.solution_items:
                return self.solution_items[heading_key]

        for heading_key, item in sorted(
            self.solution_items.items(), key=lambda pair: len(pair[0]), reverse=True
        ):
            normalized_heading = heading_key.replace("&", "and").replace("/", " ")
            if heading_key in query_lower or normalized_heading in query_lower:
                return item

        return {}

    def _is_solutions_overview_question(self, query: str) -> bool:
        query_lower = self._normalize_query_text(query)
        overview_words = ("what", "which", "list", "provide", "show", "tell")
        return "solution" in query_lower and any(
            word in query_lower for word in overview_words
        )

    def _is_services_overview_question(self, query: str) -> bool:
        query_lower = self._normalize_query_text(query)
        if self._mentioned_service_names(query):
            return False
        if self._industry_recommendation_profile(query):
            return False

        service_words = (
            "service",
            "services",
            "what do you do",
            "what you do",
            "what does wowinfotech do",
            "what does wow infotech do",
        )
        overview_words = (
            "which",
            "what",
            "list",
            "provide",
            "offer",
            "show",
            "tell",
            "available",
            "do you have",
        )
        return any(word in query_lower for word in service_words) and any(
            word in query_lower for word in overview_words
        )

    def _industry_recommendation_profile(self, query: str) -> dict:
        return {}

    def _industry_recommendation_response(self, query: str, session_id: str) -> dict:
        profile = self._industry_recommendation_profile(query)
        services = self._natural_join(profile.get("services", [])[:5])
        industry = profile.get("industry", "your business")
        focus = profile.get("focus", "growth and operations")
        text = f"For a {industry} company, I would suggest {services}. These can help with {focus}."
        return self._build_response(
            text=text,
            intent="service_info",
            follow_up="Which area do you want to improve first?",
            session_id=session_id,
        )

    def _service_availability_request(self, query: str) -> str:
        query_lower = self._normalize_query_text(query)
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

        mentioned = self._mentioned_service_names(query)
        if mentioned:
            return mentioned[0]

        return ""

    def _solution_category_context(self, category: str) -> tuple:
        items = self.solution_categories.get(category, [])
        context = "\n".join([f"{item['heading']}: {item['content']}" for item in items])
        matched = [
            {
                "service": category,
                "heading": item["heading"],
                "url": item.get("url") or SERVICE_URLS.get(category),
            }
            for item in items
        ]
        return context, matched

    def _solution_item_context(self, item: dict) -> tuple:
        context = (
            f"Category: {item['category']}\n"
            f"Solution: {item['heading']}\n"
            f"Details: {item['content']}"
        )
        matched = [
            {
                "service": item["category"],
                "heading": item["heading"],
                "url": item.get("url"),
            }
        ]
        return context, matched

    def _solutions_overview_context(self) -> tuple:
        category_names = list(self.solution_categories.keys())
        context_parts = []
        for category in category_names:
            category_context, _ = self._solution_category_context(category)
            context_parts.append(f"{category}:\n{category_context}")

        matched = [
            {
                "service": category,
                "heading": category,
                "url": SERVICE_URLS.get(category)
                or (
                    self.solution_categories.get(category, [{}])[0].get("category_url")
                    if self.solution_categories.get(category)
                    else None
                ),
            }
            for category in category_names
        ]
        return "\n\n".join(context_parts), matched

    def _solutions_overview_response(
        self, query: str, memory: dict, session_id: str
    ) -> dict:
        _, matched_chunks = self._solutions_overview_context()

        # Deterministic listing — the LLM writer turns this catalog context
        # into an unreadable "Category: Category:" chain, so build the
        # sentence directly from the loaded catalog instead.
        parts = []
        for category, items in self.solution_categories.items():
            item_names = [item["heading"] for item in items[:4] if item.get("heading")]
            if item_names:
                parts.append(f"{category} like {self._natural_join(item_names)}")
            else:
                parts.append(category)
        text = "Our software solutions include " + "; ".join(parts) + "."

        url = SERVICE_URLS.get("Top Solutions")
        self._remember_page_link(memory, "Software Solutions", url)
        return self._build_response(
            text=self._with_more_details_link(text, url),
            intent="services_overview",
            entity={"name": "Software Solutions"},
            matched_chunks=matched_chunks,
            follow_up="Would you like Best Rated, Smart, Top, Cloud, or Studio solutions?",
            session_id=session_id,
        )

    def _write_solution_answer(
        self,
        query: str,
        context: str,
        entity_name: str,
        memory: dict,
    ) -> str:
        return self.writer.write(
            query=query,
            intent="service_info",
            context=context,
            entity_name=entity_name,
            memory=memory,
        )

    def _write_services_overview_answer(self, query: str) -> str:
        groups = getattr(self, "service_overview_groups", {})
        what_we_do = [item.get("service") for item in groups.get("what_we_do", [])]
        ai_lab = [item.get("service") for item in groups.get("ai_lab", [])]
        solutions = list(self.solution_categories.keys())

        parts = []
        if what_we_do:
            parts.append(f"provides {self._natural_join(what_we_do)}")
        if ai_lab:
            parts.append(f"AI Lab services like {self._natural_join(ai_lab)}")
        if solutions:
            parts.append(f"solutions such as {self._natural_join(solutions)}")

        if not parts:
            services = [item.get("service") for item in self.service_overview_matched]
            return f"WOWinfotech provides {self._natural_join(services)}."

        return "WOWinfotech " + "; ".join(parts) + "."

    def _mentioned_service_names(self, query: str) -> list:
        query_lower = self._normalize_query_text(query)
        service_names = list(SERVICE_URLS.keys())
        alias_items = sorted(
            ENTITY_ALIASES.items(), key=lambda item: len(item[0]), reverse=True
        )
        mentioned = []

        for alias, canonical in alias_items:
            if alias in query_lower and canonical not in mentioned:
                mentioned.append(canonical)

        for service in service_names:
            if service.lower() in query_lower and service not in mentioned:
                mentioned.append(service)

        return mentioned

    def _project_service_request(self, query: str) -> str:
        query_lower = self._normalize_query_text(query)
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

        mentioned = self._mentioned_service_names(query)
        if mentioned:
            return mentioned[0]

        return ""
