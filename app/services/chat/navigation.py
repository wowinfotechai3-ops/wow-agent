import re
from urllib.parse import unquote, urlparse


def normalize_page_text(text: str) -> str:
    text = unquote(str(text or "")).lower()
    text = text.replace("&", " and ")
    text = re.sub(r"https?://[^/]+/", "", text)
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def url_slug_alias(url: str) -> str:
    path = unquote(urlparse(url or "").path).strip("/")
    if not path:
        return ""
    return path.split("/")[-1]


def page_aliases(title: str, url: str = "", slug: str = "") -> set:
    aliases = {title, slug, url_slug_alias(url)}
    normalized = {normalize_page_text(alias) for alias in aliases if alias}
    return {alias for alias in normalized if alias}


def add_page_catalog_entry(
    catalog: list,
    title: str,
    url: str,
    category: str = "",
    slug: str = "",
):
    title = (title or "").strip()
    url = (url or "").strip()
    if not title or not url:
        return

    aliases = page_aliases(title=title, url=url, slug=slug)
    if not aliases:
        return

    catalog.append(
        {
            "title": title,
            "url": url,
            "category": category,
            "aliases": aliases,
        }
    )


def is_contextual_navigation(query: str) -> bool:
    query_lower = str(query or "").lower().strip()
    phrases = (
        "open it",
        "open that",
        "open that page",
        "open above page",
        "open the above page",
        "redirect me to that page",
        "redirect me to above page",
        "redirect me to the above page",
        "redirect me to above",
        "redirect me there",
        "redirect to that page",
        "redirect to above page",
        "redirect to the above page",
        "direct me to that page",
        "direct me to above page",
        "direct me there",
        "navigate there",
        "go to that page",
        "go to above page",
        "take me there",
        "show that page",
        "show above page",
        "that page",
        "above page",
    )
    return any(phrase in query_lower for phrase in phrases)


def navigation_lookup_text(query: str) -> str:
    text = normalize_page_text(query)
    stop_words = {
        "open",
        "navigate",
        "direct",
        "redirect",
        "me",
        "to",
        "take",
        "go",
        "show",
        "view",
        "page",
        "section",
        "website",
        "link",
        "please",
        "given",
        "fiven",
        "above",
    }
    words = [word for word in text.split() if word not in stop_words]
    return " ".join(words)


def page_target_from_query(query: str, page_catalog: list) -> dict:
    lookup = navigation_lookup_text(query)
    if not lookup:
        return {}

    best_match = {}
    best_score = 0

    for page in page_catalog:
        for alias in page.get("aliases", set()):
            score = 0
            if lookup == alias:
                score = 100 + len(alias)
            elif lookup in alias and len(lookup) >= 4:
                score = 60 + len(lookup)
            elif alias in lookup and len(alias) >= 4:
                score = 50 + len(alias)

            if score > best_score:
                best_score = score
                best_match = page

    return best_match if best_score >= 50 else {}
