import re

from app.services.config.chat_config import ENTITY_ALIASES


WIA_NAME_VARIANTS = {
    "mia",
    "maya",
    "leah",
    "lia",
    "via",
    "wiya",
    "weya",
    "wea",
    "wiaa",
    "w i a",
    "w.i.a",
    "w i a.",
}

QUERY_REPLACEMENTS = {
    "solutiones": "solutions",
    "solution's": "solutions",
    "solutons": "solutions",
    "soltions": "solutions",
    "sco services": "seo services",
    "sco service": "seo service",
    "reeseo": "seo",
    "aco services": "seo services",
    "aco service": "seo service",
    "wav agent": "wow agent",
    "wia agent": "wow agent",
    "rediret": "redirect",
    "pagfe": "page",
    "concentration": "consultation",
    "concentrate": "consultation",
}


def normalize_query_text(query: str) -> str:
    query_lower = str(query or "").lower().strip()

    for variant in sorted(WIA_NAME_VARIANTS, key=len, reverse=True):
        pattern = rf"(?<![a-z0-9]){re.escape(variant)}(?![a-z0-9])"
        query_lower = re.sub(pattern, "wia", query_lower)

    for wrong, correct in QUERY_REPLACEMENTS.items():
        query_lower = query_lower.replace(wrong, correct)

    return query_lower


def normalize_entity(name: str) -> str:
    if not name:
        return name
    name_lower = str(name).lower().strip()
    normalized = normalize_query_text(name_lower)
    return ENTITY_ALIASES.get(normalized) or ENTITY_ALIASES.get(name_lower, name)


def natural_join(items: list) -> str:
    items = [str(item).strip() for item in items if str(item or "").strip()]
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + f", and {items[-1]}"
