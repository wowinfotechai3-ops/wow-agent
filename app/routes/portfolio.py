import json
import os
import re
from functools import lru_cache

from fastapi import APIRouter, HTTPException

router = APIRouter()

_PORTFOLIO_PATH = os.path.join(
    os.path.dirname(__file__), "..", "services", "data", "portfolio", "portfolio.json"
)


def _extract_items(content: str) -> list:
    match = re.search(r"(?:for|including)\s+(.+)\.\s*$", content or "")
    if not match:
        return []
    return [name.strip() for name in match.group(1).split(",") if name.strip()]


def _build_portfolio() -> dict:
    with open(_PORTFOLIO_PATH, "r", encoding="utf-8") as f:
        pages = json.load(f)

    page = next((p for p in pages if p.get("slug") == "portfolio"), None)
    if page is None:
        raise HTTPException(status_code=404, detail="Portfolio data not found")

    result = {
        "title": page.get("title"),
        "url": page.get("url"),
        "stats": {},
        "categories": [],
        "industries": [],
        "products": [],
    }

    for chunk in page.get("chunks", []):
        chunk_type = chunk.get("type")
        facts = chunk.get("facts") or {}

        if chunk_type == "service_list":
            result["categories"].append(
                {
                    "key": facts.get("category"),
                    "heading": chunk.get("heading"),
                    "items": _extract_items(chunk.get("content")),
                }
            )
        elif chunk_type == "metrics":
            result["stats"].update(facts)
        elif chunk_type == "knowledge" and facts.get("industries"):
            result["industries"] = facts["industries"]
        elif chunk_type == "product":
            result["products"].append(
                {
                    "name": facts.get("product_name") or chunk.get("heading"),
                    "category": facts.get("product_category"),
                    "description": chunk.get("content"),
                    "features": facts.get("features", []),
                    "url": chunk.get("url"),
                }
            )

    return result


@lru_cache()
def get_portfolio() -> dict:
    return _build_portfolio()


@router.get("/api/portfolio")
def portfolio_endpoint():
    return get_portfolio()
