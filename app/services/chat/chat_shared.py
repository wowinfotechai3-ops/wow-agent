"""
Shared imports, constants, and helpers for ChatService and its mixins.

ChatService is split across topical mixin classes (see app/services/chat/
mixins/). Every mixin and chat_service.py imports from here so all module-
level names (SERVICE_URLS, LOCATION_URL_MARKERS, the out-of-scope pattern,
delegated flow modules, etc.) are available everywhere without duplication
and without importing chat_service.py (which would be circular).
"""

import json
import os
import random
import re
from datetime import datetime
from difflib import SequenceMatcher

from app.services.rag_service import RAGService
from app.services.faq_rag_service import FAQRAGService
from app.services.llm.groq_service import GroqService
from app.services.llm.response_writer import ResponseWriter, limit_voice_response
from app.services.nlu.router_service import RouterService
from app.services.nlu.intent_service import IntentService
from app.services.memory.memory_service import MemoryService
from app.services.lead.lead_service import LeadService
from app.services.utils.time_utils import correct_greeting
from app.services.config.chat_config import (
    COMPANY_CONTEXT,
    CONFIRMATION_ACK_WORDS,
    CONFIRMATION_NO_WORDS,
    CONFIRMATION_THANKS_WORDS,
    CONFIRMATION_YES_WORDS,
    CONTACT_LINE,
    ENTITY_ALIASES,
    FACT_QUESTION_TERMS,
    FACT_RAG_MAX_DISTANCE,
    OUT_OF_SCOPE_TERMS,
    SERVICE_URLS,
    UNKNOWN_NAVIGATION_TERMS,
    VOICE_CONTROL_TERMS,
)
from app.services.chat import business_flow, consultation_flow, navigation
from app.services.chat.normalizer import (
    natural_join,
    normalize_entity,
    normalize_query_text,
)

DEBUG = True

# Absolute path to app/services/, so data loaders keep working after methods
# moved out of chat_service.py into mixin files (where __file__ differs).
SERVICES_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Word-boundary match so short substrings like "sing"/"song" in OUT_OF_SCOPE_TERMS
# don't false-positive inside unrelated words (e.g. "using" contains "sing").
OUT_OF_SCOPE_PATTERN = re.compile(
    r"\b(?:" + "|".join(re.escape(term) for term in OUT_OF_SCOPE_TERMS) + r")\b"
)
# Backward-compatible alias — existing method bodies reference the underscore name.
_OUT_OF_SCOPE_PATTERN = OUT_OF_SCOPE_PATTERN

# URL markers identifying location-specific service pages (UK, Dubai, ...).
LOCATION_URL_MARKERS = (
    "software-development-services-in-",
    "software-development-company-in-",
    "software-company-in-",
)
