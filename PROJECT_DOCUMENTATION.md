# WIA — WOW Infotech AI Voice Assistant · Project Documentation

WIA is a **voice + text AI  assistant** for WOWinfotech. It answers questions
about the company and its services, guides users to the right website pages
(navigation/redirects), and captures **consultation leads**. It is closed-domain:
it only talks about WOWinfotech and real business/project requirements.

- **Backend:** FastAPI (Python)
- **LLM:** Groq API (`llama-3.1-8b-instant`) — cloud, no GPU needed
- **Voice:** external STT + TTS services; browser-side mic with VAD + barge-in
- **Retrieval:** two RAG paths (see §RAG)
- **Frontend (test panel):** `static/wia_test.html`

---

## 1. How to run

```bash
# from d:\WOW-AGENT
agent\Scripts\activate            # the project virtualenv
uvicorn main:app --reload         # --reload = auto-restart on code change
```
Then open `http://localhost:8000/static/wia_test.html`.
Requires `GROQ_API_KEY` in `.env`. The embedding model loads once at startup
(a few seconds).

---

## 2. Request flow (what happens on each message)

```
User (voice/text)
  → app/routes/voice.py         (/voice/chat, /voice/chat/text)  OR  main.py (/chat)
  → STT (if voice)              app/services/voice/stt_service.py
  → ChatService.ask()           app/services/chat_service.py   ← the brain
       deterministic checks → LLM intent → business analyzer → RAG → router fallback
  → response {reply, follow_up, link, action, audio}
  → TTS (voice)                 app/services/voice/tts_service.py
  → frontend shows reply + link, plays audio, opens redirects in a new tab
```

`ChatService.ask()` tries stages in order and returns at the first match:
lead-form handling → out-of-scope fast path → location questions → info+redirect
combo → deterministic business requirement → multi-intent planner → **master LLM
intent** → business analyzer → RAG scope probe → fact mode → short follow-ups
(yes/no/thanks) → navigation → **LLM router** (final fallback dispatch).

---

## 3. File-by-file guide

### Entry points
| File | What it does |
|---|---|
| `main.py` | FastAPI app, lifespan-loads one shared `ChatService`, `/chat` endpoint, mounts voice router + `/static`. |
| `app/routes/voice.py` | Voice endpoints: `/voice/chat` (audio → STT → chat → TTS) and `/voice/chat/text` (text → chat → TTS). Handles the greeting and STT-failure fallbacks. |

### The brain — ChatService (split into mixins)
`chat_service.py` was ~5,200 lines; it is now **~760 lines** (only `__init__` +
`ask()` pipeline). All the logic lives in topical **mixin classes** that
`ChatService` inherits. `self` works normally across mixins (Python MRO).

| File | Owns |
|---|---|
| `app/services/chat_service.py` | Startup wiring + the `ask()` pipeline (the router of everything). |
| `app/services/chat/chat_shared.py` | Shared imports + constants (`SERVICE_URLS`, `LOCATION_URL_MARKERS`, out-of-scope pattern, `SERVICES_DIR`). Avoids circular imports. |
| `chat/mixins/response_mixin.py` | `_build_response` (voice-length limit + splits the page link into a separate `link` field), text cleanup, RAG/FAQ search glue, grounded voice response, business-flow wrappers, small intent detectors. |
| `chat/mixins/llm_intent_mixin.py` | Master LLM intent: detect + dispatch (greeting, company/contact info, services overview, consult, navigate, business query, service info/FAQ). |
| `chat/mixins/routed_intent_mixin.py` | Final fallback stage after the LLM **router** classifies — dispatches every remaining intent. |
| `chat/mixins/company_facts_mixin.py` | Deterministic company answers (founder/CEO/team/GST/address/contact) from `portfolio.json`, fact-mode, and the RAG scope probe that rescues company questions. |
| `chat/mixins/catalog_mixin.py` | Loads solutions / what-we-do / page catalogs at startup; "which services/solutions" answers; service-name resolution; solution item/category detection. |
| `chat/mixins/page_link_mixin.py` | Picks the correct page **link** for an answer, location-page matching (UK/Dubai/…), navigation-word detection, answer-then-redirect. |
| `chat/mixins/lead_dialog_mixin.py` | Consultation form: active-form handling (submit/confirm/cancel/interrupt/pause), short yes/no/ok replies, starting/resuming a lead. |
| `chat/mixins/planner_mixin.py` | Multi-intent: split "what services AND what are your charges" into tasks, answer each part. |
| `chat/mixins/greeting_mixin.py` | Time-of-day greeting, farewell, sales-nudge follow-up, continue-thread after "yes/ok". |
| `chat/mixins/user_memory_mixin.py` | Remember the user's name; answer "do you know my name?". |

### Supporting flow modules (used by the mixins, `function(service, ...)` style)
| File | What it does |
|---|---|
| `chat/business_flow.py` | Business-query analysis + grounded answer for real requirements ("I need X, how long, demo?") — decomposes compound asks, always attaches the service link, steers toward consultation. |
| `chat/consultation_flow.py` | Lead pause/resume, classify a message during an active form (field answer vs interruption vs cancel). |
| `chat/navigation.py` | Page catalog building + page-target lookup from a query. |
| `chat/normalizer.py` | Query text normalization, entity-alias resolution, WIA speech-variant fix ("Maya"→WIA), natural list joining. |

### Services (LLM, voice, RAG, lead, memory)
| File | What it does |
|---|---|
| `services/llm/groq_service.py` | Groq API wrapper: `generate()` (grounded reply) and `classify()` (intent/JSON tasks). |
| `services/llm/response_writer.py` | Turns RAG context into a short spoken answer; `limit_voice_response()` caps length. |
| `services/nlu/intent_service.py` | Master intent classifier (LLM prompt) — first pass in `ask()`. |
| `services/nlu/router_service.py` | Second/router classifier (LLM prompt) — fallback dispatch. |
| `services/rag_service.py` | In-house lightweight retrieval over all JSON data (token/phrase/fuzzy scoring, light stemming). Handles both `sections`/`chunks` and `content`/`fact` shapes. |
| `services/faq_rag_service.py` | **Real semantic** RAG for FAQ.json only (SentenceTransformer `all-MiniLM-L6-v2` + ChromaDB). Paraphrased FAQs match here. |
| `services/lead/lead_service.py` | The consultation form: questions, voice-friendly validation (email/phone), confirmation & correction step, refusal persuasion, saves to `data/leads.json`. |
| `services/memory/memory_service.py` | In-process per-session memory (history, current entity, last follow-up, lead state). **No persistence — restart clears it.** |
| `services/voice/stt_service.py` | Speech-to-text (external API). |
| `services/voice/tts_service.py` | Text-to-speech (external API) + pronunciation fixes (WIA, WOW Infotech, names). |
| `services/utils/time_utils.py` | Time-of-day period + greeting correction ("good morning" said at night). |
| `services/follow_up/follow_up_service.py` | Follow-up message helper. |
| `services/config/chat_config.py` | Central config: `SERVICE_URLS`, `COMPANY_CONTEXT`, `CONTACT_*`, `ENTITY_ALIASES`, confirmation word sets, out-of-scope terms. |

### Data (RAG source content — edit these to change what WIA knows)
| Path | Content |
|---|---|
| `data/FAQ.json` | ~40 FAQ pages (semantic RAG). |
| `data/portfolio/portfolio.json` | Company facts: founder, CEO, stats, team, presence. |
| `data/what_we_do/*.json` | Core services (AI, software, mobile, website, SEO, digital marketing). |
| `data/solutions/*.json` | Solution products (POS, DMS, ERP, CRM, Cloud, Studio…). |
| `data/ai_lab/*.json` | AI Lab (STT, TTS, S2S, LLM). |
| `data/office_locations/location_pages.json` | City/country pages (UK, Dubai, Mumbai, Pune, Delhi, Bangalore). |
| `data/who_we_help/who_we_help.json` | Industries served. |
| `data/leads.json` | **Captured consultation leads** (output — auto-appended). |

### Frontend
| File | What it does |
|---|---|
| `static/wia_test.html` | Test panel (orange/black/white theme). Hands-free always-on mic with adaptive VAD, single-word capture, **barge-in** (talk over WIA to interrupt), auto-stop on silence, links shown separately, redirects open in a new tab. |

---

## 4. Key features & where they live

- **Lead capture** (biggest scope): `lead_dialog_mixin.py` + `lead_service.py` + `consultation_flow.py`. Flow: offer → yes/ok → name → surname → email → phone → **review & confirm** → submit. Requirement auto-filled from the chat. Refusals are persuaded, not cancelled; any field is correctable at confirm.
- **Navigation / redirect:** `page_link_mixin.py` + `navigation.py`. "open X" / "redirect me to that page" → `action.redirect`.
- **Answer + link:** every service answer returns a separate `link` field (TTS never reads the URL).
- **Location questions:** deterministic, only links a location page the user actually named.
- **Out-of-scope:** cheap keyword fast-path (word-boundary) + LLM classification; company questions rescued via fact lookup / RAG probe.
- **Voice UX:** `wia_test.html` — barge-in, adaptive noise floor, single-word detection, auto-listen loop.

---

## 5. Known limitations / TODO
- **MemoryService is in-process** — a server restart loses in-progress leads, names, and history. Add persistence (DB/Redis) for production.
- **Data fixes pending (need real values):** `faq-cyber-security` FAQ content is wrong (cloud text); the LLM FAQ has a stray speech-to-text question; project-count and team-size numbers differ between `portfolio.json` and `location_pages.json`; Dubai/Bangalore/Pune addresses are placeholders.
- **Method-level docstrings** are not yet uniform across all mixins (class-level docs are done).
- Small Groq model occasionally varies — deterministic guards cover the critical paths (facts, links, lead flow).

---

## 6. Quick "where do I change…?"
| I want to change… | Edit |
|---|---|
| A service/FAQ answer's content | the relevant `data/*.json` |
| A page URL / company context / word lists | `config/chat_config.py` |
| How a greeting / farewell sounds | `chat/mixins/greeting_mixin.py` |
| Lead form questions / validation / confirm step | `lead/lead_service.py` |
| Company fact answers (CEO, team, address) | `chat/mixins/company_facts_mixin.py` + `data/portfolio/portfolio.json` |
| Which link an answer gets | `chat/mixins/page_link_mixin.py` |
| Pronunciation of a name/word | `voice/tts_service.py` |
| Voice mic behaviour (VAD, barge-in, UI) | `static/wia_test.html` |
| The overall decision order | `chat_service.py` → `ask()` |
