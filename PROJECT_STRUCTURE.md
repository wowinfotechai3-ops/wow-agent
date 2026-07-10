# WIA — Project Structure (which file does what)

A quick map of the whole project. Each line = one file + what's inside it.
For deeper detail see `PROJECT_DOCUMENTATION.md`.

```
WOW-AGENT/
│
├── main.py                     FastAPI app · loads ChatService once · /chat endpoint · mounts voice + static
├── .env                        GROQ_API_KEY and settings
├── requirements.txt            Python dependencies
├── PROJECT_DOCUMENTATION.md    Full project docs (flow, features, how-to)
├── PROJECT_STRUCTURE.md        This file — file map
├── TESTING_FLOW.md             Manual test checklist (95+ cases)
│
├── data/
│   └── leads.json              OUTPUT · captured consultation leads (auto-appended)
│
├── static/
│   └── wia_test.html           Frontend test panel · hands-free mic (VAD, barge-in), chat UI, links, redirects
│
└── app/
    ├── routes/
    │   └── voice.py            Voice endpoints: /voice/chat (audio→STT→chat→TTS), /voice/chat/text
    │
    └── services/
        │
        ├── chat_service.py     THE BRAIN · __init__ + ask() pipeline (decides which stage handles a message)
        │
        ├── chat/               ── conversation logic ──
        │   ├── chat_shared.py          Shared imports + constants (SERVICE_URLS, LOCATION markers, SERVICES_DIR)
        │   ├── business_flow.py         Business-requirement analysis + grounded sales answer (+ link, consultation)
        │   ├── consultation_flow.py     Lead pause/resume + classify message during an active form
        │   ├── navigation.py            Page catalog build + "open X page" target lookup
        │   ├── normalizer.py            Text normalize, entity aliases, WIA speech-variant fix, list join
        │   │
        │   └── mixins/          ── ChatService split into topical pieces (self intact) ──
        │       ├── response_mixin.py        _build_response, text cleanup, RAG/FAQ glue, business wrappers
        │       ├── llm_intent_mixin.py      Master LLM intent: detect + dispatch (first classifier)
        │       ├── routed_intent_mixin.py   Final router fallback: dispatch remaining intents
        │       ├── company_facts_mixin.py   Founder/CEO/team/GST/address answers + fact mode + RAG probe
        │       ├── catalog_mixin.py         Loads service/solution catalogs · "which services/solutions" answers
        │       ├── page_link_mixin.py       Correct page link picker + location matching + redirect
        │       ├── lead_dialog_mixin.py     Consultation form dialog (submit/confirm/cancel/interrupt/pause)
        │       ├── planner_mixin.py         Multi-intent ("services AND charges") splitter
        │       ├── greeting_mixin.py        Greeting/farewell + sales follow-up + continue after yes/ok
        │       └── user_memory_mixin.py     Remember + recall the user's name
        │
        ├── llm/                ── language model ──
        │   ├── groq_service.py          Groq API wrapper · generate() reply · classify() intent/JSON
        │   └── response_writer.py       RAG context → short spoken answer · limit_voice_response()
        │
        ├── nlu/                ── intent understanding ──
        │   ├── intent_service.py        Master intent classifier (LLM prompt)
        │   └── router_service.py        Fallback router classifier (LLM prompt)
        │
        ├── rag_service.py               General RAG over all JSON data (token/phrase/fuzzy + stemming)
        ├── faq_rag_service.py           Semantic RAG for FAQ.json only (SentenceTransformer + ChromaDB)
        │
        ├── lead/
        │   └── lead_service.py          Consultation form: questions, validation, confirm+correct, saves lead
        │
        ├── memory/
        │   └── memory_service.py        In-process session memory (history, entity, lead state) · no persistence
        │
        ├── voice/              ── speech ──
        │   ├── stt_service.py           Speech → text (external API)
        │   └── tts_service.py           Text → speech (external API) + pronunciation fixes
        │
        ├── follow_up/
        │   └── follow_up_service.py     Follow-up message helper
        │
        ├── utils/
        │   └── time_utils.py            Time-of-day period + greeting correction
        │
        ├── config/
        │   └── chat_config.py           Central config: SERVICE_URLS, COMPANY_CONTEXT, CONTACT_*, word sets
        │
        └── data/               ── RAG source content (edit to change what WIA knows) ──
            ├── FAQ.json                     ~40 FAQ pages (semantic RAG)
            ├── portfolio/portfolio.json     Company facts: founder, CEO, stats, team, presence
            ├── what_we_do/                  Core services: ai_development, digital_marketing,
            │                                mobile_app, seo, software_development, website (.json)
            ├── solutions/                   Products: best_rated, smart_solutions, top_solutions,
            │                                wow_cloud, wow_studio (.json)
            ├── ai_lab/                      llm, speech_to_text, text_to_speech, speech_to_speech (.json)
            ├── office_locations/            location_pages.json (UK, Dubai, Mumbai, Pune, Delhi, Bangalore)
            └── who_we_help/                 who_we_help.json (industries served)
```

## Sizes (rough)
| Area | Files | Notes |
|---|---|---|
| `chat_service.py` | 1 | ~760 lines (was ~5,200) — only `__init__` + `ask()` |
| `chat/mixins/` | 10 | the logic, ~150–670 lines each |
| `chat/` flow modules | 4 | business, consultation, navigation, normalizer |
| `services/*` | 12 | LLM, NLU, RAG, lead, memory, voice, utils, config |
| `data/*.json` | 21 | the knowledge WIA answers from |
| frontend | 1 | `static/wia_test.html` |

## The one rule to remember
**`chat_service.py → ask()` is the map.** It reads top-to-bottom and returns at the
first stage that handles the message. Everything else is a helper it calls.
```
