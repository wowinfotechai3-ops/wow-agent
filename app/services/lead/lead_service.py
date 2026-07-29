import json
import os
import re
import threading
from datetime import datetime

# One lock guards every write to leads.json, so two consultation forms
# submitted at the same moment can't overwrite each other (lost lead).
_LEADS_LOCK = threading.Lock()


class LeadService:

    def __init__(self, requirement_validator=None):
        self.leads_file = "data/leads.json"
        self.requirement_validator = requirement_validator
        os.makedirs("data", exist_ok=True)

        # "description" is NOT asked as a form question — the user already
        # described their problem in the chat; it is auto-filled from session
        # memory when the form starts (see start()).
        self.steps = ["first_name", "last_name", "email", "phone"]

        self.questions = {
            "first_name": "What is your first name?",
            "last_name": "What is your last name?",
            "email": "What is your email address?",
            "phone": "What is your phone number?",
            "description": "Please describe your requirement briefly.",
        }

        self.error_messages = {
            "first_name": "Please share a valid first name.",
            "last_name": "Please share a valid last name.",
            "email": "Please share a valid email address.",
            "phone": "Please share a valid 10 digit phone number.",
            "description": "Please describe a real business or project requirement.",
        }

        self.INVALID_NAMES = {
            "hello",
            "hi",
            "hey",
            "yes",
            "no",
            "ok",
            "okay",
            "sure",
            "test",
            "user",
            "name",
            "none",
            "null",
            "na",
            "n/a",
            "unknown",
            "first",
            "last",
            "surname",
            "email",
            "phone",
            "number",
        }

        # Bare negatives are ambiguous mid-form (could just be a terse answer to
        # something WIA said) and must NOT cancel the lead outright — see
        # is_cancel_request/handle_step, which ask for confirmation instead.
        self.BARE_NEGATIVES = ["no", "nope", "nah"]

        # Explicit/strong cancel language only. Matched with word boundaries so
        # "end"/"abort" don't false-positive inside words like "attend"/"aboard".
        self.EXIT_PHRASES = [
            "i dont want",
            "i don't want",
            "cancel",
            "stop",
            "exit",
            "quit",
            "no thanks",
            "not interested",
            "skip",
            "i want to stop",
            "end",
            "abort",
            "forget it",
            "never mind",
        ]
        self._exit_phrase_pattern = re.compile(
            r"\b(?:" + "|".join(re.escape(p) for p in self.EXIT_PHRASES) + r")\b"
        )

        self.REQUIREMENT_ACTION_TERMS = {
            "need",
            "want",
            "build",
            "buld",
            "create",
            "develop",
            "design",
            "make",
            "improve",
            "upgrade",
            "redesign",
            "update",
            "automate",
            "integrate",
            "launch",
            "require",
            "looking",
            "planning",
        }

        self.REQUIREMENT_SERVICE_TERMS = {
            "website",
            "websites",
            "web site",
            "mobile app",
            "mob app",
            "application",
            "aapplication",
            "app",
            "software",
            "crm",
            "erp",
            "seo",
            "digital marketing",
            "marketing",
            "ecommerce",
            "e-commerce",
            "ecom",
            "portal",
            "dashboard",
            "ai",
            "chatbot",
            "automation",
            "pos",
            "lead",
            "leads",
            "business",
            "company",
            "voice bot",
            "voicebot",
            "chat bot",
            "agent",
        }

        self.DIGIT_WORDS = {
            "zero": "0",
            "oh": "0",
            "o": "0",
            "one": "1",
            "won": "1",
            "two": "2",
            "to": "2",
            "too": "2",
            "three": "3",
            "tree": "3",
            "four": "4",
            "for": "4",
            "fore": "4",
            "five": "5",
            "six": "6",
            "seven": "7",
            "eight": "8",
            "ate": "8",
            "nine": "9",
        }

    def _requirement_from_memory(self, memory: dict) -> str:
        """
        Auto-fill the lead's requirement from what the user already said in
        this session, instead of asking them to repeat it in the form.
        """
        requirement = str(memory.get("last_business_query") or "").strip()
        if requirement:
            return requirement

        skip_phrases = (
            "consult",
            "book",
            "form",
            "yes",
            "ok",
            "okay",
            "sure",
            "hi",
            "hello",
        )
        for item in reversed(memory.get("history", []) or []):
            if item.get("role") != "user":
                continue
            text = str(item.get("text") or "").strip()
            if len(text.split()) >= 4 and not any(
                phrase in text.lower() for phrase in skip_phrases
            ):
                return text

        return "Shared during the chat conversation."

    def start(self, memory: dict) -> str:
        memory["lead"] = {
            "active": True,
            "step": 0,
            "data": {"description": self._requirement_from_memory(memory)},
        }
        return self.questions["first_name"]

    def current_step(self, memory: dict) -> str:
        lead = memory.get("lead", {})
        step_index = lead.get("step", 0)
        if step_index < 0 or step_index >= len(self.steps):
            return self.steps[0]
        return self.steps[step_index]

    def cancel(self, memory: dict) -> dict:
        memory["lead"] = {"active": False}
        return {
            "reply": "No problem. The consultation form has been cancelled.",
            "intent": "conversation",
            "action": None,
            "follow_up": "How can I help you with WOWinfotech services?",
            "entity": None,
            "matched_chunks": [],
            "input_mode": "voice_or_text",
        }

    def _clean_basic(self, value: str) -> str:
        value = str(value or "").strip()
        value = re.sub(r"\s+", " ", value)
        value = re.sub(r"^[\"'`]+|[\"'`.,!?;:]+$", "", value).strip()
        return value

    def _title_name(self, value: str) -> str:
        value = self._clean_basic(value)
        return " ".join(part.capitalize() for part in value.split())

    def normalize_name(self, value: str) -> str:
        value = self._clean_basic(value)
        patterns = [
            r"^my\s+self\s+(.+)$",
            r"^myself\s+(.+)$",
            r"^my\s+name\s+is\s+(.+)$",
            r"^my\s+name\s+(.+)$",
            r"^my\s+first\s+name\s+is\s+(.+)$",
            r"^first\s+name\s+is\s+(.+)$",
            r"^first\s+name\s+(.+)$",
            r"^my\s+last\s+name\s+is\s+(.+)$",
            r"^last\s+name\s+is\s+(.+)$",
            r"^last\s+name\s+(.+)$",
            r"^my\s+surname\s+is\s+(.+)$",
            r"^surname\s+is\s+(.+)$",
            r"^surname\s+(.+)$",
            r"^call\s+me\s+(.+)$",
            r"^you\s+can\s+call\s+me\s+(.+)$",
            r"^i\s+am\s+(.+)$",
            r"^i'm\s+(.+)$",
            r"^this\s+is\s+(.+)$",
            r"^it\s+is\s+(.+)$",
            r"^it's\s+(.+)$",
        ]
        for pattern in patterns:
            match = re.match(pattern, value, flags=re.IGNORECASE)
            if match:
                candidate = self._clean_basic(match.group(1))
                if candidate:
                    return self._title_name(candidate)
        return self._title_name(value)

    def normalize_voice_email(self, value: str) -> str:
        value = str(value or "").lower().strip()
        value = re.sub(r"\s+", " ", value)

        prefix_patterns = [
            r"^my\s+email\s+address\s+is\s+(.+)$",
            r"^my\s+email\s+is\s+(.+)$",
            r"^my\s+email\s+(.+)$",
            r"^email\s+address\s+is\s+(.+)$",
            r"^email\s+is\s+(.+)$",
            r"^email\s+(.+)$",
            r"^my\s+mail\s+id\s+is\s+(.+)$",
            r"^my\s+mail\s+is\s+(.+)$",
            r"^my\s+mail\s+(.+)$",
            r"^mail\s+id\s+is\s+(.+)$",
            r"^mail\s+is\s+(.+)$",
            r"^mail\s+(.+)$",
            r"^my\s+gmail\s+is\s+(.+)$",
            r"^my\s+gmail\s+(.+)$",
            r"^gmail\s+is\s+(.+)$",
            r"^gmail\s+(.+)$",
            r"^it\s+is\s+(.+)$",
            r"^it's\s+(.+)$",
        ]
        for pattern in prefix_patterns:
            match = re.match(pattern, value, flags=re.IGNORECASE)
            if match:
                value = match.group(1).strip()
                break

        replacements = [
            (" at the rate ", "@"),
            (" at rate ", "@"),
            (" at symbol ", "@"),
            (" at sign ", "@"),
            (" at ", "@"),
            (" dot com", ".com"),
            (" dot in", ".in"),
            (" dot net", ".net"),
            (" dot org", ".org"),
            (" dot co dot in", ".co.in"),
            (" dot co in", ".co.in"),
            (" dot ", "."),
            (" point ", "."),
            (" underscore ", "_"),
            (" under score ", "_"),
            (" dash ", "-"),
            (" hyphen ", "-"),
            (" minus ", "-"),
            (" plus ", "+"),
        ]
        value = f" {value} "
        for old, new in replacements:
            value = value.replace(old, new)

        tokens = value.split()
        converted = [self.DIGIT_WORDS.get(token, token) for token in tokens]
        value = "".join(converted)

        value = value.replace(" ", "")
        value = value.strip(".,;:'\"<>[]()")
        value = value.replace("@gmailcom", "@gmail.com")
        value = value.replace("@yahoocom", "@yahoo.com")
        value = value.replace("@outlookcom", "@outlook.com")
        value = value.replace("@hotmailcom", "@hotmail.com")
        return value

    def normalize_email(self, value: str) -> str:
        return self.normalize_voice_email(value)

    def normalize_voice_phone(self, value: str) -> str:
        value = str(value or "").lower().strip()
        value = value.replace(",", " ")
        value = re.sub(r"[^a-zA-Z0-9\s]", " ", value)
        value = re.sub(r"\s+", " ", value)

        prefix_patterns = [
            r"^my\s+phone\s+number\s+is\s+(.+)$",
            r"^my\s+mobile\s+number\s+is\s+(.+)$",
            r"^my\s+contact\s+number\s+is\s+(.+)$",
            r"^phone\s+number\s+is\s+(.+)$",
            r"^mobile\s+number\s+is\s+(.+)$",
            r"^number\s+is\s+(.+)$",
            r"^it\s+is\s+(.+)$",
            r"^it's\s+(.+)$",
        ]
        for pattern in prefix_patterns:
            match = re.match(pattern, value, flags=re.IGNORECASE)
            if match:
                value = match.group(1).strip()
                break

        multiplier = {"double": 2, "triple": 3}
        tokens = re.findall(r"[a-zA-Z]+|\d+", value)
        digits = []
        repeat_count = 1

        for token in tokens:
            token = token.lower()
            if token in multiplier:
                repeat_count = multiplier[token]
                continue
            if token.isdigit():
                for ch in token:
                    digits.extend([ch] * repeat_count)
                repeat_count = 1
                continue
            if token in self.DIGIT_WORDS:
                digits.extend([self.DIGIT_WORDS[token]] * repeat_count)
                repeat_count = 1
        if digits:
            return "".join(digits)
        return re.sub(r"\D", "", value)

    def extract_name_slots(self, value: str) -> dict:
        text = str(value or "").lower().strip()
        result = {}

        full_name_patterns = [
            r"\bmy\s+name\s+is\s+([a-zA-Z]+)\s+([a-zA-Z]+)\b",
            r"\bmyself\s+([a-zA-Z]+)\s+([a-zA-Z]+)\b",
            r"\bi\s+am\s+([a-zA-Z]+)\s+([a-zA-Z]+)\b",
            r"\bi'm\s+([a-zA-Z]+)\s+([a-zA-Z]+)\b",
            r"\bthis\s+is\s+([a-zA-Z]+)\s+([a-zA-Z]+)\b",
        ]
        for pattern in full_name_patterns:
            match = re.search(pattern, text)
            if match:
                first = self._title_name(match.group(1))
                last = self._title_name(match.group(2))
                if self._can_be_name(first):
                    result["first_name"] = first
                if self._can_be_name(last):
                    result["last_name"] = last
                return result

        # Most specific first. Skip the filler word "is" so
        # "first name is komal" captures "komal", not "is". break on the
        # first real match so a looser pattern can't overwrite it.
        first_name_patterns = [
            r"\bmy\s+first\s+name\s+is\s+([a-zA-Z]+)\b",
            r"\bfirst\s+name\s+is\s+([a-zA-Z]+)\b",
            r"\bfirst\s+name\s+(?!is\b)([a-zA-Z]+)\b",
        ]
        last_name_patterns = [
            r"\bmy\s+last\s+name\s+is\s+([a-zA-Z]+)\b",
            r"\blast\s+name\s+is\s+([a-zA-Z]+)\b",
            r"\blast\s+name\s+(?!is\b)([a-zA-Z]+)\b",
            r"\bmy\s+surname\s+is\s+([a-zA-Z]+)\b",
            r"\bsurname\s+is\s+([a-zA-Z]+)\b",
            r"\bsurname\s+(?!is\b)([a-zA-Z]+)\b",
        ]
        for pattern in first_name_patterns:
            match = re.search(pattern, text)
            if match:
                first = self._title_name(match.group(1))
                if self._can_be_name(first):
                    result["first_name"] = first
                    break
        for pattern in last_name_patterns:
            match = re.search(pattern, text)
            if match:
                last = self._title_name(match.group(1))
                if self._can_be_name(last):
                    result["last_name"] = last
                    break
        return result

    def extract_slots(self, query: str, current_field: str = "") -> dict:
        slots = {}
        slots.update(self.extract_name_slots(query))

        email = self.normalize_voice_email(query)
        if self.validate("email", email):
            slots["email"] = email

        phone = self.normalize_voice_phone(query)
        if self.validate("phone", phone):
            slots["phone"] = phone

        if current_field == "description" and self.validate("description", query):
            slots["description"] = self._clean_basic(query)
        return slots

    def _can_be_name(self, value: str) -> bool:
        value = self._title_name(value)
        value_lower = value.lower().strip()
        blocked_starts = {
            "want",
            "need",
            "dont",
            "don't",
            "do",
            "would",
            "like",
            "tell",
            "show",
            "open",
            "help",
            "explain",
            "book",
            "free",
            "consultation",
            "email",
            "phone",
            "number",
            "website",
            "software",
            "service",
            # Filler words that must never be captured as a name.
            "is",
            "am",
            "the",
            "a",
            "an",
            "my",
            "name",
            "first",
            "last",
            "surname",
            "it",
            "this",
            "that",
        }
        blocked_phrases = (
            "i want",
            "i need",
            "i dont",
            "i don't",
            "i do not",
            "me want",
            "me need",
            "tell me",
            "show me",
            "open",
            "help me",
            "explain",
            "book",
            "free consultation",
        )
        if not value_lower or value_lower in self.INVALID_NAMES:
            return False
        if value_lower.startswith(blocked_phrases):
            return False
        words = value_lower.split()
        if not words or words[0] in blocked_starts:
            return False
        return bool(re.match(r"^[a-zA-Z\s]{2,30}$", value))

    def validate(self, field: str, value: str) -> bool:
        value = str(value or "").strip()

        if field in {"first_name", "last_name"}:
            value = self.normalize_name(value)
            if len(value.split()) > 1:
                return False
            return self._can_be_name(value)

        if field == "email":
            value = self.normalize_voice_email(value)
            if len(value) >= 254:
                return False
            if re.search(r"\s", value):
                return False
            if re.search(r"[\[\]\(\)<>\'\"\\\\/]", value):
                return False
            return bool(
                re.match(r"^[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}$", value)
            )

        if field == "phone":
            digits = self.normalize_voice_phone(value) or re.sub(r"\D", "", value)
            if not re.match(r"^\d{10}$", digits):
                return False
            if len(set(digits)) == 1:
                return False
            return True

        if field == "description":
            value = self._clean_basic(value)
            words = re.findall(r"[a-zA-Z0-9]+", value)
            if len(value) < 15 or len(words) < 4:
                return False
            if re.search(r"(.)\1{5,}", value.lower()):
                return False
            if self._looks_like_requirement(value):
                return True
            if self.requirement_validator:
                return self.requirement_validator(value)
            return True
        return False

    def _looks_like_requirement(self, value: str) -> bool:
        value_lower = re.sub(r"\s+", " ", value.lower()).strip()
        if value_lower in {"hello", "hi", "nothing", "no requirement", "just testing"}:
            return False
        has_action = any(
            re.search(rf"\b{re.escape(term)}\b", value_lower)
            for term in self.REQUIREMENT_ACTION_TERMS
        )
        has_service = any(
            term in value_lower for term in self.REQUIREMENT_SERVICE_TERMS
        )
        business_context = any(
            phrase in value_lower
            for phrase in {
                "for my business",
                "for my company",
                "for our business",
                "for our company",
                "customer",
                "customers",
                "client",
                "clients",
                "my shop",
                "my store",
                "my startup",
            }
        )
        return has_service and (has_action or business_context)

    def _normalize_for_storage(self, field: str, value: str) -> str:
        if field in {"first_name", "last_name"}:
            value = self.normalize_name(value)
            return self._title_name(value.split()[0]) if value.split() else value
        if field == "email":
            return self.normalize_voice_email(value)
        if field == "phone":
            return self.normalize_voice_phone(value) or re.sub(r"\D", "", value)
        return self._clean_basic(value)

    def _advance_to_next_missing_step(self, lead: dict):
        data = lead.get("data", {})
        step_index = lead.get("step", 0)
        while step_index < len(self.steps):
            field = self.steps[step_index]
            if field in data and self.validate(field, data[field]):
                step_index += 1
            else:
                break
        lead["step"] = step_index

    def _summary_text(self, data: dict) -> str:
        # Newlines render as separate lines on the frontend; TTS collapses
        # them to a natural pause, so this reads well both ways.
        return (
            "Please confirm your details:\n"
            f"First Name: {data.get('first_name', '')}\n"
            f"Last Name: {data.get('last_name', '')}\n"
            f"Email: {data.get('email', '')}\n"
            f"Phone: {data.get('phone', '')}\n"
            "Should I submit this? Say 'yes' to submit, or tell me what to "
            "change — first name, last name, email, or phone."
        )

    def _next_question_response(self, lead: dict) -> dict:
        self._advance_to_next_missing_step(lead)
        if lead.get("step", 0) >= len(self.steps):
            # All fields collected — REVIEW before submitting, so the user
            # knows exactly what will be sent and can fix any mistake.
            lead["awaiting_confirm"] = True
            return {
                "reply": self._summary_text(lead.get("data", {})),
                "intent": "lead_collecting",
                "action": None,
                "follow_up": None,
                "entity": None,
                "matched_chunks": [],
                "input_mode": "voice_or_text",
            }
        next_field = self.steps[lead["step"]]
        return {
            "reply": self.questions[next_field],
            "intent": "lead_collecting",
            "action": None,
            "follow_up": None,
            "entity": None,
            "matched_chunks": [],
            "input_mode": "voice_or_text",
        }

    def _submit(self, memory: dict) -> dict:
        lead = memory.get("lead", {})
        data = lead.get("data", {})
        lead["active"] = False
        lead["completed"] = True
        lead["awaiting_confirm"] = False
        memory["lead"] = lead
        self.save(data)
        return {
            "reply": (
                f"Thank you {data.get('first_name')}! Your consultation request "
                "has been submitted successfully. Our team will contact you "
                f"shortly at {data.get('email')}."
            ),
            "intent": "lead_collected",
            "action": {"type": "lead_submitted"},
            "follow_up": None,
            "entity": None,
            "matched_chunks": [],
            "input_mode": "voice_or_text",
        }

    def handle_confirmation(self, query: str, memory: dict) -> dict:
        """
        User is reviewing the collected details. Submit on yes, re-ask a
        field they want to fix, otherwise repeat the summary.
        """
        query_lower = str(query or "").lower().strip()
        lead = memory.get("lead", {})
        data = lead.get("data", {})

        def ask(reply):
            return {
                "reply": reply,
                "intent": "lead_collecting",
                "action": None,
                "follow_up": None,
                "entity": None,
                "matched_chunks": [],
                "input_mode": "voice_or_text",
            }

        # 1) Affirmation / submit FIRST, so "yes, submit" can never be
        #    mistaken for a field change.
        affirmations = {
            "yes", "yeah", "yep", "sure", "ok", "okay", "correct", "submit",
            "confirm", "confirmed", "yes submit", "submit form", "submit it",
            "go ahead", "its correct", "it is correct", "all correct",
            "looks good", "thats correct", "that is correct", "perfect", "done",
        }
        if (
            query_lower in affirmations
            or "submit" in query_lower
            or "all correct" in query_lower
            or "looks good" in query_lower
        ):
            return self._submit(memory)

        # 2) Explicit cancel.
        if self.is_cancel_request(query_lower):
            return self.cancel(memory)

        # 3) Which field(s) to correct? Detect ALL mentioned, so
        #    "first name and last name" re-asks both, one after another.
        #    Check "last name" before the generic "name".
        field_aliases = {
            "last_name": ("last name", "lastname", "surname", "second name"),
            "email": ("email", "e-mail", "mail", "email id"),
            "phone": ("phone", "mobile", "number", "contact number", "phone no"),
            "first_name": ("first name", "firstname", "given name", "my name", "name"),
        }
        fields_to_fix = []
        for field, aliases in field_aliases.items():
            if any(alias in query_lower for alias in aliases):
                fields_to_fix.append(field)

        # If both "name" (=first) and "last name" matched from the phrase
        # "first name and last name", first_name is already included — good.
        if fields_to_fix:
            # Clear the values so _advance_to_next_missing_step walks through
            # each one in form order and re-asks them all.
            for field in fields_to_fix:
                data.pop(field, None)
            lead["awaiting_confirm"] = False
            lead["data"] = data
            lead["step"] = min(self.steps.index(f) for f in fields_to_fix)
            memory["lead"] = lead
            first_field = self.steps[lead["step"]]
            intro = (
                "Sure, let's fix those."
                if len(fields_to_fix) > 1
                else "Sure, let's correct that."
            )
            return ask(f"{intro} {self.questions[first_field]}")

        # 4) Bare "no" / vague change request — ask which detail.
        change_words = (
            "no", "nope", "nah", "wrong", "incorrect", "change", "edit",
            "update", "not correct", "mistake", "fix", "spelled", "spelling",
            "is not right",
        )
        if any(word in query_lower for word in change_words):
            return ask(
                "No problem. Which detail should I change — name, last name, "
                "email, or phone? Or say 'cancel' to stop."
            )

        # 5) Unclear — repeat the summary.
        return ask(self._summary_text(data))

    # Why each detail is needed — used to gently persuade a hesitant user.
    FIELD_REASONS = {
        "first_name": "so our team knows who they are speaking with",
        "last_name": "so our team can address you properly when they contact you",
        "email": "so our team can send you details and contact you about your requirement",
        "phone": "so our team can call you back about your requirement",
    }
    FIELD_LABELS = {
        "first_name": "first name",
        "last_name": "last name",
        "email": "email address",
        "phone": "phone number",
    }

    def is_contact_refusal(self, query_lower: str, current_field: str) -> bool:
        """
        "I don't want to share my name/email/number" during ANY field step is
        a hesitation to persuade, NOT a form cancellation.
        """
        if current_field not in self.FIELD_REASONS:
            return False
        refuses = any(
            phrase in query_lower
            for phrase in (
                "do not want",
                "don't want",
                "dont want",
                "not want to share",
                "won't share",
                "wont share",
                "will not share",
                "can't share",
                "cant share",
                "cannot share",
                "not share",
                "not comfortable",
                "prefer not",
                "rather not",
                "why do you need",
                "why you need",
                "why should i",
                "keep it private",
            )
        )
        return refuses

    def handle_step(self, query: str, memory: dict) -> dict:
        query = str(query or "").strip()
        query_lower = query.lower().strip()

        # Check contact-refusal BEFORE cancel — "I dont want to share my
        # name/number" must persuade, not cancel the whole form.
        current_field = self.current_step(memory)
        if self.is_contact_refusal(query_lower, current_field):
            label = self.FIELD_LABELS.get(current_field, "detail")
            reason = self.FIELD_REASONS.get(current_field, "so our team can help you")
            return {
                "reply": (
                    f"I completely understand. We only need your {label} {reason} — "
                    "it stays private and is never shared with anyone. "
                    f"{self.questions[current_field]}"
                ),
                "intent": "lead_collecting",
                "action": None,
                "follow_up": None,
                "entity": None,
                "matched_chunks": [],
                "input_mode": "voice_or_text",
            }

        if self.is_cancel_request(query_lower):
            return self.cancel(memory)

        lead = memory.get("lead", {})
        if not lead or not lead.get("active"):
            lead = {"active": True, "step": 0, "data": {}}
            memory["lead"] = lead

        data = lead.get("data", {})
        step_index = lead.get("step", 0)
        current_field = self.steps[step_index]

        slots = self.extract_slots(query, current_field=current_field)
        for field, raw_value in slots.items():
            normalized = self._normalize_for_storage(field, raw_value)
            if self.validate(field, normalized):
                data[field] = normalized

        lead["data"] = data
        self._advance_to_next_missing_step(lead)
        if lead.get("step", 0) != step_index:
            memory["lead"] = lead
            return self._next_question_response(lead)

        current_field = self.steps[lead.get("step", 0)]
        value = self._normalize_for_storage(current_field, query)
        explicit_last_only = "last name" in query_lower or "surname" in query_lower
        explicit_first_only = "first name" in query_lower

        if (
            current_field == "first_name"
            and explicit_last_only
            and not explicit_first_only
        ):
            last_slots = self.extract_name_slots(query)
            if "last_name" in last_slots and self.validate(
                "last_name", last_slots["last_name"]
            ):
                data["last_name"] = self._normalize_for_storage(
                    "last_name", last_slots["last_name"]
                )
                lead["data"] = data
            return {
                "reply": "Got your last name. Now please share your first name.",
                "intent": "lead_collecting",
                "action": None,
                "follow_up": None,
                "entity": None,
                "matched_chunks": [],
                "input_mode": "voice_or_text",
            }

        if current_field == "last_name" and explicit_first_only:
            first_slots = self.extract_name_slots(query)
            if "first_name" in first_slots and self.validate(
                "first_name", first_slots["first_name"]
            ):
                data["first_name"] = self._normalize_for_storage(
                    "first_name", first_slots["first_name"]
                )
                lead["data"] = data
            return {
                "reply": "Got your first name. Now please share your last name.",
                "intent": "lead_collecting",
                "action": None,
                "follow_up": None,
                "entity": None,
                "matched_chunks": [],
                "input_mode": "voice_or_text",
            }

        if not self.validate(current_field, value):
            return {
                "reply": self.error_messages[current_field],
                "intent": "lead_collecting",
                "action": None,
                "follow_up": None,
                "entity": None,
                "matched_chunks": [],
                "input_mode": "voice_or_text",
            }

        data[current_field] = value
        lead["data"] = data
        lead["step"] = lead.get("step", 0) + 1
        memory["lead"] = lead
        return self._next_question_response(lead)

    def is_cancel_request(self, query: str) -> bool:
        """Explicit/strong cancel language only (not a bare "no")."""
        query_lower = str(query or "").lower().strip()
        if not query_lower:
            return False
        return bool(self._exit_phrase_pattern.search(query_lower))

    def is_bare_negative(self, query: str) -> bool:
        """A terse "no"/"nope"/"nah" — ambiguous, needs cancel confirmation."""
        query_lower = str(query or "").lower().strip()
        return query_lower in self.BARE_NEGATIVES

    def is_likely_current_step_answer(self, query: str, memory: dict) -> bool:
        value = str(query or "").strip()
        if not value:
            return False
        query_lower = value.lower()
        if self.is_cancel_request(query_lower):
            return True
        current_field = self.current_step(memory)
        slots = self.extract_slots(value, current_field=current_field)
        if slots:
            return True
        normalized_value = self._normalize_for_storage(current_field, value)
        if self.validate(current_field, normalized_value):
            return True
        form_answer_signals = {
            "first_name": (
                "my name",
                "first name",
                "myself",
                "call me",
                "i am",
                "i'm",
                "this is",
            ),
            "last_name": ("last name", "surname", "family name"),
            "email": ("email", "mail", "gmail", "@", " at ", " dot "),
            "phone": ("phone", "mobile", "number", "contact", "double", "triple"),
            "description": (
                "need",
                "want",
                "require",
                "build",
                "develop",
                "website",
                "app",
                "software",
                "seo",
                "marketing",
                "crm",
                "erp",
                "ai",
                "automation",
            ),
        }
        return any(
            signal in query_lower
            for signal in form_answer_signals.get(current_field, ())
        )

    def save(self, data: dict):
        # Serialize the whole read-modify-write so concurrent submissions
        # never clobber each other, and write to a temp file first + rename so
        # a crash mid-write can't corrupt / truncate leads.json.
        with _LEADS_LOCK:
            try:
                leads = []
                if os.path.exists(self.leads_file):
                    with open(self.leads_file, "r", encoding="utf-8") as f:
                        try:
                            leads = json.load(f)
                        except json.JSONDecodeError:
                            leads = []  # don't lose the new lead over a bad file
                if not isinstance(leads, list):
                    leads = []

                final_data = dict(data)
                final_data["submitted_at"] = datetime.now().strftime(
                    "%Y-%m-%d %H:%M:%S"
                )
                leads.append(final_data)

                tmp = self.leads_file + ".tmp"
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump(leads, f, indent=2, ensure_ascii=False)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp, self.leads_file)  # atomic on the same volume

                print(
                    f"LEAD SAVED: {final_data.get('first_name')} "
                    f"{final_data.get('last_name')} (total: {len(leads)})"
                )
            except Exception as e:
                print("LEAD SAVE ERROR:", str(e))
