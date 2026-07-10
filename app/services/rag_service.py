import hashlib
import json
import math
import os
import re
from difflib import SequenceMatcher

def _light_stem(token: str) -> str:
    """Light suffix stripping so "work" matches "working" etc. in scoring."""
    for suffix in ("ing", "ed", "s"):
        if len(token) > len(suffix) + 2 and token.endswith(suffix):
            return token[: -len(suffix)]
    return token


class VectorList(list):
    def tolist(self):
        return list(self)


class SimpleEmbedder:
    """
    Lightweight fallback embedder.
    Supports encode(), .tolist(), embed_query(), and embed_documents().
    """

    def __init__(self, dim: int = 384):
        self.dim = dim

    def encode(
        self,
        sentences,
        convert_to_tensor: bool = False,
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
        **kwargs,
    ):
        single_input = isinstance(sentences, str)

        if single_input:
            vector = self._text_to_vector(sentences)

            if normalize_embeddings:
                vector = self._normalize_vector(vector)

            return VectorList(vector)

        vectors = []

        for text in sentences or []:
            vector = self._text_to_vector(text)

            if normalize_embeddings:
                vector = self._normalize_vector(vector)

            vectors.append(VectorList(vector))

        return VectorList(vectors)

    def embed_query(self, text: str):
        return self.encode(text)

    def embed_documents(self, texts: list):
        return self.encode(texts)

    def _text_to_vector(self, text: str):
        text = str(text or "").lower()
        tokens = re.findall(r"[a-z0-9]+", text)

        vector = [0.0] * self.dim

        for token in tokens:
            index = self._hash_token(token) % self.dim
            vector[index] += 1.0

        return vector

    def _hash_token(self, token: str) -> int:
        digest = hashlib.md5(token.encode("utf-8")).hexdigest()
        return int(digest, 16)

    def _normalize_vector(self, vector: list):
        norm = math.sqrt(sum(value * value for value in vector))

        if norm == 0:
            return vector

        return [value / norm for value in vector]


class RAGService:
    def __init__(self):
        self.embedder = SimpleEmbedder()
        self.chunks = []
        self._load_data()

    def _data_dir(self) -> str:
        return os.path.join(os.path.dirname(__file__), "data")

    def _normalize_text(self, text: str) -> str:
        text = str(text or "").lower()
        text = re.sub(r"[^a-z0-9]+", " ", text)
        return re.sub(r"\s+", " ", text).strip()

    def _tokens(self, text: str) -> set:
        stop_words = {
            "the",
            "and",
            "for",
            "with",
            "you",
            "your",
            "our",
            "are",
            "can",
            "what",
            "which",
            "tell",
            "about",
            "service",
            "services",
            "page",
            "details",
            "information",
            "provide",
            "offer",
            "company",
            "wowinfotech",
            "wow",
            "infotech",
        }

        return {
            _light_stem(token)
            for token in re.findall(r"[a-z0-9]+", self._normalize_text(text))
            if len(token) > 2 and token not in stop_words
        }

    def _load_data(self):
        data_dir = self._data_dir()

        if not os.path.isdir(data_dir):
            print("RAG DATA DIR NOT FOUND:", data_dir)
            return

        for root, _, files in os.walk(data_dir):
            for filename in files:
                if not filename.endswith(".json"):
                    continue

                path = os.path.join(root, filename)

                try:
                    with open(path, "r", encoding="utf-8") as f:
                        data = json.load(f)

                    self._load_json_data(data=data, source_path=path)

                except Exception as exc:
                    print("RAG JSON LOAD ERROR:", path, str(exc))

    def _load_json_data(self, data, source_path: str):
        pages = data if isinstance(data, list) else [data]

        for page in pages:
            if not isinstance(page, dict):
                continue

            service_title = (
                page.get("title")
                or page.get("service")
                or page.get("service_title")
                or page.get("name")
                or page.get("slug")
                or "WOWinfotech"
            )

            page_url = page.get("url", "")

            sections = []

            if isinstance(page.get("sections"), list):
                sections.extend(page.get("sections"))

            if isinstance(page.get("chunks"), list):
                sections.extend(page.get("chunks"))

            if isinstance(page.get("faqs"), list):
                sections.extend(page.get("faqs"))

            if not sections:
                content = (
                    page.get("content")
                    or page.get("description")
                    or page.get("summary")
                    or page.get("fact")
                    or page.get("answer")
                    or ""
                )

                if content:
                    sections.append(
                        {
                            "heading": service_title,
                            "content": content,
                            "url": page_url,
                        }
                    )

            for section in sections:
                if not isinstance(section, dict):
                    continue

                heading = (
                    section.get("heading")
                    or section.get("title")
                    or section.get("question")
                    or section.get("name")
                    or service_title
                )

                content = (
                    section.get("content")
                    or section.get("description")
                    or section.get("summary")
                    or section.get("fact")
                    or section.get("answer")
                    or ""
                )

                facts = section.get("facts")
                if facts:
                    content = (
                        f"{content}\nFacts: {json.dumps(facts, ensure_ascii=False)}"
                    )

                url = section.get("url") or page_url

                if not content and not heading:
                    continue

                text = str(content or heading).strip()

                self.chunks.append(
                    {
                        "text": text,
                        "metadata": {
                            "service_title": service_title,
                            "heading": heading,
                            "url": url,
                            "source": source_path,
                        },
                    }
                )

    def _score(self, query: str, chunk: dict) -> float:
        query_text = self._normalize_text(query)

        metadata = chunk.get("metadata", {}) or {}

        chunk_text = self._normalize_text(
            f"{metadata.get('service_title', '')} "
            f"{metadata.get('heading', '')} "
            f"{chunk.get('text', '')} "
            f"{metadata.get('url', '')}"
        )

        if not query_text or not chunk_text:
            return 0.0

        query_tokens = self._tokens(query_text)
        chunk_tokens = self._tokens(chunk_text)

        token_score = 0.0
        if query_tokens and chunk_tokens:
            overlap = len(query_tokens & chunk_tokens)
            token_score = overlap / max(len(query_tokens), 1)

        phrase_score = 0.0
        if query_text in chunk_text:
            phrase_score = 0.6

        fuzzy_score = SequenceMatcher(None, query_text, chunk_text[:600]).ratio() * 0.4

        return token_score + phrase_score + fuzzy_score

    def search(
        self,
        query: str,
        top_k: int = 3,
        max_distance: float = None,
    ) -> list:
        if not query:
            return []

        scored = []

        for chunk in self.chunks:
            score = self._score(query, chunk)

            if score <= 0:
                continue

            distance = 1 - min(score, 1)

            if max_distance is not None and distance > max_distance:
                continue

            scored.append(
                {
                    "text": chunk["text"],
                    "metadata": chunk["metadata"],
                    "distance": distance,
                    "score": score,
                }
            )

        scored.sort(key=lambda item: item["score"], reverse=True)

        return scored[:top_k]
