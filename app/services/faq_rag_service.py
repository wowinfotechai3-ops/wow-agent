import json
import os

import chromadb
from sentence_transformers import SentenceTransformer


BASE_DIR = os.path.dirname(__file__)
FAQ_FILE = os.path.join(BASE_DIR, "data", "FAQ.json")


class FAQRAGService:

    def __init__(self, embedder: SentenceTransformer = None):
        self.embedder = embedder or SentenceTransformer("all-MiniLM-L6-v2")
        self.chroma_client = chromadb.Client()
        self.collection = self.chroma_client.get_or_create_collection(
            name="wow_faq",
            metadata={"hnsw:space": "cosine"}
        )
        self._load_and_index()

    def _load_pages(self) -> list:
        with open(FAQ_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)

        if isinstance(data, list):
            return data

        return [data]

    def _load_and_index(self):
        pages = self._load_pages()
        docs, ids, embeddings, metadatas = [], [], [], []

        for page in pages:
            slug = page.get("slug", "faq")
            title = page.get("title", slug)
            page_url = page.get("url", "")

            for i, section in enumerate(page.get("sections", [])):
                question = section.get("heading", "")
                answer = section.get("content", "")
                url = section.get("url") or page_url
                doc = (
                    f"{title}\n"
                    f"Question: {question}\n"
                    f"Answer: {answer}\n"
                    f"URL: {url}"
                )

                docs.append(doc)
                ids.append(f"{slug}__faq__{i}")
                embeddings.append(
                    self.embedder.encode(
                        doc,
                        normalize_embeddings=True
                    ).tolist()
                )
                metadatas.append({
                    "faq_id": slug,
                    "service_title": title,
                    "heading": question,
                    "answer": answer,
                    "url": url
                })

        if docs:
            self.collection.add(
                documents=docs,
                ids=ids,
                embeddings=embeddings,
                metadatas=metadatas
            )

        print(f"Indexed {len(docs)} FAQ chunks from {len(pages)} FAQ pages.")

    def search(self, query: str, top_k: int = 1, max_distance: float = 0.45):
        query_embedding = self.embedder.encode(
            query,
            normalize_embeddings=True
        ).tolist()

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k
        )

        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        if not documents or not metadatas:
            return None

        distance = distances[0] if distances else 1

        if distance > max_distance:
            return None

        metadata = metadatas[0]
        return {
            "text": documents[0],
            "distance": distance,
            "metadata": metadata,
            "answer": metadata.get("answer", ""),
            "url": metadata.get("url", "")
        }
