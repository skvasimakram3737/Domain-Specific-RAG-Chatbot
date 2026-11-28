
from pathlib import Path
import os
import re

from dotenv import load_dotenv
from google import genai

from document_loader import load_pdf_documents
from vector_store import (
    create_chunks,
    build_vector_store,
    save_vector_store,
    load_vector_store,
    search_similar_chunks,
)
from prompt import build_prompt, FALLBACK_ANSWER


ENV_PATH = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=ENV_PATH, override=True)

GEMINI_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
]


class RAGPipeline:

    def __init__(self):
        self.index = None
        self.chunks = []
        self.model = None
        self.client = None

    def process_documents(self):
        print("Loading PDF documents...")
        pages = load_pdf_documents()

        print("\nCreating text chunks...")
        self.chunks = create_chunks(pages)
        print("Total chunks:", len(self.chunks))

        self.index, self.chunks, self.model = build_vector_store(
            self.chunks
        )

        save_vector_store(self.index, self.chunks)
        print("\nDocuments processed successfully!")

    def load_existing_documents(self):
        self.index, self.chunks = load_vector_store()

        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2"
        )

        print("Existing vector store loaded successfully!")

    def initialize_llm(self):
        load_dotenv(dotenv_path=ENV_PATH, override=True)
        api_key = os.getenv("GEMINI_API_KEY")

        if not api_key or api_key == "YOUR_GEMINI_API_KEY_HERE":
            raise ValueError("Gemini API key missing in .env file.")

        self.client = genai.Client(api_key=api_key)

    def generate_answer(self, prompt_text):
        if self.client is None:
            self.initialize_llm()

        errors = []

        for model_name in GEMINI_MODELS:
            try:
                print(f"Trying {model_name}, attempt 1/1")

                response = self.client.models.generate_content(
                    model=model_name,
                    contents=prompt_text
                )

                answer = (response.text or "").strip()

                if answer:
                    print("Answer generated using:", model_name)
                    return answer

                raise ValueError("Gemini returned an empty response.")

            except Exception as error:
                error_text = str(error)
                errors.append(f"{model_name}: {error_text}")
                print(f"Generation error: {error_text}")

        raise RuntimeError(
            "All Gemini model attempts failed. "
            + " | ".join(errors)
        )

    @staticmethod
    def extract_cited_sources(answer, retrieved):
        """
        Return only retrieved document-page pairs explicitly
        cited in the generated answer.
        """

        cited_sources = []
        seen = set()

        for item in retrieved:
            metadata = item["metadata"]
            document = metadata["source"]
            page = metadata["page"]

            citation_pattern = (
                re.escape(document)
                + r".{0,120}?\bpage\s*[:#]?\s*"
                + str(page)
                + r"\b"
            )

            if re.search(
                citation_pattern,
                answer,
                flags=re.IGNORECASE | re.DOTALL
            ):
                key = (document, page)

                if key not in seen:
                    seen.add(key)

                    cited_sources.append({
                        "document": document,
                        "page": page,
                        "score": round(item["score"], 4)
                    })

        return cited_sources

    def ask(self, question, top_k=5):
        if self.index is None or self.model is None:
            raise ValueError("Process or load documents first.")

        retrieved = search_similar_chunks(
            question,
            self.index,
            self.chunks,
            self.model,
            top_k=top_k
        )

        if not retrieved or retrieved[0]["score"] < 0.25:
            return {
                "answer": FALLBACK_ANSWER,
                "sources": []
            }

        prompt_text = build_prompt(question, retrieved)
        answer = self.generate_answer(prompt_text)

        sources = self.extract_cited_sources(
            answer,
            retrieved
        )

        if not sources:
            print(
                "Warning: No verifiable source citations "
                "were found in the generated answer."
            )

        return {
            "answer": answer,
            "sources": sources
        }
