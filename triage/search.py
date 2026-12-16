"""
Knowledge-base FAQ search supporting Keyword (BM25), Semantic (sentence-transformers
with TF-IDF + TruncatedSVD fallback), and Hybrid (0.4 keyword + 0.6 semantic) modes.
FAQ embeddings and BM25 index are built once and cached in memory.
"""

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import Normalizer

from triage.preprocess import clean

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_FAQ_PATH = BASE_DIR / "data" / "faq.json"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"


class FAQSearchEngine:
    """In-memory FAQ search index supporting keyword, semantic, and hybrid retrieval."""

    def __init__(self, faq_path: Path | str = DEFAULT_FAQ_PATH) -> None:
        self.faq_path = Path(faq_path)
        with self.faq_path.open("r", encoding="utf-8") as handle:
            self.faqs: list[dict[str, Any]] = json.load(handle)

        self.raw_docs = [f"{item['question']} {item['answer']}" for item in self.faqs]
        self.tokenized_docs = [clean(doc).split() for doc in self.raw_docs]
        self.bm25 = BM25Okapi(self.tokenized_docs)

        self.semantic_backend = "sentence-transformers"
        self._st_model = None
        self._lsa_vectorizer: TfidfVectorizer | None = None
        self._lsa_svd: TruncatedSVD | None = None
        self._lsa_norm: Normalizer | None = None
        self.faq_embeddings = self._build_semantic_embeddings()

    def _build_semantic_embeddings(self) -> np.ndarray:
        """Encode all FAQ documents once, falling back to LSA if sentence-transformers fails."""
        try:
            from sentence_transformers import SentenceTransformer

            try:
                self._st_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
            except Exception:
                # If offline, try loading from local HuggingFace cache before falling back to LSA.
                self._st_model = SentenceTransformer(
                    EMBEDDING_MODEL_NAME, local_files_only=True
                )
            embeddings = self._st_model.encode(
                self.raw_docs,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            return np.asarray(embeddings, dtype=np.float32)
        except Exception as exc:
            logger.warning(
                "Falling back to TF-IDF + TruncatedSVD (LSA) semantic search: %s",
                exc,
            )
            self.semantic_backend = "lsa-fallback"
            self._lsa_vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
            tfidf_matrix = self._lsa_vectorizer.fit_transform(
                [clean(doc) for doc in self.raw_docs]
            )
            max_components = min(24, tfidf_matrix.shape[0] - 1, tfidf_matrix.shape[1] - 1)
            n_components = max(2, max_components)
            self._lsa_svd = TruncatedSVD(n_components=n_components, random_state=42)
            self._lsa_norm = Normalizer(copy=False)
            reduced = self._lsa_svd.fit_transform(tfidf_matrix)
            normalized = self._lsa_norm.fit_transform(reduced)
            return np.asarray(normalized, dtype=np.float32)

    def _keyword_scores(self, query: str) -> np.ndarray:
        """Return BM25 scores normalized to [0, 1]."""
        tokens = clean(query).split()
        if not tokens:
            return np.zeros(len(self.faqs), dtype=np.float32)

        raw = np.asarray(self.bm25.get_scores(tokens), dtype=np.float32)
        raw = np.maximum(raw, 0.0)
        max_score = float(np.max(raw)) if len(raw) > 0 else 0.0
        if max_score <= 0.0:
            return np.zeros(len(self.faqs), dtype=np.float32)
        return raw / max_score

    def _semantic_scores(self, query: str) -> np.ndarray:
        """Return cosine similarity scores in [0, 1] using cached FAQ embeddings."""
        if not query.strip():
            return np.zeros(len(self.faqs), dtype=np.float32)

        if self._st_model is not None:
            query_vec = self._st_model.encode(
                query,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            query_vec = np.asarray(query_vec, dtype=np.float32)
        else:
            assert self._lsa_vectorizer is not None
            assert self._lsa_svd is not None
            assert self._lsa_norm is not None
            tfidf_q = self._lsa_vectorizer.transform([clean(query)])
            reduced_q = self._lsa_svd.transform(tfidf_q)
            query_vec = self._lsa_norm.transform(reduced_q)[0].astype(np.float32)

        sims = np.dot(self.faq_embeddings, query_vec)
        return np.clip(sims, 0.0, 1.0)

    def search(self, query: str, mode: str = "hybrid", k: int = 3) -> list[dict[str, Any]]:
        """Search FAQs using 'keyword', 'semantic', or 'hybrid' scoring."""
        mode_norm = (mode or "hybrid").strip().lower()
        if mode_norm not in ("keyword", "semantic", "hybrid"):
            raise ValueError(f"Unsupported search mode '{mode}'. Use keyword, semantic, or hybrid.")

        if mode_norm == "keyword":
            scores = self._keyword_scores(query)
        elif mode_norm == "semantic":
            scores = self._semantic_scores(query)
        else:
            kw = self._keyword_scores(query)
            sem = self._semantic_scores(query)
            scores = 0.4 * kw + 0.6 * sem

        top_indices = np.argsort(scores)[::-1][:k]
        return [
            {
                "id": self.faqs[idx]["id"],
                "question": self.faqs[idx]["question"],
                "answer": self.faqs[idx]["answer"],
                "score": round(float(scores[idx]), 4),
            }
            for idx in top_indices
        ]

    @property
    def relevance_threshold(self) -> float:
        """Minimum semantic similarity for an FAQ to count as relevant context.

        Calibrated per backend: MiniLM puts on-topic support queries around 0.6-0.8
        and off-topic ones below 0.2; LSA similarities are spread differently.
        """
        return 0.35 if self.semantic_backend == "sentence-transformers" else 0.25

    def retrieve(
        self,
        query: str,
        k: int = 5,
        intent: str = "",
        category_boost: float = 0.05,
        min_semantic: float | None = None,
    ) -> list[dict[str, Any]]:
        """Return relevance-gated FAQ context for RAG.

        Ranks by hybrid score (plus a small boost for FAQs whose category matches the
        predicted intent) but only keeps FAQs whose *semantic* score clears the
        threshold. The hybrid score alone can't gate: BM25 is max-normalised, so the
        top keyword hit always scores 1.0 even for off-topic queries.
        """
        if not query.strip():
            return []
        threshold = self.relevance_threshold if min_semantic is None else min_semantic

        kw = self._keyword_scores(query)
        sem = self._semantic_scores(query)
        hybrid = 0.4 * kw + 0.6 * sem
        if intent:
            boost = np.array(
                [category_boost if faq.get("category") == intent else 0.0 for faq in self.faqs],
                dtype=np.float32,
            )
            hybrid = hybrid + boost

        results: list[dict[str, Any]] = []
        for idx in np.argsort(hybrid)[::-1]:
            if float(sem[idx]) < threshold:
                continue
            faq = self.faqs[idx]
            results.append(
                {
                    "id": faq["id"],
                    "category": faq.get("category", ""),
                    "question": faq["question"],
                    "answer": faq["answer"],
                    "score": round(float(hybrid[idx]), 4),
                    "semantic_score": round(float(sem[idx]), 4),
                }
            )
            if len(results) >= k:
                break
        return results


_default_engine: FAQSearchEngine | None = None


def get_search_engine(faq_path: Path | str = DEFAULT_FAQ_PATH) -> FAQSearchEngine:
    """Return the cached FAQSearchEngine singleton."""
    global _default_engine
    if _default_engine is None:
        _default_engine = FAQSearchEngine(faq_path=faq_path)
    return _default_engine


def search(query: str, mode: str = "hybrid", k: int = 3) -> list[dict[str, Any]]:
    """Convenience function to search the default FAQ knowledge base."""
    return get_search_engine().search(query=query, mode=mode, k=k)
