"""
snippet_memory.py — Semantic Snippet Memory Cache
===================================================
Uses TF-IDF + Cosine Similarity to instantly match user prompts
and screen context against a curated knowledge base of code snippets.

When a match is found above the confidence threshold, the cached
code is returned instantly without querying the LLM — giving
zero-lag, zero-hallucination results.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import List, Optional, Tuple

import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)


@dataclass
class SnippetMatch:
    """Result of a successful knowledge base match."""
    snippet_id: str
    intent: str
    code: str
    confidence: float


class MemoryBank:
    """
    Semantic code snippet cache using TF-IDF vectorization.

    Loads snippets from knowledge_base.yaml and builds a TF-IDF
    matrix for fast cosine similarity matching against user queries.
    """

    def __init__(
        self,
        knowledge_path: str = "knowledge_base.yaml",
        threshold: float = 0.35,
    ) -> None:
        self.knowledge_path = knowledge_path
        self.threshold = threshold
        self.snippets: List[dict] = []
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.tfidf_matrix = None
        self._loaded = False

        self._load()

    def _load(self) -> None:
        """Load and vectorize the knowledge base."""
        if not os.path.exists(self.knowledge_path):
            logger.warning("Knowledge base not found: %s", self.knowledge_path)
            return

        try:
            with open(self.knowledge_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)

            self.snippets = data.get("templates", [])
            if not self.snippets:
                logger.warning("Knowledge base is empty")
                return

            # Build corpus: combine intent + keywords for each snippet
            corpus = []
            for s in self.snippets:
                text = f"{s.get('intent', '')} {s.get('keywords', '')} {s.get('id', '')}"
                corpus.append(text.lower())

            # Fit TF-IDF vectorizer
            self.vectorizer = TfidfVectorizer(
                stop_words="english",
                ngram_range=(1, 2),     # Unigrams + bigrams
                max_features=5000,
                sublinear_tf=True,      # Apply log normalization
            )
            self.tfidf_matrix = self.vectorizer.fit_transform(corpus)
            self._loaded = True

            logger.info(
                "MemoryBank loaded: %d snippets, %d features",
                len(self.snippets),
                self.tfidf_matrix.shape[1],
            )

        except Exception as e:
            logger.error("Failed to load knowledge base: %s", e)

    def reload(self) -> None:
        """Reload the knowledge base (e.g. after user edits the YAML)."""
        self._loaded = False
        self.snippets = []
        self._load()

    def find_match(
        self,
        query: str,
        ocr_context: str = "",
        threshold: Optional[float] = None,
    ) -> Optional[SnippetMatch]:
        """
        Find the best matching snippet for a query.

        Parameters
        ----------
        query : str
            The user's prompt or search text
        ocr_context : str
            Optional screen OCR text for additional context
        threshold : float, optional
            Override the default confidence threshold

        Returns
        -------
        SnippetMatch if confidence >= threshold, else None
        """
        if not self._loaded or not self.snippets:
            return None

        thresh = threshold if threshold is not None else self.threshold

        # Combine query with relevant OCR context
        combined = f"{query} {ocr_context}".lower().strip()
        if not combined:
            return None

        try:
            # Vectorize the query
            query_vec = self.vectorizer.transform([combined])

            # Compute cosine similarity against all snippets
            similarities = cosine_similarity(query_vec, self.tfidf_matrix).flatten()

            # Find best match
            best_idx = similarities.argmax()
            best_score = similarities[best_idx]

            if best_score >= thresh:
                snippet = self.snippets[best_idx]
                match = SnippetMatch(
                    snippet_id=snippet.get("id", "unknown"),
                    intent=snippet.get("intent", ""),
                    code=snippet.get("code", ""),
                    confidence=float(best_score),
                )
                logger.info(
                    "MemoryBank match: '%s' → '%s' (%.1f%% confidence)",
                    query[:50], match.snippet_id, match.confidence * 100,
                )
                return match
            else:
                logger.debug(
                    "No match above threshold (best: '%s' at %.1f%%)",
                    self.snippets[best_idx].get("id", "?"),
                    best_score * 100,
                )
                return None

        except Exception as e:
            logger.error("MemoryBank search error: %s", e)
            return None

    def find_by_screen(
        self,
        ocr_text: str,
        threshold: Optional[float] = None,
    ) -> Optional[SnippetMatch]:
        """
        Match screen content against snippet code signatures.

        Used by the Continue pipeline: scans the last few lines of
        OCR text and checks if they match the beginning of any
        known snippet. If so, returns the full snippet.

        Parameters
        ----------
        ocr_text : str
            The OCR-extracted screen text
        threshold : float, optional
            Override for match threshold (default: self.threshold)
        """
        if not self._loaded or not self.snippets:
            return None

        # Extract the last 5 meaningful lines from OCR
        ocr_lines = [ln.strip() for ln in ocr_text.splitlines() if ln.strip()]
        if not ocr_lines:
            return None

        tail = " ".join(ocr_lines[-5:])

        # Check each snippet: does the screen text match the start of any snippet's code?
        best_match: Optional[SnippetMatch] = None
        best_score = 0.0

        for snippet in self.snippets:
            code = snippet.get("code", "")
            if not code:
                continue

            # Get the first few meaningful lines of the snippet code
            code_lines = [ln.strip() for ln in code.splitlines() if ln.strip()]
            if not code_lines:
                continue

            code_head = " ".join(code_lines[:5])

            # Use TF-IDF similarity between screen tail and snippet code head
            try:
                vecs = self.vectorizer.transform([tail.lower(), code_head.lower()])
                sim = cosine_similarity(vecs[0:1], vecs[1:2])[0][0]

                if sim > best_score:
                    best_score = sim
                    best_match = SnippetMatch(
                        snippet_id=snippet.get("id", "unknown"),
                        intent=snippet.get("intent", ""),
                        code=code,
                        confidence=float(sim),
                    )
            except Exception:
                continue

        thresh = threshold if threshold is not None else self.threshold
        if best_match and best_match.confidence >= thresh:
            logger.info(
                "MemoryBank screen match: '%s' (%.1f%%)",
                best_match.snippet_id, best_match.confidence * 100,
            )
            return best_match

        return None

    @property
    def snippet_count(self) -> int:
        return len(self.snippets)

    @property
    def is_ready(self) -> bool:
        return self._loaded and len(self.snippets) > 0
