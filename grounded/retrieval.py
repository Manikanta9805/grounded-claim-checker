from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

from .models import Evidence
from .text import TextUnit, split_reference, tokens


STOP_WORDS = frozenset("a an the and or but if then than of to in on at by for from with as is are was were be been being it this that these those their they them he she we you i can could may might must will would should do does did have has had not no only".split())


def _terms(text: str) -> list[str]:
    return [word for word in tokens(text) if word not in STOP_WORDS]


@dataclass
class BM25Retriever:
    k1: float = 1.5
    b: float = 0.75

    def retrieve(self, reference: str, claim: str, top_k: int = 5) -> tuple[Evidence, ...]:
        units = split_reference(reference)
        query = set(_terms(claim))
        if not units or not query:
            return ()
        docs = [_terms(unit.text) for unit in units]
        lengths = [len(doc) for doc in docs]
        avg_len = sum(lengths) / max(len(lengths), 1)
        df = Counter(term for doc in docs for term in set(doc))
        ranked: list[tuple[float, TextUnit]] = []
        for unit, doc, length in zip(units, docs, lengths):
            counts = Counter(doc)
            score = 0.0
            for term in query:
                frequency = counts[term]
                if frequency:
                    idf = math.log(1 + (len(docs) - df[term] + 0.5) / (df[term] + 0.5))
                    denom = frequency + self.k1 * (1 - self.b + self.b * length / max(avg_len, 1))
                    score += idf * frequency * (self.k1 + 1) / denom
            ranked.append((score, unit))
        ranked.sort(key=lambda pair: (-pair[0], pair[1].start))
        top = [(score, unit) for score, unit in ranked[:top_k] if score > 0]
        max_score = top[0][0] if top else 1.0
        return tuple(Evidence("reference", unit.start, unit.end, unit.text, score / max_score, "bm25")
                     for score, unit in top)


class HybridRetriever:
    """BM25 plus optional local dense retrieval for paraphrased evidence."""

    def __init__(self, embedding_model: str | None = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        self.bm25 = BM25Retriever()
        self.encoder = None
        self.embedding_model = None
        if embedding_model:
            try:
                self.encoder = _load_encoder(embedding_model)
                self.embedding_model = embedding_model
            except (ImportError, OSError, ValueError):
                # Explicit rules-only mode remains available when the optional
                # package or model artifact is not installed in the environment.
                self.encoder = None

    def retrieve(self, reference: str, claim: str, top_k: int = 5) -> tuple[Evidence, ...]:
        bm25_hits = list(self.bm25.retrieve(reference, claim, top_k))
        if self.encoder is None:
            return tuple(bm25_hits)
        units = split_reference(reference)
        if not units:
            return ()
        embeddings = self.encoder.encode([claim, *(unit.text for unit in units)], normalize_embeddings=True,
                                         convert_to_numpy=True, show_progress_bar=False)
        similarities = embeddings[1:] @ embeddings[0]
        dense_hits = [Evidence("reference", unit.start, unit.end, unit.text, float(score), "dense")
                      for unit, score in zip(units, similarities)]
        by_span: dict[tuple[int, int], Evidence] = {}
        for evidence in (*bm25_hits, *dense_hits):
            key = (evidence.start, evidence.end)
            current = by_span.get(key)
            # Keep dense cosine in the 0..1 range; BM25 is useful as a lexical
            # boost, but is normalized per query so it does not represent odds.
            if current is None or evidence.retrieval_method == "dense":
                by_span[key] = evidence
        bm25_score = {(e.start, e.end): e.retrieval_score for e in bm25_hits}
        ranked = []
        for evidence in by_span.values():
            dense_score = evidence.retrieval_score if evidence.retrieval_method == "dense" else -1.0
            lexical_score = bm25_score.get((evidence.start, evidence.end), 0.0)
            if dense_score >= 0:
                combined = 0.75 * dense_score + 0.25 * lexical_score
            else:
                combined = 0.25 * lexical_score
            ranked.append((combined, evidence))
        ranked.sort(key=lambda item: (-item[0], item[1].start))
        return tuple(Evidence(e.source_id, e.start, e.end, e.text, max(-1.0, min(1.0, score)), e.retrieval_method)
                     for score, e in ranked[:top_k] if score > 0.25)


@lru_cache(maxsize=2)
def _load_encoder(model_path: str):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(model_path, local_files_only=True, device="cpu")
