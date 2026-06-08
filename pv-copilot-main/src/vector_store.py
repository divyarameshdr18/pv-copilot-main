"""FAISS-backed vector store over FAERS case narratives.

Uses flat cosine (inner-product) FAISS CPU index. Integrated with a fast
custom BM25 keyword search engine for hybrid search capability.
"""
from __future__ import annotations

import math
import re
from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd

import config
from src.logging_config import get_logger

log = get_logger("vector_db")


class BM25:
    """Pure-Python inverted-index based BM25 keyword search engine."""
    def __init__(self, corpus: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.corpus_size = len(corpus)
        self.avg_doc_len = 0.0
        self.doc_lens: list[int] = []
        self.inverted_index: dict[str, list[tuple[int, int]]] = {}  # term -> list of (doc_idx, tf)
        self.idf: dict[str, float] = {}
        self._initialize(corpus)

    def _tokenize(self, text: str) -> list[str]:
        return re.findall(r"\w+", text.lower())

    def _initialize(self, corpus: list[str]) -> None:
        total_len = 0
        doc_freqs: dict[str, int] = {}
        
        for doc_idx, doc in enumerate(corpus):
            tokens = self._tokenize(doc)
            doc_len = len(tokens)
            self.doc_lens.append(doc_len)
            total_len += doc_len
            
            # Count term frequencies in this doc
            tf: dict[str, int] = {}
            for t in tokens:
                tf[t] = tf.get(t, 0) + 1
                
            # Add to inverted index
            for t, count in tf.items():
                if t not in self.inverted_index:
                    self.inverted_index[t] = []
                self.inverted_index[t].append((doc_idx, count))
                doc_freqs[t] = doc_freqs.get(t, 0) + 1
                
        self.avg_doc_len = total_len / self.corpus_size if self.corpus_size > 0 else 1.0
        
        for t, df in doc_freqs.items():
            # Standard BM25 IDF
            self.idf[t] = math.log((self.corpus_size - df + 0.5) / (df + 0.5) + 1.0)

    def search(self, query: str, top_n: int = 20) -> list[tuple[int, float]]:
        query_tokens = self._tokenize(query)
        doc_scores: dict[int, float] = {}
        
        for q in query_tokens:
            if q not in self.inverted_index:
                continue
            idf = self.idf.get(q, 0.0)
            postings = self.inverted_index[q]
            for doc_idx, q_tf in postings:
                doc_len = self.doc_lens[doc_idx]
                num = q_tf * (self.k1 + 1)
                denom = q_tf + self.k1 * (1.0 - self.b + self.b * (doc_len / self.avg_doc_len))
                score = idf * (num / denom)
                doc_scores[doc_idx] = doc_scores.get(doc_idx, 0.0) + score
                
        scores = list(doc_scores.items())
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_n]


def build_index(vectors: np.ndarray, dim: int):
    """Create a flat cosine (inner-product) FAISS index from normalised vectors."""
    import faiss

    index = faiss.IndexFlatIP(dim)
    index.add(vectors)
    return index


def save_index(index, meta: pd.DataFrame, model_key: str) -> None:
    import faiss

    faiss.write_index(index, str(config.index_path(model_key)))
    
    # Project metadata into required structure before saving
    projected = meta.copy()
    if "document_id" not in projected.columns:
        projected["document_id"] = projected["caseid"].astype(str) if "caseid" in projected.columns else projected.index.astype(str)
        projected["case_id"] = projected["caseid"].astype(str) if "caseid" in projected.columns else projected.index.astype(str)
        projected["chunk_id"] = projected["case_id"] + "_0"
        projected["faiss_position"] = range(len(projected))
        if "narrative" in projected.columns:
            projected["text"] = projected["narrative"]
            
    projected.to_parquet(config.meta_path(model_key), index=False)


@lru_cache(maxsize=4)
def load_index(model_key: str):
    import faiss

    path = config.index_path(model_key)
    if not path.exists():
        raise FileNotFoundError(
            f"FAISS index not found at {path}. "
            f"Build it with `EMBED_MODEL_KEY={model_key} python scripts/build_index.py`."
        )
    return faiss.read_index(str(path))


@lru_cache(maxsize=4)
def load_meta(model_key: str) -> pd.DataFrame:
    path = config.meta_path(model_key)
    if not path.exists():
        raise FileNotFoundError(f"Case metadata not found at {path}.")
    df = pd.read_parquet(path)
    
    # Dynamically project columns to meet required structure if they are missing
    if "document_id" not in df.columns:
        log.info("Projecting metadata into standard schema dynamically")
        df["document_id"] = df["caseid"].astype(str) if "caseid" in df.columns else df.index.astype(str)
        df["case_id"] = df["caseid"].astype(str) if "caseid" in df.columns else df.index.astype(str)
        df["chunk_id"] = df["case_id"] + "_0"
        df["faiss_position"] = range(len(df))
        if "narrative" in df.columns:
            df["text"] = df["narrative"]
        else:
            df["text"] = ""
            
    return df


@lru_cache(maxsize=4)
def load_bm25(model_key: str) -> BM25:
    log.info("Initializing BM25 index for model=%s...", model_key)
    meta = load_meta(model_key)
    # Build corpus text array
    corpus = meta["text"].tolist()
    return BM25(corpus)


def index_exists(model_key: str) -> bool:
    return config.index_path(model_key).exists() and config.meta_path(model_key).exists()


def available_models() -> list[str]:
    """Registry keys whose index has actually been built."""
    return [key for key in config.EMBEDDING_MODELS if index_exists(key)]


def search(
    query_vector: np.ndarray, model_key: str, top_k: int | None = None
) -> list[dict[str, Any]]:
    """Return the ``top_k`` most similar cases (with cosine scores) for a model."""
    top_k = top_k or config.TOP_K
    index = load_index(model_key)
    meta = load_meta(model_key)
    if query_vector.ndim == 1:
        query_vector = query_vector.reshape(1, -1)
    scores, indices = index.search(query_vector.astype("float32"), top_k)

    # Log FAISS validation details
    valid_results_count = sum(1 for idx in indices[0] if idx >= 0)
    log.info("FAISS search complete: Total vectors = %d, Retrieved vectors = %d, Retrieved chunks = %d, Similarity scores = %s",
             index.ntotal, len(indices[0]), valid_results_count, [float(s) for s in scores[0]])

    if index.ntotal > 0 and valid_results_count == 0:
        log.error("FAISS index contains %d vectors, but retrieval returned zero results! Please debug the retrieval pipeline. Query vector shape: %s.",
                  index.ntotal, query_vector.shape)

    results: list[dict[str, Any]] = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0:
            continue
        record = meta.iloc[int(idx)].to_dict()
        record["similarity"] = float(score)
        results.append(record)
    return results


def hybrid_search(
    query: str, query_vector: np.ndarray, model_key: str, top_k: int = 3
) -> list[dict[str, Any]]:
    """Run BM25 search + FAISS Search and fuse results using Reciprocal Rank Fusion (RRF)."""
    log.info("Running hybrid search for query: '%s'", query[:40])
    
    # 1. FAISS Search
    faiss_raw = search(query_vector, model_key, top_k=20)
    
    # 2. BM25 Search
    bm25 = load_bm25(model_key)
    meta = load_meta(model_key)
    bm25_raw_indices = bm25.search(query, top_n=20)
    
    bm25_raw = []
    for idx, score in bm25_raw_indices:
        record = meta.iloc[idx].to_dict()
        record["bm25_score"] = score
        bm25_raw.append(record)
        
    # Log hybrid search retrieval stats
    log.info("RAG Retrieval Stats: FAISS index total vectors = %d, Retrieved vectors = %d, Retrieved BM25 chunks = %d",
             load_index(model_key).ntotal, len(faiss_raw), len(bm25_raw))

    # 3. Reciprocal Rank Fusion (RRF)
    rrf_scores: dict[str, float] = {}
    items: dict[str, dict[str, Any]] = {}
    
    # Compute RRF for BM25
    for rank, res in enumerate(bm25_raw, start=1):
        key = str(res["case_id"])
        rrf_scores[key] = rrf_scores.get(key, 0.0) + (1.0 / (60.0 + rank))
        items[key] = res
        
    # Compute RRF for FAISS
    for rank, res in enumerate(faiss_raw, start=1):
        key = str(res.get("case_id", res.get("caseid", "")))
        rrf_scores[key] = rrf_scores.get(key, 0.0) + (1.0 / (60.0 + rank))
        # Prefer FAISS results if present (contains cosine similarity scores)
        if key not in items or "similarity" in res:
            items[key] = res
            
    # Sort keys by RRF score descending
    sorted_keys = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
    
    final_results: list[dict[str, Any]] = []
    for key, rrf_score in sorted_keys[:top_k]:
        record = items[key].copy()
        
        # Ensure exact requested structure: similarity score, chunk text, case id, document id
        final_results.append({
            "similarity": record.get("similarity", 0.5), # fallback similarity
            "text": record.get("text", record.get("narrative", "")),
            "case_id": record.get("case_id", record.get("caseid", "")),
            "document_id": record.get("document_id", record.get("caseid", "")),
            # Keep additional columns for report metadata
            "suspect_drug": record.get("suspect_drug", ""),
            "all_drugs": record.get("all_drugs", ""),
            "reactions": record.get("reactions", ""),
            "seriousness": record.get("seriousness", ""),
            "outcome_codes": record.get("outcome_codes", ""),
            "age_display": record.get("age_display", ""),
            "sex_display": record.get("sex_display", ""),
            "weight_display": record.get("weight_display", ""),
            "occr_country": record.get("occr_country", ""),
            "event_dt": record.get("event_dt", ""),
        })
        
    # Log similarity scores of the final retrieved cases
    log.info("Top %d fused retrieved cases: %s", len(final_results), 
             [{ "case_id": r["case_id"], "similarity": r["similarity"] } for r in final_results])
        
    return final_results
