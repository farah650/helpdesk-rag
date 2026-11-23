"""Recherche en deux étages.

Étage 1 : recherche hybride dans Qdrant (dense + BM25, fusion RRF), 20 à 30 candidats.
Étage 2 : cross-encoder (reranker) qui relit chaque couple (question, candidat).

Fonctions : search_sparse, search_dense, search_hybrid, rerank, search, top_tickets.
Un filtre (queue, type, priority, language) est appliqué PENDANT la recherche.
La collection par défaut est celle retenue après le benchmark (CHOSEN_COLLECTION, common.py).
"""
from functools import lru_cache
from typing import Dict, List, Optional

from fastembed.rerank.cross_encoder import TextCrossEncoder
from qdrant_client.http import models as qm

from common import CHOSEN_COLLECTION, DENSE_NAME, SPARSE_NAME, detect_lang, get_client, get_dense, get_sparse

# Reranker multilingue : on prend le premier disponible dans fastembed
PREFERRED_RERANKERS = [
    "BAAI/bge-reranker-v2-m3",
    "jinaai/jina-reranker-v2-base-multilingual",
    "BAAI/bge-reranker-base",
]


# --------------------------------------------------------------------------- #
# Outils
# --------------------------------------------------------------------------- #
def build_filter(queue=None, ticket_type=None, priority=None, language=None, text_lang=None):
    """Construit un filtre Qdrant (toutes les conditions données doivent être vraies)."""
    pairs = [("queue", queue), ("type", ticket_type), ("priority", priority),
             ("language", language), ("text_lang", text_lang)]
    conds = [qm.FieldCondition(key=k, match=qm.MatchValue(value=v)) for k, v in pairs if v]
    return qm.Filter(must=conds) if conds else None


def _dense_query(query: str) -> List[float]:
    return list(get_dense().query_embed(query))[0].tolist()


def _sparse_query(query: str) -> qm.SparseVector:
    emb = list(get_sparse(detect_lang(query)).query_embed(query))[0]
    return qm.SparseVector(indices=emb.indices.tolist(), values=emb.values.tolist())


def _to_hits(points) -> List[Dict]:
    hits = []
    for rank, p in enumerate(points, start=1):
        hit = dict(p.payload)
        hit["score"] = float(p.score)
        hit["rank"] = rank
        hits.append(hit)
    return hits


# --------------------------------------------------------------------------- #
# Étage 1 : les trois recherches
# --------------------------------------------------------------------------- #
def search_dense(query: str, collection: str, k: int = 30, **filters) -> List[Dict]:
    res = get_client().query_points(
        collection_name=collection, query=_dense_query(query), using=DENSE_NAME,
        limit=k, query_filter=build_filter(**filters), with_payload=True)
    return _to_hits(res.points)


def search_sparse(query: str, collection: str, k: int = 30, **filters) -> List[Dict]:
    res = get_client().query_points(
        collection_name=collection, query=_sparse_query(query), using=SPARSE_NAME,
        limit=k, query_filter=build_filter(**filters), with_payload=True)
    return _to_hits(res.points)


def search_hybrid(query: str, collection: str, k: int = 30, **filters) -> List[Dict]:
    """Dense + BM25, fusionnés par RRF dans Qdrant. Le filtre s'applique aux deux recherches."""
    flt = build_filter(**filters)
    res = get_client().query_points(
        collection_name=collection,
        prefetch=[
            qm.Prefetch(query=_dense_query(query), using=DENSE_NAME, limit=k, filter=flt),
            qm.Prefetch(query=_sparse_query(query), using=SPARSE_NAME, limit=k, filter=flt),
        ],
        query=qm.FusionQuery(fusion=qm.Fusion.RRF),
        limit=k, with_payload=True)
    return _to_hits(res.points)


# --------------------------------------------------------------------------- #
# Étage 2 : cross-encoder
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def get_reranker():
    supported = {m["model"] for m in TextCrossEncoder.list_supported_models()}
    for name in PREFERRED_RERANKERS:
        if name in supported:
            print(f"[reranker] modèle utilisé : {name}")
            return TextCrossEncoder(model_name=name)
    raise RuntimeError(f"Aucun reranker disponible. Modèles supportés : {sorted(supported)}")


def rerank(query: str, hits: List[Dict], top_k: Optional[int] = None) -> List[Dict]:
    """Relit chaque couple (question, candidat) et trie du meilleur au moins bon."""
    if not hits:
        return []
    scores = list(get_reranker().rerank(query, [h["content"] for h in hits]))
    out = [dict(h, rerank_score=float(s)) for h, s in zip(hits, scores)]
    out.sort(key=lambda h: h["rerank_score"], reverse=True)
    for rank, h in enumerate(out, start=1):
        h["rank"] = rank
    return out[:top_k] if top_k else out


# --------------------------------------------------------------------------- #
# Fonction unique utilisée par le test et le benchmark
# --------------------------------------------------------------------------- #
def search(query: str, mode: str = "rerank", collection: str = CHOSEN_COLLECTION,
           k: int = 30, **filters) -> List[Dict]:
    """mode : sparse | dense | hybrid | rerank (= hybride puis cross-encoder)."""
    if mode == "sparse":
        return search_sparse(query, collection, k, **filters)
    if mode == "dense":
        return search_dense(query, collection, k, **filters)
    if mode == "hybrid":
        return search_hybrid(query, collection, k, **filters)
    if mode == "rerank":
        return rerank(query, search_hybrid(query, collection, k, **filters))
    raise ValueError(f"mode inconnu : {mode}")


def top_tickets(hits: List[Dict], k: int = 3) -> List[int]:
    """Regroupe les chunks par ticket_id (meilleur rang d'abord) et garde les k premiers."""
    seen: List[int] = []
    for h in hits:
        if h["ticket_id"] not in seen:
            seen.append(h["ticket_id"])
        if len(seen) == k:
            break
    return seen