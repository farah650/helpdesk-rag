"""
Moteur RAG Hybride avec Cross-Encoder Reranking et Mesure de Latence

Fonctionnalités :
1. Recherche Dense via Qdrant.
2. Recherche Sparse via Qdrant.
3. Fusion RRF native de Qdrant.
4. Reranking avec Cross-Encoder multilingue.
5. Filtres : queue, type, priority, language, text_lang.
6. Mesure des latences par étape.
7. Mesure du temps total de recherche.
8. Regroupement des résultats par ticket_id.
"""

import time
import logging

from functools import lru_cache
from typing import Dict, List, Optional

from fastembed.rerank.cross_encoder import TextCrossEncoder
from qdrant_client.http import models as qm

from common import (
    CHOSEN_COLLECTION,
    DENSE_NAME,
    SPARSE_NAME,
    detect_lang,
    get_client,
    get_dense,
    get_sparse
)


# --------------------------------------------------------------------------- #
# Configuration Logging
# --------------------------------------------------------------------------- #

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)

logger = logging.getLogger("RAGHybridEngine")


# --------------------------------------------------------------------------- #
# Configuration Reranker
# --------------------------------------------------------------------------- #

PREFERRED_RERANKERS = [
    "BAAI/bge-reranker-v2-m3",
    "jinaai/jina-reranker-v2-base-multilingual",
    "BAAI/bge-reranker-base",
]


# --------------------------------------------------------------------------- #
# Outils
# --------------------------------------------------------------------------- #

def build_filter(
    queue=None,
    ticket_type=None,
    priority=None,
    language=None,
    text_lang=None
):
    """Construit un filtre Qdrant."""

    pairs = [
        ("queue", queue),
        ("type", ticket_type),
        ("priority", priority),
        ("language", language),
        ("text_lang", text_lang)
    ]

    conds = [
        qm.FieldCondition(
            key=k,
            match=qm.MatchValue(value=v)
        )
        for k, v in pairs
        if v is not None
    ]

    return qm.Filter(must=conds) if conds else None


def _dense_query(query: str) -> List[float]:
    """Génère le vecteur dense de la question."""

    return list(get_dense().query_embed(query))[0].tolist()


def _sparse_query(query: str) -> qm.SparseVector:
    """Génère le vecteur sparse de la question."""

    emb = list(
        get_sparse(detect_lang(query)).query_embed(query)
    )[0]

    return qm.SparseVector(
        indices=emb.indices.tolist(),
        values=emb.values.tolist()
    )


def _to_hits(points) -> List[Dict]:
    """Convertit les résultats Qdrant en dictionnaires."""

    hits = []

    for rank, p in enumerate(points, start=1):

        hit = dict(p.payload or {})

        hit["score"] = float(p.score)
        hit["rank"] = rank

        hits.append(hit)

    return hits


# --------------------------------------------------------------------------- #
# ÉTAGE 1 : RECHERCHE DENSE
# --------------------------------------------------------------------------- #

def search_dense(
    query: str,
    collection: str,
    k: int = 30,
    **filters
) -> List[Dict]:

    """Recherche sémantique Dense avec mesure de latence."""

    t0 = time.perf_counter()

    res = get_client().query_points(
        collection_name=collection,
        query=_dense_query(query),
        using=DENSE_NAME,
        limit=k,
        query_filter=build_filter(**filters),
        with_payload=True
    )

    hits = _to_hits(res.points)

    latency_ms = (time.perf_counter() - t0) * 1000

    logger.info(
        f"Dense Search : {latency_ms:.2f} ms "
        f"({len(hits)} candidats)"
    )

    return hits


# --------------------------------------------------------------------------- #
# ÉTAGE 1 : RECHERCHE SPARSE
# --------------------------------------------------------------------------- #

def search_sparse(
    query: str,
    collection: str,
    k: int = 30,
    **filters
) -> List[Dict]:

    """Recherche lexicale Sparse avec mesure de latence."""

    t0 = time.perf_counter()

    res = get_client().query_points(
        collection_name=collection,
        query=_sparse_query(query),
        using=SPARSE_NAME,
        limit=k,
        query_filter=build_filter(**filters),
        with_payload=True
    )

    hits = _to_hits(res.points)

    latency_ms = (time.perf_counter() - t0) * 1000

    logger.info(
        f"Sparse Search : {latency_ms:.2f} ms "
        f"({len(hits)} candidats)"
    )

    return hits


# --------------------------------------------------------------------------- #
# ÉTAGE 1 : RECHERCHE HYBRIDE + FUSION RRF
# --------------------------------------------------------------------------- #

def search_hybrid(
    query: str,
    collection: str,
    k: int = 20,
    **filters
) -> List[Dict]:

    """
    Recherche Dense + Sparse avec fusion RRF native dans Qdrant.
    Le filtre est appliqué pendant les deux recherches.
    """

    t0 = time.perf_counter()

    flt = build_filter(**filters)

    res = get_client().query_points(
        collection_name=collection,

        prefetch=[
            qm.Prefetch(
                query=_dense_query(query),
                using=DENSE_NAME,
                limit=15,
                filter=flt
            ),

            qm.Prefetch(
                query=_sparse_query(query),
                using=SPARSE_NAME,
                limit=15,
                filter=flt
            ),
        ],

        query=qm.RrfQuery(rrf=qm.Rrf(k=61)),

        limit=k,
        with_payload=True
    )

    hits = _to_hits(res.points)

    latency_ms = (time.perf_counter() - t0) * 1000

    logger.info(
        f"Hybrid Search (Dense + Sparse + RRF) : "
        f"{latency_ms:.2f} ms "
        f"({len(hits)} candidats)"
    )

    return hits


# --------------------------------------------------------------------------- #
# ÉTAGE 2 : CHARGEMENT DU CROSS-ENCODER
# --------------------------------------------------------------------------- #

@lru_cache(maxsize=1)
def get_reranker():

    """Charge le premier modèle Cross-Encoder disponible."""

    supported = {
        m["model"]
        for m in TextCrossEncoder.list_supported_models()
    }

    for name in PREFERRED_RERANKERS:

        if name in supported:

            logger.info(
                f"Modèle Cross-Encoder utilisé : {name}"
            )

            return TextCrossEncoder(model_name=name)

    raise RuntimeError(
        f"Aucun reranker disponible. "
        f"Modèles supportés : {sorted(supported)}"
    )


# --------------------------------------------------------------------------- #
# ÉTAGE 2 : CROSS-ENCODER RERANKING
# --------------------------------------------------------------------------- #

def rerank(
    query: str,
    hits: List[Dict],
    top_k: Optional[int] = None
) -> List[Dict]:

    """
    Réévalue les documents avec le Cross-Encoder
    et les trie selon leur pertinence.
    """

    if not hits:

        logger.warning(
            "Reranking ignoré : aucun candidat disponible."
        )

        return []

    t0 = time.perf_counter()

    scores = list(
        get_reranker().rerank(
            query,
            [h["content"] for h in hits]
        )
    )

    out = [
        dict(h, rerank_score=float(s))
        for h, s in zip(hits, scores)
    ]

    out.sort(
        key=lambda h: h["rerank_score"],
        reverse=True
    )

    for rank, h in enumerate(out, start=1):

        h["rank"] = rank

    results = out[:top_k] if top_k is not None else out

    latency_ms = (time.perf_counter() - t0) * 1000

    logger.info(
        f"Cross-Encoder Reranking : {latency_ms:.2f} ms "
        f"({len(hits)} candidats -> {len(results)} résultats)"
    )

    return results


# --------------------------------------------------------------------------- #
# FONCTION PRINCIPALE : SEARCH
# --------------------------------------------------------------------------- #

def search(
    query: str,
    mode: str = "rerank",
    collection: str = CHOSEN_COLLECTION,
    k: int = 20,
    **filters
) -> List[Dict]:

    """
    Fonction principale du moteur RAG.

    Modes disponibles :
        sparse : recherche lexicale
        dense  : recherche sémantique
        hybrid : recherche hybride + RRF
        rerank : recherche hybride + RRF + Cross-Encoder
    """

    t0 = time.perf_counter()

    logger.info(
        f"Début recherche | Mode : {mode} | "
        f"Collection : {collection}"
    )

    if mode == "sparse":

        results = search_sparse(
            query,
            collection,
            k,
            **filters
        )

    elif mode == "dense":

        results = search_dense(
            query,
            collection,
            k,
            **filters
        )

    elif mode == "hybrid":

        results = search_hybrid(
            query,
            collection,
            k,
            **filters
        )

    elif mode == "rerank":

        candidates = search_hybrid(
            query,
            collection,
            k,
            **filters
        )

        results = rerank(
            query,
            candidates,
            top_k=5
        )

    else:

        raise ValueError(
            f"Mode inconnu : {mode}. "
            f"Utiliser sparse, dense, hybrid ou rerank."
        )

    latency_ms = (time.perf_counter() - t0) * 1000

    logger.info(
        f"TEMPS TOTAL ({mode}) : {latency_ms:.2f} ms "
        f"({len(results)} résultats)"
    )

    logger.info("=" * 65)

    return results


# --------------------------------------------------------------------------- #
# REGROUPEMENT DES RÉSULTATS PAR TICKET
# --------------------------------------------------------------------------- #

def top_tickets(
    hits: List[Dict],
    k: int = 3
) -> List[int]:

    """
    Regroupe les chunks par ticket_id.
    Conserve les k premiers tickets selon leur meilleur rang.
    """

    seen = []

    for h in hits:

        ticket_id = h["ticket_id"]

        if ticket_id not in seen:

            seen.append(ticket_id)

        if len(seen) == k:

            break

    return seen