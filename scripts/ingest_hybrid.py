"""Ingestion hybride : vecteur dense (jina) + vecteur sparse (BM25) dans Qdrant.

Une collection par stratégie de chunking :
  full   -> tickets_full   : sujet + corps + réponse en un seul chunk
  body   -> tickets_body   : sujet + corps ; la réponse reste dans le payload
  rec512 -> tickets_rec512 : découpage récursif 512/64 (chunking.py d'Ahmed)

Le script sait REPRENDRE : sans --recreate, les points déjà présents sont sautés.

Utilisation :
  python scripts/ingest_hybrid.py --strategy body --limit 5000 --recreate   (repart de zéro)
  python scripts/ingest_hybrid.py --strategy body --limit 5000              (reprend)
"""
import argparse
import logging
import time
import uuid

import pandas as pd
from qdrant_client.http import models as qm
from tqdm import tqdm

from chunking import strategy_a  # découpage récursif d'Ahmed (importé, pas modifié)
from common import (
    COLLECTIONS, DENSE_DIM, DENSE_NAME, KEYWORD_FIELDS, SPARSE_NAME,
    detect_lang, get_client, get_dense, get_sparse,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)  # moins de bruit dans le terminal
log = logging.getLogger("ingest_hybrid")

TEXT_COLS = ["subject", "body", "answer", "type", "queue", "priority", "language"]


def make_chunks(row, strategy: str) -> list:
    """Renvoie la liste des textes à indexer pour un ticket."""
    base = f"{row.subject}\n\n{row.body}".strip()
    if strategy == "full":
        return [f"{base}\n\n{row.answer}".strip()]
    if strategy == "body":
        return [base]
    return strategy_a(base)  # rec512


def point_id(strategy: str, ticket_id, k: int) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{strategy}-{ticket_id}-{k}"))


def create_collection(client, name: str, recreate: bool) -> bool:
    """Crée la collection si besoin. Renvoie True si elle existait déjà (reprise)."""
    exists = client.collection_exists(name)
    if exists and recreate:
        log.info(f"Suppression de la collection '{name}' (--recreate)")
        client.delete_collection(name)
        exists = False
    if exists:
        log.info(f"La collection '{name}' existe déjà : reprise (les points présents sont sautés)")
        return True
    client.create_collection(
        collection_name=name,
        vectors_config={DENSE_NAME: qm.VectorParams(size=DENSE_DIM, distance=qm.Distance.COSINE)},
        sparse_vectors_config={SPARSE_NAME: qm.SparseVectorParams(modifier=qm.Modifier.IDF)},
    )
    for field in KEYWORD_FIELDS:
        client.create_payload_index(name, field_name=field, field_schema=qm.PayloadSchemaType.KEYWORD)
    client.create_payload_index(name, field_name="ticket_id", field_schema=qm.PayloadSchemaType.INTEGER)
    log.info(f"Collection '{name}' créée (dense {DENSE_DIM} + sparse BM25, index de filtrage)")
    return False


def existing_ids(client, name: str) -> set:
    """Liste les identifiants des points déjà présents dans la collection."""
    ids, offset = set(), None
    while True:
        points, offset = client.scroll(
            collection_name=name, limit=2000, offset=offset,
            with_payload=False, with_vectors=False)
        ids.update(str(p.id) for p in points)
        if offset is None:
            break
    return ids


def embed_batch(texts: list, langs: list):
    """Calcule les vecteurs dense et sparse d'un lot de textes."""
    dense = list(get_dense().embed(texts, batch_size=32))
    sparse = [None] * len(texts)
    for lang in ("en", "de"):
        idx = [i for i, l in enumerate(langs) if l == lang]
        if idx:
            embs = list(get_sparse(lang).embed([texts[i] for i in idx]))
            for i, e in zip(idx, embs):
                sparse[i] = e
    return dense, sparse


def main() -> None:
    ap = argparse.ArgumentParser(description="Ingestion hybride dense + BM25 dans Qdrant")
    ap.add_argument("--csv", default="data/processed/tickets_clean.csv")
    ap.add_argument("--strategy", choices=list(COLLECTIONS), default="body")
    ap.add_argument("--limit", type=int, help="Nombre de tickets (tirage fixe, emboîté)")
    ap.add_argument("--recreate", action="store_true", help="Supprime et recrée la collection")
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    for c in TEXT_COLS:
        df[c] = df[c].fillna("").astype(str)
    if args.limit:
        # mélange fixe : les 2000 premiers font partie des 5000 premiers, etc.
        df = df.sample(frac=1, random_state=42).head(args.limit).sort_index()
    log.info(f"{len(df)} tickets à indexer, stratégie '{args.strategy}'")

    # 1. découpage de tous les tickets
    items = []  # (identifiant, texte, ticket, numéro du chunk)
    for row in df.itertuples(index=False):
        for k, text in enumerate(make_chunks(row, args.strategy)):
            items.append((point_id(args.strategy, row.ticket_id, k), text, row, k))
    log.info(f"{len(items)} chunks au total")

    # 2. collection et reprise
    client = get_client()
    name = COLLECTIONS[args.strategy]
    resumed = create_collection(client, name, args.recreate)
    if resumed:
        done = existing_ids(client, name)
        items = [it for it in items if it[0] not in done]
        log.info(f"{len(done)} points déjà présents, {len(items)} chunks restent à vectoriser")

    # 3. vectorisation + insertion par lots
    t0 = time.time()
    for start in tqdm(range(0, len(items), args.batch_size), desc="Ingestion", unit="lot"):
        batch = items[start:start + args.batch_size]
        texts = [b[1] for b in batch]
        langs = [detect_lang(t) for t in texts]
        dense, sparse = embed_batch(texts, langs)
        points = []
        for (pid, text, row, k), lang, d, s in zip(batch, langs, dense, sparse):
            points.append(qm.PointStruct(
                id=pid,
                vector={
                    DENSE_NAME: d.tolist(),
                    SPARSE_NAME: qm.SparseVector(indices=s.indices.tolist(), values=s.values.tolist()),
                },
                payload={
                    "ticket_id": int(row.ticket_id),
                    "chunk_index": k,
                    "strategy": args.strategy,
                    "content": text,
                    "subject": row.subject,
                    "answer": row.answer,
                    "queue": row.queue,
                    "type": row.type,
                    "priority": row.priority,
                    "language": row.language,
                    "text_lang": lang,
                    "source_type": "ticket",
                },
            ))
        client.upsert(collection_name=name, points=points, wait=True)

    secondes = time.time() - t0
    total = client.count(name, exact=True).count
    log.info(f"Terminé en {secondes:.0f} s")
    log.info(f"Points dans '{name}' : {total}")


if __name__ == "__main__":
    main()