"""Compare une seule requête sur les 3 collections (chunkings) et les 4 configurations.

Exemples :
  python scripts/compare_query.py "synchronization problems between ClickUp and GitLab" --expected 27673
  python scripts/compare_query.py "My payment failed" --queue "Billing and Payments"
"""
import argparse

from common import COLLECTIONS, get_dense, get_sparse
from retrieval import get_reranker, rerank, search_dense, search_hybrid, search_sparse

ap = argparse.ArgumentParser()
ap.add_argument("query")
ap.add_argument("--expected", type=int, help="ticket_id attendu (pour voir son rang)")
ap.add_argument("--queue")
ap.add_argument("--priority")
ap.add_argument("--type", dest="ticket_type")
ap.add_argument("--k", type=int, default=30, help="candidats de l'étage 1")
ap.add_argument("--rerank-k", type=int, default=20, help="candidats relus par le reranker")
args = ap.parse_args()

filtres = {k: v for k, v in
           {"queue": args.queue, "priority": args.priority, "ticket_type": args.ticket_type}.items() if v}


def tickets_ordonnes(hits):
    """ticket_id dans l'ordre, sans doublon (les chunks d'un même ticket sont regroupés)."""
    vus = []
    for h in hits:
        if h["ticket_id"] not in vus:
            vus.append(h["ticket_id"])
    return vus


def rang(tickets, attendu):
    if attendu is None:
        return ""
    return f" | rang du ticket attendu : {tickets.index(attendu) + 1 if attendu in tickets else '-'}"


print("Chargement des modèles...")
get_dense()
get_sparse("en")
get_sparse("de")
get_reranker()

print(f"\nQuestion : {args.query}")
if filtres:
    print(f"Filtres  : {filtres}")
if args.expected:
    print(f"Ticket attendu : {args.expected}")

for nom in COLLECTIONS.values():
    print(f"\n=== {nom} ===")
    sparse = search_sparse(args.query, nom, args.k, **filtres)
    dense = search_dense(args.query, nom, args.k, **filtres)
    hybrid = search_hybrid(args.query, nom, args.k, **filtres)
    reranked = rerank(args.query, hybrid[:args.rerank_k])
    for etiquette, hits in [("sparse ", sparse), ("dense  ", dense),
                            ("hybride", hybrid), ("rerank ", reranked)]:
        tickets = tickets_ordonnes(hits)
        print(f"  {etiquette}: top 3 {tickets[:3]}{rang(tickets, args.expected)}")