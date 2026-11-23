"""Test à la main de la recherche.

Exemples :
  python scripts/search_test.py "synchronization problems between ClickUp and GitLab" --mode rerank
  python scripts/search_test.py "unauthorized access to medical records" --mode rerank --queue "IT Support"
"""
import argparse
import time

from common import CHOSEN_COLLECTION
from retrieval import search, top_tickets

ap = argparse.ArgumentParser()
ap.add_argument("query")
ap.add_argument("--mode", choices=["sparse", "dense", "hybrid", "rerank"], default="hybrid")
ap.add_argument("--collection", default=CHOSEN_COLLECTION)
ap.add_argument("--k", type=int, default=30)
ap.add_argument("--top", type=int, default=3)
ap.add_argument("--queue")
ap.add_argument("--priority")
args = ap.parse_args()

t0 = time.time()
hits = search(args.query, args.mode, args.collection, args.k,
              queue=args.queue, priority=args.priority)
duree = time.time() - t0

print(f"\nMode : {args.mode} | collection : {args.collection} | {len(hits)} résultats | {duree:.2f} s")
print(f"Top {args.top} tickets : {top_tickets(hits, args.top)}\n")
for h in hits[:args.top]:
    score = h.get("rerank_score", h["score"])
    print(f"#{h['ticket_id']} | score {score:.3f} | {h['queue']} | {h['priority']} | {h['subject'][:70]}")
    print(f"    Réponse : {h['answer'][:110]}\n")