"""Benchmark du chunking et de la recherche.

Pour chaque question de eval/questions.jsonl, interroge chaque collection
(une par stratégie de chunking) avec 4 configurations :
  sparse (BM25 seul) | dense seul | hybride (RRF) | hybride + reranker

Les chunks sont regroupés par ticket_id avant de regarder le top 3.
Métriques : hit rate top 3, MRR (sur les 10 premiers tickets), points Qdrant, latence.

Utilisation :
  python scripts/benchmark_chunking.py --max-questions 3 --configs sparse,dense,hybrid --out-dir eval/results/test
  python scripts/benchmark_chunking.py
"""
import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

from common import COLLECTIONS, get_client, get_dense, get_sparse
from retrieval import get_reranker, rerank, search_dense, search_hybrid, search_sparse

CONFIGS = ["sparse", "dense", "hybrid", "rerank"]
CONFIG_LABELS = {
    "sparse": "Sparse seul",
    "dense": "Dense seul",
    "hybrid": "Hybride",
    "rerank": "Hybride + reranker",
}
GROUPS = ["TOUS", "identifiants", "paraphrases", "filtres"]
STRATEGY_LABELS = {
    "full": "A. Ticket entier (sujet+corps+réponse)",
    "body": "B. Problème seul (sujet+corps)",
    "rec512": "C. Récursif 512/64 (Ahmed)",
}
HIT_AT = 3
MRR_CUTOFF = 10


def ordered_tickets(hits):
    """Liste des ticket_id dans l'ordre, sans doublon (les chunks d'un même ticket sont regroupés)."""
    seen = []
    for h in hits:
        if h["ticket_id"] not in seen:
            seen.append(h["ticket_id"])
    return seen


def rank_of(tickets, expected):
    return tickets.index(expected) + 1 if expected in tickets else None


def to_filters(f):
    """Convertit les filtres d'une question en arguments des fonctions de recherche."""
    out = {}
    if f.get("queue"):
        out["queue"] = f["queue"]
    if f.get("priority"):
        out["priority"] = f["priority"]
    if f.get("type"):
        out["ticket_type"] = f["type"]
    if f.get("language"):
        out["language"] = f["language"]
    return out


def load_questions(path, max_questions):
    qs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                qs.append(json.loads(line))
    return qs[:max_questions] if max_questions else qs


def pct(x):
    return f"{x * 100:.0f} %"


def build_markdown(rows, strategies, configs, table_config):
    """Tableaux Markdown pour le README."""
    idx = {(r["strategie"], r["config"], r["groupe"]): r for r in rows}
    out = []

    out.append("### Hit@3 (MRR) par stratégie et par configuration, toutes questions\n")
    out.append("| Stratégie | " + " | ".join(CONFIG_LABELS[c] for c in configs) + " |")
    out.append("|---|" + "---|" * len(configs))
    for s in strategies:
        cells = []
        for c in configs:
            r = idx[(s, c, "TOUS")]
            cells.append(f"{pct(r['hit_at_3'])} ({r['mrr_at_10']:.2f})")
        out.append(f"| {STRATEGY_LABELS[s]} | " + " | ".join(cells) + " |")

    out.append(f"\n### Tableau du plan : configuration « {CONFIG_LABELS[table_config]} »\n")
    out.append("| Stratégie | Hit@3 | MRR | Points Qdrant | Latence (ms) |")
    out.append("|---|---|---|---|---|")
    for s in strategies:
        r = idx[(s, table_config, "TOUS")]
        out.append(f"| {STRATEGY_LABELS[s]} | {pct(r['hit_at_3'])} | {r['mrr_at_10']:.2f} | "
                   f"{r['points_qdrant']} | {r['latence_ms']:.0f} |")

    out.append(f"\n### Hit@3 par groupe de questions : configuration « {CONFIG_LABELS[table_config]} »\n")
    out.append("| Stratégie | Identifiants | Paraphrases | Filtres |")
    out.append("|---|---|---|---|")
    for s in strategies:
        cells = []
        for g in ["identifiants", "paraphrases", "filtres"]:
            r = idx.get((s, table_config, g))
            cells.append(f"{pct(r['hit_at_3'])} ({r['n_questions']} q.)" if r else "-")
        out.append(f"| {STRATEGY_LABELS[s]} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description="Benchmark du chunking (hit rate top 3, MRR, latence)")
    ap.add_argument("--questions", default="eval/questions.jsonl")
    ap.add_argument("--strategies", default="full,body,rec512")
    ap.add_argument("--configs", default=",".join(CONFIGS))
    ap.add_argument("--k", type=int, default=30, help="Candidats de l'étage 1")
    ap.add_argument("--rerank-k", type=int, default=20, help="Candidats relus par le reranker")
    ap.add_argument("--max-questions", type=int, default=0, help="0 = toutes")
    ap.add_argument("--out-dir", default="eval/results")
    args = ap.parse_args()

    strategies = [s.strip() for s in args.strategies.split(",")]
    configs = [c.strip() for c in args.configs.split(",")]
    questions = load_questions(args.questions, args.max_questions)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{len(questions)} questions | stratégies : {strategies} | configurations : {configs}")

    # Chargement des modèles AVANT de mesurer (la latence ne doit pas les compter)
    print("Chargement des modèles...")
    get_dense()
    get_sparse("en")
    get_sparse("de")
    if "rerank" in configs:
        get_reranker()

    client = get_client()
    points = {s: client.count(COLLECTIONS[s], exact=True).count for s in strategies}

    details = []  # une ligne par (question, stratégie, configuration)
    for s in strategies:
        coll = COLLECTIONS[s]
        print(f"\n=== {coll} ({points[s]} points) ===", flush=True)
        for q in questions:
            query, expected = q["question"], q["expected_ticket_id"]
            flt = to_filters(q.get("filters", {}))
            res = {}  # config -> (liste de chunks, millisecondes)

            if "sparse" in configs:
                t = time.perf_counter()
                hits = search_sparse(query, coll, args.k, **flt)
                res["sparse"] = (hits, (time.perf_counter() - t) * 1000)
            if "dense" in configs:
                t = time.perf_counter()
                hits = search_dense(query, coll, args.k, **flt)
                res["dense"] = (hits, (time.perf_counter() - t) * 1000)
            if "hybrid" in configs or "rerank" in configs:
                t = time.perf_counter()
                hyb = search_hybrid(query, coll, args.k, **flt)
                ms_hyb = (time.perf_counter() - t) * 1000
                if "hybrid" in configs:
                    res["hybrid"] = (hyb, ms_hyb)
                if "rerank" in configs:
                    t = time.perf_counter()
                    rr = rerank(query, hyb[:args.rerank_k])
                    res["rerank"] = (rr, ms_hyb + (time.perf_counter() - t) * 1000)

            line = []
            for c in configs:
                hits, ms = res[c]
                rk = rank_of(ordered_tickets(hits), expected)
                hit = 1 if (rk is not None and rk <= HIT_AT) else 0
                rr_val = 1 / rk if (rk is not None and rk <= MRR_CUTOFF) else 0.0
                details.append({
                    "strategie": s, "collection": coll, "config": c, "question_id": q["id"],
                    "groupe": q["group"], "expected_ticket_id": expected,
                    "rang": rk if rk is not None else "", "hit_at_3": hit,
                    "rr": round(rr_val, 4), "latence_ms": round(ms, 1),
                })
                line.append(f"{c}:{rk if rk else '-'}")
            print(f"  {q['id']} ({q['group']}) rang du bon ticket -> " + "  ".join(line), flush=True)

    # Agrégation : stratégie x configuration x groupe
    agg = defaultdict(lambda: {"n": 0, "hit": 0, "rr": 0.0, "ms": 0.0})
    for d in details:
        for g in ("TOUS", d["groupe"]):
            a = agg[(d["strategie"], d["config"], g)]
            a["n"] += 1
            a["hit"] += d["hit_at_3"]
            a["rr"] += d["rr"]
            a["ms"] += d["latence_ms"]

    rows = []
    for s in strategies:
        for c in configs:
            for g in GROUPS:
                a = agg.get((s, c, g))
                if not a:
                    continue
                rows.append({
                    "strategie": s, "collection": COLLECTIONS[s], "config": c, "groupe": g,
                    "n_questions": a["n"],
                    "hit_at_3": round(a["hit"] / a["n"], 4),
                    "mrr_at_10": round(a["rr"] / a["n"], 4),
                    "points_qdrant": points[s],
                    "latence_ms": round(a["ms"] / a["n"], 1),
                })

    with open(out_dir / "chunking_benchmark.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(out_dir / "chunking_details.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(details[0].keys()))
        w.writeheader()
        w.writerows(details)

    table_config = "rerank" if "rerank" in configs else configs[-1]
    md = build_markdown(rows, strategies, configs, table_config)
    (out_dir / "chunking_benchmark.md").write_text(md, encoding="utf-8")

    print("\n" + md)
    print(f"\nFichiers écrits dans {out_dir} : chunking_benchmark.csv, chunking_details.csv, chunking_benchmark.md")


if __name__ == "__main__":
    main()