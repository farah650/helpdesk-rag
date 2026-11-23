"""Vérifie eval/questions.jsonl avant de lancer le benchmark.

Contrôles : JSON valide, ids uniques, nombre de questions par groupe,
ticket attendu présent dans chaque collection, filtres cohérents avec le ticket visé.

Utilisation :
  python scripts/check_questions.py
"""
import collections
import json
import sys

from qdrant_client.http import models as qm

from common import COLLECTIONS, get_client

QFILE = "eval/questions.jsonl"
GROUPES = {"identifiants", "paraphrases", "filtres"}
LANGUES = {"en", "de"}

client = get_client()

# 1. lecture du fichier
questions = []
with open(QFILE, encoding="utf-8") as f:
    for n, line in enumerate(f, start=1):
        if not line.strip():
            continue
        try:
            questions.append(json.loads(line))
        except json.JSONDecodeError as e:
            sys.exit(f"Ligne {n} invalide : {e}")


def compter(collection: str, ticket_id: int, filters: dict) -> int:
    must = [qm.FieldCondition(key="ticket_id", match=qm.MatchValue(value=ticket_id))]
    for k, v in filters.items():
        must.append(qm.FieldCondition(key=k, match=qm.MatchValue(value=v)))
    return client.count(collection, count_filter=qm.Filter(must=must), exact=True).count


problemes = []

# 2. champs, doublons, groupes, langues
ids = [q.get("id") for q in questions]
for i, c in collections.Counter(ids).items():
    if c > 1:
        problemes.append(f"id en double : {i}")
tickets = collections.Counter(q.get("expected_ticket_id") for q in questions)
for t, c in tickets.items():
    if c > 1:
        problemes.append(f"ticket attendu utilisé par {c} questions : {t}")
for q in questions:
    for champ in ("id", "question", "expected_ticket_id", "group", "language", "filters"):
        if champ not in q:
            problemes.append(f"{q.get('id', '?')} : champ manquant '{champ}'")
    if q.get("group") not in GROUPES:
        problemes.append(f"{q.get('id')} : groupe inconnu '{q.get('group')}'")
    if q.get("language") not in LANGUES:
        problemes.append(f"{q.get('id')} : langue inconnue '{q.get('language')}'")
    if q.get("group") == "filtres" and not q.get("filters"):
        problemes.append(f"{q.get('id')} : groupe 'filtres' sans filtre")

# 3. ticket attendu dans chaque collection, et compatible avec les filtres
for q in questions:
    if "expected_ticket_id" not in q:
        continue
    for nom in COLLECTIONS.values():
        if compter(nom, q["expected_ticket_id"], {}) < 1:
            problemes.append(f"{q['id']} : ticket {q['expected_ticket_id']} absent de {nom}")
    if q.get("filters"):
        if compter(COLLECTIONS["body"], q["expected_ticket_id"], q["filters"]) < 1:
            problemes.append(f"{q['id']} : le ticket {q['expected_ticket_id']} ne correspond pas aux filtres {q['filters']}")

# 4. résumé
print(f"{len(questions)} questions")
print(dict(collections.Counter(q.get("group") for q in questions)))
print(dict(collections.Counter(q.get("language") for q in questions)))
if problemes:
    print(f"\n{len(problemes)} problème(s) :")
    for p in problemes:
        print("  -", p)
else:
    print("\nProblèmes : aucun")