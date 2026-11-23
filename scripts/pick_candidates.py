"""Tire au hasard des tickets de l'index pour écrire les questions de test.

Exclut les tickets déjà utilisés dans eval/questions.jsonl et ceux des fichiers
eval/candidates_seed*.txt déjà générés (sauf le fichier en cours d'écriture).

Utilisation :
  python scripts/pick_candidates.py --n 20 --seed 2
Écrit le résultat dans eval/candidates_seed2.txt
"""
import argparse
import json
import re
from pathlib import Path

import pandas as pd

from common import detect_lang

ap = argparse.ArgumentParser()
ap.add_argument("--csv", default="data/processed/tickets_clean.csv")
ap.add_argument("--n", type=int, default=20)
ap.add_argument("--seed", type=int, default=2)
args = ap.parse_args()

df = pd.read_csv(args.csv)
for c in ["subject", "body", "answer", "queue", "priority", "type", "language"]:
    df[c] = df[c].fillna("").astype(str)

# les 5000 tickets indexés dans Qdrant (même tirage que ingest_hybrid.py)
df = df.sample(frac=1, random_state=42).head(5000)
df = df[df["body"].str.len() >= 80]

# tickets à exclure : questions déjà écrites + candidats déjà tirés (autres seeds)
exclus = set()
qfile = Path("eval/questions.jsonl")
if qfile.exists():
    for line in qfile.read_text(encoding="utf-8").splitlines():
        if line.strip():
            exclus.add(json.loads(line)["expected_ticket_id"])
for f in Path("eval").glob("candidates_seed*.txt"):
    if f.name == f"candidates_seed{args.seed}.txt":
        continue
    exclus.update(int(x) for x in re.findall(r"ticket_id: (\d+)", f.read_text(encoding="utf-8")))
df = df[~df["ticket_id"].isin(exclus)]
print(f"{len(exclus)} tickets exclus, {len(df)} disponibles")

sel = df.sample(args.n, random_state=args.seed)

lignes = []
for r in sel.itertuples(index=False):
    lang = detect_lang(f"{r.subject} {r.body}")
    lignes.append(
        f"ticket_id: {r.ticket_id} | langue: {lang} | queue: {r.queue} | "
        f"priority: {r.priority} | type: {r.type}\n"
        f"sujet: {r.subject}\n"
        f"corps: {r.body[:260]}\n"
        + "-" * 40
    )

out = Path("eval") / f"candidates_seed{args.seed}.txt"
out.parent.mkdir(exist_ok=True)
out.write_text("\n".join(lignes), encoding="utf-8")
print(f"{len(sel)} candidats écrits dans {out}")