
import pandas as pd
import re

df = pd.read_csv("data/processed/tickets_clean.csv")

df["answer"] = df["answer"].fillna("").astype(str).str.strip()
df["body"] = df["body"].fillna("").astype(str).str.strip()
df["subject"] = df["subject"].fillna("").astype(str).str.strip()

df = df[
    df["answer"].str.len().between(150, 1000)
    & df["body"].str.len().between(100, 800)
    & df["subject"].str.len().between(10, 200)
].copy()

boilerplate = [
    r"\[phone\]",
    r"\[account number\]",
    r"\[email\]",
    r"contact us",
    r"call at",
    r"schedule a call",
    r"please provide more information",
    r"please provide further details",
    r"under investigation",
    r"we are investigating",
    r"we will get back to you",
    r"weitere informationen",
    r"bitte geben sie.*details",
    r"telefonisch.*besprechen",
]

pattern = re.compile("|".join(boilerplate), re.IGNORECASE)

df = df[~df["answer"].str.contains(pattern, na=False)].copy()

def calculate_score(answer):
    score = 0

    sentences = re.split(r"[.!?]+", answer)
    score += min(len([s for s in sentences if len(s.strip()) > 20]), 4)

    concrete_terms = [
        "configure", "install", "enable", "disable", "update",
        "encryption", "access", "security", "database",
        "backup", "restart", "settings", "steps", "solution",
        "configuration", "monitoring", "audit",
        "verschlüsselung", "zugriff", "sicherheit",
        "konfigurieren", "aktualisieren", "einstellungen"
    ]

    score += sum(
        2 for term in concrete_terms
        if term in answer.lower()
    )

    return score

df["candidate_score"] = df["answer"].apply(calculate_score)

candidates = []

for language in ["en", "de"]:
    group = df[df["language"] == language].copy()

    group = group.sort_values(
        "candidate_score",
        ascending=False
    ).head(30)

    selected = group.sample(
        n=min(10, len(group)),
        random_state=7
    )

    candidates.append(selected)

cand = pd.concat(candidates)

cand = cand.assign(
    question=cand["subject"],
    context="Subject: " + cand["subject"] + "\nProblem: " + cand["body"],
    ground_truth=cand["answer"],
    source_ticket_id=cand["ticket_id"],
    expected="answer"
)

output = cand[
    [
        "source_ticket_id",
        "language",
        "queue",
        "question",
        "context",
        "ground_truth",
        "expected",
        "candidate_score"
    ]
]

output.to_csv(
    "eval/golden_candidat.csv",
    index=False
)

print("Nombre de candidats :", len(output))
print("\nRépartition par langue :")
print(output["language"].value_counts())
print("\nFichier généré : eval/results/golden_candidat.csv")
