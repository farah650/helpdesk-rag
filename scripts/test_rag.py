from retrieval import search, top_tickets

query = "I cannot connect to the VPN after the latest update"

# Premier appel : charge les modèles (latence non représentative)
search(query, mode="rerank")

for mode in ["sparse", "dense", "hybrid", "rerank"]:
    hits = search(query, mode=mode, k=20)

    print(f"\n--- {mode} : {len(hits)} résultats ---")
    for h in hits[:3]:
        score = h.get("rerank_score", h["score"])
        extrait = h["content"][:100].replace("\n", " ")
        print(h["rank"], h["ticket_id"], round(score, 4), extrait)

    print("Top tickets :", top_tickets(hits))