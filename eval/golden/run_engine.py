import json, time
import pandas as pd
from app.services.rag_engine import answer_question

gold = pd.read_csv("eval/golden/golden_dataset.csv", encoding="utf-8-sig").fillna("")
with open("eval/golden/engine_outputs.jsonl", "w", encoding="utf-8") as f:
    for _, row in gold.iterrows():
        t = time.time()
        r = answer_question(row["question"])
        f.write(json.dumps({
            "question": row["question"], "context": row["context"],
            "ground_truth": row["ground_truth"], "expected": row["expected"],
            "answer": r.answer, "answerable": r.answerable,
            "abstention_reason": r.abstention_reason, "contexts": r.contexts,
            "top_score": r.top_score, "seconds": round(time.time() - t, 1),
        }, ensure_ascii=False) + "\n")
        print(f"{row['question'][:60]} -> {'réponse' if r.answerable else 'abstention'}")