import asyncio, json, os
import pandas as pd
from dotenv import load_dotenv
from openai import AsyncOpenAI
from ragas.llms import llm_factory
import re
from ragas.embeddings import HuggingFaceEmbeddings
from ragas.metrics.collections import Faithfulness, AnswerRelevancy




load_dotenv()
JUDGE = "gemini-3.5-flash-lite"
EMBED = "paraphrase-multilingual-MiniLM-L12-v2"
N_EVALUATION = 5
STRICTNESS = 3                                 # nombre de questions évaluées (3 à 5)
EMBEDDING_DEVICE = os.getenv("EMBEDDING_DEVICE")

embeddings = HuggingFaceEmbeddings(
    model=EMBED,
    device=EMBEDDING_DEVICE,
    normalize_embeddings=True
)
client = AsyncOpenAI(api_key=os.environ["GEMINI_API_KEY"],
                     base_url="https://generativelanguage.googleapis.com/v1beta/openai/")
llm = llm_factory(JUDGE, client=client, max_tokens=4096)
faith = Faithfulness(llm=llm)
relev = AnswerRelevancy(llm=llm,embeddings=embeddings, strictness=STRICTNESS)

rows = [json.loads(l) for l in open("eval/golden/engine_outputs.jsonl", encoding="utf-8")]
real = [r for r in rows if r["expected"] == "answer"]
answered = [r for r in real if r["answerable"]][:N_EVALUATION]


async def score(question, answer, contexts):
    f = await faith.ascore(user_input=question, response=answer, retrieved_contexts=contexts)
    a = await relev.ascore(user_input=question, response=answer)
    return f.value, a.value


async def main():
    results = []
    for r in answered:
        retrieved_ids = set(re.findall(
         r"\[Ticket\s+(\d+)\]",
         " ".join(r["contexts"])
        ))

        cited_ids = set(re.findall(
          r"ticket\s+(\d+)",
          r["answer"],
          re.IGNORECASE
        ))

        hit = bool(cited_ids) and cited_ids.issubset(retrieved_ids)
        try:
            f, a = await score(r["question"], r["answer"], r["contexts"])
        except Exception as e:
            print("échec :", r["question"][:50], "->", e)
            f = a = None
        results.append({"question": r["question"][:60], "faithfulness": f,
                        "answer_relevancy": a, "ticket_retrouvé": hit})
        await asyncio.sleep(15)

    df = pd.DataFrame(results)
    df.to_csv("eval/ragas_scores.csv", index=False)
    print(df.round(3).to_string(index=False))
    print(df[["faithfulness", "answer_relevancy"]].mean().round(3))
    print("échecs du juge :", df["faithfulness"].isna().sum(), "/", len(df))

    # contrôle : une phrase inventée doit faire baisser la faithfulness
    if results and results[0]["faithfulness"] is not None:
     try:
        faux = answered[0]["answer"] + (
            "\n- Also reboot the main server and notify the vendor within 24 hours."
        )

        f_faux, _ = await score(
            answered[0]["question"],
            faux,
            answered[0]["contexts"]
        )

        if f_faux is not None:
            print(
                f"Contrôle : faithfulness "
                f"{results[0]['faithfulness']:.2f} -> {f_faux:.2f}"
            )

     except Exception as e:
       print("Échec du contrôle :", repr(e))
    ab = [r for r in rows if r["expected"] == "abstain"]
    print(f"abstentions correctes : {sum(not r['answerable'] for r in ab)} / {len(ab)}")
    print(f"abstentions à tort    : {len(real) - len([r for r in real if r['answerable']])} / {len(real)}")
    print("temps moyen par question (s) :", round(sum(r["seconds"] for r in rows) / len(rows), 1))

asyncio.run(main())