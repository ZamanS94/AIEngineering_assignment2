import json, re
import pandas as pd

N = ["context_precision", "context_recall", "faithfulness", "answer_relevancy", "factual_correctness"]


def clean(s):
    s = "".join(c for c in str(s).lower().replace(".pdf", "") if c.isalnum())
    return re.sub(r"^\d+", "", s)


def show(i, scores, tests, outs):
    r, o, t = scores[scores["id"] == i].iloc[0], outs[i], tests[i]
    return (f"ID {i} ({r['type']}) hit={r['hit']} abstain={r['abstain']} avg={r['avg']:.2f}\n"
            f"Scores: " + ", ".join(f"{n}={r[n]:.2f}" for n in N) + "\n"
            f"Q: {t['question']}\nReference: {t['reference_answer']}\n"
            f"Source doc: {t['source_doc']}\n"
            f"Retrieved: {[s['source'] for s in o['sources']]}\n"
            f"Answer: {o['response']}\n"
            + "\n".join(f"  - {c[:300]}" for c in o["retrieved_contexts"]))


SEP = "\n" + "-" * 60 + "\n"

scores = pd.read_csv("data/evaluation/ragas_scores.csv")
tests = {t["id"]: t for t in json.load(open("data/test_set.json", encoding="utf-8"))}
outs = {o["id"]: o for o in json.load(open("data/RAGsystem_output.json", encoding="utf-8"))}

scores["hit"] = scores["id"].map(lambda i: clean(tests[i]["source_doc"]) in
                                 [clean(s["source"]) for s in outs[i]["sources"] if s["source"]])
scores["abstain"] = scores["id"].map(
    lambda i: outs[i]["response"].strip().lower().startswith("i don't know"))
scores["avg"] = scores[N].mean(axis=1)

# retrieval hit vs miss
text = ("1. SCORES: SOURCE RETRIEVED (True) vs MISSED (False)\n"
        + scores.groupby("hit")[N].mean().round(3).to_string()
        + f"\n\nHit: {int(scores.hit.sum())}, missed: {int((~scores.hit).sum())}\n"
        + f"Missed ids: {scores[~scores.hit]['id'].tolist()}\n")

# overall and by question type
text += ("\n2. OVERALL MEAN SCORES\n" + scores[N].mean().round(3).to_string()
         + "\n\nMEAN SCORES BY QUESTION TYPE\n"
         + scores.groupby("type")[N].mean().round(3).to_string()
         + "\n\nHIT RATE BY QUESTION TYPE\n"
         + scores.groupby("type")["hit"].mean().round(3).to_string() + "\n")

# abstentions
text += ("\n3. ABSTENTIONS (answer starts with \"I don't know\")\n"
         f"Rate: {scores.abstain.mean():.3f} ({int(scores.abstain.sum())}/{len(scores)})\n\n"
         "Mean scores: answered (False) vs abstained (True)\n"
         + scores.groupby("abstain")[N].mean().round(3).to_string()
         + "\n\nCount by retrieval hit (rows) and abstention (columns)\n"
         + pd.crosstab(scores.hit, scores.abstain).to_string() + "\n")

# missed but answered anyway
risky = scores[(~scores.hit) & (~scores.abstain)].sort_values("factual_correctness")
text += (f"\n4. MISSED BUT ANSWERED ANYWAY: {len(risky)} questions\n"
         "Read these: each answer is correct, wrong or invented.\n"
         + risky[["id", "type", "faithfulness", "factual_correctness"]].round(2).to_string(index=False)
         + "\n\nDETAILS\n"
         + SEP.join(show(i, scores, tests, outs) for i in risky["id"]) + "\n")

# lowest-scoring cases
text += ("\n5. 8 LOWEST-SCORING CASES\n"
         + SEP.join(show(i, scores, tests, outs) for i in scores.sort_values("avg")["id"].head(8)))

open("data/evaluation/analysis_results.txt", "w", encoding="utf-8").write(text)
print(f"Saved {len(text)} characters to data/evaluation/analysis_results.txt")