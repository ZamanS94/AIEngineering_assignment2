#generating gold-standard answers for the selected questions using openai model

import os, json, csv, random
from openai import OpenAI
from dotenv import load_dotenv
load_dotenv()

llm = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
MODEL = "gpt-4o"
N_PER_TYPE = 120

master = {r["id"]: r for r in json.load(open("./data/questions_master.json", encoding="utf-8"))}
edited = list(csv.DictReader(open("./data/questions.csv", encoding="utf-8-sig", newline="")))
edited = [k for k in edited if int(k["id"]) in master]

random.seed(42)
chosen = []
for t in ["factual", "explanation", "open_ended"]:
    pool = [k for k in edited if master[int(k["id"])]["type"] == t]
    chosen += random.sample(pool, min(N_PER_TYPE, len(pool)))
chosen.sort(key=lambda k: int(k["id"]))

def answer(q, passage):
    prompt = (f"Passage:\n{passage}\n\nQuestion: {q}\n\n"
              "Answer in 1-3 sentences using only the passage. "
              "Do not mention 'the passage'. Reply with the answer only.")
    r = llm.chat.completions.create(model=MODEL, temperature=0,
        messages=[{"role": "user", "content": prompt}])
    return r.choices[0].message.content.strip()

final = []
for k in chosen:
    row = dict(master[int(k["id"])])
    row["question"] = k["question"].strip()
    try:
        row["reference_answer"] = answer(row["question"], row["source_passage"])
    except Exception as e:
        print("failed:", row["id"], e); continue
    final.append(row)

json.dump(final, open("./data/test_set.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(len(final), "rows saved")