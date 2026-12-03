#to generate questions from the files using the openai model

import os, json, random, glob, csv
from pypdf import PdfReader
from openai import OpenAI
from dotenv import load_dotenv
load_dotenv()

docs = r"C:\agenticAI\RAGAS\documents"
llm = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
MODEL = "gpt-4o"
LIMIT = None   # 3 for testing
CHUNK, STEP = 600, 200

TASKS = {
 "factual": "Ask one specific factual question answerable ONLY from this passage (a number, name, setting or result).",
 "explanation": "Ask one 'why' or 'how' question that needs a multi-sentence answer from this passage.",
 "open_ended": "Ask one short, general, plain-language question about the topic of this passage, "
               "the way a user might type it into a search box, avoiding the passage's exact terms.",
}

def ask(passage, qtype):
    prompt = (f"Passage:\n{passage}\n\nTask: {TASKS[qtype]}\n"
              "Do not mention 'the passage', 'the paper' or figure/table numbers; the question must stand alone.\n"
              'Reply as JSON: {"question": "..."}')
    r = llm.chat.completions.create(model=MODEL, temperature=0.7,
        response_format={"type": "json_object"},
        messages=[{"role": "user", "content": prompt}])
    return json.loads(r.choices[0].message.content)["question"]


def chunks_of(pdf):
    words = " ".join(p.extract_text() or "" for p in PdfReader(pdf).pages).split()
    body = words[int(len(words) * 0.15): int(len(words) * 0.75)]
    chunks = [" ".join(body[i:i + CHUNK]) for i in range(0, max(len(body) - CHUNK, 1), STEP)]
    return random.sample(chunks, 3) if len(chunks) >= 3 else (chunks * 3)[:3]

pdfs = sorted(glob.glob(os.path.join(docs, "**", "*.pdf"), recursive=True))[:LIMIT]
master = []
for pdf in pdfs:
    name = os.path.basename(pdf)
    try:
        for qtype, passage in zip(TASKS, chunks_of(pdf)):
            master.append({"id": len(master) + 1, "source_doc": name, "type": qtype,
                           "question": ask(passage, qtype), "source_passage": passage})
        print("done", name)
    except Exception as e:
        print("failed:", name, e)

os.makedirs("./data", exist_ok=True)
json.dump(master, open("./data/questions_master.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
with open("./data/questions.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["id", "question"])
    for r in master:
        w.writerow([r["id"], r["question"]])
print(len(master), "questions")