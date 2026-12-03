# are generating answer using the RAG system endpoint
import json, os, time, requests
from dotenv import load_dotenv
load_dotenv()

URL = os.environ["RAG_BASE_URL"].rstrip("/") + "/v1/chat/completions"
HEADERS = {"Authorization": f"Bearer {os.environ['RAG_API_KEY']}"}
LIMIT = None   # 3 for testing
OUT = "data/RAGsystem_output.json"

testset = json.load(open("data/test_set.json", encoding="utf-8"))[:LIMIT]
out = json.load(open(OUT, encoding="utf-8")) if os.path.exists(OUT) else []
done = {r["id"] for r in out}

for item in testset:
    if item["id"] in done:
        continue
    for attempt in range(2):
        t0 = time.time()
        r = requests.post(URL, headers=HEADERS, timeout=120,
                          json={"messages": [{"role": "user", "content": item["question"]}]})
        latency = round(time.time() - t0, 2)
        if r.ok:
            break
        print("  id", item["id"], "HTTP", r.status_code, "- waiting 5 s")
        time.sleep(5)
    else:
        continue          
    d = r.json()
    ctxs = d.get("contexts", [])
    out.append({
        "id": item["id"],
        "latency_s": latency,
        "response": d["choices"][0]["message"]["content"],
        "retrieved_contexts": [c["text"] for c in ctxs],
        "sources": [{"source": c.get("source"), "score": c.get("score")} for c in ctxs],
        "raw": d,
    })
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("id", item["id"], f"{latency}s,", len(ctxs), "contexts")

print(len(out), "answers saved")