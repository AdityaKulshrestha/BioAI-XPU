#!/usr/bin/env python3
"""Validate a served reranker: text docs must rank by relevance; scores returned via /rerank and /v1/rerank."""
import json, sys, urllib.request

port, model = sys.argv[1], sys.argv[2]

def post(path, body):
    req = urllib.request.Request(f"http://localhost:{port}{path}", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=600))

query = "How is AI improving the intelligence and capabilities of robots?"
docs = ["A biological foundation model designed to analyze DNA, RNA, and protein sequences.",
        "AI enables robots to perceive, plan, and act autonomously.",
        "Paris is the capital of France."]
ok = True
for path in ("/rerank", "/v1/rerank"):
    r = post(path, {"model": model, "query": query, "documents": docs})
    res = sorted(r["results"], key=lambda x: -x["relevance_score"])
    print(path, [(x["index"], round(x["relevance_score"], 4)) for x in res])
    ok &= res[0]["index"] == 1
print("VALIDATION", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
