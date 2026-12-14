#!/usr/bin/env python3
"""Validate a served embedding model: dimension, L2 norm, and retrieval ranking."""
import json, math, sys, urllib.request

port, model = sys.argv[1], sys.argv[2]
URL = f"http://localhost:{port}/v1/embeddings"

def embed(texts):
    req = urllib.request.Request(URL, json.dumps({"model": model, "input": texts}).encode(),
                                 {"Content-Type": "application/json"})
    return [d["embedding"] for d in json.load(urllib.request.urlopen(req, timeout=600))["data"]]

queries = ["query: How is AI improving robots?", "query: What is the capital of France?"]
docs = ["passage: AI enables robots to perceive, plan, and act autonomously.",
        "passage: Paris is the capital and largest city of France.",
        "passage: Photosynthesis converts light energy into chemical energy in plants."]
q, d = embed(queries), embed(docs)
dim = len(q[0])
norms = [math.sqrt(sum(x * x for x in v)) for v in q + d]
dot = lambda a, b: sum(x * y for x, y in zip(a, b))
scores = [[dot(qi, dj) for dj in d] for qi in q]
for qi, row in zip(queries, scores):
    print(qi, [round(s, 4) for s in row])
ok = dim == 2048 and all(abs(n - 1) < 1e-2 for n in norms) and scores[0].index(max(scores[0])) == 0 \
    and scores[1].index(max(scores[1])) == 1
print(f"dim={dim} norms in [{min(norms):.4f},{max(norms):.4f}]")
print("VALIDATION", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
