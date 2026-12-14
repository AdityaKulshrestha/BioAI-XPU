#!/usr/bin/env python3
"""Validate the omni model on OCR images: send images to /v1/chat/completions and check the answer text.
usage: validate_omni.py <port> <model> [num=30]"""
import base64, json, sys, urllib.request

port, model = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 30
rows = [json.loads(l) for l in open(__file__.rsplit("/", 2)[0] + "/data/ocr/answers.jsonl")][:n]

def ask(img, prompt):
    b64 = base64.b64encode(open(img, "rb").read()).decode()
    body = {"model": model, "max_tokens": 1024, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                {"type": "text", "text": prompt}]}]}
    req = urllib.request.Request(f"http://localhost:{port}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=900))["choices"][0]["message"].get("content") or ""

norm = lambda s: "".join(c.lower() for c in s if c.isalnum())
hit = 0
for i, r in enumerate(rows):
    out = ask(r["image"], r["prompt"])
    good = any(norm(a) and norm(a) in norm(out) for a in r["answer"])
    hit += good
    if i < 8 or not good:
        print(f"[{'OK ' if good else 'BAD'}] expected={r['answer']} got={out.strip()[:80]!r}")
acc = hit / len(rows)
print(f"OCR accuracy: {hit}/{len(rows)} = {acc:.1%}")
print("VALIDATION", "PASS" if acc >= 0.5 else "FAIL")
sys.exit(0 if acc >= 0.5 else 1)
