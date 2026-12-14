#!/usr/bin/env python3
"""Build an OCR image dataset for `vllm bench serve --dataset-name custom_image` (and ground truth for validation).
Source: echo840/OCRBench (HF). Writes data/ocr/images/*.png, data/ocr/ocr_image_data.jsonl and data/ocr/answers.jsonl.
usage: prepare_ocr_data.py [num_samples=100]
"""
import json, os, sys, urllib.request

N = int(sys.argv[1]) if len(sys.argv) > 1 else 100
out = os.path.join(os.path.dirname(__file__), "..", "data", "ocr")
os.makedirs(f"{out}/images", exist_ok=True)
OCR_TYPES = {"Regular Text Recognition", "Irregular Text Recognition", "Artistic Text Recognition",
             "Handwriting Recognition", "Digit String Recognition", "Non-Semantic Text Recognition"}
rows, offset = [], 0
while len(rows) < N and offset < 1000:
    url = ("https://datasets-server.huggingface.co/rows?dataset=echo840/OCRBench&config=default&split=test"
           f"&offset={offset}&length=100")
    for r in json.load(urllib.request.urlopen(url, timeout=120))["rows"]:
        if r["row"].get("question_type") in OCR_TYPES:
            rows.append(r["row"])
    offset += 100
rows = rows[:N]
with open(f"{out}/ocr_image_data.jsonl", "w") as f, open(f"{out}/answers.jsonl", "w") as g:
    for i, r in enumerate(rows):
        path = os.path.abspath(f"{out}/images/{i:04d}.png")
        urllib.request.urlretrieve(r["image"]["src"], path)
        prompt = "Read the text in the image and output only the text."
        f.write(json.dumps({"prompt": prompt, "image_files": [path]}) + "\n")
        g.write(json.dumps({"image": path, "prompt": prompt, "answer": r["answer"]}) + "\n")
print(f"wrote {len(rows)} OCR samples to {os.path.abspath(out)}")
