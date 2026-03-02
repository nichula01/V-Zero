from flask import Flask, request, jsonify
import argparse, json, os
from collections import Counter
import torch
from PIL import Image

# safer import across transformers versions
try:
    from transformers import AutoProcessor, AutoModelForVision2Seq as AutoModel
except Exception:
    from transformers import AutoProcessor, AutoModelForCausalLM as AutoModel

def normalize_yesno(text: str) -> str:
    low = text.strip().lower()
    if "<answer>" in low and "</answer>" in low:
        low = low.split("<answer>",1)[1].split("</answer>",1)[0].strip()
    if low.startswith("yes") or low.startswith("true"): return "yes"
    if low.startswith("no")  or low.startswith("false"): return "no"
    if "yes" in low and "no" not in low: return "yes"
    if "no" in low and "yes" not in low: return "no"
    return "other"

app = Flask(__name__)
ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=5000)
ap.add_argument("--model_path", type=str, required=True)
ap.add_argument("--n", type=int, default=10)
ap.add_argument("--max_new_tokens", type=int, default=64)
ap.add_argument("--temperature", type=float, default=1.0)
ap.add_argument("--top_p", type=float, default=0.9)
args = ap.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
model = AutoModel.from_pretrained(
    args.model_path,
    torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
    device_map="auto",
    trust_remote_code=True,
)
model.eval()

def run_samples(image_path: str, question: str, n: int):
    img = Image.open(image_path).convert("RGB")
    messages = [{"role":"user","content":[{"type":"image"},{"type":"text","text":question}]}]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[prompt], images=[img], padding=True, return_tensors="pt").to(device)

    outs = []
    with torch.no_grad():
        for _ in range(n):
            gen = model.generate(
                **inputs,
                do_sample=True,
                temperature=args.temperature,
                top_p=args.top_p,
                max_new_tokens=args.max_new_tokens,
            )
            new_tokens = gen[:, inputs["input_ids"].shape[1]:]
            txt = processor.batch_decode(new_tokens, skip_special_tokens=True)[0]
            outs.append(txt)
    norm = [normalize_yesno(x) for x in outs]
    return outs, norm

@app.route("/hello", methods=["GET"])
def hello():
    name = request.args.get("name")
    with open(name, "r") as f:
        data = json.load(f)
    os.remove(name)

    results = []
    for item in data:
        img = item.get("image_path","")
        q = item.get("question","")
        ent = (item.get("entity","") or "").strip().lower()
        present = set([str(x).lower() for x in item.get("present_entities", [])])

        outs, norm = run_samples(img, q, args.n) if (img and q) else ([], [])
        c = Counter(norm)
        majority, maj_ct = c.most_common(1)[0] if norm else ("other", 0)
        p_hat = maj_ct / len(norm) if norm else 0.0
        yes_rate = c.get("yes", 0) / len(norm) if norm else 0.0
        label = ("yes" if ent in present else "no") if (ent and present) else None

        results.append({"question": q, "entity": ent, "image_path": img, "label": label,
                        "p_hat": float(p_hat), "yes_rate": float(yes_rate),
                        "majority": majority, "results": outs, "norm": norm})

    out_path = name.replace(".json","_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    return jsonify({"out": out_path, "n": len(results)})

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=args.port, threaded=True)
