import os, json, time, random
import regex as re
import numpy as np
import requests
from collections import Counter
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from sklearn.cluster import AgglomerativeClustering

STORAGE_PATH = os.getenv("STORAGE_PATH", "/tmp")
os.environ["NO_PROXY"] = "0.0.0.0,127.0.0.1"

def format_ok(text: str) -> bool:
    return bool(re.search(r"<think>.*?</think>", text, re.DOTALL)
        and re.search(r"<question>.*?</question>", text, re.DOTALL)
        and re.search(r"<entity>.*?</entity>", text, re.DOTALL))

def parse_question_entity(text: str):
    q = re.findall(r"<question>(.*?)</question>", text, re.DOTALL)
    e = re.findall(r"<entity>(.*?)</entity>", text, re.DOTALL)
    if not q: return None, None
    return q[-1].strip(), (e[-1].strip().lower() if e else "")

def _bleu_dist(sentences):
    n = len(sentences)
    dist = np.zeros((n, n))
    smoother = SmoothingFunction().method1
    for i in range(n):
        for j in range(i, n):
            if i == j:
                score = 1.0
            else:
                score = sentence_bleu([sentences[j].split()], sentences[i].split(), smoothing_function=smoother)
            dist[i, j] = dist[j, i] = 1 - score
    return dist

def repetition_penalty(questions, thr=0.5):
    if not questions: return []
    dist = _bleu_dist(questions)
    cl = AgglomerativeClustering(n_clusters=None, distance_threshold=thr, metric="precomputed", linkage="average")
    labels = cl.fit_predict(dist)
    total = len(questions)
    sizes = Counter(labels)
    ratio = {k: v/total for k,v in sizes.items()}
    return [ratio[l] for l in labels]

def temp_json():
    os.makedirs(f"{STORAGE_PATH}/temp_results", exist_ok=True)
    return f"{STORAGE_PATH}/temp_results/j_{int(time.time()*1000)}_{random.randint(0,99999)}.json"

def call_judge(tasks, port=5000):
    name = temp_json()
    with open(name, "w") as f:
        json.dump(tasks, f)
    requests.get(f"http://0.0.0.0:{port}/hello?name={name}", timeout=600)
    outp = name.replace(".json","_results.json")
    with open(outp, "r") as f:
        res = json.load(f)
    os.remove(outp)
    return res

def compute_score(predicts, ground_truths, file_path: str = ""):
    out = [{"overall": -1.0, "format": 0.0, "accuracy": 0.0} for _ in predicts]
    tasks, idxs = [], []

    for i,(pred,gt) in enumerate(zip(predicts, ground_truths)):
        if not format_ok(pred): continue
        q, ent = parse_question_entity(pred)
        if not q: continue
        try:
            meta = json.loads(gt) if isinstance(gt, str) else {}
        except Exception:
            meta = {}
        img = meta.get("image_path","")
        if not img: continue
        tasks.append({"question": q, "entity": ent, "image_path": img, "present_entities": meta.get("present_entities", [])})
        idxs.append(i)

    if not tasks: return out

    judged = call_judge(tasks, port=5000)
    pens = repetition_penalty([j.get("question","") for j in judged], thr=0.5)

    for k,(j,pen) in enumerate(zip(judged, pens)):
        p_hat = float(j.get("p_hat", 0.0))
        yes_rate = float(j.get("yes_rate", 0.0))
        label = j.get("label", None)

        r_unc = 1.0 - 2.0 * abs(p_hat - 0.5)
        r_hall = yes_rate if label == "no" else 0.0
        overall = (0.7*r_unc + 0.3*r_hall) - pen

        out[idxs[k]] = {"overall": float(overall), "format": 1.0, "accuracy": 0.0}

    return out
