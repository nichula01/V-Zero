import os, json, argparse
from pathlib import Path
from datasets import Dataset

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images_dir", required=True)
    ap.add_argument("--out_parquet", required=True)
    ap.add_argument("--coco_instances_json", default=None)
    ap.add_argument("--max_images", type=int, default=2000)
    args = ap.parse_args()

    img_paths = []
    for ext in ("*.jpg","*.jpeg","*.png","*.webp"):
        img_paths += list(Path(args.images_dir).glob(ext))
    img_paths = [str(p) for p in img_paths][:args.max_images]
    if not img_paths:
        raise SystemExit("No images found.")

    present_map = {}
    if args.coco_instances_json:
        coco = json.load(open(args.coco_instances_json, "r"))
        id2cat = {c["id"]: c["name"] for c in coco["categories"]}
        imgid2file = {im["id"]: im.get("file_name", "") for im in coco["images"]}
        tmp = {}
        for ann in coco["annotations"]:
            fn = imgid2file.get(ann["image_id"], "")
            if fn:
                tmp.setdefault(fn, set()).add(id2cat.get(ann["category_id"], ""))
        present_map = tmp

    vocab = ["cat","dog","car","bus","bicycle","motorcycle","person","laptop","phone",
             "chair","table","bottle","cup","book","tv","bird","horse"]

    rows = []
    for p in img_paths:
        fn = os.path.basename(p)
        present = sorted(list(present_map.get(fn, set()))) if present_map else []
        meta = {"image_path": p, "present_entities": present, "vocab": vocab}
        rows.append({"problem": "vzero_seed", "answer": json.dumps(meta, ensure_ascii=False), "images": [p]})

    ds = Dataset.from_list(rows)
    Path(os.path.dirname(args.out_parquet)).mkdir(parents=True, exist_ok=True)
    ds.to_parquet(args.out_parquet)
    print("Wrote:", args.out_parquet, "rows:", len(ds))

if __name__ == "__main__":
    main()
