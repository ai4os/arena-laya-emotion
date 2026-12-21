#!/usr/bin/env python3
"""Download dair-ai/emotion and convert it to Laya's JSONL format.

    python prepare_data.py
    python prepare_data.py --train-size 2000
"""
import argparse
import collections
import json
import random
from pathlib import Path

QID = "emotion"
INSTRUCTIONS = "Which emotion does the author of this text express?"
DESCRIPTIONS = {
    "sadness": "the author feels sad, down, hurt or hopeless",
    "joy": "the author feels happy, pleased, content or excited",
    "love": "the author feels affection, tenderness, care or romantic fondness",
    "anger": "the author feels angry, annoyed, irritated or resentful",
    "fear": "the author feels afraid, anxious, nervous or threatened",
    "surprise": "the author feels surprised, amazed or caught off guard",
}


def build_questions(label_names):
    criteria = {n: DESCRIPTIONS.get(n, "the author expresses %s" % n) for n in label_names}
    return {QID: {"type": "choice", "instructions": INSTRUCTIONS, "criteria": criteria}}


def build_rows(texts, label_ids, label_names, questions):
    return [
        {"state": t, "questions": questions, "expected": {QID: label_names[int(i)]}}
        for t, i in zip(texts, label_ids)
    ]


def norm(text):
    return " ".join(text.lower().split())


def stratified_subsample(rows, n, seed):
    if n >= len(rows):
        return rows
    by_label = collections.defaultdict(list)
    for r in rows:
        by_label[r["expected"][QID]].append(r)
    rng = random.Random(seed)
    out = []
    for label, group in sorted(by_label.items()):
        k = max(1, round(n * len(group) / len(rows)))
        out.extend(rng.sample(group, min(k, len(group))))
    rng.shuffle(out)
    return out[:n]


def write_jsonl(rows, path):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default="data")
    ap.add_argument("--train-size", type=int, default=None, help="stratified subsample of the train split")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from datasets import load_dataset

    ds = load_dataset("dair-ai/emotion")
    names = ds["train"].features["label"].names
    questions = build_questions(names)

    rows = {s: build_rows(ds[s]["text"], ds[s]["label"], names, questions)
            for s in ("train", "validation", "test")}

    # Drop train texts that also appear in validation/test to avoid leakage.
    held_out = {norm(r["state"]) for s in ("validation", "test") for r in rows[s]}
    before = len(rows["train"])
    rows["train"] = [r for r in rows["train"] if norm(r["state"]) not in held_out]
    removed = before - len(rows["train"])

    if args.train_size:
        rows["train"] = stratified_subsample(rows["train"], args.train_size, args.seed)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for split, rs in rows.items():
        write_jsonl(rs, out / ("%s.jsonl" % split))

    test_counts = collections.Counter(r["expected"][QID] for r in rows["test"])
    meta = {
        "dataset": "dair-ai/emotion",
        "labels": names,
        "sizes": {s: len(rs) for s, rs in rows.items()},
        "train_rows_removed_for_overlap_with_val_or_test": removed,
        "test_class_counts": dict(test_counts),
        "test_majority_class_accuracy": max(test_counts.values()) / len(rows["test"]),
        "test_random_accuracy": 1.0 / len(names),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()