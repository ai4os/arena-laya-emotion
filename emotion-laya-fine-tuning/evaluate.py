#!/usr/bin/env python3
"""Evaluate a Laya checkpoint on the emotion test set and write results/<name>.json.

    python evaluate.py --model convaiinnovations/laya --name baseline
    python evaluate.py --model ./laya-emotion          --name finetuned
"""
import argparse
import collections
import json
import math
import time
from pathlib import Path


def load_rows(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        raise SystemExit("%s is empty" % path)
    return rows


def shared_question(rows):
    questions = rows[0]["questions"]
    if len(questions) != 1:
        raise SystemExit("Expected exactly one question per row, found %d" % len(questions))
    if any(r["questions"] != questions for r in rows):
        raise SystemExit("Rows do not share the same question; the comparison would not be fair")
    return questions, next(iter(questions))


def wilson(correct, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = correct / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (centre - half, centre + half)


def ece(confs, corrects, bins=15):
    n = len(confs)
    total = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i, c in enumerate(confs) if (lo < c <= hi) or (b == 0 and c == 0.0)]
        if idx:
            acc = sum(corrects[i] for i in idx) / len(idx)
            conf = sum(confs[i] for i in idx) / len(idx)
            total += len(idx) / n * abs(acc - conf)
    return total


def compute_metrics(golds, preds, confs, true_probs, labels):
    n = len(golds)
    corrects = [int(g == p) for g, p in zip(golds, preds)]
    acc = sum(corrects) / n
    lo, hi = wilson(sum(corrects), n)

    per_class = {}
    for lab in labels:
        tp = sum(1 for g, p in zip(golds, preds) if g == lab and p == lab)
        fp = sum(1 for g, p in zip(golds, preds) if g != lab and p == lab)
        fn = sum(1 for g, p in zip(golds, preds) if g == lab and p != lab)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per_class[lab] = {"precision": prec, "recall": rec, "f1": f1, "support": tp + fn}

    confusion = {g: {p: 0 for p in labels} for g in labels}
    for g, p in zip(golds, preds):
        confusion[g][p] += 1

    gold_counts = collections.Counter(golds)
    return {
        "n": n,
        "accuracy": acc,
        "accuracy_ci95": [lo, hi],
        "macro_f1": sum(v["f1"] for v in per_class.values()) / len(labels),
        "ece": ece(confs, corrects),
        "mean_confidence": sum(confs) / n,
        "nll": -sum(math.log(max(p, 1e-6)) for p in true_probs) / n,
        "majority_class_accuracy": max(gold_counts.values()) / n,
        "random_accuracy": 1.0 / len(labels),
        "per_class": per_class,
        "confusion_gold_by_pred": confusion,
    }


def predict_all(agent, states, questions, qid, batch_size, chunk=256):
    out = []
    t0 = time.perf_counter()
    for start in range(0, len(states), chunk):
        part = states[start:start + chunk]
        results = agent.predict_batch(part, questions, batch_size=batch_size)
        if len(results) != len(part):
            raise RuntimeError("predict_batch returned %d results for %d inputs" % (len(results), len(part)))
        for res in results:
            a = res["answers"][qid]
            out.append((a["choice"], float(a["answer_confidence"]), a["probabilities"]))
        done = min(start + chunk, len(states))
        print("  %d/%d  (%.1fs)" % (done, len(states), time.perf_counter() - t0), flush=True)
    return out, time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="Hugging Face repo or local checkpoint folder")
    ap.add_argument("--name", required=True, help="report name: results/<name>.json")
    ap.add_argument("--data", default="data/test.jsonl")
    ap.add_argument("--device", default=None, help="cuda | mps | cpu (default: automatic)")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None, help="only the first N examples (quick check)")
    ap.add_argument("--results-dir", default="results")
    args = ap.parse_args()

    rows = load_rows(args.data)
    if args.limit:
        rows = rows[:args.limit]
    questions, qid = shared_question(rows)
    labels = list(questions[qid]["criteria"].keys())
    golds = [r["expected"][qid] for r in rows]
    states = [r["state"] for r in rows]

    import laya

    print("Loading %s ..." % args.model, flush=True)
    agent = laya.load(args.model, device=args.device)
    print("Evaluating %d examples ..." % len(states), flush=True)
    preds_raw, seconds = predict_all(agent, states, questions, qid, args.batch_size)

    preds = [p for p, _, _ in preds_raw]
    confs = [c for _, c, _ in preds_raw]
    true_probs = [probs.get(g, 0.0) for (_, _, probs), g in zip(preds_raw, golds)]

    m = compute_metrics(golds, preds, confs, true_probs, labels)
    m["seconds"] = seconds
    m["ms_per_example"] = 1000 * seconds / len(states)

    report = {
        "name": args.name,
        "model": args.model,
        "data": args.data,
        "labels": labels,
        "metrics": m,
        "predictions": [{"gold": g, "pred": p, "conf": c} for g, p, c in zip(golds, preds, confs)],
    }
    Path(args.results_dir).mkdir(parents=True, exist_ok=True)
    path = Path(args.results_dir) / ("%s.json" % args.name)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    lo, hi = m["accuracy_ci95"]
    print("\n=== %s ===" % args.name)
    print("accuracy      %.4f   (95%% CI %.4f-%.4f)   n=%d" % (m["accuracy"], lo, hi, m["n"]))
    print("macro-F1      %.4f" % m["macro_f1"])
    print("ECE           %.4f   (mean confidence %.4f)" % (m["ece"], m["mean_confidence"]))
    print("NLL           %.4f" % m["nll"])
    print("baselines     random %.3f | majority class %.3f" % (m["random_accuracy"], m["majority_class_accuracy"]))
    print("speed         %.1f ms/example" % m["ms_per_example"])
    print("per-class F1  " + "  ".join("%s %.3f" % (k, v["f1"]) for k, v in m["per_class"].items()))
    print("-> %s" % path)


if __name__ == "__main__":
    main()