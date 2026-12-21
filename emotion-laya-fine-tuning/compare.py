#!/usr/bin/env python3
"""Compare two evaluate.py reports and test whether the difference is significant (exact McNemar).

    python compare.py results/baseline.json results/finetuned.json
"""
import json
import math
import sys
from pathlib import Path


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    a, b = load(sys.argv[1]), load(sys.argv[2])
    ga = [p["gold"] for p in a["predictions"]]
    gb = [p["gold"] for p in b["predictions"]]
    if ga != gb:
        raise SystemExit("The two reports were not made on the same examples in the same order")

    ca = [p["pred"] == p["gold"] for p in a["predictions"]]
    cb = [p["pred"] == p["gold"] for p in b["predictions"]]
    only_a = sum(1 for x, y in zip(ca, cb) if x and not y)
    only_b = sum(1 for x, y in zip(ca, cb) if y and not x)
    p_value = mcnemar_exact(only_a, only_b)

    ma, mb = a["metrics"], b["metrics"]
    lines = []
    lines.append("| metric | %s | %s | delta |" % (a["name"], b["name"]))
    lines.append("|---|---|---|---|")

    def row(label, key, fmt="%.4f"):
        va, vb = ma[key], mb[key]
        lines.append("| %s | %s | %s | %+.4f |" % (label, fmt % va, fmt % vb, vb - va))

    row("accuracy", "accuracy")
    row("macro-F1", "macro_f1")
    row("ECE (lower = better calibrated)", "ece")
    row("NLL (lower = better)", "nll")
    row("ms per example", "ms_per_example", "%.1f")
    lines.append("")
    lines.append("| per-class F1 | %s | %s | delta |" % (a["name"], b["name"]))
    lines.append("|---|---|---|---|")
    for lab in a["labels"]:
        fa, fb = ma["per_class"][lab]["f1"], mb["per_class"][lab]["f1"]
        lines.append("| %s | %.3f | %.3f | %+.3f |" % (lab, fa, fb, fb - fa))
    lines.append("")
    lines.append("Examples (n=%d): only %s correct: %d | only %s correct: %d" %
                 (len(ca), a["name"], only_a, b["name"], only_b))
    lines.append("Exact McNemar: p = %.3g  ->  %s" % (
        p_value, "statistically significant difference (p<0.05)" if p_value < 0.05
        else "cannot claim a difference with this test"))
    lines.append("Baselines: random %.3f | majority class %.3f" %
                 (ma["random_accuracy"], ma["majority_class_accuracy"]))

    text = "\n".join(lines)
    print(text)
    out = Path(sys.argv[2]).with_name("comparison.md")
    out.write_text(text + "\n", encoding="utf-8")
    print("\n-> %s" % out)


if __name__ == "__main__":
    main()