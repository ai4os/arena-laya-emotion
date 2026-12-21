#!/usr/bin/env python3
"""Fine-tune Laya on emotion with laya.train.finetune (validation is used as eval data).

    python finetune.py --out ./laya-emotion
    python finetune.py --out ./laya-emotion-quick --epochs 1
"""
import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="convaiinnovations/laya", help="starting checkpoint")
    ap.add_argument("--data", default="data/train.jsonl")
    ap.add_argument("--eval-data", default="data/validation.jsonl")
    ap.add_argument("--out", required=True, help="output folder for the fine-tuned checkpoint")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--micro-batch", type=int, default=8, help="lower it (4, 2, 1) if you run out of memory")
    ap.add_argument("--grad-accum", type=int, default=8, help="effective batch = micro-batch x grad-accum")
    ap.add_argument("--encoder-lr", type=float, default=2.5e-5)
    ap.add_argument("--head-lr", type=float, default=1e-4)
    ap.add_argument("--loss", choices=["rlcd", "soft-ce"], default="rlcd")
    ap.add_argument("--shuffle-options", action="store_true", help="shuffle option order every epoch")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto", help="auto | cuda | mps | cpu")
    ap.add_argument("--dry-run", action="store_true", help="inspect the dataset without training")
    args = ap.parse_args()

    from laya.train import TrainConfig, dry_run, finetune

    config = TrainConfig(
        epochs=args.epochs,
        micro_batch=args.micro_batch,
        grad_accum=args.grad_accum,
        encoder_lr=args.encoder_lr,
        head_lr=args.head_lr,
        loss=args.loss,
        shuffle_options=("choice",) if args.shuffle_options else (),
        seed=args.seed,
        eval_data=args.eval_data,
    )

    if args.dry_run:
        dry_run(data=args.data, model_dir=args.base, config=config)
        return

    summary = finetune(args.data, args.base, args.out, config, device=args.device)

    Path(args.out).mkdir(parents=True, exist_ok=True)
    slim = {k: summary[k] for k in
            ("train_items", "calibration_items", "eval_items", "skipped", "epoch_loss", "temperature")
            if k in summary}
    report = summary.get("train_report") or {}
    slim["validation_before"] = report.get("before")
    slim["validation_after"] = report.get("after")
    path = Path(args.out) / "finetune_summary.json"
    path.write_text(json.dumps(slim, indent=2, default=str), encoding="utf-8")

    print("\nCheckpoint saved to %s" % args.out)
    print("Summary in %s" % path)
    print("Next step:\n  python evaluate.py --model %s --name finetuned" % args.out)


if __name__ == "__main__":
    main()