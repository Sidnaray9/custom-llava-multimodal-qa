"""Train one configuration and score it on the validation set.

    python scripts/run_experiment.py --config configs/exp1_answer_tokens.yaml
    python scripts/run_experiment.py --config configs/final_full.yaml --resume outputs/final_full/resume.pt
    python scripts/run_experiment.py --config configs/final_full.yaml --predict-test

Writes outputs/<name>/trainable_weights.pt and results/<name>.json.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llava_mcq.data import LETTERS, Collator, MCQDataset, write_jsonl  # noqa: E402
from llava_mcq.model import LlavaMCQ, answer_token_ids  # noqa: E402
from llava_mcq.train import accuracy, distribution, predict, train  # noqa: E402


def merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: str) -> dict:
    base = yaml.safe_load((ROOT / "configs" / "base.yaml").read_text())
    return merge(base, yaml.safe_load(Path(path).read_text()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--predict-test", action="store_true")
    ap.add_argument("--eval-only", action="store_true", help="load outputs/<name> weights, skip training")
    args = ap.parse_args()
    cfg = load_config(args.config)
    out_dir = ROOT / "outputs" / cfg["name"]

    from transformers import AutoTokenizer, CLIPImageProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(cfg["text_model"])
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    collate = Collator(tok, CLIPImageProcessor.from_pretrained(cfg["vision_model"]),
                       cfg["max_text_length"])

    ids = answer_token_ids(tok, leading_space=cfg["answer_leading_space"])
    model = LlavaMCQ.from_pretrained(cfg["vision_model"], cfg["text_model"], ids,
                                     cfg["projector"], dtype=dtype)
    if cfg["init_projector"]:
        state = torch.load(ROOT / cfg["init_projector"], map_location="cpu")
        model.load_state_dict({k: v for k, v in state.items() if k.startswith("projector.")},
                              strict=False)
    if cfg["freeze_projector"]:
        model.freeze_projector()
    if cfg["lora"]:
        model.add_lora(**cfg["lora"])
    model.to(device)
    n_train = sum(p.numel() for p in model.trainable_parameters())
    print(f"answer tokens {dict(zip(LETTERS, ids))}; trainable parameters {n_train:,}")

    d = cfg["data"]
    if args.eval_only:
        model.load_state_dict(torch.load(out_dir / "trainable_weights.pt", map_location="cpu"),
                              strict=False)
    else:
        train_set = MCQDataset(ROOT / d["train"], ROOT / d["root"], d["train_limit"], labelled_only=True)
        t = cfg["train"]
        train(model, train_set, collate, lr=t["lr"], epochs=t["epochs"], batch_size=t["batch_size"],
              grad_accum=t["grad_accum"], weight_decay=t["weight_decay"], schedule=t["schedule"],
              warmup_ratio=t["warmup_ratio"], seed=t["seed"], device=device, out_dir=str(out_dir),
              checkpoint_every=t["checkpoint_every"], resume_from=args.resume)

    val = MCQDataset(ROOT / d["val"], ROOT / d["root"])
    preds = predict(model, val, collate, device=device)
    labels = [x["label"] for x in val.items]
    result = {"name": cfg["name"], "val_accuracy": accuracy(preds, labels),
              "val_prediction_counts": distribution(preds),
              "val_gold_counts": distribution([y for y in labels if y >= 0]),
              "train_rows": d["train_limit"], "trainable_parameters": n_train, "seed": cfg["train"]["seed"]}
    print(json.dumps(result, indent=2))
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / f"{cfg['name']}.json").write_text(json.dumps(result, indent=2) + "\n")

    if args.predict_test:
        test = MCQDataset(ROOT / d["test"], ROOT / d["root"])
        test_preds = predict(model, test, collate, device=device)
        write_jsonl(out_dir / "test_predictions.jsonl",
                    [{**row, "answer": LETTERS[p]} for row, p in zip(test.rows, test_preds)])


if __name__ == "__main__":
    main()
