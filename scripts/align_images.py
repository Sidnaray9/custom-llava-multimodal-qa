"""Attach an image path to every validation / test question via CLIP retrieval.

    python scripts/align_images.py --captions data/corpus/caption_val.jsonl \
        --vqa data/corpus/vqa_val.jsonl --images data/corpus/images/test_val \
        --out data/corpus/vqa_val_with_images.jsonl [--gold data/corpus/caption_val_gold.jsonl]
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llava_mcq.align import alignment_accuracy, attach_images, best_image_per_caption  # noqa: E402
from llava_mcq.data import read_jsonl, write_jsonl  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--captions", required=True)
    ap.add_argument("--vqa", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gold", default=None, help="caption file with true images, to score alignment")
    ap.add_argument("--model", default="AlpachinoNLP/LongCLIP-ViT-B-32")
    args = ap.parse_args()

    from transformers import CLIPModel, CLIPProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, proc = CLIPModel.from_pretrained(args.model), CLIPProcessor.from_pretrained(args.model)
    captions = read_jsonl(args.captions)
    image_root = Path(args.images)
    images = sorted(str(p) for p in image_root.glob("*.jpg"))
    data_root = image_root.parent.parent  # paths are stored relative to the corpus folder

    hits = best_image_per_caption(model, proc, [c["caption"] for c in captions], images, device=device)
    mapping = {str(c["caption_id"]): str(Path(h["image"]).relative_to(data_root))
               for c, h in zip(captions, hits)}
    rows = attach_images(read_jsonl(args.vqa), mapping)
    write_jsonl(args.out, rows)

    dupes = sum(n - 1 for n in Counter(mapping.values()).values() if n > 1)
    print(f"{len(mapping)} captions -> {len(set(mapping.values()))} unique images "
          f"({dupes} images chosen more than once); {len(rows)} questions updated")
    if args.gold:
        pred = [{"caption_id": k, "image": v} for k, v in mapping.items()]
        print(f"alignment accuracy: {alignment_accuracy(read_jsonl(args.gold), pred):.2%}")


if __name__ == "__main__":
    main()
