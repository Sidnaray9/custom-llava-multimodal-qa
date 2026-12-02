"""Recover which image each question belongs to, using CLIP caption-image retrieval.

The validation and test images arrive in one unlabelled folder, and each
question carries only a caption id. For every caption I take the image with
the highest CLIP text-image score (independent nearest neighbour). Caption and
image batches are streamed so peak memory depends on the batch sizes, not on
the size of the image pool, while the search stays exhaustive.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

import torch
from PIL import Image


@torch.no_grad()
def best_image_per_caption(model, processor, captions: Sequence[str], image_paths: Sequence[str],
                           caption_batch: int = 32, image_batch: int = 64,
                           device: str = "cpu") -> List[dict]:
    model.eval().to(device)
    # Encode all images once (batched), keep normalised embeddings on device.
    image_embs = []
    for i in range(0, len(image_paths), image_batch):
        imgs = [Image.open(p).convert("RGB") for p in image_paths[i:i + image_batch]]
        px = processor(images=imgs, return_tensors="pt")["pixel_values"].to(device)
        e = model.get_image_features(pixel_values=px)
        image_embs.append(e / e.norm(dim=-1, keepdim=True))

    scale = model.logit_scale.exp()
    results = []
    for i in range(0, len(captions), caption_batch):
        tok = processor(text=list(captions[i:i + caption_batch]), return_tensors="pt",
                        padding=True, truncation=True).to(device)
        t = model.get_text_features(**tok)
        t = t / t.norm(dim=-1, keepdim=True)
        best_score = torch.full((t.shape[0],), -1e9, device=device)
        best_idx = torch.zeros(t.shape[0], dtype=torch.long, device=device)
        offset = 0
        for block in image_embs:  # running argmax over image blocks
            scores = scale * t @ block.T
            s, j = scores.max(dim=1)
            better = s > best_score
            best_score[better], best_idx[better] = s[better], j[better] + offset
            offset += block.shape[0]
        results += [{"image": image_paths[k], "score": float(sc)}
                    for k, sc in zip(best_idx.tolist(), best_score.tolist())]
    return results


def attach_images(vqa_rows: List[dict], caption_to_image: Dict[str, str]) -> List[dict]:
    """Copy the recovered image path onto every question via its caption id(s)."""
    out = []
    for row in vqa_rows:
        ids = row.get("caption_ids", row.get("caption_id"))
        ids = ids if isinstance(ids, list) else [ids]
        image = next((caption_to_image[str(c)] for c in ids if str(c) in caption_to_image), None)
        out.append({**row, "image": image})
    return out


def alignment_accuracy(gold: List[dict], pred: List[dict]) -> float:
    """Share of (caption_id, image) gold pairs that the prediction reproduces."""
    g = {(str(r["caption_id"]), Path(r["image"]).name) for r in gold}
    p = {(str(r["caption_id"]), Path(r["image"]).name) for r in pred}
    return len(g & p) / len(g)
