"""Training and evaluation loops, with resumable checkpoints.

Long Colab runs disconnect, so the loop saves the trainable weights, the
optimiser and scheduler state and the batch position every
`checkpoint_every` batches, and `resume_from` continues from there.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from pathlib import Path
from typing import Optional

import torch
from torch.utils.data import DataLoader, Subset

from .data import LETTERS


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def cosine_with_warmup(optimizer, warmup_steps: int, total_steps: int):
    def factor(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def _trainable_state(model) -> dict:
    names = {n for n, p in model.named_parameters() if p.requires_grad}
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if k in names}


def train(model, dataset, collate, *, lr: float, epochs: int = 1, batch_size: int = 2,
          grad_accum: int = 4, weight_decay: float = 0.01, warmup_ratio: float = 0.0,
          schedule: str = "constant", max_grad_norm: float = 1.0, seed: int = 0,
          device: str = "cuda", num_workers: int = 2, out_dir: Optional[str] = None,
          checkpoint_every: int = 0, resume_from: Optional[str] = None, log_every: int = 50):
    seed_everything(seed)
    n_batches = math.ceil(len(dataset) / batch_size)
    params = model.trainable_parameters()
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    total_updates = math.ceil(n_batches / grad_accum) * epochs
    scheduler = (cosine_with_warmup(optimizer, int(warmup_ratio * total_updates), total_updates)
                 if schedule == "cosine" else None)

    start_epoch, start_batch, history = 0, 0, []
    if resume_from:
        ck = torch.load(resume_from, map_location="cpu")
        model.load_state_dict(ck["weights"], strict=False)
        optimizer.load_state_dict(ck["optimizer"])
        if scheduler and ck.get("scheduler"):
            scheduler.load_state_dict(ck["scheduler"])
        start_epoch, start_batch, history = ck["epoch"], ck["batch"], ck["history"]
        print(f"resumed at epoch {start_epoch}, batch {start_batch}")

    model.train()
    for epoch in range(start_epoch, epochs):
        # A seeded permutation per epoch: on resume, skip the batches already seen
        # without loading their images.
        order = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(seed + epoch))
        skip = start_batch if epoch == start_epoch else 0
        loader = DataLoader(Subset(dataset, order[skip * batch_size:].tolist()),
                            batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, collate_fn=collate)
        optimizer.zero_grad(set_to_none=True)
        running = 0.0
        for step, batch in enumerate(loader, start=skip):
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(**batch)["loss"]
            (loss / grad_accum).backward()
            running += loss.item()
            if (step + 1) % grad_accum == 0 or step + 1 == n_batches:
                torch.nn.utils.clip_grad_norm_(params, max_grad_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                if scheduler:
                    scheduler.step()
            if (step + 1) % log_every == 0:
                history.append(running / log_every)
                print(f"epoch {epoch + 1} batch {step + 1}/{n_batches} loss {history[-1]:.4f}")
                running = 0.0
            if out_dir and checkpoint_every and (step + 1) % checkpoint_every == 0:
                Path(out_dir).mkdir(parents=True, exist_ok=True)
                torch.save({"weights": _trainable_state(model), "optimizer": optimizer.state_dict(),
                            "scheduler": scheduler.state_dict() if scheduler else None,
                            "epoch": epoch, "batch": step + 1, "history": history},
                           Path(out_dir) / "resume.pt")
    if out_dir:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        torch.save(_trainable_state(model), Path(out_dir) / "trainable_weights.pt")
    return history


@torch.inference_mode()
def predict(model, dataset, collate, batch_size: int = 8, device: str = "cuda",
            num_workers: int = 2) -> list:
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, collate_fn=collate)
    preds = []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items() if k != "labels"}
        preds += model(**batch)["answer_logits"].argmax(dim=-1).tolist()
    return preds


def accuracy(preds: list, labels: list) -> float:
    pairs = [(p, y) for p, y in zip(preds, labels) if y >= 0]
    return sum(p == y for p, y in pairs) / len(pairs)


def distribution(preds: list) -> dict:
    c = Counter(preds)
    return {LETTERS[i]: c.get(i, 0) for i in range(4)}
