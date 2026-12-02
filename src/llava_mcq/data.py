"""Data loading for image + multiple-choice question records.

Expected JSONL record (one per question):

    {"image": "images/train/000123.jpg", "question": "...",
     "options": ["...", "...", "...", "..."], "answer": "B"}

`answer` may be a letter, an index 0-3, or the option text; it is optional
for unlabelled (test) files.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, List, Optional

import torch
from PIL import Image
from torch.utils.data import Dataset

LETTERS = ["A", "B", "C", "D"]

PROMPT = (
    "<image>\n"  # literal marker text; image tokens are prepended as embeddings
    "Answer the multiple choice question using only one letter: A, B, C, or D.\n"
    "Question: {question}\n"
    "Options:\n"
    "A. {a}\nB. {b}\nC. {c}\nD. {d}\n"
    "Answer:"
)


def read_jsonl(path: str | Path) -> List[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def answer_index(answer, options: Optional[list] = None) -> Optional[int]:
    """Map a letter, an index or the option text to 0-3. None if unknown."""
    if answer is None:
        return None
    if isinstance(answer, int):
        return answer if 0 <= answer <= 3 else None
    text = str(answer).strip()
    if text in LETTERS:
        return LETTERS.index(text)
    if text in {"0", "1", "2", "3"}:
        return int(text)
    if options:
        for i, opt in enumerate(options[:4]):
            if str(opt).strip() == text:
                return i
    return None


def format_prompt(question: str, options: list) -> str:
    opts = (list(options) + [""] * 4)[:4]
    return PROMPT.format(question=question, a=opts[0], b=opts[1], c=opts[2], d=opts[3])


class MCQDataset(Dataset):
    def __init__(self, path: str | Path, image_root: str | Path = ".",
                 limit: Optional[int] = None, labelled_only: bool = False):
        rows = read_jsonl(path)
        if limit is not None:
            rows = rows[:limit]  # a fixed prefix, so subsets are comparable across runs
        self.items = []
        for row in rows:
            label = answer_index(row.get("answer"), row.get("options"))
            if labelled_only and label is None:
                continue
            self.items.append({
                "image": str(Path(image_root) / row["image"]),
                "prompt": format_prompt(row["question"], row["options"]),
                "label": -1 if label is None else label,
            })
        self.rows = rows

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> dict:
        return self.items[i]


class Collator:
    """Load images, run the CLIP image processor and tokenise prompts."""

    def __init__(self, tokenizer, image_processor, max_length: int = 192):
        self.tokenizer, self.image_processor, self.max_length = tokenizer, image_processor, max_length

    def __call__(self, batch: List[dict]) -> dict:
        images = [Image.open(x["image"]).convert("RGB") for x in batch]
        pixels = self.image_processor(images=images, return_tensors="pt")["pixel_values"]
        text = self.tokenizer([x["prompt"] for x in batch], padding=True, truncation=True,
                              max_length=self.max_length, return_tensors="pt")
        return {"pixel_values": pixels, "input_ids": text["input_ids"],
                "attention_mask": text["attention_mask"],
                "labels": torch.tensor([x["label"] for x in batch], dtype=torch.long)}
