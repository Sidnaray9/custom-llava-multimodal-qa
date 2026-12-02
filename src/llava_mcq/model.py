"""LLaVA-style multiple-choice VQA model.

    image -> CLIP vision tower (frozen) -> patch tokens -> projector -> LM embedding space
    [projected image tokens ; prompt token embeddings] -> causal LM
    logits at the last prompt position, restricted to the four answer tokens -> A/B/C/D

Treating the answer as a 4-way choice over next-token logits gives
deterministic predictions and no free-text parsing. The catch, and the
largest single fix in this project, is choosing the right four tokens: after
"Answer:" the natural continuation is " A" (space-prefixed), which is a
different vocabulary entry from "A".
"""

from __future__ import annotations

from typing import List, Optional, Sequence

import torch
from torch import nn


# --------------------------------------------------------------------------- #
# Answer tokens
# --------------------------------------------------------------------------- #
def answer_token_ids(tokenizer, letters: Sequence[str] = "ABCD", leading_space: bool = True,
                     prompt_suffix: str = "Answer:") -> List[int]:
    """Token id for each answer letter as it would follow `prompt_suffix`.

    With leading_space=True this checks that " A" is a single token and that it
    is exactly the token produced at the "Answer: A" boundary.
    """
    ids = []
    for letter in letters:
        piece = (" " if leading_space else "") + letter
        toks = tokenizer.encode(piece, add_special_tokens=False)
        if len(toks) != 1:
            raise ValueError(f"{piece!r} is not a single token: {toks}")
        if leading_space:
            boundary = tokenizer.encode(prompt_suffix + piece, add_special_tokens=False)
            if boundary[-1] != toks[0]:
                raise ValueError(f"{piece!r} tokenises differently after {prompt_suffix!r}")
        ids.append(toks[0])
    return ids


# --------------------------------------------------------------------------- #
# Projectors
# --------------------------------------------------------------------------- #
class MLPProjector(nn.Module):
    """Two-layer MLP over patch tokens (CLS dropped), as in LLaVA-1.5."""

    uses_cls = False

    def __init__(self, vision_dim: int, text_dim: int, hidden_dim: Optional[int] = None,
                 dropout: float = 0.1):
        super().__init__()
        hidden_dim = hidden_dim or text_dim
        self.net = nn.Sequential(nn.Linear(vision_dim, hidden_dim), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(hidden_dim, text_dim))

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.net(hidden[:, 1:, :])


class GatedGlobalProjector(nn.Module):
    """Patch MLP plus a gated copy of the projected CLS token added to every patch.

    F_i = LN(P_local(LN(h_i)) + sigmoid(a) * P_global(LN(h_cls))), with a = -1.5 at
    start so training begins close to local-only behaviour. This was a negative
    result (see README), kept so it can be reproduced.
    """

    uses_cls = True

    def __init__(self, vision_dim: int, text_dim: int, dropout: float = 0.1,
                 gate_init: float = -1.5):
        super().__init__()
        self.patch_norm = nn.LayerNorm(vision_dim)
        self.cls_norm = nn.LayerNorm(vision_dim)
        self.local = nn.Sequential(nn.Linear(vision_dim, text_dim), nn.GELU(),
                                   nn.Dropout(dropout), nn.Linear(text_dim, text_dim))
        self.glob = nn.Linear(vision_dim, text_dim)
        self.gate = nn.Parameter(torch.tensor(gate_init))
        self.out_norm = nn.LayerNorm(text_dim)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        local = self.local(self.patch_norm(hidden[:, 1:, :]))
        glob = self.glob(self.cls_norm(hidden[:, 0, :])).unsqueeze(1)
        return self.out_norm(local + torch.sigmoid(self.gate) * glob)


PROJECTORS = {"mlp": MLPProjector, "gated_global": GatedGlobalProjector}


# --------------------------------------------------------------------------- #
# Full model
# --------------------------------------------------------------------------- #
class LlavaMCQ(nn.Module):
    def __init__(self, vision_model: nn.Module, language_model: nn.Module,
                 answer_ids: Sequence[int], projector: str = "mlp"):
        super().__init__()
        self.vision = vision_model
        self.lm = language_model
        self.register_buffer("answer_ids", torch.tensor(list(answer_ids)), persistent=False)
        self.projector = PROJECTORS[projector](vision_model.config.hidden_size,
                                               language_model.config.hidden_size)
        for p in list(self.vision.parameters()) + list(self.lm.parameters()):
            p.requires_grad = False

    @classmethod
    def from_pretrained(cls, vision_id: str, text_id: str, answer_ids: Sequence[int],
                        projector: str = "mlp", dtype: Optional[torch.dtype] = None):
        from transformers import AutoModelForCausalLM, CLIPVisionModel

        vision = CLIPVisionModel.from_pretrained(vision_id, torch_dtype=dtype)
        lm = AutoModelForCausalLM.from_pretrained(text_id, torch_dtype=dtype)
        return cls(vision, lm, answer_ids, projector)

    def add_lora(self, rank: int = 8, alpha: int = 16, dropout: float = 0.05,
                 targets: Sequence[str] = ("q_proj", "k_proj", "v_proj", "o_proj")) -> None:
        """Attach LoRA adapters to the LM attention projections (adapters kept in fp32)."""
        from peft import LoraConfig, TaskType, get_peft_model

        cfg = LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=dropout,
                         target_modules=list(targets), bias="none", task_type=TaskType.CAUSAL_LM)
        self.lm = get_peft_model(self.lm, cfg)
        for name, p in self.lm.named_parameters():
            if "lora_" in name:
                p.data = p.data.float()

    def freeze_projector(self) -> None:
        for p in self.projector.parameters():
            p.requires_grad = False

    def trainable_parameters(self) -> List[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    def forward(self, pixel_values, input_ids, attention_mask, labels=None) -> dict:
        """Prompts must be right-padded: the answer is read at the last real token."""
        lm_dtype = self.lm.get_input_embeddings().weight.dtype
        with torch.no_grad():
            hidden = self.vision(pixel_values=pixel_values.to(self.vision.dtype)).last_hidden_state
        image_embeds = self.projector(hidden.float()).to(lm_dtype)
        text_embeds = self.lm.get_input_embeddings()(input_ids)

        embeds = torch.cat([image_embeds, text_embeds], dim=1)
        n_img = image_embeds.shape[1]
        mask = torch.cat([attention_mask.new_ones(attention_mask.shape[0], n_img), attention_mask], dim=1)
        logits = self.lm(inputs_embeds=embeds, attention_mask=mask, use_cache=False).logits

        last = n_img + attention_mask.sum(dim=1) - 1
        rows = torch.arange(input_ids.shape[0], device=input_ids.device)
        answer_logits = logits[rows, last][:, self.answer_ids].float()

        loss = None
        if labels is not None:
            valid = labels >= 0
            loss = (nn.functional.cross_entropy(answer_logits[valid], labels[valid])
                    if valid.any() else answer_logits.sum() * 0.0)
        return {"loss": loss, "answer_logits": answer_logits}
