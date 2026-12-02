"""CPU tests with tiny randomly initialised models (no downloads, no GPU)."""

import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llava_mcq.align import alignment_accuracy, attach_images  # noqa: E402
from llava_mcq.data import MCQDataset, answer_index, format_prompt  # noqa: E402
from llava_mcq.model import LlavaMCQ  # noqa: E402
from llava_mcq.train import cosine_with_warmup, train  # noqa: E402

transformers = pytest.importorskip("transformers")


def tiny_model(projector="mlp"):
    from transformers import CLIPVisionConfig, CLIPVisionModel, Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(0)
    vision = CLIPVisionModel(CLIPVisionConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                              num_attention_heads=4, image_size=32, patch_size=16))
    lm = Qwen3ForCausalLM(Qwen3Config(vocab_size=64, hidden_size=48, intermediate_size=96,
                                      num_hidden_layers=2, num_attention_heads=4,
                                      num_key_value_heads=2, head_dim=12))
    return LlavaMCQ(vision, lm, answer_ids=[10, 11, 12, 13], projector=projector)


def batch(n=4, seq=7):
    mask = torch.ones(n, seq, dtype=torch.long)
    mask[0, 5:] = 0  # one right-padded prompt
    return {"pixel_values": torch.randn(n, 3, 32, 32), "input_ids": torch.randint(0, 64, (n, seq)),
            "attention_mask": mask, "labels": torch.tensor([0, 1, 2, 3])[:n]}


@pytest.mark.parametrize("projector", ["mlp", "gated_global"])
def test_forward_shapes_and_only_projector_trains(projector):
    m = tiny_model(projector)
    out = m(**batch())
    assert out["answer_logits"].shape == (4, 4) and out["loss"].ndim == 0
    out["loss"].backward()
    assert all(p.grad is None for p in m.vision.parameters())
    assert all(p.grad is None for p in m.lm.parameters())
    assert any(p.grad is not None for p in m.projector.parameters())


def test_answer_read_at_last_real_token():
    m = tiny_model().eval()
    b = batch()
    full = m(**b)["answer_logits"][0]
    b2 = {k: v[:1].clone() for k, v in b.items()}
    b2["input_ids"], b2["attention_mask"] = b2["input_ids"][:, :5], b2["attention_mask"][:, :5]
    assert torch.allclose(full, m(**b2)["answer_logits"][0], atol=1e-5)


def test_lora_trains_adapters_only():
    m = tiny_model()
    m.freeze_projector()
    m.add_lora(rank=2, alpha=4)
    names = [n for n, p in m.named_parameters() if p.requires_grad]
    assert names and all("lora_" in n for n in names)


def test_training_reduces_loss_and_resumes(tmp_path):
    m = tiny_model()
    torch.manual_seed(1)
    fixed = batch()
    data = [{k: v[i] for k, v in fixed.items()} for i in range(4)] * 4

    class DS(torch.utils.data.Dataset):
        def __len__(self): return len(data)
        def __getitem__(self, i): return data[i]

    def collate(items):
        return {k: torch.stack([x[k] for x in items]) for k in items[0]}

    m.eval()
    before = m(**fixed)["loss"].item()
    hist = train(m, DS(), collate, lr=1e-2, epochs=3, batch_size=4, grad_accum=1, device="cpu",
                 num_workers=0, out_dir=str(tmp_path), checkpoint_every=2, log_every=1)
    m.eval()
    assert m(**fixed)["loss"].item() < before and hist
    assert (tmp_path / "resume.pt").exists() and (tmp_path / "trainable_weights.pt").exists()
    train(tiny_model(), DS(), collate, lr=1e-2, epochs=3, batch_size=4, grad_accum=1, device="cpu",
          num_workers=0, resume_from=str(tmp_path / "resume.pt"), log_every=1)


def test_cosine_schedule_warms_up_then_decays():
    opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    sched = cosine_with_warmup(opt, warmup_steps=5, total_steps=100)
    lrs = []
    for _ in range(100):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step(); sched.step()
    assert lrs[0] < lrs[4] <= 1.0 and lrs[-1] < 0.01


def test_data_helpers(tmp_path):
    assert answer_index("C") == 2 and answer_index(1) == 1
    assert answer_index("cat", ["dog", "cat"]) == 1 and answer_index(None) is None
    assert format_prompt("Q?", ["a", "b"]).endswith("D. \nAnswer:")
    rows = [{"image": "x.jpg", "question": "q", "options": ["1", "2", "3", "4"], "answer": "B"},
            {"image": "y.jpg", "question": "q", "options": ["1", "2", "3", "4"]}]
    p = tmp_path / "d.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows))
    assert len(MCQDataset(p)) == 2 and len(MCQDataset(p, labelled_only=True)) == 1
    assert MCQDataset(p, limit=1).items[0]["label"] == 1


def test_alignment_helpers():
    vqa = [{"caption_ids": [7], "q": 1}, {"caption_id": 8, "q": 2}]
    out = attach_images(vqa, {"7": "images/a.jpg", "8": "images/b.jpg"})
    assert [r["image"] for r in out] == ["images/a.jpg", "images/b.jpg"]
    gold = [{"caption_id": 7, "image": "images/a.jpg"}, {"caption_id": 8, "image": "images/b.jpg"}]
    pred = [{"caption_id": "7", "image": "a.jpg"}, {"caption_id": "8", "image": "c.jpg"}]
    assert alignment_accuracy(gold, pred) == 0.5
