# Building a LLaVA-Style Visual Question Answering Model from Parts

I joined a frozen LongCLIP vision encoder to Qwen3-0.6B through a trained projector and raised 4-way multiple-choice VQA accuracy from 26.85% to 65.21% (random is 25%). The largest single gain, +21 points, came from fixing which answer tokens the model was scored on, not from any architecture change.

![Validation accuracy for each configuration](assets/accuracy_progression.png)

## Why I built this
Vision-language assistants such as LLaVA are built by connecting a pretrained image encoder to a pretrained language model. I wanted to build one myself, from those two parts, under a tight compute budget (a single Colab GPU). The aim was to find out which parts of the design matter, and to change one thing at a time so that each gain can be attributed to its cause. I did this during my MSc in AI.

## What I did
- **Recovered the image for each question.** The validation and test images came in one unlabelled folder; each question had only a caption id. I used LongCLIP as a text-to-image retriever, streaming caption and image batches so the search stays exhaustive while memory stays bounded. This matched 99.83% of validation captions to the right image.
- **Built the model.** It takes 49 LongCLIP patch tokens (CLS dropped) through a 2-layer MLP projector into Qwen's embedding space, places them before the prompt, and reads Qwen's logits for the four answer letters at the last prompt token. The answer is a 4-way classification over next-token logits, so there is no free text to parse and predictions are deterministic.
- **Diagnosed the weak baseline before adding capacity.** The baseline predicted D 1,504 times and C only 267 times on a balanced validation set. The cause was in the tokenizer: after `Answer:`, Qwen continues with `" A"` (token 362), not `"A"` (token 32), so the model was trained and scored on vocabulary entries it would never naturally produce.
- **Changed one variable per experiment** and kept the 4,000-question training subset and the full validation set fixed until the design settled:
  - aligned answer tokens;
  - a gated global-context projector;
  - LoRA (rank 8) on Qwen's attention projections, with the projector frozen;
  - 4x more data;
  - finally all 56,055 questions with 5% warmup and cosine decay.
- **Made long runs survivable.** The final run saves the adapter, optimiser and scheduler state every 4,000 batches. Colab disconnected at batch 12,000; I resumed from that checkpoint, and the rebuilt model reproduced its validation accuracy exactly before the test predictions were written.

## Results
The model was trained on a private 65k-question multiple-choice VQA corpus (not redistributable): 11,600 images, each with 5 to 6 four-option questions, split into 56k training, 3,300 validation and 5,538 test questions. Each configuration was trained once (seed 0), so there are no error bars.

| Configuration | Training questions | Trainable parameters | Val. accuracy | Change |
|---|---|---|---|---|
| Baseline: MLP projector, bare `A`-`D` tokens | 4,000 | 1.84M | 26.85% | |
| Space-prefixed answer tokens | 4,000 | 1.84M | 47.88% | +21.03 pp |
| Gated global-context projector (rejected) | 4,000 | 2.63M | 26.18% | -21.70 pp |
| LoRA r=8 on q/k/v/o, projector frozen | 4,000 | 2.29M (0.33%) | 55.58% | +7.70 pp |
| Same, more data | 16,000 | 2.29M | 60.88% | +5.30 pp |
| Same, all data, warmup + cosine | 56,055 | 2.29M | **65.21%** | +4.33 pp |

Predicted answer counts tell the same story. The validation labels are close to balanced (A 842, B 823, C 832, D 803). The baseline predicted A 549, B 980, C 267, D 1,504, and the rejected projector collapsed to D (2,256). The final model predicts A 824, B 856, C 864, D 756.

What I take from it:
- **Get the output interface right first.** That one fix gave more than half of the total gain.
- **Adapt the language model with LoRA** rather than making the projector more elaborate.
- **The model was still data-limited** when training stopped.

The global-context projector added the same projected CLS vector to every patch token. That probably made the patch tokens less distinct from each other, and its failure rules out this mechanism, not the value of global context.

Limitations:
- **Single runs.** The 21-point gain is far beyond seed noise; the final 4.33 points needs 2 to 3 seeds to be firm.
- **Confounded final step.** It changed both data size and the schedule, so that gain is not attributable to either alone.
- **Projector never retrained at scale.** It was trained on 4,000 questions and then frozen.
- **One epoch.** Every run used a single epoch.
- **Token fix applied to training and scoring together.** The model was retrained with corrected tokens rather than rescored, so the two effects are not separated.
- **Test accuracy unavailable.** Test labels are hidden. I checked the 5,538 test predictions structurally only.

## Tech stack
Python, PyTorch, Hugging Face Transformers, PEFT (LoRA), LongCLIP-ViT-B/32, Qwen3-0.6B, Google Colab (single GPU).

## How to run
The original corpus is private (see [data/README.md](data/README.md)), so the commands below expect any image + multiple-choice dataset in the same JSONL format under `data/corpus/`.

```bash
git clone https://github.com/Sidnaray9/custom-llava-multimodal-qa.git
cd custom-llava-multimodal-qa
pip install -r requirements.txt
pytest -q                                   # CPU tests with tiny random models, no downloads

# on a GPU (or open notebooks/colab_train.ipynb in Colab)
python scripts/align_images.py --captions data/corpus/caption_val.jsonl --vqa data/corpus/vqa_val.jsonl \
    --images data/corpus/images/test_val --out data/corpus/vqa_val_with_images.jsonl
python scripts/run_experiment.py --config configs/exp1_answer_tokens.yaml
python scripts/run_experiment.py --config configs/final_full.yaml --predict-test
```

Each config in `configs/` is one row of the results table; it overrides `configs/base.yaml`. A disconnected final run continues with `--resume outputs/final_full/resume.pt`.

## Project structure
```
src/llava_mcq/
  data.py      JSONL loading, prompt format, batching
  model.py     projectors, answer-token selection, LLaVA-style model, LoRA
  align.py     caption-to-image retrieval with LongCLIP
  train.py     training with warmup/cosine and resumable checkpoints, prediction, accuracy
scripts/       align_images.py, run_experiment.py
configs/       one YAML per experiment
notebooks/     colab_train.ipynb
tests/         CPU tests with tiny random models
```

## What I'd do next
- Train the projector and the LoRA adapters jointly on all the data; the final model still uses a projector fitted on 7% of it.
- Run 3 seeds per configuration and rescore the baseline checkpoint with corrected tokens, to separate the training effect from the scoring effect.
- Retest global context as one extra visual token instead of adding it to every patch.

## Acknowledgements
Built with [PyTorch](https://pytorch.org/), [Hugging Face Transformers](https://github.com/huggingface/transformers) and [PEFT](https://github.com/huggingface/peft). Models: [LongCLIP-ViT-B-32](https://huggingface.co/AlpachinoNLP/LongCLIP-ViT-B-32) (Long-CLIP, Zhang et al., 2024) and [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) (Qwen Team, 2025). The architecture follows LLaVA (Liu et al., 2023), and the adapters follow LoRA (Hu et al., 2021).

## License
MIT

---
Built by Sid Narayanan · [LinkedIn](https://www.linkedin.com/in/siddharth-narayanan-19b86722a/) · [GitHub](https://github.com/Sidnaray9)
