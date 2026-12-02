# Data

The model was trained on a private 65k-question multiple-choice VQA corpus (not redistributable). No images, questions or predictions are included in this repository.

Corpus shape, for reference:

| Split | Images | Questions | Image known? |
|---|---|---|---|
| Train | 10,000 | 56,055 labelled | yes |
| Validation | 600 | 3,300 | no, recovered from captions with `scripts/align_images.py` |
| Test | 1,000 | 5,538 (labels hidden) | no, recovered the same way |

To run the code on your own data, place it under `data/corpus/` in this format, one JSON object per line:

```json
{"image": "images/train/000123.jpg", "question": "What is the man holding?",
 "options": ["a kite", "an umbrella", "a phone", "a bag"], "answer": "B"}
```

`answer` may be a letter, an index 0 to 3, or the option text, and is omitted for unlabelled files. For the alignment step, a caption file has `{"caption_id": ..., "caption": ...}` per line, and each question carries `caption_ids` instead of `image`.

Public datasets with the same shape (image + four options + one answer) include [A-OKVQA](https://allenai.org/project/a-okvqa/home) multiple-choice and [ScienceQA](https://scienceqa.github.io/) (image subset).
