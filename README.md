## Dataset Tokenization Pipeline

`src/dataset.py` contains the data utilities that prepare the WikiQA span-extraction dataset for training/evaluating extractive QA models such as DistilBERT or BERT. The module provides four main pieces of functionality:

1. **`load_extractive_qa_dataset`** – loads the annotated CSV (`data/extractive_qa.csv`) as a Hugging Face `DatasetDict`, shuffling and splitting into train/validation.
2. **`TokenizationConfig` / `build_tokenizer`** – standardizes tokenizer creation (fast DistilBERT tokenizer by default) and keeps configurable truncation/stride parameters in one place.
3. **`tokenize_training_dataset`** – tokenizes the training split with sliding windows, strips questions, and aligns the gold character spans to token indices (`start_positions`, `end_positions`). Answers that fall outside a window are mapped to the `[CLS]` token.
4. **`tokenize_validation_dataset`** – tokenizes the validation split while preserving `example_id` and filtered `offset_mapping`, so model predictions can be projected back to character spans during post-processing.

### Quick Smoke Test

Once the dependencies are installed (`pip install -r requirements.txt`), you can exercise all helpers with:

```bash
PYTHONPATH=src python - <<'PY'
from dataset import (
    load_extractive_qa_dataset,
    build_tokenizer,
    TokenizationConfig,
    tokenize_training_dataset,
    tokenize_validation_dataset,
)

datasets = load_extractive_qa_dataset()
tokenizer = build_tokenizer("distilbert-base-cased")
config = TokenizationConfig()

train_feats = tokenize_training_dataset(datasets["train"].select(range(2)), tokenizer, config)
val_feats = tokenize_validation_dataset(datasets["validation"].select(range(2)), tokenizer, config)

print("Train start/end:", train_feats[0]["start_positions"], train_feats[0]["end_positions"])
print("Val example:", val_feats[0]["example_id"])
PY
```

To inspect the actual context tokens and their character spans during alignment:

```bash
PYTHONPATH=src python - <<'PY'
from dataset import load_extractive_qa_dataset, build_tokenizer, TokenizationConfig, tokenize_validation_dataset

data = load_extractive_qa_dataset()
tok = build_tokenizer("distilbert-base-cased")
cfg = TokenizationConfig()
example = tokenize_validation_dataset(data["validation"].select(range(1)), tok, cfg)[0]

tokens = tok.convert_ids_to_tokens(example["input_ids"])
for idx, (token, offset) in enumerate(zip(tokens, example["offset_mapping"])):
    if offset is None:
        continue
    print(f"{idx:>3}: {token:<12} chars[{offset[0]}:{offset[1]}]")
PY
```

These snippets confirm that tokenization, doc-stride chunking, and span alignment operate correctly before you integrate the dataset into the training/evaluation loops.
