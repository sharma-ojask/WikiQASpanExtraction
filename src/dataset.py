"""
Utilities to load the WikiQA span extraction data and convert it into
tokenized features that can be used for training/evaluating extractive
question answering models such as DistilBERT.
"""

from dataclasses import dataclass
from typing import Dict, List

from datasets import Dataset, DatasetDict, load_dataset
from transformers import AutoTokenizer, PreTrainedTokenizerBase


DEFAULT_DATA_PATH = "data/extractive_qa.csv"


@dataclass
class TokenizationConfig:
    """
    Configuration options controlling how contexts/questions are tokenized
    and aligned to the gold span indices.
    """

    model_name: str = "distilbert-base-cased"
    max_length: int = 384
    doc_stride: int = 128
    padding: str = "max_length"


def load_extractive_qa_dataset(
    csv_path: str = DEFAULT_DATA_PATH,
    validation_size: float = 0.2,
    seed: int = 42,
) -> DatasetDict:
    """
    Load the annotated WikiQA data from CSV and return a DatasetDict with
    train/validation splits.
    """
    raw_dataset = load_dataset("csv", data_files=csv_path)["train"]
    dataset_dict = raw_dataset.train_test_split(
        test_size=validation_size, seed=seed, shuffle=True
    )

    # Rename the splits for clarity
    return DatasetDict(
        {
            "train": dataset_dict["train"],
            "validation": dataset_dict["test"],
        }
    )


def build_tokenizer(model_name: str) -> PreTrainedTokenizerBase:
    """
    Convenience helper that always returns a fast tokenizer which exposes
    the offset mappings required for span alignment.
    """

    return AutoTokenizer.from_pretrained(model_name, use_fast=True)


def _prepare_examples(
    examples: Dict[str, List],
    tokenizer: PreTrainedTokenizerBase,
    *,
    config: TokenizationConfig,
    is_training: bool,
) -> Dict[str, List]:
    # Questions can have leading whitespace. Stripping helps the tokenizer.
    questions = [q.strip() for q in examples["question"]]
    contexts = examples["context"]

    pad_on_right = tokenizer.padding_side == "right"
    truncation_side = "only_second" if pad_on_right else "only_first"

    tokenized_examples = tokenizer(
        questions if pad_on_right else contexts,
        contexts if pad_on_right else questions,
        truncation=truncation_side,
        max_length=config.max_length,
        stride=config.doc_stride,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding=config.padding,
    )

    sample_mapping = tokenized_examples.pop("overflow_to_sample_mapping")
    offset_mapping = tokenized_examples.pop("offset_mapping")

    start_positions: List[int] = []
    end_positions: List[int] = []
    example_ids: List[str] = []

    for i, offsets in enumerate(offset_mapping):
        input_ids = tokenized_examples["input_ids"][i]
        cls_index = input_ids.index(tokenizer.cls_token_id)
        sequence_ids = tokenized_examples.sequence_ids(i)
        sample_index = sample_mapping[i]

        if is_training:
            start_char = int(examples["answer_start"][sample_index])
            end_char = int(examples["answer_end"][sample_index])
        else:
            offset_mapping[i] = [
                (o if sequence_ids[k] == (1 if pad_on_right else 0) else None)
                for k, o in enumerate(offsets)
            ]

        if not is_training:
            example_ids.append(examples["id"][sample_index])
            continue

        # Identify the start and end token positions inside the context window.
        token_start_index = 0
        while sequence_ids[token_start_index] != (1 if pad_on_right else 0):
            token_start_index += 1
        token_end_index = len(input_ids) - 1
        while sequence_ids[token_end_index] != (1 if pad_on_right else 0):
            token_end_index -= 1

        # If the span is not fully inside the context window, send the model
        # to predict the [CLS] token. HuggingFace's QA recipe.
        if not (
            offsets[token_start_index][0] <= start_char
            and offsets[token_end_index][1] >= end_char
        ):
            start_positions.append(cls_index)
            end_positions.append(cls_index)
            continue

        while (
            token_start_index < len(offsets)
            and offsets[token_start_index][0] <= start_char
        ):
            token_start_index += 1
        start_positions.append(token_start_index - 1)

        while offsets[token_end_index][1] >= end_char:
            token_end_index -= 1
        end_positions.append(token_end_index + 1)

    if is_training:
        tokenized_examples["start_positions"] = start_positions
        tokenized_examples["end_positions"] = end_positions
    else:
        tokenized_examples["example_id"] = example_ids
        tokenized_examples["offset_mapping"] = offset_mapping

    return tokenized_examples


def tokenize_training_dataset(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizerBase,
    config: TokenizationConfig,
) -> Dataset:
    """
    Tokenize and align for the training split.
    """

    return dataset.map(
        lambda examples: _prepare_examples(
            examples, tokenizer, config=config, is_training=True
        ),
        batched=True,
        remove_columns=dataset.column_names,
    )


def tokenize_validation_dataset(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizerBase,
    config: TokenizationConfig,
) -> Dataset:
    """
    Tokenize the validation split. Alignment metadata is preserved so that
    post-processing can project predictions back to character spans.
    """

    return dataset.map(
        lambda examples: _prepare_examples(
            examples, tokenizer, config=config, is_training=False
        ),
        batched=True,
        remove_columns=dataset.column_names,
    )
