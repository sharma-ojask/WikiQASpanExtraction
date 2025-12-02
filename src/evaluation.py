"""
evaluation.py

Evaluate a trained extractive QA model on your validation set.
Uses the trained model in checkpoint-1110 and computes EM/F1.
"""

import json
import torch
from transformers import DistilBertForQuestionAnswering, AutoTokenizer
from dataset import TokenizationConfig, tokenize_validation_dataset

import argparse
import re

import pandas as pd
from datasets import Dataset

def normalize_text(s: str) -> str:
    """Lower text, remove punctuation, articles and extra whitespace."""
    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)
    def remove_punc(text):
        return re.sub(r"[^\w\s]", "", text)
    def white_space_fix(text):
        return " ".join(text.split())
    return white_space_fix(remove_articles(remove_punc(s.lower())))

def compute_exact(a_gold: str, a_pred: str) -> int:
    return int(normalize_text(a_gold) == normalize_text(a_pred))

def compute_f1(a_gold: str, a_pred: str) -> float:
    gold_tokens = normalize_text(a_gold).split()
    pred_tokens = normalize_text(a_pred).split()
    if not gold_tokens or not pred_tokens:
        return int(gold_tokens == pred_tokens)
    common = set(gold_tokens) & set(pred_tokens)
    if not common:
        return 0
    precision = len(common) / len(pred_tokens)
    recall = len(common) / len(gold_tokens)
    return 2 * (precision * recall) / (precision + recall)

def main(model_path="../checkpoint-1110", val_csv="../data/llm_annotated_draft.csv"):
    df = pd.read_csv(val_csv)
    full_dataset = Dataset.from_pandas(df)
    dataset_dict = full_dataset.train_test_split(test_size=0.2, seed=42, shuffle=True)
    raw_dataset = dataset_dict["test"]
    print(f"Total examples: {len(full_dataset)}")
    print(f"Training examples: {len(dataset_dict['train'])}")
    print(f"Evaluating on {len(raw_dataset)} validation examples")

    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)

    config = TokenizationConfig()
    tokenized_validation = tokenize_validation_dataset(raw_dataset, tokenizer, config)

    print(f"Number of raw examples: {len(raw_dataset)}")
    print(f"Number of tokenized features: {len(tokenized_validation)}")
    if len(tokenized_validation) > 0:
        print(f"Keys in tokenized features: {tokenized_validation[0].keys()}")

    id_to_context = {}
    id_to_answer = {}
    for i in range(len(raw_dataset)):
        example_id = str(raw_dataset[i]["id"])
        id_to_context[example_id] = raw_dataset[i]["context"]
        id_to_answer[example_id] = raw_dataset[i]["answer_text"]

    print(f"Type of tokenized_validation: {type(tokenized_validation)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DistilBertForQuestionAnswering.from_pretrained(model_path)
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    predictions = dict()

    exact_matches = []
    f1_scores = []

    for i in range(len(tokenized_validation)):
        feature = tokenized_validation[i]
        example_id = feature["example_id"]
        feature["context"] = id_to_context[example_id]

        input_ids = torch.tensor([feature["input_ids"]]).to(device)
        attention_mask = torch.tensor([feature["attention_mask"]]).to(device)
        with torch.no_grad():
            outputs = model(input_ids, attention_mask)

        answer_start_index = outputs.start_logits.argmax()
        answer_end_index = outputs.end_logits.argmax()
        predict_answer_tokens = feature["input_ids"][answer_start_index : answer_end_index + 1]

        pred_text = tokenizer.decode(predict_answer_tokens)
        gold_text = id_to_answer[example_id]
        predictions[example_id] = (pred_text, gold_text)

        exact_matches.append(compute_exact(gold_text, pred_text))
        f1_scores.append(compute_f1(gold_text, pred_text))

    em = 100.0 * sum(exact_matches) / len(exact_matches)
    f1 = 100.0 * sum(f1_scores) / len(f1_scores)

    print(f"\nExact Match (EM): {em:.2f}")
    print(f"F1 Score: {f1:.2f}")

    with open("predictions.json", "w") as f:
        json.dump(predictions, f, indent=2)
    print("\nPredictions saved to predictions.json")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="checkpoint-1110")
    parser.add_argument("--val_csv", type=str, default="../data/llm_annotated_draft.csv")
    args = parser.parse_args()
    main(args.model_path, args.val_csv)
