"""
evaluation.py

Evaluate a trained extractive QA model on your validation set.
Uses the trained model in checkpoint-1110 and computes EM/F1.
"""

import json
import torch
from transformers import DistilBertForQuestionAnswering, AutoTokenizer
from datasets import load_dataset
from dataset import TokenizationConfig, tokenize_validation_dataset, load_extractive_qa_dataset

from collections import defaultdict
import argparse
import re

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


def postprocess_predictions(features, start_logits_list, end_logits_list, max_answer_length=30):
    """
    Converts model token predictions to character spans in context,
    aggregates predictions across sliding-window features per example.
    """
    example_to_features = defaultdict(list)
    for i, f in enumerate(features):
        example_to_features[f["example_id"]].append({
            "start_logits": start_logits_list[i],
            "end_logits": end_logits_list[i],
            "offset_mapping": f["offset_mapping"],
            "context": f["context"]
        })

    predictions = {}
    for example_id, feats in example_to_features.items():
        best_score = float("-inf")
        best_text = ""
        for f in feats:
            start_logits = f["start_logits"]
            end_logits = f["end_logits"]
            offsets = f["offset_mapping"]
            context = f["context"]

            start_indexes = sorted(range(len(start_logits)), key=lambda i: start_logits[i], reverse=True)[:20]
            end_indexes = sorted(range(len(end_logits)), key=lambda i: end_logits[i], reverse=True)[:20]

            for start_index in start_indexes:
                for end_index in end_indexes:
                    if start_index >= len(offsets) or end_index >= len(offsets):
                        continue
                    if offsets[start_index] is None or offsets[end_index] is None:
                        continue
                    if end_index < start_index:
                        continue
                    length = offsets[end_index][1] - offsets[start_index][0]
                    if length > max_answer_length:
                        continue
                    score = start_logits[start_index] + end_logits[end_index]
                    if score > best_score:
                        best_score = score
                        start_char, end_char = offsets[start_index][0], offsets[end_index][1]
                        best_text = context[start_char:end_char]
        predictions[example_id] = best_text
    return predictions


def main(model_path="../checkpoint-1110", val_csv="../data/llm_annotated_draft.csv"):
    import pandas as pd
    from datasets import Dataset
    import os

    df = pd.read_csv(val_csv)
    full_dataset = Dataset.from_pandas(df)
    
    dataset_dict = full_dataset.train_test_split(test_size=0.2, seed=42, shuffle=True)
    raw_dataset = dataset_dict["test"]  #validation
    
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
    
    tokenized_features = []
    for i in range(len(tokenized_validation)):
        feature = dict(tokenized_validation[i])
        
        if "example_id" in feature:
            example_id = str(feature["example_id"])
        elif "id" in feature:
            example_id = str(feature["id"])
        elif "overflow_to_sample_mapping" in feature:
            example_idx = feature["overflow_to_sample_mapping"]
            example_id = str(raw_dataset[example_idx]["id"])
        else:
            example_id = str(raw_dataset[i]["id"])
        
        feature["example_id"] = example_id
        feature["context"] = id_to_context[example_id]
        
        tokenized_features.append(feature)
    
    print(f"After processing, sample keys: {tokenized_features[0].keys()}")
    print(f"Context present: {'context' in tokenized_features[0]}")

    model = DistilBertForQuestionAnswering.from_pretrained(model_path)
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    all_start_logits = []
    all_end_logits = []
    all_features = []

    for i, feature in enumerate(tokenized_features):
        input_ids = torch.tensor([feature["input_ids"]]).to(device)
        attention_mask = torch.tensor([feature["attention_mask"]]).to(device)
        with torch.no_grad():
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        all_start_logits.append(outputs.start_logits[0].cpu().numpy())
        all_end_logits.append(outputs.end_logits[0].cpu().numpy())
        all_features.append(feature)

    predictions = postprocess_predictions(all_features, all_start_logits, all_end_logits)


    exact_matches = []
    f1_scores = []

    for example_id, gold_text in id_to_answer.items():
        if example_id in predictions:
            pred_text = predictions[example_id]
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